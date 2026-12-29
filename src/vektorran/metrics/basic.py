"""Basic metrics (reference components): throughput, SINR, Jain's fairness index.

PT-BR: Métricas básicas (componentes de referência): vazão, SINR, índice de justiça de Jain.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SlotReport, SystemInfo
from vektorran.core.registry import register


class _UeAccumulator(Component):
    """Shared accumulation of per-UE delivered bits.

    PT-BR: Acumulação compartilhada dos bits entregues por UE.
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.bits = np.zeros(info.n_ues)
        self.cell_bits = np.zeros(info.n_cells)
        self.n_slots = 0

    def on_slot(self, report: SlotReport) -> None:
        self.bits += report.ue["served_bits"]
        self.cell_bits += report.cell["served_bits"]
        self.n_slots += 1

    def ue_tput_bps(self) -> np.ndarray:
        assert self.info is not None
        dur = max(self.n_slots, 1) * self.info.slot_duration_s
        return self.bits / dur


@register(
    "metric",
    "throughput",
    summary="Mean/percentile UE throughput and mean cell throughput.",
    summary_pt="Vazão média/percentis por UE e vazão média da célula.",
    status="experimental",
    author="VektorRAN contributors",
)
class ThroughputMetric(_UeAccumulator):
    """UE throughput = delivered bits / simulated time.

    PT-BR: Vazão do UE = bits entregues / tempo simulado.
    """

    class Params(ParamsModel):
        percentiles: list[float] = Field(
            [5.0, 50.0, 95.0],
            description="UE throughput percentiles.",
            json_schema_extra={"description_pt": "Percentis da vazão por UE."},
        )

    params: Params

    def summary(self) -> dict[str, float]:
        t = self.ue_tput_bps() / 1e6
        out = {"mean_ue_tput_mbps": float(t.mean()) if t.size else 0.0}
        for q in self.params.percentiles:
            out[f"p{q:g}_ue_tput_mbps"] = float(np.percentile(t, q)) if t.size else 0.0
        assert self.info is not None
        dur = max(self.n_slots, 1) * self.info.slot_duration_s
        out["mean_cell_tput_mbps"] = float(self.cell_bits.mean() / dur / 1e6) if self.cell_bits.size else 0.0
        out["sum_tput_mbps"] = float(self.bits.sum() / dur / 1e6)
        return out


@register(
    "metric",
    "jain",
    summary="Jain's fairness index of the UE throughputs.",
    summary_pt="Índice de justiça de Jain das vazões dos UEs.",
    references=["R. Jain, D. Chiu, W. Hawe, DEC-TR-301, 1984, eq. (1)"],
    status="experimental",
    author="VektorRAN contributors",
)
class JainMetric(_UeAccumulator):
    """J = (Σx)² / (n Σx²).

    PT-BR: J = (Σx)² / (n Σx²).
    """

    def summary(self) -> dict[str, float]:
        return {"jain_index": jain_index(self.ue_tput_bps())}


def jain_index(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    den = x.size * np.sum(x**2)
    return float(np.sum(x) ** 2 / den) if den > 0 else 1.0


@register(
    "metric",
    "sinr",
    summary="Wideband (geometry) and effective SINR statistics.",
    summary_pt="Estatísticas da SINR de banda larga (geometria) e da SINR efetiva.",
    status="experimental",
    author="VektorRAN contributors",
)
class SinrMetric(Component):
    """Mean/median of the wideband SINR and of the effective SINR of scheduled UEs.

    PT-BR: Média/mediana da SINR de banda larga e da SINR efetiva dos UEs escalonados.
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.wb_sum = np.zeros(info.n_ues)
        self.eff_sum_db = 0.0
        self.eff_count = 0
        self.n_slots = 0

    def on_slot(self, report: SlotReport) -> None:
        self.wb_sum += report.ue["wideband_sinr_db"]
        eff = report.ue["sinr_eff_db"]
        ok = np.isfinite(eff)
        self.eff_sum_db += float(eff[ok].sum())
        self.eff_count += int(ok.sum())
        self.n_slots += 1

    def summary(self) -> dict[str, float]:
        wb = self.wb_sum / max(self.n_slots, 1)
        return {
            "mean_wideband_sinr_db": float(wb.mean()) if wb.size else float("nan"),
            "median_wideband_sinr_db": float(np.median(wb)) if wb.size else float("nan"),
            "mean_effective_sinr_db": self.eff_sum_db / self.eff_count if self.eff_count else float("nan"),
            "p5_wideband_sinr_db": float(np.percentile(wb, 5)) if wb.size else float("nan"),
        }


@register(
    "metric",
    "bler",
    summary="Initial (first-transmission) and overall BLER from the ACK/NACK of the slot reports.",
    summary_pt="BLER inicial (primeira transmissão) e global a partir dos ACK/NACK dos relatórios de slot.",
    references=["3GPP TS 38.214 §5.2.2.1 (CQI defined at a 10 % first-transmission BLER target)"],
    status="tested",
    author="VektorRAN contributors",
)
class BlerMetric(Component):
    """Counts decoded TBs: ``initial_bler`` = NACK fraction of new TBs, ``bler`` = of all TBs,
    ``mean_predicted_bler`` = mean of the abstraction's BLER over scheduled TBs. With carrier aggregation the TBs
    of every CC are counted (``report.extra["cc_reports"]``).

    PT-BR: Conta TBs decodificados: ``initial_bler`` = fração de NACK dos TBs novos, ``bler`` = de todos os TBs,
    ``mean_predicted_bler`` = média da BLER da abstração sobre os TBs escalonados. Com agregação de portadoras os
    TBs de toda CC são contados (``report.extra["cc_reports"]``).
    """

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.n = np.zeros(2)  # [new, retx] transmissions / PT: [novas, retx] transmissões
        self.nack = np.zeros(2)
        self.p_sum = 0.0

    def on_slot(self, report: SlotReport) -> None:
        # carrier aggregation: one TB per UE and CC, counted on every CC report
        # PT: agregação de portadoras: um TB por UE e CC, contado em todo relatório de CC
        for rep in report.extra.get("cc_reports") or (report,):
            self._count(rep)

    def _count(self, report: SlotReport) -> None:
        sch = np.asarray(report.ue["scheduled"], dtype=bool) & (np.asarray(report.ue["tbs_bits"]) > 0)
        if not sch.any():
            return
        retx = np.asarray(report.ue["is_retx"], dtype=bool)[sch]
        nack = ~np.asarray(report.ue["ack"], dtype=bool)[sch]
        for i, m in enumerate((~retx, retx)):
            self.n[i] += m.sum()
            self.nack[i] += (nack & m).sum()
        self.p_sum += float(np.asarray(report.ue["bler"], dtype=float)[sch].sum())

    def summary(self) -> dict[str, float]:
        tot = self.n.sum()
        return {
            "initial_bler": float(self.nack[0] / self.n[0]) if self.n[0] else float("nan"),
            "bler": float(self.nack.sum() / tot) if tot else float("nan"),
            "retx_fraction": float(self.n[1] / tot) if tot else float("nan"),
            "mean_predicted_bler": float(self.p_sum / tot) if tot else float("nan"),
        }
