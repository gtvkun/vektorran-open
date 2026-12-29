"""Per-slice KPIs ``metric/slicing`` (``docs/specs/slicing.md`` §7).

Reads ``report.extra["slicing"]`` (published by ``scheduler/sliced``) and summarizes per slice ``<name>``:

* ``slice_<name>_tput_mbps`` — DL goodput of the slice over the whole network (ACKed payload / time);
* ``slice_<name>_prb_util`` — mean share of all PRBs (cells × PRBs × slots) held by the slice;
* ``slice_<name>_quota_util`` — PRBs held / PRBs of the slice quota (≥ 1 when it uses shared PRBs);
* ``slice_<name>_hol_delay_ms`` — mean over active (cell, slot) pairs of the largest HOL delay;
* ``slice_<name>_sla_violation_rate`` — violated / active (cell, slot) pairs;
* ``slice_<name>_isolation`` — mean guarantee ratio ``prb / min(quota, demand)`` (1 = its guarantee always held,
  whatever the load of the other slices).

Without slicing data (a scenario without ``slicing:``) only ``slicing_slots`` (0) is reported.

PT-BR: KPIs por fatia ``metric/slicing`` (``docs/specs/slicing.md`` §7).

Lê ``report.extra["slicing"]`` (publicado pelo ``scheduler/sliced``) e resume por fatia ``<name>``: vazão útil de DL
da fatia na rede inteira, fração média de todos os PRBs usada, PRBs usados / PRBs da cota, média do maior atraso HOL
nos pares (célula, slot) ativos, taxa de violação de SLA e razão média de garantia ``prb / min(cota, demanda)`` (1 =
garantia sempre cumprida, qualquer que seja a carga das outras fatias). Sem dados de fatiamento apenas
``slicing_slots`` (0) é reportado.
"""

from __future__ import annotations

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import SlotReport, SystemInfo
from vektorran.core.registry import register

__all__ = ["SlicingMetric"]


@register(
    "metric",
    "slicing",
    summary="Per-slice throughput, PRB utilization, HOL delay, SLA violation rate and isolation ratio.",
    description=__doc__ or "",
    references=["docs/specs/slicing.md §7", "3GPP TS 28.541 V17, SliceProfile (throughput, latency targets)"],
    status="tested",
    author="VektorRAN contributors",
    summary_pt="Vazão por fatia, utilização de PRBs, atraso HOL, taxa de violação de SLA e razão de isolamento.",
)
class SlicingMetric(Component):
    """Accumulates :class:`~vektorran.slicing.model.SliceSlotStats`.

    PT-BR: Acumula :class:`~vektorran.slicing.model.SliceSlotStats`.
    """

    def reset(self, info: SystemInfo) -> None:
        """Clear the accumulators.

        PT-BR: Zera os acumuladores.
        """
        super().reset(info)
        self.n_slots = 0
        self.names: list[str] = []

    def _init(self, n_s: int, names: list[str]) -> None:
        """Allocate the accumulators for the slices of the first report.

        PT-BR: Cria os acumuladores para as fatias do primeiro relatório.
        """
        self.names = list(names)
        z = np.zeros(n_s)
        self.bits, self.prb, self.quota = z.copy(), z.copy(), z.copy()
        self.hol_sum, self.active, self.viol = z.copy(), z.copy(), z.copy()
        self.guar_sum, self.guar_n = z.copy(), z.copy()

    def on_slot(self, report: SlotReport) -> None:
        """Accumulate the per-slice KPIs of one slot.

        PT-BR: Acumula os KPIs por fatia de um slot.
        """
        st = report.extra.get("slicing")
        if st is None:
            return
        if not self.names:
            self._init(len(st.names), st.names)
        self.n_slots += 1
        self.bits += st.served_bits.sum(axis=0)
        self.prb += st.prb.sum(axis=0)
        self.quota += st.quota.sum(axis=0)
        act = np.asarray(st.active, dtype=bool)
        self.active += act.sum(axis=0)
        self.viol += (np.asarray(st.violated, dtype=bool) & act).sum(axis=0)
        self.hol_sum += np.where(act, st.hol_max_s, 0.0).sum(axis=0)
        g = np.asarray(st.guarantee, dtype=float)
        self.guar_sum += np.nansum(g, axis=0)
        self.guar_n += np.isfinite(g).sum(axis=0)

    def summary(self) -> dict[str, float]:
        """Per-slice summary keys (see the card).

        PT-BR: Chaves de resumo por fatia (ver a ficha).
        """
        out = {"slicing_slots": float(self.n_slots)}
        if not self.names or self.info is None:
            return out
        info = self.info
        dur = max(self.n_slots, 1) * info.slot_duration_s
        tot = max(self.n_slots, 1) * info.n_cells * info.n_rb

        def ratio(a: np.ndarray, b: np.ndarray, empty: float) -> np.ndarray:
            """Safe ratio (nan when the denominator is 0).

            PT-BR: Razão segura (nan quando o denominador é 0).
            """
            return np.where(b > 0, a / np.maximum(b, 1e-300), empty)

        tput = self.bits / dur / 1e6
        util = self.prb / tot
        qutil = ratio(self.prb, self.quota, float("nan"))
        hol = ratio(self.hol_sum, self.active, 0.0) * 1e3
        viol = ratio(self.viol, self.active, 0.0)
        iso = ratio(self.guar_sum, self.guar_n, 1.0)
        for s, n in enumerate(self.names):
            out[f"slice_{n}_tput_mbps"] = float(tput[s])
            out[f"slice_{n}_prb_util"] = float(util[s])
            out[f"slice_{n}_quota_util"] = float(qutil[s])
            out[f"slice_{n}_hol_delay_ms"] = float(hol[s])
            out[f"slice_{n}_sla_violation_rate"] = float(viol[s])
            out[f"slice_{n}_isolation"] = float(iso[s])
        return out
