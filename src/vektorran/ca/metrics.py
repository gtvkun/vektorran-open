"""Metric ``carrier_aggregation``: per-CC and aggregated KPIs (``docs/specs/carrier_aggregation.md`` §6).

PT-BR: Métrica ``carrier_aggregation``: KPIs por CC e agregados (``docs/specs/carrier_aggregation.md`` §6).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SlotReport, SystemInfo
from vektorran.core.registry import register


@register(
    "metric",
    "carrier_aggregation",
    aliases=["ca"],
    summary="Per-CC and aggregated throughput, RB utilization and first-transmission BLER of a CA run.",
    summary_pt="Vazão por CC e agregada, utilização de RBs e BLER da primeira transmissão de uma execução com CA.",
    description=(
        "Reads the per-CC reports report.extra['cc_reports'] (index 0 = PCell) of a scenario with a carriers: "
        "section; a single-carrier report counts as one CC. Per CC k: cc<k>_mean_ue_tput_mbps, cc<k>_sum_tput_mbps, "
        "cc<k>_rb_utilization (used / available RB-slots), cc<k>_initial_bler (NACK fraction of new TBs). "
        "Aggregated: ca_mean_ue_tput_mbps, ca_p<q>_ue_tput_mbps, ca_sum_tput_mbps, n_cc and multi_cc_fraction "
        "(fraction of the scheduled UE-slots served on two or more CCs at once)."
    ),
    references=[
        "3GPP TS 38.300 V17.x §5.4.1 (carrier aggregation; version to be confirmed)",
        "3GPP TS 38.321 V17.x §5.3.2.1 (one HARQ entity per serving cell)",
    ],
    status="tested",
    author="VektorRAN contributors",
)
class CarrierAggregationMetric(Component):
    """Per-CC and aggregated KPIs of carrier aggregation (see the card).

    PT-BR: KPIs por CC e agregados da agregação de portadoras (ver a ficha).
    """

    class Params(ParamsModel):
        """Parameters of the metric. PT-BR: Parâmetros da métrica."""

        percentiles: list[float] = Field(
            [5.0, 50.0],
            description="Percentiles of the aggregated UE throughput.",
            json_schema_extra={"description_pt": "Percentis da vazão agregada por UE."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        """Clear the accumulators (the per-CC arrays are sized at the first report).

        PT-BR: Zera os acumuladores (os arrays por CC são dimensionados no primeiro relatório).
        """
        super().reset(info)
        self.n_slots = 0
        self.bits: np.ndarray | None = None  # [K,U], sized at the first report / PT: dimensionado no primeiro relatório
        self.rb_used = np.zeros(0)
        self.rb_cap = np.zeros(0)
        self.n_new = np.zeros(0)
        self.nack_new = np.zeros(0)
        self.sched_slots = 0
        self.multi_slots = 0

    def on_slot(self, report: SlotReport) -> None:
        """Accumulate the served bits, RB use, new-TB NACKs and multi-CC scheduling of every CC report.

        PT-BR: Acumula os bits servidos, o uso de RB, os NACKs de TBs novos e o escalonamento em várias CCs de todo
        relatório de CC.
        """
        reps = report.extra.get("cc_reports") or [report]
        k = len(reps)
        n_u = np.asarray(reps[0].ue["served_bits"]).shape[0]
        if self.bits is None or self.bits.shape != (k, n_u):
            self.bits = np.zeros((k, n_u))
            self.rb_used, self.rb_cap = np.zeros(k), np.zeros(k)
            self.n_new, self.nack_new = np.zeros(k), np.zeros(k)
        n_sched = np.zeros(n_u, dtype=np.int64)
        for i, r in enumerate(reps):
            self.bits[i] += np.asarray(r.ue["served_bits"], dtype=float)
            self.rb_used[i] += float(np.sum(r.cell["rb_used"]))
            self.rb_cap[i] += float(np.asarray(r.allocation.rb_owner).size)
            sched = np.asarray(r.ue["scheduled"], dtype=bool)
            new = sched & (np.asarray(r.ue["tbs_bits"]) > 0) & ~np.asarray(r.ue["is_retx"], dtype=bool)
            self.n_new[i] += new.sum()
            self.nack_new[i] += (new & ~np.asarray(r.ue["ack"], dtype=bool)).sum()
            n_sched += sched
        self.sched_slots += int((n_sched >= 1).sum())
        self.multi_slots += int((n_sched >= 2).sum())
        self.n_slots += 1

    def summary(self) -> dict[str, float]:
        """Per-CC and aggregated KPIs (keys in the card description).

        PT-BR: KPIs por CC e agregados (chaves na descrição da ficha).
        """
        assert self.info is not None
        dur = max(self.n_slots, 1) * self.info.slot_duration_s
        if self.bits is None:
            return {"n_cc": 0.0, "ca_sum_tput_mbps": 0.0, "ca_mean_ue_tput_mbps": 0.0}
        out: dict[str, float] = {"n_cc": float(self.bits.shape[0])}
        for i in range(self.bits.shape[0]):
            t = self.bits[i] / dur / 1e6
            out[f"cc{i}_mean_ue_tput_mbps"] = float(t.mean()) if t.size else 0.0
            out[f"cc{i}_sum_tput_mbps"] = float(t.sum())
            out[f"cc{i}_rb_utilization"] = float(self.rb_used[i] / self.rb_cap[i]) if self.rb_cap[i] else float("nan")
            out[f"cc{i}_initial_bler"] = float(self.nack_new[i] / self.n_new[i]) if self.n_new[i] else float("nan")
        agg = self.bits.sum(axis=0) / dur / 1e6
        out["ca_mean_ue_tput_mbps"] = float(agg.mean()) if agg.size else 0.0
        for q in self.params.percentiles:
            out[f"ca_p{q:g}_ue_tput_mbps"] = float(np.percentile(agg, q)) if agg.size else 0.0
        out["ca_sum_tput_mbps"] = float(agg.sum())
        out["multi_cc_fraction"] = float(self.multi_slots / self.sched_slots) if self.sched_slots else 0.0
        return out
