"""Handover statistics metric (``docs/specs/rrm.md`` §9).

Consumes the :class:`~vektorran.core.interfaces.HoEvents` of ``report.extra["ho_events"]``
(records of the ``handover`` component, see :mod:`vektorran.rrm.handover`).

PT-BR: Métrica de estatísticas de handover (``docs/specs/rrm.md`` §9).

Consome os :class:`~vektorran.core.interfaces.HoEvents` de ``report.extra["ho_events"]`` (registros do
componente ``handover``, ver :mod:`vektorran.rrm.handover`).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SlotReport, SystemInfo
from vektorran.core.registry import register

_KINDS = ("ho", "pingpong", "rlf", "ho_failure", "reestablish", "too_late", "too_early", "wrong_cell")


@register(
    "metric",
    "handover",
    summary="HO statistics: HO / ping-pong / RLF / HO-failure / MRO counts, HO rate, interruption, time of stay.",
    description=(
        "Counts the records of report.extra['ho_events'] by kind; ho_rate_per_ue_per_s = HOs / (U · simulated "
        "time); pingpong_ratio = ping-pongs / HOs; interrupted_fraction = interrupted UE-time / total UE-time; "
        "mean_time_of_stay_s = mean time between consecutive HOs of a UE. n_ue_groups > 1 adds the HO rate of "
        "UE group g = u mod n_ue_groups (matches mobility speed_dist='groups')."
    ),
    references=["3GPP TR 36.839 V11.1.0 (HO performance metrics, ping-pong)", "3GPP TS 38.300 §15.5.2.2 (MRO)"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"n_ue_groups": 3}],
    summary_pt=(
        "Estatísticas de HO: contagens de HO / ping-pong / RLF / falha de HO / "
        "MRO, taxa de HO, interrupção, tempo de permanência."
    ),
)
class HandoverMetric(Component):
    """Accumulates handover events.

    PT-BR: Acumula eventos de handover.
    """

    class Params(ParamsModel):
        n_ue_groups: int = Field(
            1,
            ge=1,
            le=64,
            description="Report the HO rate per UE group u mod n_ue_groups.",
            json_schema_extra={"description_pt": "Reporta a taxa de HO por grupo de UEs u mod n_ue_groups."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.n_slots = 0
        self.counts = dict.fromkeys(_KINDS, 0)
        self.ho_per_ue = np.zeros(info.n_ues, dtype=np.int64)
        self.interrupted_slots = np.zeros(info.n_ues, dtype=np.int64)
        self.last_ho = np.full(info.n_ues, -1, dtype=np.int64)
        self.stay_sum_slots = 0
        self.stay_n = 0

    def on_slot(self, report: SlotReport) -> None:
        self.n_slots += 1
        ev = (report.extra or {}).get("ho_events")
        if ev is None or len(ev.kind) == 0:
            return
        kinds = np.asarray(ev.kind)
        for k in _KINDS:
            self.counts[k] += int(np.count_nonzero(kinds == k))
        ho = kinds == "ho"
        if ho.any():
            u, t = np.asarray(ev.ue)[ho], np.asarray(ev.t_exec)[ho]
            np.add.at(self.ho_per_ue, u, 1)
            prev = self.last_ho[u]
            had = prev >= 0
            self.stay_sum_slots += int(np.sum(t[had] - prev[had]))
            self.stay_n += int(had.sum())
            self.last_ho[u] = t
        it = kinds == "interruption"
        if it.any():
            dur = np.asarray(ev.t_exec)[it] - np.asarray(ev.t_trigger)[it]
            np.add.at(self.interrupted_slots, np.asarray(ev.ue)[it], np.maximum(dur, 0))

    def summary(self) -> dict[str, float]:
        assert self.info is not None
        T = self.info.slot_duration_s
        n_u = max(self.info.n_ues, 1)
        dur = max(self.n_slots, 1) * T
        out = {f"{k}_count": float(v) for k, v in self.counts.items()}
        n_ho = self.counts["ho"]
        out["ho_rate_per_ue_per_s"] = float(n_ho / (n_u * dur))
        out["pingpong_ratio"] = float(self.counts["pingpong"] / n_ho) if n_ho else 0.0
        out["rlf_rate_per_ue_per_s"] = float(self.counts["rlf"] / (n_u * dur))
        out["time_interrupted_s_mean"] = (
            float(self.interrupted_slots.mean() * T) if self.interrupted_slots.size else 0.0
        )
        out["interrupted_fraction"] = float(self.interrupted_slots.sum() / (n_u * max(self.n_slots, 1)))
        out["mean_time_of_stay_s"] = float(self.stay_sum_slots / self.stay_n * T) if self.stay_n else float("nan")
        g = self.params.n_ue_groups
        if g > 1:
            grp = np.arange(self.ho_per_ue.size) % g
            for k in range(g):
                m = grp == k
                out[f"ho_rate_per_ue_per_s_g{k}"] = float(self.ho_per_ue[m].sum() / (max(int(m.sum()), 1) * dur))
        return out
