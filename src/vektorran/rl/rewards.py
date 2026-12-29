"""Reward terms (kind ``reward``, ``docs/specs/rl.md`` §6) and their weighted composition.

Every term is computed **per agent cell** from the slot report:
``reward(report, prev, ctx, *, view=None, data=None) -> float`` where ``ctx`` is the
:class:`SlotContext` the decision was taken on (state *before* the slot), ``report`` the
:class:`SlotReport` of that slot (state *after*), ``prev`` the previous report (may be ``None``)
and ``data`` a :class:`StepData` (post-slot HOL delays, invalid-action count). Without a view
the cell ``params.cell`` is used.

:class:`RewardSet` combines terms ``{name: weight}`` into the scalar reward
``clip(scale · Σ_k w_k r_k)`` and the vector ``reward_vec`` (all terms, fixed order: the
multi-objective reward, mo-gymnasium style) plus the CMDP costs ``costs`` (``delay``, ``drop``,
``gbr``; positive, see :class:`vektorran.rl.wrappers.LagrangianWrapper`).

PT-BR: Termos de recompensa (kind ``reward``, ``docs/specs/rl.md`` §6) e sua composição ponderada.

Todo termo é calculado **por célula agente** a partir do relatório do slot:
``reward(report, prev, ctx, *, view=None, data=None) -> float``, em que ``ctx`` é o :class:`SlotContext` em que a
decisão foi tomada (estado *antes* do slot), ``report`` o :class:`SlotReport` daquele slot (estado *depois*),
``prev`` o relatório anterior (pode ser ``None``) e ``data`` um :class:`StepData` (atrasos HOL após o slot,
contagem de ações inválidas). Sem view, é usada a célula ``params.cell``.

:class:`RewardSet` combina termos ``{name: weight}`` na recompensa escalar ``clip(scale · Σ_k w_k r_k)`` e no
vetor ``reward_vec`` (todos os termos, ordem fixa: a recompensa multiobjetivo, estilo mo-gymnasium) mais os
custos de CMDP ``costs`` (``delay``, ``drop``, ``gbr``; positivos, ver
:class:`vektorran.rl.wrappers.LagrangianWrapper`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.interfaces import SlotContext, SlotReport
from vektorran.core.registry import register
from vektorran.rl.base import RlComponent
from vektorran.rl.view import CellView, bits_max_rb


@dataclass
class StepData:
    """Extra per-slot data for reward terms.

    PT-BR: Dados extras por slot para os termos de recompensa.
    """

    hol_delay_s: np.ndarray | None = None  # [U] after the slot / PT: [U] após o slot
    invalid: dict[int, int] = field(default_factory=dict)  # cell -> invalid actions / PT: célula -> ações inválidas


class RewardTerm(RlComponent):
    """Base of the reward terms (per cell).

    PT-BR: Base dos termos de recompensa (por célula).
    """

    def _cell(self, view: CellView | None) -> int:
        return int(view.cell) if view is not None else int(self.params.cell)

    def _ues(self, report: SlotReport, view: CellView | None) -> np.ndarray:
        return np.flatnonzero(np.asarray(report.ue["serving_cell"]) == self._cell(view))

    def reward(
        self,
        report: SlotReport,
        prev: SlotReport | None,
        ctx: SlotContext | None,
        *,
        view: CellView | None = None,
        data: StepData | None = None,
    ) -> float:
        raise NotImplementedError


_CARD: dict[str, Any] = {"status": "tested", "author": "VektorRAN contributors"}


@register(
    "reward",
    "throughput",
    summary="ACKed bits of the cell's UEs over the slot capacity B·n_RE·SE_max·L_max (∈[0,1]).",
    references=["docs/specs/rl.md §6"],
    **_CARD,
    summary_pt="Bits com ACK dos UEs da célula divididos pela capacidade do slot B·n_RE·SE_max·L_max (∈[0,1]).",
)
class ThroughputReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        u = self._ues(report, view)
        info = ctx.info if ctx is not None else self.info
        assert info is not None
        return float(np.asarray(report.ue["served_bits"])[u].sum() / (info.n_rb * bits_max_rb(info)))


@register(
    "reward",
    "pf_utility",
    summary="Δ Σ_u log(R̄_u + ε) over the slot (potential-based PF utility; telescopes to the final utility).",
    description=(
        "Σ_u [log(R̄_u(t+1)+ε) − log(R̄_u(t)+ε)], R̄ = framework EWMA (bit/s). Potential-based shaping "
        "(Ng, Harada & Russell 1999): the episode sum is the change of the PF utility Σ log R̄."
    ),
    references=[
        "docs/specs/rl.md §6",
        "A. Y. Ng, D. Harada, S. Russell, 'Policy invariance under reward transformations', ICML 1999",
        "F. Kelly, 'Charging and rate control for elastic traffic', Eur. Trans. Telecommun. 8, 1997",
    ],
    **_CARD,
    summary_pt=(
        "Δ Σ_u log(R̄_u + ε) no slot (utilidade PF baseada em potencial; soma telescópica até a utilidade final)."
    ),
)
class PfUtilityReward(RewardTerm):
    class Params(RewardTerm.Params):
        eps_bps: float = Field(
            1e4,
            gt=0,
            description="ε added to R̄.",
            json_schema_extra={"description_pt": "ε somado a R̄.", "unit": "bit/s"},
        )

    params: Params

    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        if ctx is None:
            return 0.0
        u = self._ues(report, view)
        e = self.params.eps_bps
        after = np.asarray(report.ue["avg_tput_bps"], dtype=float)[u]
        before = np.asarray(ctx.avg_tput_bps, dtype=float)[u]
        return float(np.sum(np.log(after + e) - np.log(before + e)))


@register(
    "reward",
    "alpha_utility",
    summary="Δ Σ_u U_α(R̄_u) with the α-fair utility U_α(x) = x^(1−α)/(1−α) (x in Mbit/s; α=1 → log).",
    references=["J. Mo, J. Walrand, 'Fair end-to-end window-based congestion control', IEEE/ACM ToN 8(5), 2000"],
    **_CARD,
    summary_pt="Δ Σ_u U_α(R̄_u) com a utilidade α-fair U_α(x) = x^(1−α)/(1−α) (x em Mbit/s; α=1 → log).",
)
class AlphaUtilityReward(RewardTerm):
    class Params(RewardTerm.Params):
        alpha: float = Field(
            2.0,
            ge=0,
            description="Fairness exponent α.",
            json_schema_extra={"description_pt": "Expoente de justiça α."},
        )
        eps_mbps: float = Field(
            1e-2,
            gt=0,
            description="ε added to R̄ (Mbit/s).",
            json_schema_extra={"description_pt": "ε somado a R̄ (Mbit/s)."},
        )

    params: Params

    def _u(self, x: np.ndarray) -> np.ndarray:
        a = self.params.alpha
        x = x / 1e6 + self.params.eps_mbps
        return np.log(x) if abs(a - 1.0) < 1e-12 else x ** (1.0 - a) / (1.0 - a)

    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        if ctx is None:
            return 0.0
        u = self._ues(report, view)
        after = np.asarray(report.ue["avg_tput_bps"], dtype=float)[u]
        before = np.asarray(ctx.avg_tput_bps, dtype=float)[u]
        return float(np.sum(self._u(after) - self._u(before)))


@register(
    "reward",
    "jain",
    summary="Jain index (ΣR̄)²/(n·ΣR̄²) of the cell's UEs after the slot (∈[0,1]).",
    references=["R. Jain, D. Chiu, W. Hawe, DEC-TR-301, 1984"],
    **_CARD,
    summary_pt="Índice de Jain (ΣR̄)²/(n·ΣR̄²) dos UEs da célula após o slot (∈[0,1]).",
)
class JainReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        x = np.asarray(report.ue["avg_tput_bps"], dtype=float)[self._ues(report, view)]
        if x.size == 0 or not np.any(x > 0):
            return 0.0
        return float(x.sum() ** 2 / (x.size * np.sum(x**2)))


def _violation(report: SlotReport, ctx: SlotContext | None, data: StepData | None, u: np.ndarray) -> np.ndarray:
    if ctx is None or u.size == 0:
        return np.zeros(0)
    hol = data.hol_delay_s if data is not None and data.hol_delay_s is not None else ctx.hol_delay_s
    pdb = np.asarray(ctx.qos.pdb_s, dtype=float)[u]
    h = np.asarray(hol, dtype=float)[u]
    return np.where(np.isfinite(pdb) & (pdb > 0), h / np.where(pdb > 0, pdb, 1.0), 0.0)


@register(
    "reward",
    "delay_violation",
    summary="−(1/n) Σ_u 1[W_u > τ_u]: fraction of the cell's UEs whose HOL delay exceeds the PDB (∈[−1,0]).",
    references=["docs/specs/rl.md §6", "3GPP TS 23.501 §5.7.3.4 (PDB)"],
    **_CARD,
    summary_pt="−(1/n) Σ_u 1[W_u > τ_u]: fração dos UEs da célula cujo atraso HOL excede o PDB (∈[−1,0]).",
)
class DelayViolationReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        r = _violation(report, ctx, data, self._ues(report, view))
        return -float(np.mean(r > 1.0)) if r.size else 0.0


@register(
    "reward",
    "delay_norm",
    summary="−(1/n) Σ_u min(W_u/τ_u, 2)/2 (∈[−1,0]).",
    references=["docs/specs/rl.md §6"],
    **_CARD,
    summary_pt="−(1/n) Σ_u min(W_u/τ_u, 2)/2 (∈[−1,0]).",
)
class DelayNormReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        r = _violation(report, ctx, data, self._ues(report, view))
        return -float(np.mean(np.minimum(r, 2.0) / 2.0)) if r.size else 0.0


def _lost_bits(report: SlotReport, u: np.ndarray) -> float:
    ev = report.extra.get("harq_events")
    if ev is None or not getattr(ev, "failed_ue", np.zeros(0)).size:
        return 0.0
    sel = np.isin(np.asarray(ev.failed_ue), u)
    return float(np.asarray(ev.failed_bits, dtype=float)[sel].sum())


@register(
    "reward",
    "drops",
    summary="−lost/(served + lost + 1) bits of the cell in the slot (HARQ failures) (∈[−1,0]).",
    references=["docs/specs/rl.md §6"],
    **_CARD,
    summary_pt="−bits perdidos/(servidos + perdidos + 1) da célula no slot (falhas de HARQ) (∈[−1,0]).",
)
class DropsReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        u = self._ues(report, view)
        lost = _lost_bits(report, u)
        served = float(np.asarray(report.ue["served_bits"])[u].sum())
        return -lost / (served + lost + 1.0)


@register(
    "reward",
    "gbr_deficit",
    summary="−(1/n_gbr) Σ_{u∈GBR} max(0, 1 − R̄_u/GBR_u) (∈[−1,0]; 0 without GBR UEs).",
    references=["docs/specs/rl.md §6", "3GPP TS 23.501 §5.7.2.5 (GFBR)"],
    **_CARD,
    summary_pt="−(1/n_gbr) Σ_{u∈GBR} max(0, 1 − R̄_u/GBR_u) (∈[−1,0]; 0 sem UEs GBR).",
)
class GbrDeficitReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        if ctx is None:
            return 0.0
        u = self._ues(report, view)
        gbr = np.asarray(ctx.qos.gbr_bps, dtype=float)[u]
        sel = np.asarray(ctx.qos.is_gbr, dtype=bool)[u] & (gbr > 0)
        if not sel.any():
            return 0.0
        r = np.asarray(report.ue["avg_tput_bps"], dtype=float)[u][sel]
        return -float(np.mean(np.maximum(0.0, 1.0 - r / gbr[sel])))


@register(
    "reward",
    "bler",
    summary="−fraction of the cell's transmitted TBs that were NACKed in the slot (∈[−1,0]).",
    references=["docs/specs/rl.md §6"],
    **_CARD,
    summary_pt="−fração dos TBs transmitidos pela célula que receberam NACK no slot (∈[−1,0]).",
)
class BlerReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        u = self._ues(report, view)
        # carrier aggregation: the TBs of every CC / PT: agregação de portadoras: os TBs de toda CC
        reps = report.extra.get("cc_reports") or (report,)
        nack = [~np.asarray(r.ue["ack"], dtype=bool)[u][np.asarray(r.ue["scheduled"], dtype=bool)[u]] for r in reps]
        n = sum(x.size for x in nack)
        if not n:
            return 0.0
        return -float(sum(int(x.sum()) for x in nack) / n)


@register(
    "reward",
    "rb_usage",
    summary="−RBs used / B in the cell (energy / spectrum cost) (∈[−1,0]).",
    references=["docs/specs/rl.md §6"],
    **_CARD,
    summary_pt="−RBs usados / B na célula (custo de energia / espectro) (∈[−1,0]).",
)
class RbUsageReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        c = self._cell(view)
        used = float(np.asarray(report.cell["rb_used"])[c])
        return -used / float(np.asarray(report.allocation.rb_owner).shape[1])


@register(
    "reward",
    "invalid",
    summary="−invalid actions / B of the cell's decision (∈[−1,0]).",
    references=["docs/specs/rl.md §6"],
    **_CARD,
    summary_pt="−ações inválidas / B da decisão da célula (∈[−1,0]).",
)
class InvalidReward(RewardTerm):
    def reward(self, report, prev, ctx, *, view=None, data=None) -> float:
        n = data.invalid.get(self._cell(view), 0) if data is not None else 0
        return -float(n) / float(np.asarray(report.allocation.rb_owner).shape[1])


COST_NAMES: tuple[str, ...] = ("delay", "drop", "gbr")


class RewardSet:
    """Weighted sum of reward terms (``reward:`` config, ``rl.md`` §6).

    ``spec`` forms: ``"pf_utility"``; ``{"pf_utility": 1.0, "throughput": 0.5}``;
    ``{"terms": {...}, "clip": [-10, 10], "scale": 1.0}``; a term may be
    ``{"weight": w, "params": {...}}``.

    PT-BR: Soma ponderada de termos de recompensa (config ``reward:``, ``rl.md`` §6). Formas de ``spec``:
    ``"pf_utility"``; ``{"pf_utility": 1.0, "throughput": 0.5}``; ``{"terms": {...}, "clip": [-10, 10], "scale": 1.0}``;
    um termo pode ser ``{"weight": w, "params": {...}}``.
    """

    def __init__(self, spec: Any):
        if isinstance(spec, str):
            spec = {"terms": {spec: 1.0}}
        spec = dict(spec or {"terms": {"pf_utility": 1.0}})
        if "terms" not in spec:
            spec = {"terms": spec}
        self.clip: tuple[float, float] | None = tuple(spec["clip"]) if spec.get("clip") else None
        self.scale = float(spec.get("scale", 1.0))
        self.names: list[str] = []
        self.weights: list[float] = []
        self.terms: list[RewardTerm] = []
        for name, w in dict(spec["terms"]).items():
            params: dict[str, Any] = {}
            if isinstance(w, Mapping):
                params = dict(w.get("params") or {})
                w = w.get("weight", 1.0)
            self.names.append(str(name))
            self.weights.append(float(w))
            self.terms.append(cast(RewardTerm, registry.create("reward", str(name), params)))
        self.w = np.asarray(self.weights, dtype=float)

    def reset(self, info: Any) -> None:
        for t in self.terms:
            t.reset(info)

    def compute(
        self,
        report: SlotReport,
        prev: SlotReport | None,
        ctx: SlotContext | None,
        view: CellView,
        data: StepData,
    ) -> tuple[float, np.ndarray]:
        """(scalar reward, vector of term values) for one cell and one slot.

        PT-BR: (recompensa escalar, vetor dos valores dos termos) para uma célula e um slot.
        """
        vec = np.array([t.reward(report, prev, ctx, view=view, data=data) for t in self.terms], dtype=float)
        r = self.scale * float(self.w @ vec)
        if self.clip is not None:
            r = float(np.clip(r, self.clip[0], self.clip[1]))
        return r, vec

    @staticmethod
    def costs(report: SlotReport, ctx: SlotContext, view: CellView, data: StepData) -> np.ndarray:
        """CMDP costs (``delay``, ``drop``, ``gbr``) ≥ 0 for one cell and one slot.

        PT-BR: Custos de CMDP (``delay``, ``drop``, ``gbr``) ≥ 0 para uma célula e um slot.
        """
        u = np.flatnonzero(np.asarray(report.ue["serving_cell"]) == view.cell)
        viol = _violation(report, ctx, data, u)
        lost = _lost_bits(report, u)
        served = float(np.asarray(report.ue["served_bits"])[u].sum())
        gbr = np.asarray(ctx.qos.gbr_bps, dtype=float)[u]
        sel = np.asarray(ctx.qos.is_gbr, dtype=bool)[u] & (gbr > 0)
        g = 0.0
        if sel.any():
            r = np.asarray(report.ue["avg_tput_bps"], dtype=float)[u][sel]
            g = float(np.mean(np.maximum(0.0, 1.0 - r / gbr[sel])))
        return np.array([float(np.mean(viol > 1.0)) if viol.size else 0.0, lost / (served + lost + 1.0), g])
