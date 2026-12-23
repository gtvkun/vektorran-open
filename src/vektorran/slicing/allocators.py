"""Inter-slice PRB allocators (kind ``slice_allocator``, ``docs/specs/slicing.md`` §4).

Every allocator maps a :class:`~vektorran.slicing.model.SliceState` to a
:class:`~vektorran.slicing.model.SliceBudget` per cell: ``quota`` (the contiguous PRB region the slice is
guaranteed), ``cap`` (the most PRBs it may hold once the PRBs left unused by the others are shared) and
``dedicated`` (PRBs of its region that stay reserved even when unused).

* ``static`` — fixed shares (``SliceConfig.share``; unset shares split the rest equally); hard partition by
  default (``share_unused: false``).
* ``rrm_policy`` — TS 28.541 ``RRMPolicyRatio``: quota = ``rRMPolicyMinRatio``, cap = ``rRMPolicyMaxRatio``,
  dedicated = ``rRMPolicyDedicatedRatio``; the prioritized part (min − dedicated) of an idle slice is lent.
* ``sla_dynamic`` — SLA-aware heuristic: demand- and GBR-driven quotas with a delay-urgency boost, the rest
  shared in proportion to ``weight / EWMA share`` (the weight-over-average rule of NVS, Kokku et al. 2012).
* ``external`` — shares set from outside (an RL agent, ``action/slice_shares``) with
  :meth:`ExternalAllocator.set_shares`.

PT-BR: Alocadores de PRBs entre fatias (kind ``slice_allocator``, ``docs/specs/slicing.md`` §4).

Todo alocador mapeia um :class:`~vektorran.slicing.model.SliceState` num :class:`~vektorran.slicing.model.SliceBudget`
por célula: ``quota`` (a região contígua de PRBs garantida à fatia), ``cap`` (o máximo de PRBs que ela pode ter
quando os PRBs não usados pelas outras são compartilhados) e ``dedicated`` (PRBs da sua região que continuam
reservados mesmo sem uso).

* ``static`` — frações fixas (``SliceConfig.share``; frações não dadas dividem o resto igualmente); partição
  rígida por padrão (``share_unused: false``).
* ``rrm_policy`` — ``RRMPolicyRatio`` da TS 28.541: cota = ``rRMPolicyMinRatio``, teto = ``rRMPolicyMaxRatio``,
  dedicado = ``rRMPolicyDedicatedRatio``; a parte priorizada (mín − dedicado) de uma fatia ociosa é emprestada.
* ``sla_dynamic`` — heurística ciente de SLA: cotas guiadas pela demanda e pela GBR com reforço por urgência de
  atraso, o resto compartilhado em proporção a ``peso / fração EWMA`` (a regra peso-sobre-média do NVS, Kokku et
  al. 2012).
* ``external`` — frações definidas de fora (um agente de RL, ``action/slice_shares``) com
  :meth:`ExternalAllocator.set_shares`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register
from vektorran.slicing.model import SliceBudget, SliceState, quota_from_shares, ratio_prbs

__all__ = ["ExternalAllocator", "RrmPolicyAllocator", "SlaDynamicAllocator", "StaticAllocator"]

_TS28541 = "3GPP TS 28.541 V17, RRMPolicyRatio (rRMPolicyMinRatio/MaxRatio/DedicatedRatio; section to be confirmed)"
_TS23501 = "3GPP TS 23.501 V17 §5.15 (network slicing), §5.15.2.2 (standardized SST values)"
_NVS = (
    "R. Kokku, R. Mahindra, H. Zhang, S. Rangarajan, 'NVS: A substrate for virtualizing wireless resources in "
    "cellular networks', IEEE/ACM Trans. Netw. 20(5), 2012, §IV (slice scheduler)"
)


class SliceAllocatorBase(Component):
    """Common base: ``budgets(slot, state, rng) -> SliceBudget`` (see module docstring).

    PT-BR: Base comum: ``budgets(slot, state, rng) -> SliceBudget`` (ver a docstring do módulo).
    """

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        raise NotImplementedError

    @staticmethod
    def _caps(state: SliceState, quota: np.ndarray) -> np.ndarray:
        """``max(floor(max_ratio·n_rb), quota)`` per cell and slice.

        PT-BR: ``max(floor(max_ratio·n_rb), quota)`` por célula e fatia.
        """
        mx = np.broadcast_to(ratio_prbs(state.table.max_ratio, state.n_rb)[None, :], quota.shape)
        return np.maximum(mx, quota).astype(np.int64)


@register(
    "slice_allocator",
    "static",
    summary="Fixed PRB shares per slice (SliceConfig.share; the rest split equally), hard partition by default.",
    description=(
        "quota = largest-remainder rounding of share·n_rb per cell. share_unused: false (default) = complete "
        "isolation (cap = dedicated = quota); true = the PRBs a slice leaves unused are lent up to max_ratio."
    ),
    references=[_TS23501, _TS28541],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"share_unused": True}],
)
class StaticAllocator(SliceAllocatorBase):
    """Fixed shares.

    PT-BR: Frações fixas.
    """

    class Params(ParamsModel):
        share_unused: bool = Field(False, description="Lend the PRBs a slice leaves unused (up to max_ratio).")

    params: Params

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        sh = np.broadcast_to(state.table.fixed_shares()[None, :], (state.n_cells, state.n_slices))
        q = quota_from_shares(sh, state.n_rb)
        return SliceBudget.fixed(q, self.params.share_unused, state.n_rb, self._caps(state, q))


@register(
    "slice_allocator",
    "rrm_policy",
    summary="TS 28.541 RRMPolicyRatio: guaranteed min ratio, max ratio cap, dedicated ratio never lent.",
    description=(
        "quota = floor(rRMPolicyMinRatio·n_rb) (prioritized + dedicated PRBs, a contiguous region), cap = "
        "floor(rRMPolicyMaxRatio·n_rb), dedicated = floor(rRMPolicyDedicatedRatio·n_rb). PRBs of the region the "
        "slice does not use are lent to the other slices (by priority, up to their cap), except its unused "
        "dedicated PRBs; PRBs outside every region are shared the same way."
    ),
    references=[_TS28541, _TS23501],
    status="tested",
    author="VektorRAN contributors",
)
class RrmPolicyAllocator(SliceAllocatorBase):
    """RRM policy ratios.

    PT-BR: Razões da política de RRM.
    """

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        t, shape = state.table, (state.n_cells, state.n_slices)
        q = np.broadcast_to(ratio_prbs(t.min_ratio, state.n_rb)[None, :], shape).astype(np.int64)
        d = np.minimum(np.broadcast_to(ratio_prbs(t.dedicated_ratio, state.n_rb)[None, :], shape), q)
        return SliceBudget(quota=q.copy(), cap=self._caps(state, q), dedicated=d.astype(np.int64))


@register(
    "slice_allocator",
    "sla_dynamic",
    summary="SLA-aware dynamic quotas: GBR/demand-driven, delay-urgency boost, rest shared by weight/EWMA share.",
    description=(
        "Per cell: want_s = max(dedicated, min(max(⌈g_s·boost_s⌉, min_s), demand_s, max_s)) with g_s the PRBs of "
        "the throughput target at the estimated per-PRB rate and boost_s = 1 + urgency_boost·clip((W_s/τ_s − θ)/"
        "(1 − θ), 0, 1) for the HOL delay W_s of a slice with a delay budget τ_s. If Σ want ≤ n_rb the rest goes "
        "to the slices with unmet demand in proportion to weight_s / max(EWMA share_s, ε) (the weight-over-average "
        "rule of the NVS slice scheduler), capped by min(demand, max); otherwise the dedicated PRBs are kept and "
        "the remainder is given by decreasing priority, then urgency. Adaptation of NVS to PRB-level shares."
    ),
    references=[_NVS, _TS28541, _TS23501],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"urgency_boost": 2.0, "urgency_threshold": 0.3}, {"share_unused": False}],
)
class SlaDynamicAllocator(SliceAllocatorBase):
    """SLA-aware heuristic.

    PT-BR: Heurística ciente de SLA.
    """

    class Params(ParamsModel):
        urgency_threshold: float = Field(0.5, ge=0, lt=1, description="θ: HOL/budget ratio where the boost starts.")
        urgency_boost: float = Field(1.0, ge=0, description="Extra PRB factor at HOL = budget.")
        eps_share: float = Field(0.01, gt=0, le=1, description="ε of weight / max(EWMA share, ε).")
        share_unused: bool = Field(True, description="Lend PRBs left unused (estimation errors) up to max_ratio.")

    params: Params

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        p, t = self.params, state.table
        n_c, n_s, n_rb = state.n_cells, state.n_slices, state.n_rb
        mn = np.broadcast_to(ratio_prbs(t.min_ratio, n_rb)[None, :], (n_c, n_s))
        mx = np.maximum(np.broadcast_to(ratio_prbs(t.max_ratio, n_rb)[None, :], (n_c, n_s)), mn)
        ded = np.minimum(np.broadcast_to(ratio_prbs(t.dedicated_ratio, n_rb)[None, :], (n_c, n_s)), mn)
        dem = state.demand_prbs()
        with np.errstate(divide="ignore", invalid="ignore"):
            urg = np.where(np.isfinite(t.delay_budget_s)[None, :], state.hol_max_s / t.delay_budget_s[None, :], 0.0)
        urg = np.nan_to_num(urg, nan=0.0, posinf=1.0)
        ramp = np.clip((urg - p.urgency_threshold) / (1.0 - p.urgency_threshold), 0.0, 1.0)
        boost = 1.0 + p.urgency_boost * ramp
        g = np.ceil(state.gbr_prbs() * boost - 1e-9)
        want = np.minimum(np.minimum(np.maximum(g, mn), dem), mx)
        want = np.maximum(want, ded).astype(np.int64)
        quota = np.zeros((n_c, n_s), dtype=np.int64)
        ratio = t.weight[None, :] / np.maximum(np.asarray(state.share_ewma, dtype=float), p.eps_share)
        for c in range(n_c):
            if want[c].sum() > n_rb:
                q = ded[c].astype(np.int64).copy()
                left = n_rb - int(q.sum())
                order = np.lexsort((-urg[c], -t.priority))
                for s in order:
                    extra = min(int(want[c, s] - q[s]), left)
                    q[s] += max(extra, 0)
                    left -= max(extra, 0)
                quota[c] = q
            else:
                quota[c] = _water_fill(want[c], np.minimum(dem[c], mx[c]), ratio[c], n_rb)
        cap = mx if p.share_unused else quota
        return SliceBudget(quota=quota, cap=np.maximum(cap, quota).astype(np.int64), dedicated=ded.astype(np.int64))


def _water_fill(base: np.ndarray, top: np.ndarray, weight: np.ndarray, n_rb: int) -> np.ndarray:
    """Integer water-filling: start from ``base``, add the free PRBs in proportion to ``weight`` among the
    slices below ``top`` (largest remainder, repeated until no PRB or no room is left).

    PT-BR: Enchimento inteiro: parte de ``base`` e soma os PRBs livres em proporção a ``weight`` entre as fatias
    abaixo de ``top`` (maior resto, repetido até não sobrar PRB nem espaço).
    """
    q = base.astype(np.int64).copy()
    top = np.maximum(top.astype(np.int64), q)
    left = n_rb - int(q.sum())
    while left > 0:
        room = top - q
        open_ = room > 0
        if not open_.any():
            break
        w = np.where(open_, np.maximum(weight, 0.0), 0.0)
        w = np.where(open_, w + (w.sum() <= 0), w)  # all-zero weights: equal / PT: pesos todos zero: iguais
        x = w / w.sum() * left
        add = np.minimum(np.floor(x + 1e-9).astype(np.int64), room)
        rest = left - int(add.sum())
        if rest > 0:
            for s in np.argsort(-(x - np.floor(x + 1e-9)), kind="stable"):
                if rest == 0:
                    break
                if add[s] < room[s]:
                    add[s] += 1
                    rest -= 1
        if add.sum() == 0:
            break
        q += add
        left -= int(add.sum())
    return q


@register(
    "slice_allocator",
    "external",
    summary="Shares set from outside (RL agent, action slice_shares) per cell; held until changed.",
    description=(
        "set_shares(cell, shares[S]) (cell None = every cell) fixes the shares used at the next decision; "
        "quota = largest-remainder rounding of share·n_rb. share_unused (default true): PRBs a slice leaves "
        "unused are lent up to max_ratio; false = hard partition. Before any command the shares are `initial` "
        "(None = SliceConfig.share, the rest split equally)."
    ),
    references=[_TS28541, "docs/specs/slicing.md §6 (RL action slice_shares)"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"share_unused": False}, {"initial": [0.5, 0.3, 0.2]}],
)
class ExternalAllocator(SliceAllocatorBase):
    """Agent-controlled shares.

    PT-BR: Frações controladas por um agente.
    """

    class Params(ParamsModel):
        initial: list[float] | None = Field(None, description="Initial shares [S] (None = the slice shares).")
        share_unused: bool = Field(True, description="Lend the PRBs a slice leaves unused (up to max_ratio).")

    params: Params

    def reset(self, info: Any) -> None:
        super().reset(info)
        self._shares: np.ndarray | None = None
        self._pending: list[tuple[int | None, np.ndarray]] = []
        #: True after a command not yet used by a decision (the scheduler re-decides at once).
        # PT: True após um comando ainda não usado por uma decisão (o escalonador decide de novo na hora).
        self.changed = False

    def set_shares(self, cell: int | None, shares: Any) -> None:
        """Shares [S] of ``cell`` (``None`` = every cell; or ``[C,S]`` with ``cell=None``) from the next decision.

        PT-BR: Frações [S] da ``cell`` (``None`` = toda célula; ou ``[C,S]`` com ``cell=None``) a partir da
        próxima decisão.
        """
        self._pending.append((None if cell is None else int(cell), np.asarray(shares, dtype=float)))
        self.changed = True

    @property
    def shares(self) -> np.ndarray | None:
        """Current shares [C,S] (``None`` before the first decision).

        PT-BR: Frações atuais [C,S] (``None`` antes da primeira decisão).
        """
        return None if self._shares is None else self._shares.copy()

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        n_c, n_s = state.n_cells, state.n_slices
        if self._shares is None or self._shares.shape != (n_c, n_s):
            init = state.table.fixed_shares() if self.params.initial is None else np.asarray(self.params.initial)
            if init.shape != (n_s,):
                raise ValueError(f"slice_allocator/external: initial needs {n_s} shares, got {init.shape}")
            self._shares = np.broadcast_to(init.astype(float), (n_c, n_s)).copy()
        for cell, sh in self._pending:
            if cell is None:
                self._shares[...] = np.broadcast_to(sh, (n_c, n_s))
            else:
                if sh.shape != (n_s,):
                    raise ValueError(f"set_shares: expected {n_s} shares, got {sh.shape}")
                self._shares[cell] = sh
        self._pending.clear()
        self.changed = False
        q = quota_from_shares(self._shares, state.n_rb)
        return SliceBudget.fixed(q, self.params.share_unused, state.n_rb, self._caps(state, q))
