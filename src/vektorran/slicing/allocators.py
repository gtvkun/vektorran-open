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
from pydantic import Field, field_validator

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
    """Common base: ``budgets(slot, state, rng) -> SliceBudget`` (see module docstring), with the helpers
    :meth:`feasible` (projection of quotas onto the RRM-policy bounds) and :meth:`_caps` (``floor(max_ratio·n_rb)``).

    PT-BR: Base comum: ``budgets(slot, state, rng) -> SliceBudget`` (ver a docstring do módulo), com os auxiliares
    :meth:`feasible` (projeção das cotas nos limites da política de RRM) e :meth:`_caps` (``floor(max_ratio·n_rb)``).
    """

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        """Budget ``[C,S]`` of the decision at ``slot``.

        PT-BR: Orçamento ``[C,S]`` da decisão em ``slot``.
        """
        raise NotImplementedError

    @staticmethod
    def _caps(state: SliceState, quota: np.ndarray) -> np.ndarray:
        """``floor(max_ratio·n_rb)`` per cell and slice (shape of ``quota``; never below ``floor(min_ratio·n_rb)``).

        PT-BR: ``floor(max_ratio·n_rb)`` por célula e fatia (forma de ``quota``; nunca abaixo de
        ``floor(min_ratio·n_rb)``).
        """
        t = state.table
        mx = np.maximum(ratio_prbs(t.max_ratio, state.n_rb), ratio_prbs(t.min_ratio, state.n_rb))
        return np.broadcast_to(mx[None, :], np.shape(quota)).astype(np.int64).copy()

    @staticmethod
    def feasible(state: SliceState, quota: np.ndarray) -> np.ndarray:
        """Project integer quotas ``[C,S]`` onto the RRM-policy bounds: ``floor(min_ratio·n_rb) ≤ quota`` for
        the active slices (``floor(dedicated_ratio·n_rb)`` for the idle ones), ``quota ≤ floor(max_ratio·n_rb)``
        and ``Σ quota ≤ n_rb`` (the excess is taken from the slices furthest above their lower bound).

        PT-BR: Projeta cotas inteiras ``[C,S]`` nos limites da política de RRM: ``floor(min_ratio·n_rb) ≤ quota``
        para as fatias ativas (``floor(dedicated_ratio·n_rb)`` para as ociosas), ``quota ≤ floor(max_ratio·n_rb)``
        e ``Σ quota ≤ n_rb`` (o excesso sai das fatias mais acima do seu limite inferior).
        """
        t, n_rb = state.table, state.n_rb
        mn = ratio_prbs(t.min_ratio, n_rb)
        dd = np.minimum(ratio_prbs(t.dedicated_ratio, n_rb), mn)
        hi = np.maximum(ratio_prbs(t.max_ratio, n_rb), mn)
        lo = np.where(np.asarray(state.n_active) > 0, mn[None, :], dd[None, :])
        q = np.clip(np.asarray(quota, dtype=np.int64), lo, hi[None, :]).astype(np.int64)
        for c in np.flatnonzero(q.sum(axis=1) > n_rb):
            excess = int(q[c].sum()) - n_rb
            while excess > 0:  # Σ lo ≤ n_rb (Σ min_ratio ≤ 1) / PT: Σ lo ≤ n_rb (Σ min_ratio ≤ 1)
                k = int(np.argmax(q[c] - lo[c]))
                take = min(excess, int(q[c, k] - lo[c, k]))
                q[c, k] -= take
                excess -= take
        return q

    @staticmethod
    def _dedicated(state: SliceState, quota: np.ndarray) -> np.ndarray:
        """``min(floor(dedicated_ratio·n_rb), quota)`` per cell and slice.

        PT-BR: ``min(floor(dedicated_ratio·n_rb), quota)`` por célula e fatia.
        """
        dd = ratio_prbs(state.table.dedicated_ratio, state.n_rb)
        return np.minimum(np.broadcast_to(dd[None, :], np.shape(quota)), quota).astype(np.int64)


@register(
    "slice_allocator",
    "static",
    summary="Fixed PRB shares per slice (SliceConfig.share; the rest split equally), hard partition by default.",
    description=(
        "quota = largest-remainder rounding of share·n_rb per cell, projected onto the RRM-policy bounds "
        "(min_ratio for active slices, max_ratio, Σ ≤ n_rb). share_unused: false (default) = complete isolation "
        "(cap = dedicated = quota); true = the PRBs a slice leaves unused (except its dedicated_ratio PRBs) are "
        "lent, each slice up to max_ratio."
    ),
    references=[_TS23501, _TS28541],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"share_unused": True}],
    summary_pt=(
        "Frações fixas de PRB por fatia (SliceConfig.share; o restante dividido "
        "igualmente), partição rígida por padrão."
    ),
)
class StaticAllocator(SliceAllocatorBase):
    """Fixed shares.

    PT-BR: Frações fixas.
    """

    class Params(ParamsModel):
        share_unused: bool = Field(
            False,
            description="Lend the PRBs a slice leaves unused (up to max_ratio).",
            json_schema_extra={"description_pt": "Empresta os PRBs que uma fatia deixa sem uso (até max_ratio)."},
        )

    params: Params

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        """Fixed shares, projected onto the RRM-policy bounds.

        PT-BR: Frações fixas, projetadas nos limites da política de RRM.
        """
        sh = np.broadcast_to(state.table.fixed_shares()[None, :], (state.n_cells, state.n_slices))
        q = self.feasible(state, quota_from_shares(sh, state.n_rb))
        return SliceBudget.fixed(
            q, self.params.share_unused, state.n_rb, self._caps(state, q), self._dedicated(state, q)
        )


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
    summary_pt=(
        "RRMPolicyRatio da TS 28.541: razão mínima garantida, teto de razão máxima, razão dedicada nunca emprestada."
    ),
)
class RrmPolicyAllocator(SliceAllocatorBase):
    """RRM policy ratios.

    PT-BR: Razões da política de RRM.
    """

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        """quota = min, cap = max, dedicated = dedicated ratio (in PRBs).

        PT-BR: cota = mín, teto = máx, dedicado = razão dedicada (em PRBs).
        """
        t, shape = state.table, (state.n_cells, state.n_slices)
        q = np.broadcast_to(ratio_prbs(t.min_ratio, state.n_rb)[None, :], shape).astype(np.int64).copy()
        return SliceBudget(quota=q, cap=self._caps(state, q), dedicated=self._dedicated(state, q))


@register(
    "slice_allocator",
    "sla_dynamic",
    summary="SLA-aware dynamic quotas: GBR/demand-driven, delay-urgency boost, rest shared by weight/EWMA share.",
    description=(
        "Per cell: want_s = max(dedicated, min(max(⌈g_s·boost_s⌉, min_s), demand_s, max_s)) with g_s the PRBs of "
        "the throughput target at the estimated per-PRB rate and boost_s = 1 + urgency_boost·clip((W_s/τ_s − θ)/"
        "(1 − θ), 0, 1) for the HOL delay W_s of a slice with a delay budget τ_s. If Σ want ≤ n_rb the rest goes "
        "to the slices with unmet demand in proportion to weight_s / max(EWMA share_s, ε) (the weight-over-average "
        "rule of the NVS slice scheduler), capped by min(demand, max); otherwise (overload) every slice keeps "
        "min(want_s, min_s) and the remainder is given by decreasing priority, then urgency. Adaptation of NVS to "
        "PRB-level shares."
    ),
    references=[_NVS, _TS28541, _TS23501],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"urgency_boost": 2.0, "urgency_threshold": 0.3}, {"share_unused": False}],
    summary_pt=(
        "Cotas dinâmicas cientes de SLA: guiadas por GBR/demanda, reforço por "
        "urgência de atraso, restante por peso/fração EWMA."
    ),
)
class SlaDynamicAllocator(SliceAllocatorBase):
    """SLA-aware heuristic.

    PT-BR: Heurística ciente de SLA.
    """

    class Params(ParamsModel):
        urgency_threshold: float = Field(
            0.5,
            ge=0,
            lt=1,
            description="θ: HOL/budget ratio where the boost starts.",
            json_schema_extra={"description_pt": "θ: razão HOL/orçamento a partir da qual o reforço começa."},
        )
        urgency_boost: float = Field(
            1.0,
            ge=0,
            description="Extra PRB factor at HOL = budget.",
            json_schema_extra={"description_pt": "Fator extra de PRBs quando HOL = orçamento."},
        )
        eps_share: float = Field(
            0.01,
            gt=0,
            le=1,
            description="ε of weight / max(EWMA share, ε).",
            json_schema_extra={"description_pt": "ε de weight / max(fração EWMA, ε)."},
        )
        share_unused: bool = Field(
            True,
            description="Lend PRBs left unused (estimation errors) up to max_ratio.",
            json_schema_extra={
                "description_pt": "Empresta os PRBs deixados sem uso (erros de estimação) até max_ratio."
            },
        )

    params: Params

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        """SLA-driven quotas (see the card description).

        PT-BR: Cotas guiadas pelo SLA (ver a descrição da ficha).
        """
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
                # every slice keeps min(want, min_ratio PRBs) (≥ dedicated); Σ ≤ Σ min ≤ n_rb
                # PT: toda fatia mantém min(want, PRBs de min_ratio) (≥ dedicado); Σ ≤ Σ mín ≤ n_rb
                q = np.maximum(np.minimum(want[c], mn[c]), ded[c]).astype(np.int64)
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
        "quota = largest-remainder rounding of share·n_rb, projected onto the RRM-policy bounds (min_ratio for "
        "active slices, max_ratio, Σ ≤ n_rb). share_unused (default true): PRBs a slice leaves unused (except "
        "its dedicated_ratio PRBs) are lent, up to max_ratio; false = hard partition. Before any command the "
        "shares are `initial` (None = SliceConfig.share, the rest split equally)."
    ),
    references=[_TS28541, "docs/specs/slicing.md §6 (RL action slice_shares)"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"share_unused": False}, {"initial": [0.5, 0.3, 0.2]}],
    summary_pt=(
        "Frações definidas externamente (agente de RL, ação slice_shares) por célula; mantidas até serem alteradas."
    ),
)
class ExternalAllocator(SliceAllocatorBase):
    """Agent-controlled shares.

    PT-BR: Frações controladas por um agente.
    """

    class Params(ParamsModel):
        initial: list[float] | None = Field(
            None,
            description="Initial shares [S] (None = the slice shares).",
            json_schema_extra={"description_pt": "Frações iniciais [S] (None = as frações das fatias)."},
        )
        share_unused: bool = Field(
            True,
            description="Lend the PRBs a slice leaves unused (up to max_ratio).",
            json_schema_extra={"description_pt": "Empresta os PRBs que uma fatia deixa sem uso (até max_ratio)."},
        )

        @field_validator("initial")
        @classmethod
        def _finite(cls, v: list[float] | None) -> list[float] | None:
            """Initial shares finite and >= 0.

            PT-BR: Frações iniciais finitas e >= 0.
            """
            if v is not None and any(not np.isfinite(x) or x < 0 for x in v):
                raise ValueError("initial shares must be finite and >= 0")
            return v

    params: Params

    def reset(self, info: Any) -> None:
        """Forget the shares and the pending commands.

        PT-BR: Esquece as frações e os comandos pendentes.
        """
        super().reset(info)
        self._n_cells = int(getattr(info, "n_cells", 0) or 0)
        self._shares: np.ndarray | None = None
        self._pending: list[tuple[int | None, np.ndarray]] = []
        #: True after a command not yet used by a decision (the scheduler re-decides at once).
        # PT: True após um comando ainda não usado por uma decisão (o escalonador decide de novo na hora).
        self.changed = False

    def set_shares(self, cell: int | None, shares: Any) -> None:
        """Shares [S] of ``cell`` (``None`` = every cell; or ``[C,S]`` with ``cell=None``) from the next decision.
        Shares must be finite and ``>= 0``, ``cell`` a valid cell index (``ValueError`` otherwise); the shares of a
        cell are projected onto the RRM-policy bounds of the slices (min/max/dedicated ratios).

        PT-BR: Frações [S] da ``cell`` (``None`` = toda célula; ou ``[C,S]`` com ``cell=None``) a partir da
        próxima decisão. As frações devem ser finitas e ``>= 0`` e ``cell`` um índice de célula válido
        (``ValueError`` caso contrário); as frações de uma célula são projetadas nos limites da política de RRM das
        fatias (razões mín/máx/dedicada).
        """
        sh = np.asarray(shares, dtype=float)
        if sh.ndim not in (1, 2) or not np.all(np.isfinite(sh)) or np.any(sh < 0):
            raise ValueError(f"set_shares: shares must be a finite, non-negative [S] or [C,S] array, got {sh}")
        if cell is not None:
            c = int(cell)
            if self._n_cells and not 0 <= c < self._n_cells:
                raise ValueError(f"set_shares: cell {c} out of range [0, {self._n_cells})")
            if sh.ndim != 1:
                raise ValueError("set_shares: give [S] shares for one cell")
        n_s = None if self._shares is None else self._shares.shape[1]
        if n_s is not None and sh.shape[-1] != n_s:
            raise ValueError(f"set_shares: expected {n_s} shares, got {sh.shape[-1]}")
        self._pending.append((None if cell is None else int(cell), sh))
        self.changed = True

    @property
    def shares(self) -> np.ndarray | None:
        """Current shares [C,S] (``None`` before the first decision).

        PT-BR: Frações atuais [C,S] (``None`` antes da primeira decisão).
        """
        return None if self._shares is None else self._shares.copy()

    def budgets(self, slot: int, state: SliceState, rng: np.random.Generator) -> SliceBudget:
        """Quotas of the current shares, projected onto the RRM-policy bounds.

        PT-BR: Cotas das frações atuais, projetadas nos limites da política de RRM.
        """
        n_c, n_s = state.n_cells, state.n_slices
        if self._shares is None or self._shares.shape != (n_c, n_s):
            init = state.table.fixed_shares() if self.params.initial is None else np.asarray(self.params.initial)
            if init.shape != (n_s,):
                raise ValueError(f"slice_allocator/external: initial needs {n_s} shares, got {init.shape}")
            self._shares = np.broadcast_to(init.astype(float), (n_c, n_s)).copy()
        for cell, sh in self._pending:
            if sh.shape[-1] != n_s:
                raise ValueError(f"set_shares: expected {n_s} shares, got {sh.shape[-1]}")
            if cell is None:
                self._shares[...] = np.broadcast_to(sh, (n_c, n_s))
            else:
                if not 0 <= cell < n_c:
                    raise ValueError(f"set_shares: cell {cell} out of range [0, {n_c})")
                self._shares[cell] = sh
        self._pending.clear()
        self.changed = False
        q = self.feasible(state, quota_from_shares(self._shares, state.n_rb))
        return SliceBudget.fixed(
            q, self.params.share_unused, state.n_rb, self._caps(state, q), self._dedicated(state, q)
        )
