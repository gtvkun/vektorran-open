"""Two-level sliced scheduler ``scheduler/sliced`` (``docs/specs/slicing.md`` §3, §5).

Level 1 — a ``slice_allocator`` gives every slice a PRB budget per cell (``quota``, ``cap``, ``dedicated``),
re-decided every ``period_slots`` slots. Level 2 — one instance of an intra-slice scheduler per slice (any
:class:`~vektorran.mac.base.MetricScheduler`: PF, RR, M-LWDF, FLS, MILP, ...) fills the PRBs of its slice
through its own ``assign_new``. Per slot and cell:

1. **regions**: slice ``s`` owns the contiguous PRBs ``[Σ_{k<s} quota_k, Σ_{k≤s} quota_k)`` (configuration
   order); PRBs beyond ``Σ quota`` belong to no slice;
2. **phase 1 (guaranteed)**: per slice, HARQ retransmissions of its UEs first (inside the region), then new
   data by the slice's scheduler restricted to the region;
3. **phase 2 (sharing)**: the PRBs still free — minus the unused *dedicated* PRBs of each slice — form a pool;
   slices by decreasing priority take up to ``cap − used`` PRBs of it (lowest PRB index first), retransmissions
   first, for UEs whose buffer is not yet covered;
4. ``complete`` (link adaptation) on the final RB sets, then every slice scheduler's ``post_allocate``.

The restriction is exact: PRBs outside the allowed set are shown to the slice scheduler as owned by a UE it may
not schedule, so its metric passes, trimming and re-assignment work unchanged inside the region. Hence a slice
never holds more than ``cap`` PRBs, holds at most ``quota`` PRBs of the guaranteed phase, and with
``cap = dedicated = quota`` (hard partition) exactly ``min(quota, what its UEs can use)``. The allocation goes
through the engine's usual :func:`~vektorran.core.engine.validate_allocation`.

UE → slice mapping (each slot, so traffic groups assigned at run time are honoured): explicit ``ues``, then
traffic ``groups``, then ``five_qi``, else the default slice (``default_slice``; by default the
first slice without a mapping, else the first slice). ``observe`` publishes the per-slot KPIs in
``report.extra["slicing"]`` (:class:`~vektorran.slicing.model.SliceSlotStats`).

PT-BR: Escalonador fatiado de dois níveis ``scheduler/sliced`` (``docs/specs/slicing.md`` §3, §5).

Nível 1 — um ``slice_allocator`` dá a toda fatia um orçamento de PRBs por célula (``quota``, ``cap``,
``dedicated``), redecidido a cada ``period_slots`` slots. Nível 2 — uma instância de escalonador intra-fatia por
fatia (qualquer :class:`~vektorran.mac.base.MetricScheduler`: PF, RR, M-LWDF, FLS, MILP, ...) preenche os PRBs da
sua fatia pelo seu próprio ``assign_new``. Por slot e célula:

1. **regiões**: a fatia ``s`` possui os PRBs contíguos ``[Σ_{k<s} quota_k, Σ_{k≤s} quota_k)`` (ordem da
   configuração); PRBs além de ``Σ quota`` não pertencem a nenhuma fatia;
2. **fase 1 (garantida)**: por fatia, as retransmissões HARQ dos seus UEs primeiro (dentro da região), depois os
   dados novos pelo escalonador da fatia restrito à região;
3. **fase 2 (compartilhamento)**: os PRBs ainda livres — menos os PRBs *dedicados* não usados de cada fatia —
   formam um pool; as fatias, por prioridade decrescente, tomam até ``cap − used`` PRBs dele (menor índice de PRB
   primeiro), retransmissões primeiro, para UEs cujo buffer ainda não está coberto;
4. ``complete`` (adaptação de enlace) sobre os conjuntos finais de RBs, depois o ``post_allocate`` de todo
   escalonador de fatia.

A restrição é exata: os PRBs fora do conjunto permitido aparecem para o escalonador da fatia como pertencentes a
um UE que ele não pode escalonar, então as suas passadas por métrica, o corte e a reatribuição funcionam inalterados
dentro da região. Logo uma fatia nunca tem mais que ``cap`` PRBs, tem no máximo ``quota`` PRBs na fase garantida e,
com ``cap = dedicated = quota`` (partição rígida), exatamente ``min(quota, o que os seus UEs conseguem usar)``. A
alocação passa pela :func:`~vektorran.core.engine.validate_allocation` usual do motor.

Mapeamento UE → fatia (a cada slot, para respeitar grupos de tráfego atribuídos em tempo de execução): ``ues``
explícitos, depois ``groups`` de tráfego, depois ``five_qi``, senão a fatia padrão (``default_slice``; por padrão a
primeira fatia sem mapeamento, senão a primeira). ``observe`` publica os KPIs por
slot em ``report.extra["slicing"]`` (:class:`~vektorran.slicing.model.SliceSlotStats`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field, model_validator

from vektorran.core import registry
from vektorran.core.interfaces import Allocation, SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.base import MetricScheduler, cell_mask
from vektorran.slicing.model import SliceBudget, SliceSlotStats, SliceState, SliceTable

__all__ = ["SlicedScheduler", "find_sliced"]

_REFS = [
    "3GPP TS 23.501 V17 §5.15 (network slicing), §5.15.2.2 (S-NSSAI, standardized SST values)",
    "3GPP TS 28.541 V17, RRMPolicyRatio and SliceProfile attributes (sections to be confirmed)",
    "R. Kokku et al., 'NVS: A substrate for virtualizing wireless resources in cellular networks', IEEE/ACM "
    "Trans. Netw. 20(5), 2012 (two-level slice / flow scheduling)",
    "docs/specs/slicing.md",
]


def find_sliced(scheduler: Any) -> SlicedScheduler | None:
    """The :class:`SlicedScheduler` behind ``scheduler`` (itself or a ``base``/``inner`` wrapper), or ``None``.

    PT-BR: O :class:`SlicedScheduler` por trás de ``scheduler`` (ele mesmo ou um wrapper ``base``/``inner``), ou
    ``None``.
    """
    seen = 0
    while scheduler is not None and seen < 8:
        if isinstance(scheduler, SlicedScheduler):
            return scheduler
        scheduler = getattr(scheduler, "base", None) or getattr(scheduler, "inner", None)
        seen += 1
    return None


@register(
    "scheduler",
    "sliced",
    summary="Two-level RAN slicing: a slice_allocator sets PRB budgets, one intra-slice scheduler per slice.",
    description=(
        "Slices get contiguous PRB regions (quota) per cell from the slice allocator; each slice's own scheduler "
        "(any metric scheduler) fills its region, retransmissions first; PRBs left unused (except unused "
        "dedicated ones) are shared by priority up to each slice's cap. Built by the engine from the scenario "
        "section `slicing:`; can also be used directly as mac.scheduler with the same keys. Per-slot KPIs in "
        "report.extra['slicing']."
    ),
    references=_REFS,
    status="experimental",
    author="VektorRAN contributors",
    examples=[
        {
            "slices": [
                {"name": "even", "ues": [0, 2, 4, 6, 8, 10], "share": 0.5},
                {"name": "odd", "type": "URLLC", "ues": [1, 3, 5, 7, 9, 11], "scheduler": {"name": "round_robin"}},
            ]
        },
        {
            "slices": [
                {"name": "embb", "min_ratio": 0.25, "max_ratio": 1.0},
                {"name": "urllc", "type": "URLLC", "ues": [0, 1, 2], "min_ratio": 0.5, "dedicated_ratio": 0.25},
            ],
            "allocator": {"name": "rrm_policy"},
        },
        {
            "slices": [
                {"name": "embb", "thpt_per_ue_bps": 1e6},
                {"name": "urllc", "type": "URLLC", "ues": [3, 4, 5], "max_delay_ms": 5.0, "priority": 1},
            ],
            "allocator": {"name": "sla_dynamic"},
            "period_slots": 2,
        },
        {"slices": [{"name": "a"}, {"name": "b", "ues": [1, 2]}], "allocator": {"name": "external"}},
    ],
)
class SlicedScheduler(MetricScheduler):
    """Two-level slice scheduler (module docstring). The ``MetricScheduler`` parameters of this wrapper
    (``retx_priority``, ``retx_mode``) govern the placement of retransmissions; the trimming / passes
    parameters of each slice are those of its own scheduler.

    PT-BR: Escalonador de fatias de dois níveis (docstring do módulo). Os parâmetros de ``MetricScheduler`` deste
    wrapper (``retx_priority``, ``retx_mode``) regem o posicionamento das retransmissões; os parâmetros de corte /
    passadas de cada fatia são os do seu próprio escalonador.
    """

    class Params(MetricScheduler.Params):
        slices: list[dict[str, Any]] = Field(
            default_factory=lambda: [{"name": "default"}],
            description="Slice definitions (keys of SliceConfig, docs/specs/slicing.md §2).",
        )
        allocator: dict[str, Any] = Field(
            default_factory=lambda: {"name": "static"}, description="Inter-slice allocator {name, params}."
        )
        period_slots: int = Field(1, ge=1, description="Slots between two allocator decisions.")
        default_slice: str | None = Field(
            None, description="Slice of the unmapped UEs (None = the first slice without a mapping, else the first)."
        )
        default_scheduler: dict[str, Any] = Field(
            default_factory=lambda: {"name": "proportional_fair"},
            description="Intra-slice scheduler of the slices without their own {name, params}.",
        )
        group_names: list[str] | None = Field(
            None, description="Names of the traffic groups by index (filled by the engine from a mix traffic)."
        )
        ewma_slots: float = Field(100.0, ge=1, description="Time constant of the slice EWMAs (share, served rate).")

        @model_validator(mode="after")
        def _slicing(self) -> SlicedScheduler.Params:
            from vektorran.core.config import SlicingConfig

            SlicingConfig.model_validate(
                {
                    "slices": self.slices,
                    "allocator": self.allocator,
                    "period_slots": self.period_slots,
                    "default_slice": self.default_slice,
                }
            )
            return self

    params: Params

    def __init__(self, params: Any = None, **kw: Any):
        super().__init__(params, **kw)
        from vektorran.core.config import SliceConfig

        p = self.params
        cfgs = [SliceConfig.model_validate(s) for s in p.slices]
        self.slice_configs = cfgs
        self.table = SliceTable.from_configs(cfgs)
        if p.default_slice is not None:
            self.default_index = self.table.names.index(p.default_slice)
        else:  # the first slice without a mapping, else the first / PT: a primeira fatia sem mapeamento, senão a 1ª
            self.default_index = next((i for i, c in enumerate(cfgs) if not c.has_mapping()), 0)
        self.schedulers: list[MetricScheduler] = []
        for c in cfgs:
            spec = c.scheduler.model_dump() if c.scheduler is not None else dict(p.default_scheduler)
            s = registry.create("scheduler", spec.get("name", "proportional_fair"), spec.get("params") or {})
            if not isinstance(s, MetricScheduler) or type(s).allocate is not MetricScheduler.allocate:
                raise ValueError(
                    f"slice {c.name!r}: the intra-slice scheduler must be a metric scheduler that does not "
                    f"override allocate (got {type(s).__name__})"
                )
            self.schedulers.append(s)
        a = dict(p.allocator)
        self.allocator: Any = registry.create("slice_allocator", a.get("name", "static"), a.get("params") or {})
        self._own_allocator = True

    def use_allocator(self, allocator: Any) -> None:
        """Use an allocator owned by someone else (the engine's ``slicing.allocator`` component, bound,
        reset and observed by the engine).

        PT-BR: Usa um alocador de outro dono (o componente ``slicing.allocator`` do motor, ligado, reiniciado e
        observado pelo motor).
        """
        self.allocator = allocator
        self._own_allocator = False

    @property
    def n_slices(self) -> int:
        return self.table.n

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def bind(self, layout: Any) -> None:
        super().bind(layout)
        for s in self.schedulers:
            s.bind(layout)
        if self._own_allocator:
            self.allocator.bind(layout)

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        for s in self.schedulers:
            s.reset(info)
        if self._own_allocator:
            self.allocator.reset(info)
        shape = (info.n_cells, self.n_slices)
        self.budget: SliceBudget | None = None
        self._budget_slot = -1
        self._next_decision = 0
        self.share_ewma = np.zeros(shape)
        self.served_ewma_bps = np.zeros(shape)
        self.last_stats: SliceSlotStats | None = None
        self.last_state: SliceState | None = None
        self._rec: dict[str, Any] | None = None

    def observe(self, report: SlotReport) -> None:
        for s in self.schedulers:
            s.observe(report)
        if self._own_allocator:
            self.allocator.observe(report)
        self._publish(report)

    # ------------------------------------------------------------------ mapping / mapeamento
    def slice_of(self, ctx: SlotContext) -> np.ndarray:
        """Slice index [U] of every UE (module docstring for the precedence).

        PT-BR: Índice de fatia [U] de todo UE (docstring do módulo para a precedência).
        """
        n_u = ctx.n_ues
        out = np.full(n_u, self.default_index, dtype=np.int64)
        qos = ctx.qos
        five = np.asarray(qos.five_qi) if qos is not None and qos.five_qi is not None else None
        grp = np.asarray(qos.group) if qos is not None and getattr(qos, "group", None) is not None else None
        rev = list(enumerate(self.slice_configs))[::-1]  # first listed wins / PT: a primeira listada vence
        for s, c in rev:
            if c.five_qi and five is not None:
                out[np.isin(five, c.five_qi)] = s
        for s, c in rev:
            if c.groups and grp is not None:
                out[np.isin(grp, self._group_ids(c.groups))] = s
        for s, c in rev:
            if c.ues:
                u = np.asarray(c.ues, dtype=np.int64)
                if u.size and (int(np.min(u)) < 0 or int(np.max(u)) >= n_u):
                    raise ValueError(f"slice {c.name!r}: UE index out of range [0, {n_u})")
                out[u] = s
        return out

    def _group_ids(self, groups: list[str | int]) -> list[int]:
        names = self.params.group_names
        ids = []
        for g in groups:
            if isinstance(g, int):
                ids.append(g)
            elif names is not None and g in names:
                ids.append(names.index(g))
            else:
                raise ValueError(f"slicing: unknown traffic group {g!r} (groups of the traffic model: {names})")
        return ids

    # ------------------------------------------------------------------ level 1 / nível 1
    def state(self, ctx: SlotContext, sl: np.ndarray | None = None) -> SliceState:
        """:class:`SliceState` of the slot (``sl`` = :meth:`slice_of`, computed if omitted).

        PT-BR: :class:`SliceState` do slot (``sl`` = :meth:`slice_of`, calculado se omitido).
        """
        info = ctx.info
        sl = self.slice_of(ctx) if sl is None else sl
        n_c, n_s = info.n_cells, self.n_slices
        serv = np.asarray(ctx.serving_cell, dtype=np.int64)
        key = serv * n_s + sl
        buf = np.asarray(ctx.buffer_bits, dtype=float)
        active = self.active_ues(ctx)
        size = n_c * n_s
        n_ues = np.bincount(key, minlength=size).reshape(n_c, n_s)
        n_act = np.bincount(key, weights=active, minlength=size).reshape(n_c, n_s)
        demand = np.bincount(key, weights=np.where(active, buf, 0.0), minlength=size).reshape(n_c, n_s)
        bpp_ue = np.asarray(ctx.bits_per_rb, dtype=float).mean(axis=1)
        bpp = np.bincount(key, weights=np.where(active, bpp_ue, 0.0), minlength=size).reshape(n_c, n_s)
        bpp = np.where(n_act > 0, bpp / np.maximum(n_act, 1), 0.0)
        hol = np.zeros(size)
        np.maximum.at(hol, key[active], np.nan_to_num(np.asarray(ctx.hol_delay_s, dtype=float)[active], nan=0.0))
        return SliceState(
            slot=int(ctx.slot),
            n_rb=info.n_rb,
            slot_duration_s=info.slot_duration_s,
            table=self.table,
            n_ues=n_ues.astype(np.int64),
            n_active=n_act.astype(np.int64),
            demand_bits=demand,
            bits_per_prb=bpp,
            hol_max_s=hol.reshape(n_c, n_s),
            share_ewma=self.share_ewma.copy(),
            served_ewma_bps=self.served_ewma_bps.copy(),
        )

    @staticmethod
    def active_ues(ctx: SlotContext) -> np.ndarray:
        """[U] UEs with queued data or a pending retransmission, not interrupted by a handover.

        PT-BR: [U] UEs com dados na fila ou uma retransmissão pendente, não interrompidos por handover.
        """
        has_retx = np.zeros(ctx.n_ues, dtype=bool)
        if ctx.retx.size:
            has_retx[np.asarray(ctx.retx.ue, dtype=np.int64)] = True
        return np.asarray(ctx.eligible_base, dtype=bool) & ((np.asarray(ctx.buffer_bits) > 0) | has_retx)

    def _budget_for(self, ctx: SlotContext, sl: np.ndarray) -> SliceBudget:
        slot = int(ctx.slot)
        changed = bool(getattr(self.allocator, "changed", False))
        due = self.budget is None or changed or (slot != self._budget_slot and slot >= self._next_decision)
        st = self.state(ctx, sl)
        self.last_state = st
        if due:
            b = self.allocator.budgets(slot, st, ctx.rng)
            self.budget = b.check(ctx.info.n_rb, (ctx.info.n_cells, self.n_slices))
            self._budget_slot = slot
            self._next_decision = slot + self.params.period_slots
        assert self.budget is not None
        return self.budget

    # ------------------------------------------------------------------ level 2 / nível 2
    def allocate(self, ctx: SlotContext, cells: np.ndarray | None = None) -> Allocation:
        info = ctx.info
        n_c, n_u, n_b, n_s = info.n_cells, ctx.n_ues, info.n_rb, self.n_slices
        sl = self.slice_of(ctx)
        budget = self._budget_for(ctx, sl)
        serv = np.asarray(ctx.serving_cell, dtype=np.int64)
        ue_in = np.ones(n_u, dtype=bool) if cells is None else cell_mask(cells, n_c)[serv]
        owner = np.full((n_c, n_b), -1, dtype=np.int32)
        alloc = Allocation.empty(n_c, n_u, n_b)
        retx_mask = np.zeros(n_u, dtype=bool)
        member = [(sl == s) & ue_in for s in range(n_s)]
        elig = [np.asarray(self.schedulers[s].eligible(ctx), dtype=bool) & member[s] for s in range(n_s)]
        # 1. regions and the guaranteed phase / PT: 1. regiões e a fase garantida
        hi = np.cumsum(budget.quota, axis=1)
        lo = hi - budget.quota
        b_idx = np.arange(n_b)[None, None, :]
        region = (b_idx >= lo.T[:, :, None]) & (b_idx < hi.T[:, :, None])  # [S,C,B]
        for s in range(n_s):
            if not member[s].any():
                continue
            self._place_retx_in(ctx, owner, alloc, retx_mask, member[s], region[s])
            e = elig[s] & ~retx_mask
            if e.any():
                self._run(s, ctx, owner, e, retx_mask, region[s])
        # 2. sharing of the PRBs left unused / PT: 2. compartilhamento dos PRBs não usados
        used = self._used(owner, sl, n_c, n_s)
        if np.any(budget.cap > used):
            reserved = np.zeros((n_c, n_b), dtype=bool)
            keep = np.maximum(budget.dedicated - used, 0)  # [C,S]
            for s in range(n_s):
                for c in np.flatnonzero(keep[:, s] > 0):
                    free = np.flatnonzero(region[s, c] & (owner[c] < 0))
                    reserved[c, free[free.size - min(int(keep[c, s]), free.size) :]] = True
            bits = np.asarray(ctx.bits_per_rb, dtype=float)
            buf = np.asarray(ctx.buffer_bits, dtype=float)
            for s in self.table.sharing_order():
                room = np.where(np.bincount(serv[member[s]], minlength=n_c) > 0, budget.cap[:, s] - used[:, s], 0)
                if not np.any(room > 0):
                    continue
                pool = (owner < 0) & ~reserved
                allowed = pool & (np.cumsum(pool, axis=1) <= room[:, None])
                if not allowed.any():
                    continue
                self._place_retx_in(ctx, owner, alloc, retx_mask, member[s], allowed)
                held = np.where(owner[serv] == np.arange(n_u)[:, None], bits, 0.0).sum(axis=1)
                e = elig[s] & ~retx_mask & (held < buf)
                if e.any():
                    self._run(s, ctx, owner, e, retx_mask, allowed)
                used[:, s] = self._used(owner, sl, n_c, n_s)[:, s]
        # 3. link adaptation, hooks / PT: 3. adaptação de enlace, hooks
        alloc.rb_owner = owner
        self.complete(ctx, alloc, retx_mask)
        for inner in self.schedulers:
            inner.post_allocate(ctx, alloc)
        self.post_allocate(ctx, alloc)
        self._rec = {
            "slot": int(ctx.slot),
            "sl": sl,
            "budget": budget,
            "state": self.last_state,
            "active_ue": self.active_ues(ctx),
        }
        return alloc

    @staticmethod
    def _used(owner: np.ndarray, sl: np.ndarray, n_c: int, n_s: int) -> np.ndarray:
        c, _ = np.nonzero(owner >= 0)
        u = owner[owner >= 0]
        return np.bincount(c * n_s + sl[u], minlength=n_c * n_s).reshape(n_c, n_s).astype(np.int64)

    def _run(
        self,
        s: int,
        ctx: SlotContext,
        owner: np.ndarray,
        elig: np.ndarray,
        retx_mask: np.ndarray,
        allowed: np.ndarray,
    ) -> None:
        """New data of slice ``s`` on the free PRBs of ``allowed`` [C,B] (in place on ``owner``).

        PT-BR: Dados novos da fatia ``s`` nos PRBs livres de ``allowed`` [C,B] (in place em ``owner``).
        """
        sched = self.schedulers[s]
        blocked = (owner < 0) & ~allowed
        if not blocked.any():
            sched.assign_new(ctx, owner, elig, retx_mask)
            return
        o = owner.copy()
        stand_in = np.flatnonzero(~elig)
        if stand_in.size:  # a UE the slice scheduler may not schedule / PT: um UE que ele não pode escalonar
            o[blocked] = stand_in[0]
        sched.assign_new(ctx, o, elig, retx_mask)
        owner[...] = np.where(blocked, owner, o)

    def _place_retx_in(
        self,
        ctx: SlotContext,
        owner: np.ndarray,
        alloc: Allocation,
        retx_mask: np.ndarray,
        ue_ok: np.ndarray,
        allowed: np.ndarray,
    ) -> None:
        """Retransmissions of the UEs ``ue_ok`` [U] on free PRBs of ``allowed`` [C,B] (oldest first, as
        :meth:`MetricScheduler._place_retx`).

        PT-BR: Retransmissões dos UEs ``ue_ok`` [U] em PRBs livres de ``allowed`` [C,B] (a mais antiga primeiro, como
        :meth:`MetricScheduler._place_retx`).
        """
        r = ctx.retx
        if not self.params.retx_priority or r.size == 0:
            return
        bits = ctx.bits_per_rb
        for k in np.argsort(r.t_first_tx, kind="stable"):
            u = int(r.ue[k])
            if not ue_ok[u] or not ctx.eligible_base[u] or retx_mask[u]:
                continue
            c = int(ctx.serving_cell[u])
            if self.params.retx_mode == "non_adaptive":
                sel = np.flatnonzero(r.rbs[k])
                if sel.size == 0 or np.any(owner[c, sel] >= 0) or not np.all(allowed[c, sel]):
                    continue
            else:
                free = np.flatnonzero((owner[c] < 0) & allowed[c])
                n = int(r.n_rb[k])
                if free.size < n or n <= 0:
                    continue
                sel = free[np.argsort(-np.asarray(bits[u, free]), kind="stable")[:n]]
            owner[c, sel] = u
            retx_mask[u] = True
            assert alloc.modcod is not None and alloc.harq_proc is not None and alloc.tb_id is not None
            alloc.tbs_bits[u] = r.tbs_bits[k]
            alloc.mcs[u] = r.mcs[k]
            alloc.modcod[u] = r.modcod[k]
            alloc.layers[u] = r.layers[k]
            alloc.is_retx[u] = True
            alloc.harq_proc[u] = r.proc[k]
            alloc.tb_id[u] = r.tb_id[k]

    # ------------------------------------------------------------------ KPIs / PT: KPIs
    def _publish(self, report: SlotReport) -> None:
        """Per-slot KPIs of the simulated allocation into ``report.extra["slicing"]`` and the EWMAs.

        PT-BR: KPIs por slot da alocação simulada em ``report.extra["slicing"]`` e as EWMAs.
        """
        rec = self._rec
        info = self.info
        if rec is None or rec["slot"] != report.slot or info is None or report.allocation is None:
            return
        n_c, n_s, n_b = info.n_cells, self.n_slices, info.n_rb
        sl, budget, st = rec["sl"], rec["budget"], rec["state"]
        serv = np.asarray(report.ue["serving_cell"], dtype=np.int64)
        prb = self._used(np.asarray(report.allocation.rb_owner), sl, n_c, n_s)
        key = serv * n_s + sl
        served = np.bincount(
            key, weights=np.asarray(report.ue["served_bits"], dtype=float), minlength=n_c * n_s
        ).reshape(n_c, n_s)
        a = 1.0 / self.params.ewma_slots
        self.share_ewma = (1 - a) * self.share_ewma + a * prb / n_b
        self.served_ewma_bps = (1 - a) * self.served_ewma_bps + a * served / info.slot_duration_s
        t = self.table
        active = st.n_active > 0
        tput = np.asarray(report.ue["avg_tput_bps"], dtype=float)
        bad_ue = rec["active_ue"] & (t.thpt_ue_bps[sl] > 0) & (tput < t.thpt_ue_bps[sl])
        viol = np.bincount(key, weights=bad_ue, minlength=n_c * n_s).reshape(n_c, n_s) > 0
        viol |= (t.thpt_slice_bps[None, :] > 0) & (self.served_ewma_bps < t.thpt_slice_bps[None, :])
        viol |= st.hol_max_s > t.delay_budget_s[None, :]
        viol &= active
        need = np.minimum(budget.quota, st.demand_prbs())
        with np.errstate(divide="ignore", invalid="ignore"):
            guar = np.where(need > 0, np.clip(prb / np.maximum(need, 1), 0.0, 1.0), np.nan)
        stats = SliceSlotStats(
            slot=int(report.slot),
            names=list(t.names),
            ue_slice=sl.copy(),
            quota=budget.quota.copy(),
            cap=budget.cap.copy(),
            dedicated=budget.dedicated.copy(),
            prb=prb,
            served_bits=served,
            active=active,
            violated=viol,
            hol_max_s=st.hol_max_s.copy(),
            guarantee=guar,
        )
        report.extra["slicing"] = stats
        self.last_stats = stats


def sliced_of(sim: Any) -> SlicedScheduler | None:
    """The sliced scheduler of a simulator (``sim.scheduler``), or ``None``.

    PT-BR: O escalonador fatiado de um simulador (``sim.scheduler``), ou ``None``.
    """
    return find_sliced(getattr(sim, "scheduler", None))
