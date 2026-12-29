"""Scheduling framework: :class:`MetricScheduler` (``docs/specs/schedulers.md`` §2).

A metric scheduler computes a priority ``metric(ctx) -> [U, B]`` (higher wins, ``-inf`` =
forbidden). Per slot and cell the base class

1. **retransmissions first** (``retx_priority``): every pending HARQ retx gets ``n_rb`` free
   RBs (adaptive: the free RBs with the largest ``bits_per_rb``; non-adaptive: the original
   RBs, else it waits), keeping TBS/MCS/layers, oldest first;
2. **new data**: per RB, the eligible UE (``ctx.eligible()`` minus UEs with a retx) of the
   cell with the largest metric (ties → lowest UE index, rule ``per_rb``);
   RBs where the UE's estimate is 0 bits (``bits_per_rb``, e.g. CQI 0) are skipped
   (``skip_zero_rate``) — otherwise a rate-agnostic rule (round robin) can keep wasting a
   cell's slots on a UE that cannot be served;
3. **buffer awareness** (``buffer_aware`` + ``trim``): a UE keeps only its best RBs (largest
   ``bits_per_rb``) needed to empty its buffer; released RBs go to the remaining UEs in up to
   ``max_passes`` extra passes;
4. **link adaptation**: ``layers = min(csi.ri, max_layers)``; ``la.decide`` gives MCS, TBS and
   modcod on the final RB set; a UE whose TBS is 0 loses its RBs.

Everything is vectorized over UEs, RBs and cells (``numpy.minimum.reduceat`` grouping by
serving cell); only the (few) retransmissions are placed in a Python loop.

Subclasses implement ``metric`` and optionally ``eligible``, ``post_allocate(ctx, alloc)``
and ``observe(report)``. The framework (engine) keeps ``ctx.avg_tput_bps``.

PT-BR: Arcabouço de escalonamento: :class:`MetricScheduler` (``docs/specs/schedulers.md`` §2).

Um escalonador por métrica calcula uma prioridade ``metric(ctx) -> [U, B]`` (a maior vence, ``-inf`` =
proibido). Por slot e célula a classe base faz:

1. **retransmissões primeiro** (``retx_priority``): toda retx de HARQ pendente recebe ``n_rb`` RBs livres
   (adaptativa: os RBs livres com maior ``bits_per_rb``; não adaptativa: os RBs originais, senão espera),
   mantendo TBS/MCS/camadas, a mais antiga primeiro;
2. **dados novos**: por RB, o UE elegível (``ctx.eligible()`` menos os UEs com retx) da célula com a maior
   métrica (empates → menor índice de UE, regra ``per_rb``); RBs em que a estimativa do UE é 0 bits
   (``bits_per_rb``, p.ex. CQI 0) são pulados (``skip_zero_rate``) — caso contrário uma regra que ignora a
   taxa (round robin) pode continuar desperdiçando os slots de uma célula com um UE que não pode ser servido;
3. **consciência de buffer** (``buffer_aware`` + ``trim``): um UE mantém apenas os seus melhores RBs (maior
   ``bits_per_rb``) necessários para esvaziar o buffer; os RBs liberados vão para os UEs restantes em até
   ``max_passes`` passadas extras;
4. **adaptação de enlace**: ``layers = min(csi.ri, max_layers)``; ``la.decide`` dá MCS, TBS e modcod sobre o
   conjunto final de RBs; um UE cujo TBS é 0 perde os seus RBs.

Tudo é vetorizado sobre UEs, RBs e células (``numpy.minimum.reduceat`` agrupando por célula servidora); apenas as
(poucas) retransmissões são posicionadas num laço Python.

As subclasses implementam ``metric`` e opcionalmente ``eligible``, ``post_allocate(ctx, alloc)`` e
``observe(report)``. O arcabouço (motor) mantém ``ctx.avg_tput_bps``.
"""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Allocation, SlotContext
from vektorran.core.state import group_by

#: Parameters of :class:`MetricScheduler` read at every slot (``allocate``/``_assign_new``).
# PT: Parâmetros de :class:`MetricScheduler` lidos a cada slot (``allocate``/``_assign_new``).
RUNTIME_BASE: frozenset[str] = frozenset(
    {"buffer_aware", "trim", "max_passes", "retx_priority", "retx_mode", "skip_zero_rate"}
)


def cell_mask(cells: np.ndarray | list[int], n_cells: int) -> np.ndarray:
    """Boolean mask [C] from a boolean mask or a list of cell indices.

    PT-BR: Máscara booleana [C] a partir de uma máscara booleana ou de uma lista de índices de células.
    """
    c = np.asarray(cells)
    if c.dtype == bool:
        if c.shape != (n_cells,):
            raise ValueError(f"cells mask must have shape ({n_cells},), got {c.shape}")
        return c
    m = np.zeros(n_cells, dtype=bool)
    m[c.astype(np.int64).reshape(-1)] = True
    return m


def per_cell_argmax(metric: np.ndarray, serving_cell: np.ndarray, n_cells: int) -> np.ndarray:
    """rb_owner [C,B]: for each cell and RB, the UE (served by that cell) with the largest
    finite metric; -1 if none. ``metric`` is [U,B]; ``-inf``/``nan`` mean "not allowed".
    Ties are broken towards the lowest UE index.

    PT-BR: rb_owner [C,B]: para cada célula e RB, o UE (servido por essa célula) com a maior métrica finita; -1 se
    nenhum. ``metric`` é [U,B]; ``-inf``/``nan`` significam "não permitido". Empates vão para o menor índice de UE.
    """
    n_u, n_b = metric.shape
    owner = np.full((n_cells, n_b), -1, dtype=np.int32)
    if n_u == 0:
        return owner
    m = np.where(np.isnan(metric), -np.inf, metric)
    order, starts = group_by(serving_cell, n_cells)
    counts = np.diff(starts)
    cells = np.flatnonzero(counts)
    if cells.size == 0:
        return owner
    idx = starts[:-1][cells]
    ms = m[order]
    maxv = np.maximum.reduceat(ms, idx, axis=0)  # [Cn,B]
    seg = np.repeat(np.arange(cells.size), counts[cells])
    is_max = (ms == maxv[seg]) & np.isfinite(ms)
    pos = np.where(is_max, np.arange(n_u)[:, None], n_u)
    first = np.minimum.reduceat(pos, idx, axis=0)  # [Cn,B] position in sorted order
    # PT: [Cn,B] posição na ordem classificada
    valid = first < n_u
    owner[cells] = np.where(valid, order[np.minimum(first, n_u - 1)], -1)
    return owner


def _trim(
    owner: np.ndarray,
    serving: np.ndarray,
    bits: np.ndarray,
    need: np.ndarray,
    finite: np.ndarray,
    exclude: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Release, per UE with finite ``need``, the RBs beyond those (best first) that cover the
    need. Returns ``(released_mask [C,B], satisfied [U])``.

    PT-BR: Libera, por UE com ``need`` finito, os RBs além daqueles (melhores primeiro) que cobrem a necessidade.
    Retorna ``(released_mask [C,B], satisfied [U])``.
    """
    n_u = need.shape[0]
    c, b = np.nonzero(owner >= 0)
    u = owner[c, b]
    sel = finite[u] & ~exclude[u]
    c, b, u = c[sel], b[sel], u[sel]
    released = np.zeros(owner.shape, dtype=bool)
    satisfied = np.zeros(n_u, dtype=bool)
    if u.size == 0:
        return released, satisfied
    v = np.asarray(bits[u, b], dtype=float)
    o = np.lexsort((-v, u))
    u, c, b, v = u[o], c[o], b[o], v[o]
    cs = np.cumsum(v)
    first = np.r_[True, u[1:] != u[:-1]]
    base = np.maximum.accumulate(np.where(first, cs - v, -np.inf))
    before = cs - v - base
    keep = before < need[u]
    released[c[~keep], b[~keep]] = True
    kept_bits = np.bincount(u[keep], weights=v[keep], minlength=n_u)
    satisfied = finite & (kept_bits >= need) & ~exclude & (np.bincount(u, minlength=n_u) > 0)
    return released, satisfied


class MetricScheduler(Component):
    """Base class for per-RB metric schedulers (not registered itself).

    PT-BR: Classe base para escalonadores por métrica por RB (ela mesma não registrada).
    """

    class Params(ParamsModel):
        buffer_aware: bool = Field(
            True,
            description="Stop giving RBs to a UE whose buffer is covered.",
            json_schema_extra={"description_pt": "Deixa de dar RBs a um UE cujo buffer já está coberto."},
        )
        trim: bool = Field(
            True,
            description="Release RBs beyond the buffer need and re-assign them.",
            json_schema_extra={"description_pt": "Libera os RBs além da necessidade do buffer e os realoca."},
        )
        max_passes: int = Field(
            3,
            ge=1,
            le=16,
            description="Assignment passes (1 + re-assignment passes).",
            json_schema_extra={"description_pt": "Passadas de alocação (1 + passadas de realocação)."},
        )
        retx_priority: bool = Field(
            True,
            description="Place HARQ retransmissions before new data.",
            json_schema_extra={"description_pt": "Aloca as retransmissões HARQ antes dos dados novos."},
        )
        retx_mode: Literal["adaptive", "non_adaptive"] = Field(
            "adaptive",
            description="Retx RB choice (TS 38.214 §5.1.3.1 adaptive retx).",
            json_schema_extra={"description_pt": "Escolha dos RBs de retx (retx adaptativa, TS 38.214 §5.1.3.1)."},
        )
        skip_zero_rate: bool = Field(
            True,
            description="Never give a new-data RB to a UE whose estimate there is 0 bits (e.g. CQI 0).",
            json_schema_extra={
                "description_pt": (
                    "Nunca dá um RB de dados novos a um UE cuja estimativa nele é 0 bits (p. ex. CQI 0)."
                )
            },
        )

    params: Params

    #: O-RAN-style control capabilities (docs/specs/oran.md §6). ``supports_ue_weight``: multiplying
    #: :meth:`metric` by a positive per-UE weight raises that UE's priority (opt-in per class; ``False`` when the
    #: metric can be negative, is not a priority, or ``allocate``/``assign_new`` ignore it). ``runtime_params``:
    #: parameters read at every slot, so a change between slots takes effect (the others are read only in
    #: ``reset``; the default is none).
    # PT: Capacidades de controle no estilo O-RAN (docs/specs/oran.md §6). ``supports_ue_weight``: multiplicar
    # PT: :meth:`metric` por um peso positivo por UE eleva a prioridade desse UE (adesão explícita por classe;
    # PT: ``False`` quando a métrica pode ser negativa, não é uma prioridade ou ``allocate``/``assign_new`` a
    # PT: ignoram). ``runtime_params``: parâmetros lidos a cada slot, de modo que uma mudança entre slots tem
    # PT: efeito (os demais só são lidos em ``reset``; por padrão, nenhum).
    supports_ue_weight: ClassVar[bool] = False
    runtime_params: ClassVar[frozenset[str]] = frozenset()

    #: Optional ``[C,B]`` mask of the RBs new data may use (``None`` = all). Set by ``scheduler/sliced`` around
    #: ``assign_new`` to restrict a slice scheduler to its PRBs (docs/specs/slicing.md §3); a custom
    #: ``assign_new`` that does not go through :meth:`_assign_new` must honour it.
    # PT: Máscara ``[C,B]`` opcional dos RBs que os dados novos podem usar (``None`` = todos). Definida pelo
    # PT: ``scheduler/sliced`` em volta do ``assign_new`` para restringir o escalonador de uma fatia aos seus PRBs
    # PT: (docs/specs/slicing.md §3); um ``assign_new`` próprio que não passa por :meth:`_assign_new` deve respeitá-la.
    rb_allowed: np.ndarray | None = None

    # ------------------------------------------------------------------ hooks
    def metric(self, ctx: SlotContext) -> np.ndarray:
        """Priority [U,B] (or broadcastable, e.g. [U,1]); larger wins.

        PT-BR: Prioridade [U,B] (ou difundível, p.ex. [U,1]); a maior vence.
        """
        raise NotImplementedError

    def eligible(self, ctx: SlotContext) -> np.ndarray:
        return ctx.eligible()

    def post_allocate(self, ctx: SlotContext, alloc: Allocation) -> None:
        """Hook called after the allocation is built.

        PT-BR: Gancho chamado depois que a alocação é montada.
        """

    # ------------------------------------------------------------------ main / principal
    def allocate(self, ctx: SlotContext, cells: np.ndarray | None = None) -> Allocation:
        """Allocation of the slot. ``cells`` (optional): boolean mask [C] or indices of the cells
        to schedule; the other cells stay empty (no RBs, no retx, no link adaptation for their
        UEs). Every step is per cell / per UE, so the scheduled cells get exactly the rows that
        a full call would give them (callers that fill the other cells themselves, e.g. RL
        agent cells, skip that work).

        PT-BR: Alocação do slot. ``cells`` (opcional): máscara booleana [C] ou índices das células a escalonar; as
        outras células ficam vazias (sem RBs, sem retx, sem adaptação de enlace para os seus UEs). Todo passo é por
        célula / por UE, então as células escalonadas recebem exatamente as linhas que uma chamada completa lhes daria
        (quem preenche as outras células por conta própria, p.ex. células de agentes de RL, pula esse trabalho).
        """
        info = ctx.info
        n_c, n_u, n_b = info.n_cells, ctx.n_ues, info.n_rb
        p = self.params
        owner = np.full((n_c, n_b), -1, dtype=np.int32)
        alloc = Allocation.empty(n_c, n_u, n_b)
        retx_mask = np.zeros(n_u, dtype=bool)
        ue_in = None if cells is None else cell_mask(cells, n_c)[np.asarray(ctx.serving_cell)]
        if p.retx_priority and ctx.retx.size:
            self._place_retx(ctx, owner, alloc, retx_mask, ue_in)
        elig = np.asarray(self.eligible(ctx), dtype=bool) & ~retx_mask
        if ue_in is not None:
            elig &= ue_in
        if elig.any():
            self.assign_new(ctx, owner, elig, retx_mask)
        alloc.rb_owner = owner
        self.complete(ctx, alloc, retx_mask)
        self.post_allocate(ctx, alloc)
        return alloc

    def _place_retx(
        self,
        ctx: SlotContext,
        owner: np.ndarray,
        alloc: Allocation,
        retx_mask: np.ndarray,
        ue_in: np.ndarray | None = None,
    ) -> None:
        """Place the pending retransmissions (oldest first); ``ue_in`` [U] (optional) limits
        them to those UEs.

        PT-BR: Posiciona as retransmissões pendentes (a mais antiga primeiro); ``ue_in`` [U] (opcional) as limita a
        esses UEs.
        """
        r = ctx.retx
        bits = ctx.bits_per_rb
        for k in np.argsort(r.t_first_tx, kind="stable"):
            u = int(r.ue[k])
            if not ctx.eligible_base[u] or retx_mask[u] or (ue_in is not None and not ue_in[u]):
                continue
            c = int(ctx.serving_cell[u])
            if self.params.retx_mode == "non_adaptive":
                sel = np.flatnonzero(r.rbs[k])
                if sel.size == 0 or np.any(owner[c, sel] >= 0):
                    continue
            else:
                free = np.flatnonzero(owner[c] < 0)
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

    def assign_new(self, ctx: SlotContext, owner: np.ndarray, elig: np.ndarray, retx_mask: np.ndarray) -> None:
        """Fill the free entries of ``owner`` [C,B] (in place) with new-data UEs among ``elig``
        [U]. Default: metric passes of :meth:`_assign_new`. Override for non-metric deciders
        (e.g. ``mac.optim``) or multi-stage rules (e.g. FLS).

        PT-BR: Preenche as entradas livres de ``owner`` [C,B] (in place) com UEs de dados novos dentre ``elig`` [U].
        Padrão: passadas por métrica de :meth:`_assign_new`. Sobrescreva para decisores sem métrica (p.ex.
        ``mac.optim``) ou regras de vários estágios (p.ex. FLS).
        """
        self._assign_new(ctx, owner, elig, retx_mask)

    def _assign_new(
        self,
        ctx: SlotContext,
        owner: np.ndarray,
        elig: np.ndarray,
        retx_mask: np.ndarray,
        metric: np.ndarray | None = None,
        need: np.ndarray | None = None,
    ) -> None:
        """Metric passes over the free RBs. ``metric`` [U,B] defaults to ``self.metric(ctx)``,
        ``need`` [U] (bits, ``inf`` = unlimited) to ``ctx.buffer_bits``.

        PT-BR: Passadas por métrica sobre os RBs livres. ``metric`` [U,B] tem como padrão ``self.metric(ctx)``, ``need``
        [U] (bits, ``inf`` = ilimitado) tem como padrão ``ctx.buffer_bits``.
        """
        p = self.params
        n_c = ctx.info.n_cells
        serving = ctx.serving_cell
        if metric is None:
            metric = self.metric(ctx)
        m = np.broadcast_to(np.asarray(metric, dtype=float), (ctx.n_ues, ctx.info.n_rb))
        m = np.where(elig[:, None], m, -np.inf)
        if self.rb_allowed is not None:  # slice restriction / PT: restrição de fatia
            m = np.where(np.asarray(self.rb_allowed, dtype=bool)[serving], m, -np.inf)
        if p.skip_zero_rate:
            m = np.where(np.asarray(ctx.bits_per_rb) > 0, m, -np.inf)
        if (owner >= 0).any():
            m = np.where(owner[serving] >= 0, -np.inf, m)
        need = ctx.buffer_bits if need is None else need
        finite = np.isfinite(need) & elig if p.buffer_aware else np.zeros(ctx.n_ues, dtype=bool)
        for _ in range(p.max_passes):
            new = per_cell_argmax(m, serving, n_c)
            new = np.where(owner < 0, new, -1)
            if not (new >= 0).any():
                break
            np.copyto(owner, new, where=new >= 0)
            if not finite.any():
                break
            released, satisfied = _trim(owner, serving, ctx.bits_per_rb, need, finite, retx_mask)
            if p.trim and released.any():
                owner[released] = -1
            m = np.where(satisfied[:, None] | (owner[serving] >= 0), -np.inf, m)
            if not (p.trim and released.any()):
                break

    @staticmethod
    def complete(ctx: SlotContext, alloc: Allocation, retx_mask: np.ndarray | None = None) -> Allocation:
        """Fill layers/MCS/TBS/modcod of the *new-data* UEs of ``alloc.rb_owner`` via the link
        adaptation; UEs with TBS 0 lose their RBs.

        PT-BR: Preenche camadas/MCS/TBS/modcod dos UEs de *dados novos* de ``alloc.rb_owner`` pela adaptação de enlace;
        UEs com TBS 0 perdem os seus RBs.
        """
        n_u = ctx.n_ues
        retx_mask = np.zeros(n_u, dtype=bool) if retx_mask is None else retx_mask
        mask = alloc.ue_rb_mask(ctx.serving_cell) & ~retx_mask[:, None]
        new = mask.any(axis=1)
        if not new.any():
            return alloc
        ri = np.asarray(ctx.csi.ri) if ctx.csi.ri is not None else np.ones(n_u)
        layers = np.where(new, np.minimum(np.maximum(ri, 1), ctx.info.max_layers), 0).astype(np.int8)
        dec = ctx.link_adaptation.decide(ctx.csi, mask, layers)
        zero = new & (np.asarray(dec.tbs_bits) <= 0)
        if zero.any():
            alloc.rb_owner[np.isin(alloc.rb_owner, np.flatnonzero(zero))] = -1
            new &= ~zero
        alloc.layers = np.where(new, layers, alloc.layers).astype(np.int8)
        alloc.mcs = np.where(new, dec.mcs, alloc.mcs).astype(np.int16)
        alloc.tbs_bits = np.where(new, dec.tbs_bits, alloc.tbs_bits).astype(np.int64)
        alloc.modcod = np.where(new, dec.modcod, alloc.modcod).astype(np.int32)
        return alloc

    @classmethod
    def finalize(cls, ctx: SlotContext, rb_owner: np.ndarray) -> Allocation:
        """Build a complete :class:`Allocation` (all new data) from ``rb_owner`` [C,B] — for
        external deciders such as RL agents.

        PT-BR: Monta uma :class:`Allocation` completa (apenas dados novos) a partir de ``rb_owner`` [C,B] — para
        decisores externos como agentes de RL.
        """
        alloc = Allocation.empty(ctx.info.n_cells, ctx.n_ues, ctx.info.n_rb)
        alloc.rb_owner = np.asarray(rb_owner, dtype=np.int32).copy()
        return cls.complete(ctx, alloc)
