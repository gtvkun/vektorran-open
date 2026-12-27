"""Turn agent decisions into an :class:`Allocation` (``docs/specs/rl.md`` §1.2, §4).

An action never bypasses the MAC/PHY rules: decisions go through the
:class:`~vektorran.mac.base.MetricScheduler` pipeline — HARQ retransmissions first, eligibility
(buffer, free HARQ process, handover interruption), skip of 0-bit RBs, buffer-aware trimming
(metric decisions) and link adaptation (``complete``). Cells that are not controlled by the
agent keep the allocation of the configured (default) scheduler, merged row by row (per cell
and per served UE); every metric-scheduler step is per cell, so the merge is exact.

A :class:`Decision` is produced per agent cell by an action component
(``to_scheduler``) in one of three forms:

* ``metric`` [n, B] or [n, 1] for the cell's UEs ``ues`` (larger wins) — metric passes;
* ``owner`` [B] (global UE id, ``-1`` = leave empty, ``-2`` = fallback: argmax of ``metric``)
  — explicit per-RB assignment (``rb_discrete``, ``softmax_share``);
* ``rule`` — a scheduler component whose own allocation is used for that cell.

``la_offset_db`` [n] (optional) is added to the link-adaptation offset (OLLA Δ) while the
MCS of the cell's new transmissions is chosen.

PT-BR: Transforma decisões do agente numa :class:`Allocation` (``docs/specs/rl.md`` §1.2, §4).

Uma ação nunca contorna as regras de MAC/PHY: as decisões passam pelo pipeline do
:class:`~vektorran.mac.base.MetricScheduler` — retransmissões HARQ primeiro, elegibilidade (buffer, processo
HARQ livre, interrupção de handover), descarte de RBs de 0 bit, corte ciente do buffer (decisões por métrica) e
adaptação de enlace (``complete``). Células não controladas pelo agente mantêm a alocação do escalonador
configurado (padrão), combinada linha a linha (por célula e por UE servido); todo passo do escalonador por
métrica é por célula, então a combinação é exata.

Uma :class:`Decision` é produzida por célula agente por um componente de ação (``to_scheduler``) numa de três
formas:

* ``metric`` [n, B] ou [n, 1] para os UEs ``ues`` da célula (maior vence) — passadas de métrica;
* ``owner`` [B] (id global do UE, ``-1`` = deixar vazio, ``-2`` = alternativa: argmax de ``metric``) — atribuição
  explícita por RB (``rb_discrete``, ``softmax_share``);
* ``rule`` — um componente escalonador cuja própria alocação é usada para aquela célula.

``la_offset_db`` [n] (opcional) é somado ao offset da adaptação de enlace (Δ do OLLA) enquanto o MCS das novas
transmissões da célula é escolhido.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

from vektorran.core.interfaces import Allocation, SlotContext
from vektorran.mac.base import MetricScheduler
from vektorran.rl.view import CellView

_UE_FIELDS = ("mcs", "layers", "tbs_bits", "is_retx", "modcod", "harq_proc", "tb_id")


@dataclass
class Decision:
    """What an action means for one cell (see module docstring).

    PT-BR: O que uma ação significa para uma célula (ver a docstring do módulo).
    """

    view: CellView
    ues: np.ndarray  # [n] global UEs of the cell the metric / offsets refer to
    # PT: [n] UEs globais da célula a que a métrica / os offsets se referem
    metric: np.ndarray | None = None
    owner: np.ndarray | None = None
    rule: Any = None
    la_offset_db: np.ndarray | None = None
    invalid: int = 0

    @property
    def cell(self) -> int:
        return self.view.cell


def cell_ues(serving: np.ndarray, cell: int) -> np.ndarray:
    return np.flatnonzero(np.asarray(serving) == cell).astype(np.int64)


def merge_rows(dst: Allocation, src: Allocation, cells: np.ndarray | list[int], serving: np.ndarray) -> None:
    """Copy the rows of ``cells`` (RBs) and of the UEs they serve from ``src`` into ``dst``.

    PT-BR: Copia de ``src`` para ``dst`` as linhas de ``cells`` (RBs) e dos UEs que elas servem.
    """
    cm = np.zeros(dst.rb_owner.shape[0], dtype=bool)
    cm[np.asarray(cells, dtype=np.int64)] = True
    um = cm[np.asarray(serving)]
    dst.rb_owner[cm] = src.rb_owner[cm]
    for f in _UE_FIELDS:
        d, s = getattr(dst, f), getattr(src, f)
        if d is not None and s is not None:
            d[um] = s[um]
    if dst.rb_users is not None or src.rb_users is not None:
        du = _users(dst)
        su = _users(src)
        k = max(du.shape[2], su.shape[2])
        du, su = _pad_k(du, k), _pad_k(su, k)
        du[cm] = su[cm]
        dst.rb_users = du
        dst.power_frac = None


def _users(a: Allocation) -> np.ndarray:
    if a.rb_users is not None:
        return np.array(a.rb_users, dtype=np.int32)
    return np.asarray(a.rb_owner, dtype=np.int32)[:, :, None].copy()


def _pad_k(x: np.ndarray, k: int) -> np.ndarray:
    if x.shape[2] == k:
        return x
    pad = np.full((*x.shape[:2], k - x.shape[2]), -1, dtype=np.int32)
    return np.concatenate([x, pad], axis=2)


class Materializer(MetricScheduler):
    """MetricScheduler that allocates only the agent cells from :class:`Decision` objects
    (not registered: an internal tool of the RL environment and ``OnnxScheduler``).

    PT-BR: MetricScheduler que aloca apenas as células agente a partir de objetos :class:`Decision` (não registrado:
    ferramenta interna do ambiente de RL e do ``OnnxScheduler``).
    """

    def allocate_decisions(
        self, ctx: SlotContext, decisions: list[Decision], base: Allocation | None = None
    ) -> Allocation:
        """Allocation where the cells of ``decisions`` follow them and the other cells keep
        ``base`` (``None`` = empty).

        PT-BR: Alocação em que as células de ``decisions`` as seguem e as outras células mantêm ``base`` (``None`` =
        vazia).
        """
        info = ctx.info
        n_c, n_u, n_b = info.n_cells, ctx.n_ues, info.n_rb
        serving = np.asarray(ctx.serving_cell)
        out = base if base is not None else Allocation.empty(n_c, n_u, n_b)
        # rule decisions: the rule's own allocation for those cells
        # PT: decisões por regra: a própria alocação da regra para essas células
        by_rule: dict[int, tuple[Any, list[int]]] = {}
        for d in decisions:
            if d.rule is not None:
                by_rule.setdefault(id(d.rule), (d.rule, []))[1].append(d.cell)
        for rule, cells in by_rule.values():
            merge_rows(out, rule.allocate(ctx), cells, serving)
        own = [d for d in decisions if d.rule is None]
        if not own:
            return out
        own_cells = np.array([d.cell for d in own], dtype=np.int64)
        cm = np.zeros(n_c, dtype=bool)
        cm[own_cells] = True
        ue_h = cm[serving]
        owner = np.full((n_c, n_b), -1, dtype=np.int32)
        alloc = Allocation.empty(n_c, n_u, n_b)
        retx_mask = np.zeros(n_u, dtype=bool)
        if self.params.retx_priority and ctx.retx.size:
            r = ctx.retx
            keep = ue_h[np.asarray(r.ue, dtype=np.int64)]
            if keep.any():
                rr = r if keep.all() else type(r)(*(getattr(r, f.name)[keep] for f in dataclasses.fields(r)))
                self._place_retx(dataclasses.replace(ctx, retx=rr), owner, alloc, retx_mask)
        elig = np.asarray(self.eligible(ctx), dtype=bool) & ~retx_mask & ue_h
        # metric decisions
        # PT: decisões por métrica
        met = [d for d in own if d.owner is None]
        if met:
            m = np.full((n_u, n_b), -np.inf)
            ue_m = np.zeros(n_u, dtype=bool)
            for d in met:
                if d.ues.size:
                    m[d.ues] = np.broadcast_to(np.asarray(d.metric, dtype=float), (d.ues.size, n_b))
                    ue_m[d.ues] = True
            if (elig & ue_m).any():
                self._assign_new(ctx, owner, elig & ue_m, retx_mask, metric=m)
        # explicit per-RB decisions (+ fallback RBs by metric argmax, without trimming)
        # PT: decisões explícitas por RB (+ RBs alternativos por argmax da métrica, sem corte)
        exp = [d for d in own if d.owner is not None]
        if exp:
            fb = np.zeros((n_c, n_b), dtype=bool)
            m = np.full((n_u, n_b), -np.inf)
            ue_e = np.zeros(n_u, dtype=bool)
            for d in exp:
                c = d.cell
                req = np.asarray(d.owner, dtype=np.int64)
                free = owner[c] < 0
                ok = (req >= 0) & free
                ok[ok] = elig[req[ok]] & (serving[req[ok]] == c)
                owner[c, ok] = req[ok]
                fb[c] = free & ~ok & (req != -1)
                if d.ues.size and d.metric is not None:
                    m[d.ues] = np.broadcast_to(np.asarray(d.metric, dtype=float), (d.ues.size, n_b))
                    ue_e[d.ues] = True
            if fb.any() and (elig & ue_e).any():
                m = np.where(fb[serving], m, -np.inf)
                self._assign_new(ctx, owner, elig & ue_e, retx_mask, metric=m, need=np.full(n_u, np.inf))
        alloc.rb_owner = owner
        offs = [d for d in own if d.la_offset_db is not None]
        if offs:
            self._complete_with_offset(ctx, alloc, retx_mask, offs)
        else:
            self.complete(ctx, alloc, retx_mask)
        merge_rows(out, alloc, own_cells, serving)
        return out

    def _complete_with_offset(
        self, ctx: SlotContext, alloc: Allocation, retx_mask: np.ndarray, decisions: list[Decision]
    ) -> None:
        la = ctx.link_adaptation
        cur = getattr(la, "offset_db", None)
        if cur is None:
            self.complete(ctx, alloc, retx_mask)
            return
        saved = np.array(cur, dtype=float, copy=True)
        delta = np.zeros_like(saved)
        for d in decisions:
            delta[d.ues] = np.asarray(d.la_offset_db, dtype=float)
        cur[...] = saved + delta
        try:
            self.complete(ctx, alloc, retx_mask)
        finally:
            cur[...] = saved
