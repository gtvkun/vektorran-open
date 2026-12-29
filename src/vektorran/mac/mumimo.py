"""MU-MIMO user pairing as a scheduler wrapper: semi-orthogonal user selection (SUS) on the
reported Type I PMI beams (T. Yoo, A. Goldsmith, "On the optimality of multiantenna broadcast
scheduling using zero-forcing beamforming", IEEE JSAC 24(3), 2006).

1. The ``base`` scheduler (any registered scheduler) allocates the slot (SU).
2. Per cell, every primary UE (new data, rank 1, valid CSI) is the seed of a group on its RBs.
   Candidates = eligible UEs of the cell not scheduled yet, rank-1 report, valid CSI. Greedy SUS:
   with the orthonormal basis Q of the selected beams g (= rank-1 codebook vector of the reported
   PMI, unit norm), candidate k is admissible if ``|g_kᴴ g_j| ≤ ε`` for every selected j; it is
   ranked by ``m_k·‖(I − QQᴴ)g_k‖²`` with ``m_k`` the base PF-like value Σ_b rate_rb / R̄ over the
   group's RBs; up to ``max_users`` per group.
3. Paired UEs are listed in ``Allocation.rb_users`` (interfaces v1.2), transmit 1 layer, and their
   MCS/TBS are recomputed by the link adaptation with a back-off of ``10·log10(n) + backoff_db``
   (power split over n streams + residual inter-user interference), applied as a temporary
   OLLA-offset shift (``LinkAdaptationBase.offset_db``).

In the SISO path (``info.mimo`` False) or with a single BS port the wrapper is transparent.

PT-BR: Pareamento de usuários MU-MIMO como wrapper de escalonador: seleção de usuários semi-ortogonais (SUS) sobre os
feixes de PMI Type I reportados (T. Yoo, A. Goldsmith, "On the optimality of multiantenna broadcast scheduling
using zero-forcing beamforming", IEEE JSAC 24(3), 2006).

1. O escalonador ``base`` (qualquer escalonador registrado) aloca o slot (SU).
2. Por célula, todo UE primário (dados novos, rank 1, CSI válida) é a semente de um grupo nos seus RBs.
   Candidatos = UEs elegíveis da célula ainda não escalonados, relatório de rank 1, CSI válida. SUS guloso: com a
   base ortonormal Q dos feixes selecionados g (= vetor de codebook de rank 1 do PMI reportado, norma
   unitária), o candidato k é admissível se ``|g_kᴴ g_j| ≤ ε`` para todo j selecionado; ele é ordenado por
   ``m_k·‖(I − QQᴴ)g_k‖²`` com ``m_k`` o valor tipo PF da base Σ_b rate_rb / R̄ sobre os RBs do grupo; até
   ``max_users`` por grupo.
3. Os UEs pareados são listados em ``Allocation.rb_users`` (interfaces v1.2), transmitem 1 camada, e seus
   MCS/TBS são recalculados pela adaptação de enlace com um back-off de ``10·log10(n) + backoff_db`` (potência
   dividida entre n fluxos + interferência residual entre usuários), aplicado como um deslocamento temporário
   do offset do OLLA (``LinkAdaptationBase.offset_db``).

No caminho SISO (``info.mimo`` False) ou com uma única porta na BS o wrapper é transparente.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pydantic import Field

from vektorran.antenna.codebook import codebook_for
from vektorran.core import registry
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import Allocation, SlotContext
from vektorran.core.registry import register

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.interfaces import Scheduler

    class _SchedulerComponent(Component, Scheduler):
        """Static type of the base scheduler. PT-BR: Tipo estático do escalonador base."""


__all__ = ["SusMuMimo"]


@register(
    "scheduler",
    "mu_sus",
    summary="MU-MIMO wrapper: semi-orthogonal user selection on PMI beams over any base scheduler.",
    description=(
        "Pairs rank-1 UEs whose reported Type I beams are semi-orthogonal (|g_i^H g_j| <= epsilon) with the SU "
        "allocation of the base scheduler; co-scheduled UEs go into Allocation.rb_users (ZF/RZF precoding by "
        "the engine) and get MCS/TBS with a power-split back-off."
    ),
    references=[
        "T. Yoo, A. Goldsmith, IEEE JSAC 24(3), 2006 (SUS)",
        "3GPP TS 38.214 V17 §5.2.2.2.1 (Type I codebook)",
    ],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"max_users": 3, "epsilon": 0.3}],
    summary_pt=(
        "Camada MU-MIMO (wrapper): seleção semiortogonal de usuários sobre feixes PMI, sobre qualquer escalonador base."
    ),
)
class SusMuMimo(Component):
    """SUS MU-MIMO pairing wrapper.

    PT-BR: Wrapper de pareamento MU-MIMO por SUS.
    """

    class Params(ParamsModel):
        base: dict[str, Any] = Field(
            default_factory=lambda: {"name": "proportional_fair"},
            description="Base scheduler {name, params}.",
            json_schema_extra={"description_pt": "Escalonador base {name, params}."},
        )
        max_users: int = Field(
            2,
            ge=1,
            le=8,
            description="Max co-scheduled UEs per RB.",
            json_schema_extra={"description_pt": "Máximo de UEs coescalonados por RB."},
        )
        epsilon: float = Field(
            0.4,
            ge=0,
            le=1,
            description="Semi-orthogonality threshold on |g_iᴴ g_j|.",
            json_schema_extra={"description_pt": "Limiar de semiortogonalidade sobre |g_iᴴ g_j|."},
        )
        backoff_db: float = Field(
            1.0,
            ge=0,
            le=20,
            description="Extra SINR back-off of paired UEs.",
            json_schema_extra={"description_pt": "Recuo (back-off) adicional de SINR dos UEs pareados.", "unit": "dB"},
        )

    params: Params

    def __init__(self, params: Any = None, **kw: Any):
        super().__init__(params, **kw)
        b = dict(self.params.base)
        self.base = cast(
            "_SchedulerComponent", registry.create("scheduler", b.get("name", "proportional_fair"), b.get("params", {}))
        )

    def bind(self, layout: Any) -> None:
        super().bind(layout)
        self.base.bind(layout)

    def reset(self, info: Any) -> None:
        super().reset(info)
        self.base.reset(info)
        self.cb = codebook_for(info.ports)

    def observe(self, report: Any) -> None:
        self.base.observe(report)

    # ------------------------------------------------------------------ main / principal
    def allocate(self, ctx: SlotContext) -> Allocation:
        alloc = self.base.allocate(ctx)
        info = ctx.info
        p = self.params
        if not getattr(info, "mimo", False) or info.n_tx < 2 or p.max_users < 2 or ctx.csi.pmi is None:
            return alloc
        csi = ctx.csi
        n_u = ctx.n_ues
        valid = np.asarray(csi.valid, dtype=bool)
        ri = np.asarray(csi.ri)
        pmi = np.asarray(csi.pmi)
        pmi_wb = pmi[:, 0] if pmi.ndim == 2 else pmi
        # rank-1 beams of every UE (from its report; other ranks: same (i11, i12) beam)
        # PT: feixes de rank 1 de todo UE (a partir do seu relatório; outros ranks: mesmo feixe (i11, i12))
        conv = self.cb.convert(np.maximum(pmi_wb, 0), np.clip(ri, 1, self.cb.max_rank), 1)
        g = self.cb.matrices(1)[conv][:, :, 0]  # [U,T] unit norm / PT: [U,T] norma unitária
        mask = alloc.ue_rb_mask(ctx.serving_cell)
        sched = mask.any(axis=1)
        new = sched & ~alloc.is_retx
        prim_ok = new & (np.asarray(alloc.layers) == 1) & valid
        cand_ok = np.asarray(ctx.eligible(), dtype=bool) & ~sched & valid & (ri == 1)
        if not prim_ok.any() or not cand_ok.any():
            return alloc
        rate = np.broadcast_to(np.asarray(ctx.rate_rb_bps, dtype=float), (n_u, info.n_rb))
        avg = np.asarray(ctx.avg_tput_bps, dtype=float) + 1e-9
        k_mu = p.max_users
        users = np.full((info.n_cells, info.n_rb, k_mu), -1, dtype=np.int32)
        users[:, :, 0] = alloc.rb_owner
        paired = np.zeros(n_u, dtype=bool)
        group_size = np.ones(n_u, dtype=np.int64)
        serving = ctx.serving_cell
        for u1 in np.flatnonzero(prim_ok):
            c = int(serving[u1])
            rbs = np.flatnonzero(mask[u1])
            pool = np.flatnonzero(cand_ok & (serving == c) & ~paired)
            if pool.size == 0:
                continue
            metric = rate[pool][:, rbs].sum(axis=1) / avg[pool]
            sel = [int(u1)]
            q = g[u1][:, None]  # orthonormal basis [T,n] / PT: base ortonormal [T,n]
            while len(sel) < k_mu and pool.size:
                corr = np.abs(np.conj(g[pool]) @ g[sel].T).max(axis=1)
                proj = g[pool] - (g[pool] @ np.conj(q)) @ q.T
                score = np.where((corr <= p.epsilon) & (metric > 0), metric * np.sum(np.abs(proj) ** 2, axis=1), -1.0)
                j = int(np.argmax(score))
                if score[j] <= 0:
                    break
                k = int(pool[j])
                sel.append(k)
                v = proj[j] / np.linalg.norm(proj[j])
                q = np.column_stack([q, v])
                pool, metric = np.delete(pool, j), np.delete(metric, j)
            if len(sel) < 2:
                continue
            for m, u in enumerate(sel[1:], start=1):
                users[c, rbs, m] = u
            paired[sel] = True
            cand_ok[sel] = False
            group_size[sel] = len(sel)
        if not paired.any():
            return alloc
        alloc.rb_users = users
        self._relink(ctx, alloc, paired, group_size)
        return alloc

    def _relink(self, ctx: SlotContext, alloc: Allocation, paired: np.ndarray, n: np.ndarray) -> None:
        """MCS/TBS of the paired UEs on their (union) RBs with the MU back-off.

        PT-BR: MCS/TBS dos UEs pareados nos seus RBs (união) com o back-off MU.
        """
        la = ctx.link_adaptation
        mask = alloc.ue_rb_mask(ctx.serving_cell) & paired[:, None]
        layers = np.where(paired, 1, 0).astype(np.int8)
        off = getattr(la, "offset_db", None)
        shift = np.where(paired, 10.0 * np.log10(np.maximum(n, 1)) + self.params.backoff_db, 0.0)
        if off is not None:
            saved = off.copy()
            off -= shift
        try:
            dec = la.decide(ctx.csi, mask, layers)
        finally:
            if off is not None:
                off[:] = saved
        ok = paired & (np.asarray(dec.tbs_bits) > 0)
        alloc.layers = np.where(paired, 1, alloc.layers).astype(np.int8)
        alloc.mcs = np.where(paired, dec.mcs, alloc.mcs).astype(np.int16)
        alloc.tbs_bits = np.where(paired, dec.tbs_bits, alloc.tbs_bits).astype(np.int64)
        alloc.modcod = np.where(paired, dec.modcod, alloc.modcod).astype(np.int32)
        drop = paired & ~ok
        if drop.any():  # paired UEs without a valid TBS leave the group / PT: UEs pareados sem TBS válido saem do grupo
            ru = np.asarray(alloc.rb_users)
            ru[np.isin(ru, np.flatnonzero(drop))] = -1
            # keep [...,0] == rb_owner: compact each list to the front
            # PT: mantém [...,0] == rb_owner: compacta cada lista para a frente
            order = np.argsort(ru < 0, axis=2, kind="stable")
            alloc.rb_users = np.take_along_axis(ru, order, axis=2)
            alloc.rb_owner = alloc.rb_users[:, :, 0].copy()
