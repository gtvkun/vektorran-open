"""OPT-1: per-slot MILP with a single rate level per UE (``docs/specs/schedulers.md`` §7.1).

For each cell, over the eligible UEs U_c and the RBs B_c left free by retransmissions:

    max   Σ_u w_u Σ_b Σ_m β_{u,m} z_{u,b,m}
    s.t.  Σ_u Σ_m z_{u,b,m} ≤ 1                ∀b      (one owner per RB)
          z_{u,b,m} ≤ y_{u,m},  Σ_m y_{u,m} ≤ 1 ∀u     (one level = one MCS per UE)
          z_{u,b,m} = 0 unless r_{u,b} ≥ β_{u,m}        (level supported on every RB: "min-ESM")
          Σ_{b,m} β_{u,m} z_{u,b,m} ≤ D_u + max_m β_{u,m}   (buffer, one RB of slack; D_u finite)
          z, y ∈ {0,1}   (``relax=True``: [0,1], the LP bound)

Levels β_{u,m}: the distinct bits/RB values r_{u,b} of the UE (``ctx.bits_per_rb``; with an MCS
table these are exactly the MCS rates for the UE's rank), reduced to at most ``n_levels``
quantiles (taken among the existing values). This is the spec's MCS formulation made
independent of the link-adaptation table; x_{u,b} = Σ_m z_{u,b,m} is implicit (tighter than
the z ≥ x + y − 1 linearization). Weights w_u: ``"pf"`` 1/(R̄_u+ε) (normalized), ``"sum_rate"`` 1.

After the MILP the usual :class:`MetricScheduler` assembly runs (``la.decide`` picks the final
MCS on the chosen RBs, which is ≥ the conservative level). Solver: HiGHS through CVXPY
(Diamond & Boyd 2016; Huangfu & Hall 2018). Not real-time: an upper-bound reference.

PT-BR: OPT-1: MILP por slot com um único nível de taxa por UE (``docs/specs/schedulers.md`` §7.1).

Para cada célula, sobre os UEs elegíveis U_c e os RBs B_c deixados livres pelas retransmissões: ver a
formulação acima (um dono por RB; um nível = um MCS por UE; nível suportado em todo RB, "min-ESM"; buffer com
um RB de folga; ``relax=True`` dá o limitante LP).

Níveis β_{u,m}: os valores distintos de bits/RB r_{u,b} do UE (``ctx.bits_per_rb``; com uma tabela MCS são
exatamente as taxas MCS para o rank do UE), reduzidos a no máximo ``n_levels`` quantis (tomados entre os
valores existentes). Esta é a formulação MCS da especificação tornada independente da tabela de adaptação de enlace;
x_{u,b} = Σ_m z_{u,b,m} é implícito (mais apertado que a linearização z ≥ x + y − 1). Pesos w_u: ``"pf"``
1/(R̄_u+ε) (normalizado), ``"sum_rate"`` 1.

Depois do MILP é executada a montagem usual de :class:`MetricScheduler` (``la.decide`` escolhe o MCS final nos RBs
escolhidos, que é ≥ o nível conservador). Solver: HiGHS via CVXPY (Diamond & Boyd 2016; Huangfu & Hall 2018).
Não é tempo real: é uma referência de limitante superior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.base import MetricScheduler, _trim
from vektorran.mac.optim import require_cvxpy


@dataclass
class MilpResult:
    """Solution of one cell: ``owner`` [B] local UE index (-1 free), ``level_bits`` [n] chosen
    β per UE (0 = none), ``objective`` (nan if no solution), solver ``status``.

    PT-BR: Solução de uma célula: ``owner`` [B] índice local do UE (-1 livre), ``level_bits`` [n] β escolhido por UE
    (0 = nenhum), ``objective`` (nan se não houver solução), ``status`` do solver.
    """

    owner: np.ndarray
    level_bits: np.ndarray
    objective: float
    status: str


def rate_levels(bits: np.ndarray, n_levels: int) -> np.ndarray:
    """[n, M] candidate levels per UE (0-padded): the distinct positive values of each row,
    or ``n_levels`` quantiles among them (method 'lower' → achievable values).

    PT-BR: [n, M] níveis candidatos por UE (preenchidos com 0): os valores positivos distintos de cada linha, ou
    ``n_levels`` quantis entre eles (método 'lower' → valores alcançáveis).
    """
    n = bits.shape[0]
    rows = []
    for u in range(n):
        v = np.unique(bits[u][bits[u] > 0])
        if v.size > n_levels:
            v = np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_levels), method="lower"))
        rows.append(v)
    m = max((r.size for r in rows), default=0)
    out = np.zeros((n, max(m, 1)))
    for u, r in enumerate(rows):
        out[u, : r.size] = r
    return out


def min_rule_value(bits: np.ndarray, owner: np.ndarray, weight: np.ndarray) -> float:
    """Objective of the MILP (without buffer rows) for a given allocation ``owner`` [B] (local
    UE ids): every UE carries the minimum r over its RBs on each of them.

    PT-BR: Objetivo do MILP (sem as linhas de buffer) para uma alocação dada ``owner`` [B] (ids locais de UE): todo UE
    carrega o mínimo de r sobre os seus RBs em cada um deles.
    """
    total = 0.0
    for u in np.unique(owner[owner >= 0]):
        rbs = owner == u
        total += float(weight[u]) * float(bits[u, rbs].min()) * int(rbs.sum())
    return total


def solve_milp_slot(
    bits: np.ndarray,
    weight: np.ndarray,
    need: np.ndarray | None = None,
    *,
    n_levels: int = 8,
    relax: bool = False,
    time_limit_s: float = 10.0,
    mip_gap: float = 1e-4,
    solver: str = "HIGHS",
) -> MilpResult:
    """Solve OPT-1 for one cell. ``bits`` [n,B] bits/RB/slot (0 = unusable), ``weight`` [n],
    ``need`` [n] bits (``inf``/None = no buffer limit).

    PT-BR: Resolve o OPT-1 para uma célula. ``bits`` [n,B] bits/RB/slot (0 = inutilizável), ``weight`` [n], ``need`` [n]
    bits (``inf``/None = sem limite de buffer).
    """
    cp = require_cvxpy()
    import scipy.sparse as sp

    bits = np.asarray(bits, dtype=float)
    n, n_b = bits.shape
    weight = np.asarray(weight, dtype=float)
    need = np.full(n, np.inf) if need is None else np.asarray(need, dtype=float)
    empty = MilpResult(np.full(n_b, -1, np.int64), np.zeros(n), 0.0, "empty")
    if n == 0 or n_b == 0:
        return empty
    lev = rate_levels(bits, n_levels)  # [n,M]
    n_m = lev.shape[1]
    feas = (bits[:, :, None] >= lev[:, None, :]) & (lev[:, None, :] > 0)  # [n,B,M]
    ku, kb, km = np.nonzero(feas)
    k = ku.size
    if k == 0:
        return empty
    beta = lev[ku, km]
    ar = np.arange(k)
    a_rb = sp.csr_matrix((np.ones(k), (kb, ar)), shape=(n_b, k))
    a_link = sp.csr_matrix((np.ones(k), (ar, ku * n_m + km)), shape=(k, n * n_m))
    a_one = sp.csr_matrix((np.ones(n * n_m), (np.repeat(np.arange(n), n_m), np.arange(n * n_m))), shape=(n, n * n_m))
    boolean = not relax
    z = cp.Variable(k, boolean=boolean)
    y = cp.Variable(n * n_m, boolean=boolean)
    cons = [a_rb @ z <= 1, z <= a_link @ y, a_one @ y <= 1]
    if relax:
        cons += [z >= 0, y >= 0, y <= 1]
    fin = np.flatnonzero(np.isfinite(need))
    if fin.size:
        sel = np.isin(ku, fin)
        rows = np.searchsorted(fin, ku[sel])
        a_buf = sp.csr_matrix((beta[sel], (rows, ar[sel])), shape=(fin.size, k))
        cons.append(a_buf @ z <= need[fin] + lev[fin].max(axis=1))
    c = weight[ku] * beta
    prob = cp.Problem(cp.Maximize(c @ z), cons)
    opts: dict[str, float] = {"time_limit": float(time_limit_s)}
    if not relax:
        opts["mip_rel_gap"] = float(mip_gap)
    try:
        prob.solve(solver=getattr(cp, solver), **opts)
    except cp.error.SolverError as exc:  # pragma: no cover - solver failure path
        return MilpResult(np.full(n_b, -1, np.int64), np.zeros(n), float("nan"), f"error: {exc}")
    if z.value is None:
        return MilpResult(np.full(n_b, -1, np.int64), np.zeros(n), float("nan"), str(prob.status))
    zv = np.asarray(z.value)
    owner = np.full(n_b, -1, np.int64)
    level = np.zeros(n)
    if relax:
        # fractional solution: report the RB owner with the largest mass (informative only)
        # PT: solução fracionária: reporta como dono do RB o de maior massa (apenas informativo)
        mass = np.zeros((n, n_b))
        np.add.at(mass, (ku, kb), zv)
        has = mass.max(axis=0) > 1e-9
        owner[has] = mass.argmax(axis=0)[has]
    else:
        on = zv > 0.5
        owner[kb[on]] = ku[on]
        level[ku[on]] = beta[on]
    return MilpResult(owner, level, float(prob.value), str(prob.status))


@register(
    "scheduler",
    "optim_milp_slot",
    summary="Per-slot MILP (one rate level per UE, min-ESM, buffer) solved by HiGHS: upper-bound reference.",
    description=(
        "OPT-1 of schedulers.md §7.1 per cell: max Σ_u w_u Σ_{b,m} β_{u,m} z_{u,b,m} s.t. one owner per RB, "
        "one level per UE, level supported on every RB of the UE, buffer D_u + one RB. w = 1/R̄ (pf) or 1 "
        "(sum_rate). Needs the [optim] extra (cvxpy + highspy); falls back to the PF metric for a cell if "
        "the solver returns no solution."
    ),
    references=[
        "docs/specs/schedulers.md §7.1 (OPT-1)",
        "S. Diamond, S. Boyd, 'CVXPY: a Python-embedded modeling language for convex optimization', JMLR 17, 2016",
        "Q. Huangfu, J. A. J. Hall, 'Parallelizing the dual revised simplex method', Math. Prog. Comp. 10, 2018",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="optim",
    examples=[{"weights": "sum_rate", "n_levels": 4}],
    summary_pt=(
        "MILP por slot (um nível de taxa por UE, min-ESM, buffer) resolvido "
        "pelo HiGHS: referência de limitante superior."
    ),
)
class MilpSlotScheduler(MetricScheduler):
    """Optimal per-slot allocation (per cell) under the OPT-1 model.

    PT-BR: Alocação ótima por slot (por célula) sob o modelo OPT-1.
    """

    class Params(MetricScheduler.Params):
        weights: Literal["pf", "sum_rate"] = Field(
            "pf",
            description="w_u = 1/R̄_u (pf) or 1 (sum_rate).",
            json_schema_extra={"description_pt": "w_u = 1/R̄_u (pf) ou 1 (sum_rate)."},
        )
        n_levels: int = Field(
            8,
            ge=1,
            le=64,
            description="Max rate levels (MCS candidates) per UE.",
            json_schema_extra={"description_pt": "Máximo de níveis de taxa (candidatos de MCS) por UE."},
        )
        relax: bool = Field(
            False,
            description="Solve the LP relaxation (bound; RB owner = largest fraction).",
            json_schema_extra={"description_pt": "Resolve a relaxação LP (limitante; dono do RB = maior fração)."},
        )
        time_limit_s: float = Field(
            10.0,
            gt=0,
            description="Solver time limit per cell.",
            json_schema_extra={"description_pt": "Tempo limite do solver por célula.", "unit": "s"},
        )
        mip_gap: float = Field(
            1e-4, ge=0, description="Relative MIP gap.", json_schema_extra={"description_pt": "Gap relativo do MIP."}
        )
        solver: str = Field(
            "HIGHS", description="CVXPY solver name.", json_schema_extra={"description_pt": "Nome do solver do CVXPY."}
        )
        eps: float = Field(
            1e-9,
            gt=0,
            description="Added to R̄ (bit/s) in the PF weight.",
            json_schema_extra={"description_pt": "Somado a R̄ (bit/s) no peso PF."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        require_cvxpy()
        self.last_results: dict[int, MilpResult] = {}

    def weight(self, ctx: SlotContext) -> np.ndarray:
        if self.params.weights == "sum_rate":
            return np.ones(ctx.n_ues)
        return 1.0 / (np.asarray(ctx.avg_tput_bps, dtype=float) + self.params.eps)

    def metric(self, ctx: SlotContext) -> np.ndarray:
        """Fallback metric (PF or Max C/I, matching ``weights``).

        PT-BR: Métrica alternativa (PF ou Max C/I, conforme ``weights``).
        """
        return np.asarray(ctx.rate_rb_bps, dtype=float) * self.weight(ctx)[:, None]

    def assign_new(self, ctx: SlotContext, owner: np.ndarray, elig: np.ndarray, retx_mask: np.ndarray) -> None:
        p = self.params
        bits = np.asarray(ctx.bits_per_rb, dtype=float)
        w_all = self.weight(ctx)
        need_all = np.asarray(ctx.buffer_bits, dtype=float) if p.buffer_aware else np.full(ctx.n_ues, np.inf)
        self.last_results = {}
        fallback = np.zeros(ctx.n_ues, dtype=bool)
        for c in range(ctx.info.n_cells):
            ues = np.flatnonzero(elig & (ctx.serving_cell == c))
            free_mask = owner[c] < 0
            if self.rb_allowed is not None:  # slice restriction / PT: restrição de fatia
                free_mask &= np.asarray(self.rb_allowed[c], dtype=bool)
            free = np.flatnonzero(free_mask)
            if ues.size == 0 or free.size == 0:
                continue
            w = w_all[ues]
            w = w / w.max() if w.max() > 0 else w
            res = solve_milp_slot(
                bits[np.ix_(ues, free)],
                w,
                need_all[ues],
                n_levels=p.n_levels,
                relax=p.relax,
                time_limit_s=p.time_limit_s,
                mip_gap=p.mip_gap,
                solver=p.solver,
            )
            self.last_results[c] = res
            if not np.isfinite(res.objective):
                fallback[ues] = True
                continue
            got = res.owner >= 0
            owner[c, free[got]] = ues[res.owner[got]]
        if fallback.any():
            self._assign_new(ctx, owner, fallback, retx_mask)
        if p.buffer_aware and p.trim:
            # §2.4 trim (the MILP buffer row allows one RB of slack); freed RBs go to the
            # UEs still needing data by the fallback metric.
            # PT: trim da §2.4 (a linha de buffer do MILP permite um RB de folga); os RBs liberados vão para os UEs que
            # ainda
            # precisam de dados pela métrica de fallback.
            finite = np.isfinite(need_all) & elig
            released, satisfied = _trim(owner, ctx.serving_cell, bits, need_all, finite, retx_mask)
            if released.any():
                owner[released] = -1
                rest = elig & ~satisfied
                if rest.any():
                    self._assign_new(ctx, owner, rest, retx_mask)
