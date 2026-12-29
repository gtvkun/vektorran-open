"""Action modes (kind ``action``, ``docs/specs/rl.md`` §4).

Each mode defines ``space(info)`` (a ``gymnasium`` space for **one** agent cell),
``mask(ctx, *, view=None)`` (``None`` or a boolean array, True = allowed) and
``to_scheduler(action, ctx, *, view=None) -> Decision`` (see
:mod:`vektorran.rl.materialize`): the action is materialized through the
``MetricScheduler`` pipeline, never around it. ``neutral()`` is the action that reproduces the
mode's reference behaviour (PF for ``scores``/``la_offset``/``metric_weights``) and
``from_allocation(alloc, ctx, view)`` the action "equivalent" to an allocation of another
scheduler (exact for ``rb_discrete``, the neutral action otherwise; used for offline datasets).

UEs of the cell beyond ``U_max`` (``view.overflow``) always get the neutral treatment.

PT-BR: Modos de ação (kind ``action``, ``docs/specs/rl.md`` §4).

Cada modo define ``space(info)`` (um espaço ``gymnasium`` para **uma** célula agente), ``mask(ctx, *, view=None)``
(``None`` ou um array booleano, True = permitido) e ``to_scheduler(action, ctx, *, view=None) -> Decision`` (ver
:mod:`vektorran.rl.materialize`): a ação é materializada pelo pipeline do ``MetricScheduler``, nunca por fora
dele. ``neutral()`` é a ação que reproduz o comportamento de referência do modo (PF para
``scores``/``la_offset``/``metric_weights``) e ``from_allocation(alloc, ctx, view)`` a ação "equivalente" a uma
alocação de outro escalonador (exata para ``rb_discrete``, a ação neutra nos demais; usada em conjuntos de dados
offline).

UEs da célula além de ``U_max`` (``view.overflow``) sempre recebem o tratamento neutro.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.interfaces import Allocation, SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.rules.external import FEATURES as WEIGHT_FEATURES
from vektorran.mac.rules.external import WeightedRuleScheduler
from vektorran.rl.base import RlComponent, gym_spaces
from vektorran.rl.materialize import Decision
from vektorran.rl.view import CellView, ordered_ues

PF_EPS_BPS = 1e-9  # same ε as ``proportional_fair`` (bit-exact neutral action)
# PT: mesmo ε do ``proportional_fair`` (ação neutra idêntica bit a bit)


def pf_rows(ctx: SlotContext, ues: np.ndarray) -> np.ndarray:
    """PF metric r_{u,b}/(R̄_u+ε) of ``ues`` — the exact expression of ``proportional_fair``.

    PT-BR: Métrica PF r_{u,b}/(R̄_u+ε) de ``ues`` — a expressão exata do ``proportional_fair``.
    """
    rate = np.broadcast_to(np.asarray(ctx.rate_rb_bps), (ctx.n_ues, ctx.info.n_rb))[ues]
    avg = np.asarray(ctx.avg_tput_bps)[ues] + PF_EPS_BPS
    return rate / avg[:, None]


class ActionBase(RlComponent):
    """Common helpers of the action modes.

    PT-BR: Auxiliares comuns dos modos de ação.
    """

    def mask(self, ctx: SlotContext, *, view: CellView | None = None) -> np.ndarray | None:
        return None

    def neutral(self) -> Any:
        raise NotImplementedError

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        return self.neutral()

    def _ues(self, ctx: SlotContext, view: CellView) -> np.ndarray:
        """UEs of the cell: visible ones in slot order (rows ``action[view.valid]``), then overflow.

        PT-BR: UEs da célula: os visíveis na ordem das posições (linhas ``action[view.valid]``), depois os excedentes.
        """
        return ordered_ues(view, ctx.serving_cell)


@register(
    "action",
    "scores",
    summary="Continuous scores in [-1,1] per UE (or UE×RB) modulating PF (pf_mult: a=0 ⇒ PF exactly).",
    description=(
        "Box(-1,1,(U_max,)) or (U_max,B) (`score_shape`). score_map: 'pf_mult' (default) "
        "M[u,b] = r_{u,b}/(R̄_u+ε)·exp(κ·a_u[,b]) — the agent modulates PF, a = 0 reproduces proportional_fair "
        "bit for bit (good starting point for DDPG/TD3/SAC with tanh actors); 'raw' M = a (the agent is the "
        "whole rule); 'softmax_share' (score_shape='ue'): RB shares π = softmax(κa) over the eligible UEs, "
        "quotas by largest remainder, RBs inside the quota by decreasing r_{u,b}. Padding scores are ignored."
    ),
    references=[
        "docs/specs/rl.md §4.1",
        "T. P. Lillicrap et al., 'Continuous control with deep reinforcement learning' (DDPG), ICLR 2016",
        "S. Fujimoto, H. van Hoof, D. Meger, 'Addressing function approximation error in actor-critic methods', "
        "ICML 2018",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"score_shape": "ue_rb"}, {"score_map": "raw"}, {"score_map": "softmax_share", "kappa": 1.0}],
    summary_pt="Escores contínuos em [-1,1] por UE (ou UE×RB) que modulam o PF (pf_mult: a=0 ⇒ exatamente PF).",
)
class ScoresAction(ActionBase):
    class Params(ActionBase.Params):
        score_shape: Literal["ue", "ue_rb"] = Field(
            "ue",
            description="Scores per UE [U_max] or per UE×RB.",
            json_schema_extra={"description_pt": "Escores por UE [U_max] ou por UE×RB."},
        )
        score_map: Literal["pf_mult", "raw", "softmax_share"] = Field(
            "pf_mult", description="Score → metric map.", json_schema_extra={"description_pt": "Mapa escore → métrica."}
        )
        kappa: float = Field(
            3.0,
            ge=0,
            description="Gain κ of exp(κ·a) / softmax(κ·a).",
            json_schema_extra={"description_pt": "Ganho κ de exp(κ·a) / softmax(κ·a)."},
        )

    params: Params

    def shape(self, info: SystemInfo) -> tuple[int, ...]:
        return (self.u_max,) if self.params.score_shape == "ue" else (self.u_max, info.n_rb)

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Box(-1.0, 1.0, self.shape(info), dtype=np.float32)

    def neutral(self) -> Any:
        assert self.info is not None
        return np.zeros(self.shape(self.info), dtype=np.float32)

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        ues = self._ues(ctx, v)
        nv = int(v.valid.sum())
        a = np.clip(np.nan_to_num(np.asarray(action, dtype=np.float64), nan=0.0), -1.0, 1.0)
        a = a.reshape(self.shape(ctx.info))[v.valid]
        p = self.params
        if p.score_map == "softmax_share":
            return self._softmax_share(a.reshape(nv, -1).mean(axis=1), ctx, v, ues)
        n_b = ctx.info.n_rb
        if p.score_map == "raw":
            m = np.full((ues.size, n_b), -1.0)
            m[:nv] = np.broadcast_to(a.reshape(nv, -1), (nv, n_b))
            return Decision(view=v, ues=ues, metric=m)
        pf = pf_rows(ctx, ues)
        mult = np.ones((ues.size, 1 if p.score_shape == "ue" else n_b))
        mult[:nv] = np.exp(p.kappa * a.reshape(nv, -1))
        return Decision(view=v, ues=ues, metric=pf * mult)

    def _softmax_share(self, a: np.ndarray, ctx: SlotContext, v: CellView, ues: np.ndarray) -> Decision:
        n_b = ctx.info.n_rb
        nv = a.size
        vis = ues[:nv]
        bits = np.broadcast_to(np.asarray(ctx.bits_per_rb, dtype=float), (ctx.n_ues, n_b))[vis]
        el = np.asarray(ctx.eligible(), dtype=bool)[vis] & (bits > 0).any(axis=1)
        owner = np.full(n_b, -2, dtype=np.int64)
        if el.any():
            z = self.params.kappa * a[el]
            pi = np.exp(z - z.max())
            pi /= pi.sum()
            raw = pi * n_b
            quota = np.floor(raw).astype(np.int64)
            rest = n_b - int(quota.sum())
            if rest > 0:  # largest remainder (Hamilton) / PT: maior resto (Hamilton)
                quota[np.argsort(-(raw - quota), kind="stable")[:rest]] += 1
            cand = vis[el]
            q = dict(zip(cand.tolist(), quota.tolist(), strict=True))
            r = bits[el]
            order = np.argsort(-r, axis=None, kind="stable")
            for flat in order:
                i, b = divmod(int(flat), n_b)
                u = int(cand[i])
                if owner[b] == -2 and q[u] > 0 and r[i, b] > 0:
                    owner[b] = u
                    q[u] -= 1
        return Decision(view=v, ues=ues, owner=owner, metric=pf_rows(ctx, ues))


@register(
    "action",
    "rb_discrete",
    summary="Per-RB owner choice MultiDiscrete([U_max+1]·B) with validity mask (U_max = leave empty).",
    description=(
        "Owner of RB b = view UE a[b]; a[b] = U_max leaves the RB empty. Invalid choices (padding, ineligible "
        "UE: empty buffer / no free HARQ process / pending retransmission / handover, or 0-bit estimate on that "
        "RB) are counted in info['invalid_actions'] and handled by invalid_policy: 'fallback' (PF argmax) or "
        "'empty'. mask(ctx) → bool[B, U_max+1]; the environment exposes action_masks() (flattened) for "
        "sb3_contrib.MaskablePPO. RBs taken by HARQ retransmissions are not available. No buffer trimming."
    ),
    references=[
        "docs/specs/rl.md §4 (rb_discrete), §4.3 tests A1, A2, A6",
        "S. Huang, S. Ontañón, 'A closer look at invalid action masking in policy gradient algorithms', FLAIRS 2022",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"invalid_policy": "empty"}],
    summary_pt=(
        "Escolha do dono de cada RB MultiDiscrete([U_max+1]·B) com máscara de validade (U_max = deixar vazio)."
    ),
)
class RbDiscreteAction(ActionBase):
    class Params(ActionBase.Params):
        invalid_policy: Literal["fallback", "empty"] = Field(
            "fallback",
            description="Treatment of invalid choices.",
            json_schema_extra={"description_pt": "Tratamento das escolhas inválidas."},
        )

    params: Params

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().MultiDiscrete(np.full(info.n_rb, self.u_max + 1, dtype=np.int64))

    def neutral(self) -> Any:
        assert self.info is not None
        return np.full(self.info.n_rb, self.u_max, dtype=np.int64)

    def mask(self, ctx: SlotContext, *, view: CellView | None = None) -> np.ndarray:
        v = self.view_of(ctx, view)
        n_b = ctx.info.n_rb
        u = v.safe
        ok_u = v.valid & np.asarray(ctx.eligible(), dtype=bool)[u]
        if ctx.retx.size:
            ok_u &= ~np.isin(u, np.asarray(ctx.retx.ue))
        bits = np.broadcast_to(np.asarray(ctx.bits_per_rb, dtype=float), (ctx.n_ues, n_b))[u]
        m = np.zeros((n_b, v.u_max + 1), dtype=bool)
        m[:, : v.u_max] = (ok_u[:, None] & (bits > 0)).T
        m[:, v.u_max] = True
        return m

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        n_b = ctx.info.n_rb
        a = np.asarray(action, dtype=np.int64).reshape(n_b)
        a = np.clip(a, 0, v.u_max)
        m = self.mask(ctx, view=v)
        allowed = m[np.arange(n_b), a]
        empty = a == v.u_max
        invalid = ~allowed  # "empty" is always allowed / PT: "vazio" é sempre permitido
        bad = -2 if self.params.invalid_policy == "fallback" else -1
        owner = np.where(empty, -1, np.where(allowed, v.ues[np.minimum(a, v.u_max - 1)], bad))
        ues = self._ues(ctx, v)
        return Decision(view=v, ues=ues, owner=owner, metric=pf_rows(ctx, ues), invalid=int(invalid.sum()))

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        row = np.asarray(alloc.rb_owner)[view.cell]
        slot = np.full(ctx.n_ues + 1, view.u_max, dtype=np.int64)
        slot[view.ues[view.valid]] = np.flatnonzero(view.valid)
        return slot[np.where(row >= 0, row, ctx.n_ues)]


def _make_rules(names: list[Any], info: SystemInfo, layout: Any) -> tuple[list[str], list[Any]]:
    labels, comps = [], []
    for spec in names:
        if isinstance(spec, str):
            name, params = spec, {}
        else:
            name, params = spec["name"], dict(spec.get("params") or {})
        c = registry.create("scheduler", name, params)
        if layout is not None:
            c.bind(layout)
        c.reset(info)
        labels.append(name)
        comps.append(c)
    return labels, comps


@register(
    "action",
    "rule_choice",
    summary="Discrete choice of a classic scheduling rule per slot/period (DQN/PPO).",
    description=(
        "Discrete(K) over `rules` (scheduler names or {name, params}); the chosen rule's allocation is used for "
        "the agent cell. Each rule keeps its own state (e.g. round-robin ages advance only when it allocates)."
    ),
    references=[
        "docs/specs/rl.md §4 (rule_choice), test A5",
        "I.-S. Comşa et al., 'Towards 5G: a reinforcement learning-based scheduling solution for data traffic "
        "management', IEEE TNSM 15(4):1661–1675, 2018, doi:10.1109/TNSM.2018.2863563",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"rules": ["proportional_fair", "max_ci"]}],
    summary_pt="Escolha discreta de uma regra clássica de escalonamento por slot/período (DQN/PPO).",
)
class RuleChoiceAction(ActionBase):
    class Params(ActionBase.Params):
        rules: list[Any] = Field(
            ["round_robin", "proportional_fair", "max_ci", "mlwdf", "exp_rule", "log_rule"],
            description="Scheduler names (or {name, params}) to choose from.",
            json_schema_extra={
                "description_pt": "Nomes dos escalonadores (ou {name, params}) entre os quais escolher."
            },
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.labels, self.rules = _make_rules(list(self.params.rules), info, self.layout)

    def observe(self, report: SlotReport) -> None:
        for r in self.rules:
            r.observe(report)

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Discrete(len(self.params.rules))

    def neutral(self) -> Any:
        return int(self.labels.index("proportional_fair")) if "proportional_fair" in self.labels else 0

    def mask(self, ctx: SlotContext, *, view: CellView | None = None) -> np.ndarray:
        return np.ones(len(self.params.rules), dtype=bool)

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        k = int(np.clip(int(np.asarray(action).reshape(-1)[0]), 0, len(self.rules) - 1))
        return Decision(view=v, ues=self._ues(ctx, v), rule=self.rules[k])

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        return self.labels.index(scheduler) if scheduler in self.labels else self.neutral()


@register(
    "action",
    "metric_weights",
    summary="Weights w of a log-linear metric log M = Σ w_k log f_k (w = (1,−1,0,…) ⇒ PF decisions).",
    description=(
        f"Box(-1, 1, (F,)) with F = {len(WEIGHT_FEATURES)} features {WEIGHT_FEATURES} of the `weighted` "
        "scheduler (rate, R̄+ε, HOL+w0, queue+q0, 1/PDB, priority, −ln PER); the action a is mapped to the "
        "weights w = c + h·a with c = (low+high)/2, h = (high−low)/2 (normalized=False: Box(low, high) and "
        "w = a, the legacy space). Interpretable and transferable between scenarios. per_ue=True gives one "
        "weight vector per UE slot (U_max, F)."
    ),
    references=["docs/specs/rl.md §4.2, test A4"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"per_ue": True}],
    summary_pt="Pesos w de uma métrica log-linear log M = Σ w_k log f_k (w = (1,−1,0,…) ⇒ decisões PF).",
)
class MetricWeightsAction(ActionBase):
    class Params(ActionBase.Params):
        low: float = Field(
            -2.0, description="Lower weight bound.", json_schema_extra={"description_pt": "Limite inferior dos pesos."}
        )
        high: float = Field(
            2.0, description="Upper weight bound.", json_schema_extra={"description_pt": "Limite superior dos pesos."}
        )
        per_ue: bool = Field(
            False,
            description="One weight vector per UE slot.",
            json_schema_extra={"description_pt": "Um vetor de pesos por slot de UE."},
        )
        normalized: bool = Field(
            True,
            description="Symmetric Box(-1, 1) remapped to [low, high] (False: Box(low, high), w = a).",
            json_schema_extra={
                "description_pt": "Box(-1, 1) simétrico remapeado para [low, high] (False: Box(low, high), w = a)."
            },
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._w = WeightedRuleScheduler()
        self._w.reset(info)

    def shape(self) -> tuple[int, ...]:
        f = len(WEIGHT_FEATURES)
        return (self.u_max, f) if self.params.per_ue else (f,)

    def _affine(self) -> tuple[float, float]:
        """``(c, h)`` of w = c + h·a (``(0, 1)`` when not normalized).

        PT-BR: ``(c, h)`` de w = c + h·a (``(0, 1)`` quando não normalizado).
        """
        p = self.params
        if not p.normalized:
            return 0.0, 1.0
        return 0.5 * (p.low + p.high), 0.5 * (p.high - p.low)

    def space(self, info: SystemInfo) -> Any:
        p = self.params
        lo, hi = (-1.0, 1.0) if p.normalized else (p.low, p.high)
        return gym_spaces().Box(lo, hi, self.shape(), dtype=np.float32)

    def weights(self, action: Any) -> np.ndarray:
        """Weights w (float64, clipped to [low, high]) of an action.

        PT-BR: Pesos w (float64, limitados a [low, high]) de uma ação.
        """
        p = self.params
        c, h = self._affine()
        a = np.nan_to_num(np.asarray(action, dtype=float))
        if p.normalized:
            a = np.clip(a, -1.0, 1.0)
        return np.clip(c + h * a, p.low, p.high).reshape(self.shape())

    def neutral(self) -> Any:
        w = np.zeros(len(WEIGHT_FEATURES), dtype=np.float64)
        w[0], w[1] = 1.0, -1.0
        c, h = self._affine()
        return np.broadcast_to((w - c) / h, self.shape()).astype(np.float32)

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        ues = self._ues(ctx, v)
        p = self.params
        w = self.weights(action)
        f = len(WEIGHT_FEATURES)
        wn = np.zeros(f)
        wn[0], wn[1] = 1.0, -1.0  # neutral weights (PF) / PT: pesos neutros (PF)
        wu = np.broadcast_to(wn, (ues.size, f)).copy()
        nv = int(v.valid.sum())
        wu[:nv] = w[v.valid] if p.per_ue else w[None, :]
        feats = self._w.log_features(ctx)
        n_b = ctx.info.n_rb
        out = np.zeros((ues.size, n_b))
        for k, fk in enumerate(feats):
            fk = np.broadcast_to(fk, (ctx.n_ues, n_b))[ues]
            wk = wu[:, k : k + 1]
            if np.any(wk != 0):
                out = out + wk * fk
        return Decision(view=v, ues=ues, metric=np.where(np.isnan(out), -1e100, out))


@register(
    "action",
    "la_offset",
    summary="Per-UE link-adaptation offset in [-1,1]·Δ dB added to the OLLA offset (RL for link adaptation).",
    description=(
        "Box(-1,1,(U_max,)); offset_db = a·max_offset_db is added to the link-adaptation offset (OLLA Δ, "
        "`offset_db` of the LA component) only while the MCS of the cell's new transmissions is selected; RBs "
        "are assigned by PF. a = 0 ⇒ PF with the configured LA (bit-exact)."
    ),
    references=["docs/specs/rl.md §4 (la_offset)", "docs/specs/csi_harq_la.md (OLLA)"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"max_offset_db": 6.0}],
    summary_pt=(
        "Offset de adaptação de enlace por UE em [-1,1]·Δ dB somado ao offset do OLLA (RL para adaptação de enlace)."
    ),
)
class LaOffsetAction(ActionBase):
    class Params(ActionBase.Params):
        max_offset_db: float = Field(
            3.0,
            gt=0,
            description="Δ: offset for a = ±1.",
            json_schema_extra={"description_pt": "Δ: offset para a = ±1.", "unit": "dB"},
        )

    params: Params

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Box(-1.0, 1.0, (self.u_max,), dtype=np.float32)

    def neutral(self) -> Any:
        return np.zeros(self.u_max, dtype=np.float32)

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        ues = self._ues(ctx, v)
        nv = int(v.valid.sum())
        a = np.clip(np.nan_to_num(np.asarray(action, dtype=float)).reshape(self.u_max), -1.0, 1.0)
        off = np.zeros(ues.size)
        off[:nv] = a[v.valid] * self.params.max_offset_db
        return Decision(view=v, ues=ues, metric=pf_rows(ctx, ues), la_offset_db=off)


@register(
    "action",
    "hierarchical",
    summary="Dict(high = rule index every n_high slots, low = per-UE scores modulating that rule's metric).",
    description=(
        "high ∈ Discrete(K) over metric rules (taken into account at the slots where the per-cell slot counter "
        "is a multiple of n_high, held otherwise); low ∈ Box(-1,1,(U_max,)) multiplies the rule metric by "
        "exp(κ·a·sign(M)) (monotone: a larger score always raises the priority). low = 0 ⇒ the chosen rule."
    ),
    references=[
        "docs/specs/rl.md §4 (hierarchical)",
        "R. S. Sutton, D. Precup, S. Singh, 'Between MDPs and semi-MDPs: a framework for temporal abstraction in "
        "reinforcement learning', Artificial Intelligence 112, 1999",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"n_high": 1}],
    summary_pt=(
        "Dict(high = índice da regra a cada n_high slots, low = escores por UE que modulam a métrica dessa regra)."
    ),
)
class HierarchicalAction(ActionBase):
    class Params(ActionBase.Params):
        rules: list[Any] = Field(
            ["proportional_fair", "max_ci", "mlwdf", "exp_rule"],
            description="Metric rules of the high level.",
            json_schema_extra={"description_pt": "Regras de métrica do nível superior."},
        )
        n_high: int = Field(
            10,
            ge=1,
            description="Slots between high-level decisions.",
            json_schema_extra={"description_pt": "Slots entre decisões do nível superior."},
        )
        kappa: float = Field(
            3.0,
            ge=0,
            description="Gain κ of the low-level modulation.",
            json_schema_extra={"description_pt": "Ganho κ da modulação do nível inferior."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.labels, self.rules = _make_rules(list(self.params.rules), info, self.layout)
        self._state: dict[int, list[int]] = {}  # cell -> [slot counter, current rule]
        # PT: célula -> [contador de slots, regra atual]

    def observe(self, report: SlotReport) -> None:
        for r in self.rules:
            r.observe(report)

    def space(self, info: SystemInfo) -> Any:
        sp = gym_spaces()
        return sp.Dict(
            {"high": sp.Discrete(len(self.params.rules)), "low": sp.Box(-1.0, 1.0, (self.u_max,), dtype=np.float32)}
        )

    def neutral(self) -> Any:
        return {"high": 0, "low": np.zeros(self.u_max, dtype=np.float32)}

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        ues = self._ues(ctx, v)
        st = self._state.setdefault(v.cell, [0, 0])
        if st[0] % self.params.n_high == 0:
            st[1] = int(np.clip(int(np.asarray(action["high"]).reshape(-1)[0]), 0, len(self.rules) - 1))
        st[0] += 1
        rule = self.rules[st[1]]
        n_b = ctx.info.n_rb
        m = np.array(np.broadcast_to(np.asarray(rule.metric(ctx), dtype=float), (ctx.n_ues, n_b))[ues])
        nv = int(v.valid.sum())
        a = np.clip(np.nan_to_num(np.asarray(action["low"], dtype=float)).reshape(self.u_max), -1.0, 1.0)[v.valid]
        if nv:
            mv = m[:nv]
            m[:nv] = mv * np.exp(self.params.kappa * a[:, None] * np.where(mv >= 0, 1.0, -1.0))
        return Decision(view=v, ues=ues, metric=m)
