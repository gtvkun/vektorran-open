"""RL building blocks of RAN slicing (``docs/specs/slicing.md`` §6).

* ``action/slice_shares`` — ``Box(-1, 1, (S,))`` per agent cell: the PRB shares of the slices of the cell,
  ``π = softmax(κ·a)`` (``mapping: softmax``, default) or ``π ∝ a + 1`` (``mapping: linear``); ``a = 0`` gives
  equal shares. They command the ``slice_allocator/external`` of the scenario (needs
  ``slicing.allocator: external``) and the cell is allocated by ``scheduler/sliced`` (intra-slice schedulers,
  retransmissions, sharing of unused PRBs) — continuous and low-dimensional, suited to DDPG/TD3/SAC.
* ``observation/slice_features`` — ``Box(0, 1, (S, 8))`` per agent cell (columns :data:`SLICE_FEATURES`).
* ``reward/slice_sla`` — weighted fraction of the active slices of the cell that met their SLA in the slot
  (∈ [0, 1]; ``mode: violation`` gives ``−`` the weighted violated fraction instead).

Without an attached simulator (contract tests) the components use a stand-in sliced scheduler of ``n_slices``
slices (UE ``u`` in slice ``u mod S``).

PT-BR: Blocos de RL do fatiamento da RAN (``docs/specs/slicing.md`` §6).

* ``action/slice_shares`` — ``Box(-1, 1, (S,))`` por célula agente: as frações de PRBs das fatias da célula,
  ``π = softmax(κ·a)`` (``mapping: softmax``, padrão) ou ``π ∝ a + 1`` (``mapping: linear``); ``a = 0`` dá frações
  iguais. Elas comandam o ``slice_allocator/external`` do cenário (exige ``slicing.allocator: external``) e a célula
  é alocada pelo ``scheduler/sliced`` (escalonadores intra-fatia, retransmissões, compartilhamento dos PRBs não
  usados) — contínua e de baixa dimensão, adequada a DDPG/TD3/SAC.
* ``observation/slice_features`` — ``Box(0, 1, (S, 8))`` por célula agente (colunas :data:`SLICE_FEATURES`).
* ``reward/slice_sla`` — fração ponderada das fatias ativas da célula que cumpriram o seu SLA no slot (∈ [0, 1];
  ``mode: violation`` dá ``−`` a fração ponderada violada).

Sem um simulador anexado (testes de contrato) os componentes usam um escalonador fatiado substituto de ``n_slices``
fatias (UE ``u`` na fatia ``u mod S``).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator

from vektorran.core.interfaces import Allocation, SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.rl.actions import ActionBase
from vektorran.rl.base import RlComponent, gym_spaces
from vektorran.rl.materialize import Decision
from vektorran.rl.rewards import RewardTerm, StepData
from vektorran.rl.view import CellView, bits_max_rb
from vektorran.slicing.scheduler import SlicedScheduler, sliced_of

__all__ = ["SLICE_FEATURES", "SliceFeatures", "SliceSharesAction", "SliceSlaReward"]

#: Columns of ``observation/slice_features`` (one row per slice).
#: PT-BR: Colunas de ``observation/slice_features`` (uma linha por fatia).
SLICE_FEATURES: tuple[str, ...] = (
    "active_frac",
    "buffer",
    "rate",
    "hol_over_budget",
    "prb_share",
    "quota_share",
    "sla_ok",
    "tput_ratio",
)

_LOG_BUF = np.log1p(1e8)  # 100 Mbit / PT: 100 Mbit
_HOL_REF_S = 0.1  # HOL normalization of slices without a delay budget / PT: normalização sem orçamento de atraso
_REFS = ["docs/specs/slicing.md §6", "3GPP TS 28.541 V17, RRMPolicyRatio (section to be confirmed)"]


def _clip01(x: Any) -> np.ndarray:
    """Clip to [0, 1] (nan → 0, +inf → 1).

    PT-BR: Limita a [0, 1] (nan → 0, +inf → 1).
    """
    return np.clip(np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


class _SliceRl(RlComponent):
    """Access to the sliced scheduler of the simulator (or a stand-in without one).

    PT-BR: Acesso ao escalonador fatiado do simulador (ou um substituto sem simulador).
    """

    class Params(RlComponent.Params):
        n_slices: int = Field(
            2,
            ge=1,
            le=16,
            description="Slices of the stand-in scheduler (no simulator attached).",
            json_schema_extra={"description_pt": "Fatias do escalonador substituto (sem simulador acoplado)."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        """Reset with a stand-in sliced scheduler (replaced by the simulator's in ``attach``).

        PT-BR: Reinicia com um escalonador fatiado substituto (trocado pelo do simulador em ``attach``).
        """
        super().reset(info)
        n_s = self.params.n_slices
        slices = [{"name": f"s{k}", "ues": list(range(k, info.n_ues, n_s)) or None} for k in range(n_s)]
        self.slicer: SlicedScheduler = SlicedScheduler(slices=slices, allocator={"name": "external"})
        layout = getattr(self, "layout", None)
        if layout is not None:
            self.slicer.bind(layout)
        self.slicer.reset(info)
        self._attached = False

    def attach(self, sim: Any) -> None:
        """Use the sliced scheduler of ``sim`` (``ValueError`` without slicing).

        PT-BR: Usa o escalonador fatiado de ``sim`` (``ValueError`` sem fatiamento).
        """
        super().attach(sim)
        s = sliced_of(sim)
        if s is None:
            raise ValueError(f"{self.ref()} needs a scenario with a slicing: section")
        self.slicer = s
        self._attached = True

    @property
    def n_slices(self) -> int:
        """Number of slices.

        PT-BR: Número de fatias.
        """
        return self.slicer.n_slices


@register(
    "action",
    "slice_shares",
    summary="Continuous PRB shares per slice of the agent cell (softmax(κa) or ∝ a+1); a = 0 ⇒ equal shares.",
    description=(
        "Box(-1,1,(S,)). Commands slice_allocator/external (scenario slicing.allocator: external) for the "
        "agent cell; the cell is then allocated by scheduler/sliced, so retransmissions, intra-slice "
        "scheduling and the sharing of unused PRBs (share_unused) follow the normal pipeline."
    ),
    references=[
        *_REFS,
        "T. P. Lillicrap et al., 'Continuous control with deep reinforcement learning' (DDPG), ICLR 2016",
    ],
    status="experimental",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"mapping": "linear"}, {"n_slices": 3, "kappa": 1.0}],
    summary_pt=(
        "Frações contínuas de PRB por fatia da célula do agente (softmax(κa) ou ∝ a+1); a = 0 ⇒ frações iguais."
    ),
)
class SliceSharesAction(ActionBase, _SliceRl):
    """Slice shares of the agent cell (module docstring).

    PT-BR: Frações das fatias da célula agente (docstring do módulo).
    """

    class Params(_SliceRl.Params):
        mapping: Literal["softmax", "linear"] = Field(
            "softmax", description="Action → shares map.", json_schema_extra={"description_pt": "Mapa ação → frações."}
        )
        kappa: float = Field(
            2.0,
            gt=0,
            description=(
                "Gain κ of softmax(κ·a); with a ∈ [−1, 1] a share is at least 1 / (1 + (S − 1)·e^{2κ}) "
                "(S = 2, κ = 2: 1.8 %) and at most 1 / (1 + (S − 1)·e^{−2κ})."
            ),
            json_schema_extra={
                "description_pt": (
                    "Ganho κ de softmax(κ·a); com a ∈ [−1, 1], uma fração é no mínimo 1 / "
                    "(1 + (S − 1)·e^{2κ}) (S = 2, κ = 2: 1.8 %) e no máximo 1 / (1 + (S − "
                    "1)·e^{−2κ})."
                )
            },
        )

    params: Params

    #: The RL core accepts this action on slicing scenarios (it commands the slice budgets).
    # PT: O núcleo de RL aceita esta ação em cenários fatiados (ela comanda os orçamentos das fatias).
    slice_aware = True

    def reset(self, info: SystemInfo) -> None:
        """Reset with a stand-in sliced scheduler (replaced by the simulator's in ``attach``).

        PT-BR: Reinicia com um escalonador fatiado substituto (trocado pelo do simulador em ``attach``).
        """
        super().reset(info)
        self._rule = _CellsRule(self)

    def attach(self, sim: Any) -> None:
        """Use the sliced scheduler of ``sim`` (``ValueError`` without slicing).

        PT-BR: Usa o escalonador fatiado de ``sim`` (``ValueError`` sem fatiamento).
        """
        super().attach(sim)
        if not hasattr(self.slicer.allocator, "set_shares"):
            raise ValueError("action slice_shares needs slicing.allocator: external (agent-controlled shares)")

    def space(self, info: SystemInfo) -> Any:
        """Gymnasium space of one agent cell.

        PT-BR: Espaço Gymnasium de uma célula agente.
        """
        return gym_spaces().Box(-1.0, 1.0, (self.n_slices,), dtype=np.float32)

    def neutral(self) -> Any:
        """The equal-shares action (zeros).

        PT-BR: A ação de frações iguais (zeros).
        """
        return np.zeros(self.n_slices, dtype=np.float32)

    def shares(self, action: Any) -> np.ndarray:
        """Shares [S] (sum 1) of an action.

        PT-BR: Frações [S] (soma 1) de uma ação.
        """
        a = np.clip(np.nan_to_num(np.asarray(action, dtype=float).reshape(-1), nan=0.0), -1.0, 1.0)
        if a.size != self.n_slices:
            raise ValueError(f"slice_shares: expected {self.n_slices} values, got {a.size}")
        if self.params.mapping == "linear":
            w = a + 1.0
            return w / w.sum() if w.sum() > 0 else np.full(a.size, 1.0 / a.size)
        z = np.exp(self.params.kappa * (a - a.max()))
        return z / z.sum()

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        """Action whose shares match the PRBs held by each slice in ``alloc`` (cell of ``view``).

        PT-BR: Ação cujas frações correspondem aos PRBs de cada fatia em ``alloc`` (célula de ``view``).
        """
        sl = self.slicer.slice_of(ctx)
        own = np.asarray(alloc.rb_owner)[view.cell]
        cnt = np.bincount(sl[own[own >= 0]], minlength=self.n_slices).astype(float)
        if cnt.sum() <= 0:
            return self.neutral()
        sh = cnt / cnt.sum()
        if self.params.mapping == "linear":
            a = 2.0 * sh / float(np.max(sh)) - 1.0
        else:
            ls = np.log(sh + 1e-3)
            a = (ls - ls.mean()) / self.params.kappa
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        """Command the shares of the cell and return a rule decision (the sliced scheduler allocates the cell).

        PT-BR: Comanda as frações da célula e retorna uma decisão por regra (o escalonador fatiado aloca a célula).
        """
        v = self.view_of(ctx, view)
        self.slicer.allocator.set_shares(v.cell, self.shares(action))
        self._rule.add(int(ctx.slot), v.cell)
        ues = np.flatnonzero(np.asarray(ctx.serving_cell) == v.cell).astype(np.int64)
        return Decision(view=v, ues=ues, rule=self._rule)


class _CellsRule:
    """Rule of the ``slice_shares`` decisions: the sliced scheduler on the agent cells of the slot.

    PT-BR: Regra das decisões ``slice_shares``: o escalonador fatiado nas células agente do slot.
    """

    def __init__(self, action: SliceSharesAction):
        """Rule bound to ``action``.

        PT-BR: Regra ligada à ``action``.
        """
        self.action = action
        self.slot = -1
        self.cells: list[int] = []

    def add(self, slot: int, cell: int) -> None:
        """Register ``cell`` as an agent cell of ``slot``.

        PT-BR: Registra ``cell`` como célula agente do ``slot``.
        """
        if slot != self.slot:
            self.slot, self.cells = slot, []
        if cell not in self.cells:
            self.cells.append(cell)

    def allocate(self, ctx: SlotContext) -> Allocation:
        """Rows of the agent cells of the slot in the sliced scheduler's allocation.

        PT-BR: Linhas das células agente do slot na alocação do escalonador fatiado.
        """
        cells = self.cells if self.slot == int(ctx.slot) and self.cells else list(range(ctx.info.n_cells))
        return self.action.slicer.allocate(ctx, cells=np.asarray(cells, dtype=np.int64))


@register(
    "observation",
    "slice_features",
    summary="Per-slice state of the agent cell: load, buffer, rate, HOL/budget, PRB and quota share, SLA, tput.",
    description=(
        "Box(0,1,(S,8)), columns " + ", ".join(SLICE_FEATURES) + ": active UEs / UEs of the cell, "
        "log1p(queued bits)/log1p(1e8), mean bits per PRB / max, max HOL / delay budget (100 ms without "
        "budget), PRBs held in the last slot / n_rb, current quota / n_rb, 1 − SLA violated in the last slot, "
        "EWMA served rate / throughput target (1 without target)."
    ),
    references=_REFS,
    status="experimental",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"n_slices": 3}],
    summary_pt=(
        "Estado por fatia da célula do agente: carga, buffer, taxa, "
        "HOL/orçamento, frações de PRB e de cota, SLA, vazão."
    ),
)
class SliceFeatures(_SliceRl):
    """Per-slice features (module docstring).

    PT-BR: Atributos por fatia (docstring do módulo).
    """

    def space(self, info: SystemInfo) -> Any:
        """Gymnasium space of one agent cell.

        PT-BR: Espaço Gymnasium de uma célula agente.
        """
        return gym_spaces().Box(0.0, 1.0, (self.n_slices, len(SLICE_FEATURES)), dtype=np.float32)

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        """Per-slice features ``[S, 8]`` of the agent cell.

        PT-BR: Atributos por fatia ``[S, 8]`` da célula agente.
        """
        c = self.view_of(ctx, view).cell
        sc = self.slicer
        st = sc.state(ctx)
        t = sc.table
        n_b = ctx.info.n_rb
        n_cell = max(int(st.n_ues[c].sum()), 1)
        budget_s = np.where(np.isfinite(t.delay_budget_s), t.delay_budget_s, _HOL_REF_S)
        target = t.thpt_ue_bps * st.n_active[c] + t.thpt_slice_bps * (st.n_active[c] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tput_ratio = np.where(target > 0, st.served_ewma_bps[c] / target, 1.0)
        last = sc.last_stats
        prb = last.prb[c] / n_b if last is not None else np.zeros(sc.n_slices)
        ok = 1.0 - last.violated[c] if last is not None else np.ones(sc.n_slices)
        quota = sc.budget.quota[c] / n_b if sc.budget is not None else np.zeros(sc.n_slices)
        x = np.stack(
            [
                st.n_active[c] / n_cell,
                np.log1p(np.minimum(st.demand_bits[c], 1e30)) / _LOG_BUF,
                st.bits_per_prb[c] / bits_max_rb(ctx.info),
                st.hol_max_s[c] / budget_s,
                prb,
                quota,
                ok,
                tput_ratio,
            ],
            axis=1,
        )
        return _clip01(x).astype(np.float32)


@register(
    "reward",
    "slice_sla",
    summary="Weighted fraction of the active slices of the cell that met their SLA in the slot (∈[0,1]).",
    description=(
        "Σ_s w_s·1[active_s ∧ ¬violated_s] / Σ_s w_s·1[active_s] from report.extra['slicing'] (1 when no slice "
        "is active, 0 without slicing data). mode: violation gives −Σ_s w_s·1[violated_s] / Σ_s w_s·1[active_s]. "
        "The delay check uses the HOL delay seen at scheduling time, so a violation is reported in the slot "
        "where the late packet was waiting, before it is served."
    ),
    references=_REFS,
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"mode": "violation"}],
    summary_pt="Fração ponderada das fatias ativas da célula que cumpriram seu SLA no slot (∈[0,1]).",
)
class SliceSlaReward(RewardTerm):
    """SLA satisfaction of the cell (module docstring).

    PT-BR: Satisfação de SLA da célula (docstring do módulo).
    """

    class Params(RewardTerm.Params):
        mode: Literal["satisfaction", "violation"] = Field(
            "satisfaction", description="Reward form.", json_schema_extra={"description_pt": "Forma da recompensa."}
        )
        weights: list[float] | None = Field(
            None,
            description="Weights [S] ≥ 0 (None = SliceConfig.weight).",
            json_schema_extra={"description_pt": "Pesos [S] ≥ 0 (None = SliceConfig.weight)."},
        )

        @field_validator("weights")
        @classmethod
        def _nonneg(cls, v: list[float] | None) -> list[float] | None:
            """Weights finite and >= 0.

            PT-BR: Pesos finitos e >= 0.
            """
            if v is not None and any(not np.isfinite(x) or x < 0 for x in v):
                raise ValueError("slice_sla weights must be finite and >= 0")
            return v

    params: Params

    def reward(
        self,
        report: SlotReport,
        prev: SlotReport | None,
        ctx: SlotContext | None,
        *,
        view: CellView | None = None,
        data: StepData | None = None,
    ) -> float:
        """SLA reward of the cell (see the card).

        PT-BR: Recompensa de SLA da célula (ver a ficha).
        """
        st = report.extra.get("slicing")
        if st is None:
            return 0.0
        c = self._cell(view)
        act = np.asarray(st.active[c], dtype=bool)
        viol = np.asarray(st.violated[c], dtype=bool) & act
        sim = getattr(self, "sim", None)
        sc = sliced_of(sim) if sim is not None else None
        if self.params.weights is not None:
            w = np.asarray(self.params.weights, dtype=float)
        elif sc is not None:
            w = sc.table.weight
        else:
            w = np.ones(act.size)
        if w.size != act.size:
            raise ValueError(f"slice_sla: {w.size} weights for {act.size} slices")
        den = float((w * act).sum())
        if den <= 0:
            return 1.0 if self.params.mode == "satisfaction" else 0.0
        if self.params.mode == "violation":
            return -float((w * viol).sum()) / den
        return float((w * (act & ~viol)).sum()) / den
