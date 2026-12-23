"""RL action ``beam_select``: a scheduling action plus the analog beams of the agent cell
(``docs/specs/beam_management.md`` §8).

``Dict({"sched": <inner action space>, "beam": MultiDiscrete([n_beams + 1]·K)})``. The ``sched`` part goes unchanged
to the inner action mode (``scores`` by default, any ``action`` component). The ``beam`` part gives, per RF chain,
a beam index of the codebook or ``n_beams`` = "let the fallback policy decide"; it commands the agent cell through
the ``beam_scheduler/external`` policy of the scenario and takes effect at the next slot (the beams of a slot are
chosen before its scheduling, ``beam_management.md`` §7). ``neutral()`` is the inner neutral action with every chain
left to the fallback (round robin). Without an attached simulator (contract tests) the beam part is sized by
``n_beams`` × ``n_rf``.

PT-BR: Ação de RL ``beam_select``: uma ação de escalonamento mais os feixes analógicos da célula agente
(``docs/specs/beam_management.md`` §8).

``Dict({"sched": <espaço da ação interna>, "beam": MultiDiscrete([n_beams + 1]·K)})``. A parte ``sched`` vai
inalterada ao modo de ação interno (``scores`` por padrão, qualquer componente ``action``). A parte ``beam`` dá, por
cadeia de RF, um índice de feixe do codebook ou ``n_beams`` = "a política de reserva decide"; ela comanda a célula
agente pela política ``beam_scheduler/external`` do cenário e vale a partir do próximo slot (os feixes de um slot são
escolhidos antes do seu escalonamento, ``beam_management.md`` §7). ``neutral()`` é a ação neutra interna com toda
cadeia deixada à reserva (round robin). Sem um simulador anexado (testes de contrato) a parte de feixe é
dimensionada por ``n_beams`` × ``n_rf``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.interfaces import Allocation, SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.rl.actions import ActionBase
from vektorran.rl.base import gym_spaces
from vektorran.rl.materialize import Decision
from vektorran.rl.view import CellView


@register(
    "action",
    "beam_select",
    summary="Dict(sched = inner scheduling action, beam = codebook beam per RF chain of the cell, or 'fallback').",
    description=(
        "Joint scheduling + analog beam selection for DRL (needs beam_management.scheduler: external). The beam "
        "part commands the agent cell and takes effect at the next slot; index n_beams leaves a chain to the "
        "round-robin fallback."
    ),
    references=[
        "docs/specs/beam_management.md §8",
        "M. Giordani et al., 'A tutorial on beam management for 3GPP NR at mmWave frequencies', IEEE Commun. "
        "Surveys Tuts. 21(1), 2019",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"inner": {"name": "rb_discrete"}}, {"n_rf": 2}],
)
class BeamSelectAction(ActionBase):
    """Scheduling action + analog beams of the agent cell (module docstring).

    PT-BR: Ação de escalonamento + feixes analógicos da célula agente (docstring do módulo).
    """

    class Params(ActionBase.Params):
        inner: Any = Field("scores", description="Inner scheduling action (name or {name, params}).")
        n_beams: int = Field(32, ge=1, description="Beams of the codebook when no simulator is attached.")
        n_rf: int = Field(1, ge=1, description="RF chains when no simulator is attached.")

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        spec = self.params.inner
        name, params = (spec, {}) if isinstance(spec, str) else (spec["name"], dict(spec.get("params") or {}))
        params.setdefault("u_max", self.u_max)
        params.setdefault("cell", self.params.cell)
        self.inner: Any = registry.create("action", name, params)
        layout = getattr(self, "layout", None)
        if layout is not None:
            self.inner.bind(layout)
        self.inner.reset(info)
        self._ctl: Any = None
        self._sizes_sim: tuple[int, int] | None = None

    def attach(self, sim: Any) -> None:
        super().attach(sim)
        self.inner.attach(sim)
        bm = getattr(sim, "bm", None)
        if bm is None:
            raise ValueError("action beam_select needs a scenario with a beam_management: section")
        if not hasattr(bm.scheduler, "set_beams"):
            raise ValueError("action beam_select needs beam_management.scheduler: external (agent-chosen beams)")
        self._ctl = bm.scheduler
        self._sizes_sim = (int(bm.n_beams), int(bm.n_rf))

    def observe(self, report: SlotReport) -> None:
        self.inner.observe(report)

    def _sizes(self) -> tuple[int, int]:
        if self._sizes_sim is not None:
            return self._sizes_sim
        return self.params.n_beams, self.params.n_rf

    def _beam_space(self) -> Any:
        n_b, n_rf = self._sizes()
        return gym_spaces().MultiDiscrete(np.full(n_rf, n_b + 1, dtype=np.int64))

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Dict({"sched": self.inner.space(info), "beam": self._beam_space()})

    def neutral(self) -> Any:
        n_b, n_rf = self._sizes()
        return {"sched": self.inner.neutral(), "beam": np.full(n_rf, n_b, dtype=np.int64)}

    def mask(self, ctx: SlotContext, *, view: CellView | None = None) -> np.ndarray | None:
        return self.inner.mask(ctx, view=view)

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        out = self.neutral()
        out["sched"] = self.inner.from_allocation(alloc, ctx, view, scheduler)
        return out

    def apply_beams(self, action: Any, cell: int) -> None:
        """Command the beams of ``cell`` from the ``beam`` part of an action (no-op without a simulator). A chain at
        ``n_beams`` is left to the fallback policy; all chains at ``n_beams`` clear the command.

        PT-BR: Comanda os feixes da ``cell`` a partir da parte ``beam`` de uma ação (nada sem simulador). Uma cadeia em
        ``n_beams`` é deixada à política de reserva; todas as cadeias em ``n_beams`` descartam o comando.
        """
        if self._ctl is None:
            return
        n_b, n_rf = self._sizes()
        idx = np.asarray(action, dtype=np.int64).reshape(-1)[:n_rf]
        if idx.size == 0 or np.all((idx < 0) | (idx >= n_b)):
            self._ctl.clear(int(cell))
            return
        self._ctl.set_beams(int(cell), np.where((idx >= 0) & (idx < n_b), idx, -1))

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        self.apply_beams(action["beam"], v.cell)
        return self.inner.to_scheduler(action["sched"], ctx, view=v)
