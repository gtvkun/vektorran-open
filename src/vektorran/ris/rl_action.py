"""RL action ``ris_phase``: a scheduling action plus the RIS phases of the agent cell (``docs/specs/ris.md`` §6).

``Dict({"sched": <inner action space>, "ris": <RIS part>})``. The ``sched`` part goes unchanged to the inner
action mode (``scores`` by default, any ``action`` component); the ``ris`` part commands the panels whose
controller is the agent cell, through the ``ris_control/external`` policy of the scenario:

* ``mode: phases`` — ``Box(-1, 1, (P_max, N_max))``, ``θ = π·a`` per element (padding ignored);
* ``mode: beam`` — ``MultiDiscrete([n_beams]·P_max)``, a DFT beam index per panel (``ris.control``).

The command takes effect at the next slot (one-slot control latency, ``ris.md`` §4.4). ``neutral()`` is the inner
neutral action with all-zero phases / beam 0. Without an attached simulator (contract tests) the RIS part is
ignored and sized by ``n_panels`` × ``n_elements``.

PT-BR: Ação de RL ``ris_phase``: uma ação de escalonamento mais as fases da RIS da célula agente
(``docs/specs/ris.md`` §6).

``Dict({"sched": <espaço da ação interna>, "ris": <parte RIS>})``. A parte ``sched`` vai inalterada ao modo de ação
interno (``scores`` por padrão, qualquer componente ``action``); a parte ``ris`` comanda os painéis cuja
controladora é a célula agente, pela política ``ris_control/external`` do cenário:

* ``mode: phases`` — ``Box(-1, 1, (P_max, N_max))``, ``θ = π·a`` por elemento (preenchimento ignorado);
* ``mode: beam`` — ``MultiDiscrete([n_beams]·P_max)``, um índice de feixe DFT por painel (``ris.control``).

O comando vale a partir do próximo slot (latência de controle de um slot, ``ris.md`` §4.4). ``neutral()`` é a ação
neutra interna com fases todas zero / feixe 0. Sem um simulador anexado (testes de contrato) a parte RIS é ignorada
e dimensionada por ``n_panels`` × ``n_elements``.
"""

from __future__ import annotations

from typing import Any, Literal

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
    "ris_phase",
    summary="Dict(sched = inner scheduling action, ris = RIS phases θ = π·a or DFT beam per panel of the cell).",
    summary_pt=(
        "Dict(sched = ação de escalonamento interna, ris = fases da RIS θ = π·a ou feixe DFT por painel da célula)."
    ),
    description=(
        "Joint scheduling + RIS control for DRL (needs ris.control: external in the scenario). The RIS part "
        "commands the panels controlled by the agent cell and takes effect at the next slot."
    ),
    references=[
        "docs/specs/ris.md §6",
        "C. Huang, R. Mo, C. Yuen, 'Reconfigurable intelligent surface assisted multiuser MISO systems exploiting "
        "deep reinforcement learning', IEEE J. Sel. Areas Commun. 38(8), 2020",
    ],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    interface_version="1.8",
    examples=[{"mode": "beam"}, {"inner": {"name": "rb_discrete"}}],
)
class RisPhaseAction(ActionBase):
    """Scheduling action + RIS phases (module docstring).

    PT-BR: Ação de escalonamento + fases da RIS (docstring do módulo).
    """

    class Params(ActionBase.Params):
        inner: Any = Field(
            "scores",
            description="Inner scheduling action (name or {name, params}).",
            json_schema_extra={"description_pt": "Ação de escalonamento interna (nome ou {name, params})."},
        )
        mode: Literal["phases", "beam"] = Field(
            "phases",
            description="Continuous phases or a DFT beam per panel.",
            json_schema_extra={"description_pt": "Fases contínuas ou um feixe DFT por painel."},
        )
        n_panels: int = Field(
            1,
            ge=1,
            description="Panels per cell when no simulator is attached.",
            json_schema_extra={"description_pt": "Painéis por célula quando nenhum simulador está acoplado."},
        )
        n_elements: int = Field(
            16,
            ge=1,
            description="Elements per panel when no simulator is attached.",
            json_schema_extra={"description_pt": "Elementos por painel quando nenhum simulador está acoplado."},
        )
        n_beams: int = Field(
            16,
            ge=1,
            description="Beams per panel when no simulator is attached (beam mode).",
            json_schema_extra={
                "description_pt": "Feixes por painel quando nenhum simulador está acoplado (modo beam)."
            },
        )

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
        self._by_cell: dict[int, list[int]] = {}

    def attach(self, sim: Any) -> None:
        super().attach(sim)
        self.inner.attach(sim)
        ris = getattr(sim, "ris", None)
        if ris is None:
            raise ValueError("action ris_phase needs a scenario with a ris: section")
        if not hasattr(ris.control, "set_phases"):
            raise ValueError("action ris_phase needs ris.control: external (agent-controlled phases)")
        self._ctl = ris.control
        self._by_cell = {}
        for p, c in enumerate(ris.controller):
            self._by_cell.setdefault(int(c), []).append(p)

    def observe(self, report: SlotReport) -> None:
        self.inner.observe(report)

    # ------------------------------------------------------------------ sizes / tamanhos
    def _sizes(self) -> tuple[int, int, int]:
        if self._ctl is None:
            return self.params.n_panels, self.params.n_elements, self.params.n_beams
        ris = self.sim.ris
        n_p = max((len(v) for v in self._by_cell.values()), default=1)
        n_e = max(pn.n_elements for pn in ris.panels)
        n_b = max(self._ctl.n_beams(p) for p in range(len(ris.panels)))
        return n_p, n_e, n_b

    def _ris_space(self) -> Any:
        sp = gym_spaces()
        n_p, n_e, n_b = self._sizes()
        if self.params.mode == "beam":
            return sp.MultiDiscrete(np.full(n_p, n_b, dtype=np.int64))
        return sp.Box(-1.0, 1.0, (n_p, n_e), dtype=np.float32)

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Dict({"sched": self.inner.space(info), "ris": self._ris_space()})

    def neutral(self) -> Any:
        n_p, n_e, _ = self._sizes()
        ris = np.zeros(n_p, dtype=np.int64) if self.params.mode == "beam" else np.zeros((n_p, n_e), dtype=np.float32)
        return {"sched": self.inner.neutral(), "ris": ris}

    def mask(self, ctx: SlotContext, *, view: CellView | None = None) -> np.ndarray | None:
        return self.inner.mask(ctx, view=view)

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        out = self.neutral()
        out["sched"] = self.inner.from_allocation(alloc, ctx, view, scheduler)
        return out

    # ------------------------------------------------------------------ action / ação
    def apply_ris(self, action: Any, cell: int) -> None:
        """Command the panels of ``cell`` from the ``ris`` part of an action (no-op without a simulator).

        PT-BR: Comanda os painéis da ``cell`` a partir da parte ``ris`` de uma ação (nada sem simulador).
        """
        if self._ctl is None:
            return
        panels = self._by_cell.get(int(cell), [])
        if self.params.mode == "beam":
            idx = np.asarray(action, dtype=np.int64).reshape(-1)
            for i, p in enumerate(panels):
                self._ctl.set_beam(p, int(np.clip(idx[i], 0, self._ctl.n_beams(p) - 1)))
            return
        a = np.clip(np.nan_to_num(np.asarray(action, dtype=float), nan=0.0), -1.0, 1.0)
        a = a.reshape(len(a), -1) if a.ndim > 1 else a.reshape(1, -1)
        for i, p in enumerate(panels):
            n = self._ctl.n_elements(p)
            self._ctl.set_phases(p, np.pi * a[i, :n])

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        self.apply_ris(action["ris"], v.cell)
        return self.inner.to_scheduler(action["sched"], ctx, view=v)
