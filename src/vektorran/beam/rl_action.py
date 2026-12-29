"""RL action ``beam_select``: a scheduling action plus the analog beams of the agent cell
(``docs/specs/beam_management.md`` §8).

``Dict({"sched": <inner action space>, "beam": MultiDiscrete([n_beams + 1]·K)})``. The ``sched`` part goes unchanged
to the inner action mode (``scores`` by default, any ``action`` component). The ``beam`` part gives, per RF chain,
a beam index of the codebook or ``n_beams`` = "let the fallback policy decide"; it commands the agent cell through
the ``beam_scheduler/external`` policy of the scenario and takes effect at the next slot (the beams of a slot are
chosen before its scheduling, ``beam_management.md`` §7). ``neutral()`` is the inner neutral action with every chain
left to the fallback (round robin). Without an attached simulator (contract tests) the beam part is sized by
``n_beams`` × ``n_rf``.

With ``beam_space: box`` the beam part is a continuous ``Box(-1, 1, (K, n_beams + 1))`` of per-beam scores (column
``n_beams`` = fallback) for DDPG/TD3/SAC: chain ``k`` takes the best-scored beam not taken by an earlier chain
(argmax). Discrete actions are rounded to the nearest integer; values outside ``[0, n_beams]`` raise
``ValueError``; a chain repeating an earlier chain's beam is left to the fallback. ``from_allocation`` fills the
beam part with the beams the cell actually pointed in the slot (imitation of the beam scheduler).

PT-BR: Ação de RL ``beam_select``: uma ação de escalonamento mais os feixes analógicos da célula agente
(``docs/specs/beam_management.md`` §8).

``Dict({"sched": <espaço da ação interna>, "beam": MultiDiscrete([n_beams + 1]·K)})``. A parte ``sched`` vai
inalterada ao modo de ação interno (``scores`` por padrão, qualquer componente ``action``). A parte ``beam`` dá, por
cadeia de RF, um índice de feixe do codebook ou ``n_beams`` = "a política de reserva decide"; ela comanda a célula
agente pela política ``beam_scheduler/external`` do cenário e vale a partir do próximo slot (os feixes de um slot são
escolhidos antes do seu escalonamento, ``beam_management.md`` §7). ``neutral()`` é a ação neutra interna com toda
cadeia deixada à reserva (round robin). Sem um simulador anexado (testes de contrato) a parte de feixe é
dimensionada por ``n_beams`` × ``n_rf``.

Com ``beam_space: box`` a parte de feixe é um ``Box(-1, 1, (K, n_beams + 1))`` contínuo de pontuações por feixe (coluna
``n_beams`` = reserva) para DDPG/TD3/SAC: a cadeia ``k`` escolhe o feixe de maior pontuação não escolhido por uma cadeia
anterior (argmax). Ações discretas são arredondadas para o inteiro mais próximo; valores fora de ``[0, n_beams]``
levantam ``ValueError``; uma cadeia que repete o feixe de uma cadeia anterior é deixada à reserva. ``from_allocation``
preenche a parte de feixe com os feixes que a célula de fato apontou no slot (imitação do escalonador de feixes).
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
    "beam_select",
    summary="Dict(sched = inner scheduling action, beam = codebook beam per RF chain of the cell, or 'fallback').",
    summary_pt=(
        "Dict(sched = ação de escalonamento interna, beam = feixe do codebook por cadeia "
        "de RF da célula, ou 'fallback')."
    ),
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
    examples=[{"inner": {"name": "rb_discrete"}}, {"n_rf": 2}, {"beam_space": "box", "n_rf": 2}],
)
class BeamSelectAction(ActionBase):
    """Scheduling action + analog beams of the agent cell (module docstring).

    PT-BR: Ação de escalonamento + feixes analógicos da célula agente (docstring do módulo).
    """

    class Params(ActionBase.Params):
        inner: Any = Field(
            "scores",
            description="Inner scheduling action (name or {name, params}).",
            json_schema_extra={"description_pt": "Ação de escalonamento interna (nome ou {name, params})."},
        )
        n_beams: int = Field(
            32,
            ge=1,
            description="Beams of the codebook when no simulator is attached.",
            json_schema_extra={"description_pt": "Feixes do codebook quando nenhum simulador está acoplado."},
        )
        n_rf: int = Field(
            1,
            ge=1,
            description="RF chains when no simulator is attached.",
            json_schema_extra={"description_pt": "Cadeias de RF quando nenhum simulador está acoplado."},
        )
        beam_space: Literal["discrete", "box"] = Field(
            "discrete",
            description="Beam part: MultiDiscrete beam per chain, or Box per-beam scores per chain (argmax).",
            json_schema_extra={
                "description_pt": (
                    "Parte de feixe: MultiDiscrete com um feixe por cadeia, ou Box com escores por "
                    "feixe por cadeia (argmax)."
                )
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
        if self.params.beam_space == "box":
            return gym_spaces().Box(-1.0, 1.0, (n_rf, n_b + 1), dtype=np.float32)
        return gym_spaces().MultiDiscrete(np.full(n_rf, n_b + 1, dtype=np.int64))

    def _encode(self, beams: np.ndarray) -> Any:
        """Beam part of an action for ``beams`` [K] (``-1`` / ``≥ n_beams`` = fallback).

        PT-BR: Parte de feixe de uma ação para ``beams`` [K] (``-1`` / ``≥ n_beams`` = reserva).
        """
        n_b, n_rf = self._sizes()
        b = np.asarray(beams, dtype=np.int64).reshape(-1)[:n_rf]
        idx = np.full(n_rf, n_b, dtype=np.int64)
        idx[: b.size] = np.where((b >= 0) & (b < n_b), b, n_b)
        if self.params.beam_space == "box":
            x = np.full((n_rf, n_b + 1), -1.0, dtype=np.float32)
            x[np.arange(n_rf), idx] = 1.0
            return x
        return idx

    def _decode(self, action: Any) -> np.ndarray:
        """[K] beam per chain of the beam part (``n_beams`` = fallback; a repeated beam falls back).

        PT-BR: [K] feixe por cadeia da parte de feixe (``n_beams`` = reserva; um feixe repetido vai à reserva).
        """
        n_b, n_rf = self._sizes()
        if self.params.beam_space == "box":
            x = np.asarray(action, dtype=float).reshape(n_rf, n_b + 1)
            out = np.full(n_rf, n_b, dtype=np.int64)
            taken = np.zeros(n_b + 1, dtype=bool)
            for k in range(n_rf):
                sc = np.where(taken, -np.inf, np.nan_to_num(x[k], nan=-np.inf))
                sc[n_b] = np.nan_to_num(x[k, n_b], nan=-np.inf)  # fallback always allowed / PT: reserva sempre
                b = int(np.argmax(sc))
                out[k] = b
                if b < n_b:
                    taken[b] = True
            return out
        raw = np.asarray(action).reshape(-1)[:n_rf]
        idx = np.rint(raw).astype(np.int64) if raw.dtype.kind == "f" else raw.astype(np.int64)
        if np.any((idx < 0) | (idx > n_b)):
            raise ValueError(f"action beam_select: beam indices must be in [0, {n_b}] ({n_b} = fallback)")
        seen: set[int] = set()
        for k, b in enumerate(idx):
            if b < n_b and int(b) in seen:
                idx[k] = n_b
            seen.add(int(b))
        return idx

    def space(self, info: SystemInfo) -> Any:
        return gym_spaces().Dict({"sched": self.inner.space(info), "beam": self._beam_space()})

    def neutral(self) -> Any:
        return {"sched": self.inner.neutral(), "beam": self._encode(np.full(self._sizes()[1], -1))}

    def mask(self, ctx: SlotContext, *, view: CellView | None = None) -> np.ndarray | None:
        return self.inner.mask(ctx, view=view)

    def from_allocation(self, alloc: Allocation, ctx: SlotContext, view: CellView, scheduler: str = "") -> Any:
        out = self.neutral()
        out["sched"] = self.inner.from_allocation(alloc, ctx, view, scheduler)
        bm = getattr(self.sim, "bm", None) if self._ctl is not None else None
        if bm is not None:  # beams the cell pointed in the slot / PT: feixes que a célula apontou no slot
            out["beam"] = self._encode(bm.active[int(view.cell)])
        return out

    def apply_beams(self, action: Any, cell: int) -> None:
        """Command the beams of ``cell`` from the ``beam`` part of an action (no-op without a simulator). A chain at
        ``n_beams`` is left to the fallback policy; all chains at ``n_beams`` clear the command.

        PT-BR: Comanda os feixes da ``cell`` a partir da parte ``beam`` de uma ação (nada sem simulador). Uma cadeia em
        ``n_beams`` é deixada à política de reserva; todas as cadeias em ``n_beams`` descartam o comando.
        """
        if self._ctl is None:
            return
        n_b = self._sizes()[0]
        idx = self._decode(action)
        if idx.size == 0 or np.all(idx >= n_b):
            self._ctl.clear(int(cell))
            return
        self._ctl.set_beams(int(cell), np.where(idx < n_b, idx, -1))

    def to_scheduler(self, action: Any, ctx: SlotContext, *, view: CellView | None = None) -> Decision:
        v = self.view_of(ctx, view)
        self.apply_beams(action["beam"], v.cell)
        return self.inner.to_scheduler(action["sched"], ctx, view=v)
