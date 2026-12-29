"""Common base of the RL building blocks (kinds ``observation``, ``action``, ``reward``).

These components only need NumPy and the core; ``gymnasium`` is imported lazily by
``space()`` so that the catalog lists them (and ``OnnxScheduler`` uses them) without the
``[rl]`` extra.

PT-BR: Base comum dos blocos de RL (kinds ``observation``, ``action``, ``reward``).

Estes componentes precisam apenas de NumPy e do núcleo; o ``gymnasium`` é importado sob demanda por ``space()``, para
que o catálogo os liste (e o ``OnnxScheduler`` os use) sem o extra ``[rl]``.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SlotContext, SystemInfo
from vektorran.rl.view import CellView, auto_u_max, cell_view


def gym_spaces() -> Any:
    """``gymnasium.spaces`` (raises :class:`MissingExtraError` without the ``[rl]`` extra).

    PT-BR: ``gymnasium.spaces`` (levanta :class:`MissingExtraError` sem o extra ``[rl]``).
    """
    try:
        from gymnasium import spaces
    except ImportError as exc:  # pragma: no cover - depends on the environment
        from vektorran.core.registry import MissingExtraError

        raise MissingExtraError("rl", "gymnasium") from exc
    return spaces


class RlComponent(Component):
    """Base: ``u_max`` UE slots per agent cell and a default ``cell`` (used when no
    :class:`CellView` is given, e.g. by contract tests or ``OnnxScheduler``).

    PT-BR: Base: ``u_max`` posições de UE por célula agente e uma ``cell`` padrão (usada quando nenhuma
    :class:`CellView` é
    dada, ex.: pelos testes de contrato ou pelo ``OnnxScheduler``).
    """

    class Params(ParamsModel):
        u_max: int | None = Field(
            None,
            ge=1,
            description="UE slots per agent cell (None = 2·U/C, at least 4).",
            json_schema_extra={"description_pt": "Slots de UE por célula do agente (None = 2·U/C, no mínimo 4)."},
        )
        cell: int = Field(
            0,
            ge=0,
            description="Cell used when no view is given.",
            json_schema_extra={"description_pt": "Célula usada quando nenhuma visão é fornecida."},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.u_max = int(self.params.u_max or auto_u_max(info))
        self.sim: Any = None

    def attach(self, sim: Any) -> None:
        """Optional: access to the simulator (large-scale gains for graph observations).

        PT-BR: Opcional: acesso ao simulador (ganhos de larga escala para observações em grafo).
        """
        self.sim = sim

    def view_of(self, ctx: SlotContext, view: CellView | None) -> CellView:
        if view is not None:
            return view
        return cell_view(ctx.serving_cell, min(self.params.cell, ctx.info.n_cells - 1), self.u_max)
