"""No small-scale fading (reference/minimal component).

PT-BR: Sem desvanecimento de pequena escala (componente de referência/mínimo).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import FadingOutput
from vektorran.core.registry import register

_ONE = np.ones((1, 1, 1))


@register(
    "fading",
    "flat",
    summary="No small-scale fading: unit power gain on every link and RB.",
    summary_pt=("Sem desvanecimento de pequena escala: ganho de potência unitário em todo enlace e RB."),
    status="experimental",
    author="VektorRAN contributors",
)
class FlatFading(Component):
    """Unit gain (a (1,1,1) array, broadcastable to [C,U,B]).

    PT-BR: Ganho unitário (um array (1,1,1), difundível para [C,U,B]).
    """

    def channel(self, links: Any, t_s: float, rng: np.random.Generator) -> FadingOutput:
        return FadingOutput(gain=_ONE)
