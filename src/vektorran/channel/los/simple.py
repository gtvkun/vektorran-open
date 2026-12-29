"""Trivial LOS models (reference/minimal components).

PT-BR: Modelos LOS triviais (componentes de referência/mínimos).
"""

from __future__ import annotations

import numpy as np

from vektorran.core.component import Component
from vektorran.core.registry import register


@register(
    "los",
    "always_los",
    summary="Every link is LOS (probability 1).",
    summary_pt="Todo enlace é LOS (probabilidade 1).",
    status="experimental",
    author="VektorRAN contributors",
)
class AlwaysLos(Component):
    """All links LOS.

    PT-BR: Todos os enlaces em LOS.
    """

    def p_los(self, d2d_m: np.ndarray, h_bs_m: np.ndarray, h_ut_m: np.ndarray, indoor: np.ndarray) -> np.ndarray:
        return np.ones_like(d2d_m, dtype=float)
