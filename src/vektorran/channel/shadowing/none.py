"""No shadow fading (reference/minimal component).

PT-BR: Sem sombreamento (componente de referência/mínimo).
"""

from __future__ import annotations

import numpy as np

from vektorran.core.component import Component
from vektorran.core.registry import register


@register(
    "shadowing",
    "none",
    summary="No shadow fading (0 dB on every link).",
    summary_pt="Sem sombreamento (0 dB em todo enlace).",
    status="experimental",
    author="VektorRAN contributors",
)
class NoShadowing(Component):
    """Zero shadowing.

    PT-BR: Sombreamento zero.
    """

    def sample(
        self,
        ue_pos_m: np.ndarray,
        los: np.ndarray,
        rng: np.random.Generator,
        *,
        ue_idx: np.ndarray | None = None,
        indoor: np.ndarray | None = None,
        floor: np.ndarray | None = None,
        cell_site: np.ndarray | None = None,
    ) -> np.ndarray:
        return np.zeros(np.shape(los))
