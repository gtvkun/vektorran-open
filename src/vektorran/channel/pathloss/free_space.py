"""Free-space pathloss (reference/minimal component).

FSPL(dB) = 32.45 + 20 log10(f / GHz) + 20 log10(d3D / m)
(ITU-R P.525-4, eq. (4) rewritten for f in GHz and d in metres).

PT-BR: Perda de percurso no espaço livre (componente de referência/mínimo).

FSPL(dB) = 32.45 + 20 log10(f / GHz) + 20 log10(d3D / m) (ITU-R P.525-4, eq. (4) reescrita para f em GHz e d
em metros).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register(
    "pathloss",
    "free_space",
    summary="Free-space (Friis) pathloss on the 3D distance; LOS/NLOS ignored.",
    summary_pt=("Perda de percurso em espaço livre (Friis) sobre a distância 3D; LOS/NLOS ignorado."),
    references=["ITU-R P.525-4 (2019), eq. (4)"],
    status="experimental",
    author="VektorRAN contributors",
)
class FreeSpace(Component):
    """Free-space pathloss.

    PT-BR: Perda de percurso no espaço livre.
    """

    class Params(ParamsModel):
        min_distance_m: float = Field(
            1.0,
            gt=0,
            description="Distances are clamped to this value.",
            json_schema_extra={
                "unit": "m",
                "description_pt": "As distâncias são limitadas inferiormente a este valor.",
            },
        )

    params: Params

    def compute(
        self,
        d2d_m: np.ndarray,
        d3d_m: np.ndarray,
        h_bs_m: np.ndarray,
        h_ut_m: np.ndarray,
        fc_ghz: float,
        los: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
        indoor: np.ndarray | None = None,
        d2d_in_m: np.ndarray | None = None,
        o2i_high_loss: np.ndarray | None = None,
        in_car: np.ndarray | None = None,
    ) -> np.ndarray:
        d = np.maximum(np.asarray(d3d_m, dtype=float), self.params.min_distance_m)
        return 32.45 + 20.0 * np.log10(fc_ghz) + 20.0 * np.log10(d)
