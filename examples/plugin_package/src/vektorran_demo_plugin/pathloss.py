"""pathloss/close_in — close-in free-space reference distance (CI) model.

PL(f, d) [dB] = FSPL(f, 1 m) + 10 · n · log10(d3D / 1 m),   FSPL(f, 1 m) = 32.45 + 20 log10(f / GHz)

with the pathloss exponent n chosen per LOS state (``n_los``, ``n_nlos``). Shadowing is not
included (it is a separate component kind).

PT-BR: pathloss/close_in — modelo close-in com distância de referência no espaço livre (CI).

Fórmula acima, com o expoente de perda de percurso n escolhido por estado LOS (``n_los``, ``n_nlos``). O
sombreamento não está incluído (é um kind de componente separado).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register(
    "pathloss",
    "close_in",
    summary="Close-in (CI) model: FSPL at 1 m + 10·n·log10(d), n per LOS/NLOS.",
    references=[
        "S. Sun et al., 'Investigation of prediction accuracy, sensitivity, and parameter stability of "
        "large-scale propagation path loss models for 5G wireless communications', IEEE TVT 65(5), 2016",
        "ITU-R P.525-4 (2019), eq. (4) (free-space loss at the 1 m reference distance)",
    ],
    author="vektorran-demo-plugin",
    status="experimental",
    examples=[{}, {"n_los": 2.0, "n_nlos": 3.2}],
)
class CloseIn(Component):
    """Close-in free-space reference distance pathloss (example plugin).

    PT-BR: Perda de percurso close-in com distância de referência no espaço livre (plugin de exemplo).
    """

    class Params(ParamsModel):
        n_los: float = Field(2.0, gt=0, description="Pathloss exponent in LOS.")
        n_nlos: float = Field(3.0, gt=0, description="Pathloss exponent in NLOS.")
        min_distance_m: float = Field(
            1.0, gt=0, description="Distances are clamped to this value.", json_schema_extra={"unit": "m"}
        )

    def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, **kwargs) -> np.ndarray:
        p = self.params
        d = np.maximum(np.asarray(d3d_m, dtype=float), p.min_distance_m)
        n = np.where(np.asarray(los, dtype=bool), p.n_los, p.n_nlos)
        return 32.45 + 20.0 * np.log10(fc_ghz) + 10.0 * n * np.log10(d)
