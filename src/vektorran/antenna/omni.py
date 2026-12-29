"""Omnidirectional BS antenna (reference/minimal component).

PT-BR: Antena omnidirecional de BS (componente de referência/mínimo).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register(
    "antenna",
    "omni",
    summary="Isotropic/omni element with constant gain.",
    summary_pt="Elemento isotrópico/omnidirecional com ganho constante.",
    status="experimental",
    author="VektorRAN contributors",
)
class Omni(Component):
    """Constant gain in every direction.

    PT-BR: Ganho constante em todas as direções.
    """

    class Params(ParamsModel):
        gain_dbi: float = Field(
            0.0, description="Constant gain.", json_schema_extra={"unit": "dBi", "description_pt": "Ganho constante."}
        )

    params: Params

    def gain_db(self, theta_deg: np.ndarray, phi_deg: np.ndarray, orientation_deg: np.ndarray) -> np.ndarray:
        return np.full(np.shape(phi_deg), self.params.gain_dbi)
