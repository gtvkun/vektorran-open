"""Simple sector antenna (reference/minimal component).

Horizontal cut of the TR 38.901 single-element pattern (Table 7.3-1):
A_H(φ) = -min(12 (φ/φ_3dB)², A_m), plus the maximum directional gain G_max.
Uses the GCS azimuth relative to the bearing α. The vertical pattern is ignored
(it is implemented by the full TR 38.901 antenna model).

PT-BR: Antena setorial simples (componente de referência/mínimo).

Corte horizontal do padrão de elemento único da TR 38.901 (Tabela 7.3-1):
A_H(φ) = -min(12 (φ/φ_3dB)², A_m), mais o ganho direcional máximo G_max.
Usa o azimute GCS relativo à orientação α. O padrão vertical é ignorado (ele é implementado pelo modelo de
antena completo da TR 38.901).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register(
    "antenna",
    "sector_simple",
    summary="Horizontal-only parabolic sector pattern (TR 38.901 Table 7.3-1 horizontal cut).",
    summary_pt=("Padrão setorial parabólico apenas horizontal (corte horizontal da Tabela 7.3-1 do TR 38.901)."),
    references=["3GPP TR 38.901 V17.0.0 §7.3, Table 7.3-1"],
    status="experimental",
    author="VektorRAN contributors",
)
class SectorSimple(Component):
    """G(φ) = G_max - min(12 (φ/φ_3dB)², A_m).

    PT-BR: G(φ) = G_max - min(12 (φ/φ_3dB)², A_m).
    """

    class Params(ParamsModel):
        hpbw_deg: float = Field(
            65.0,
            gt=0,
            description="Horizontal 3 dB beamwidth.",
            json_schema_extra={"unit": "deg", "description_pt": "Largura de feixe horizontal de 3 dB."},
        )
        max_attenuation_db: float = Field(
            30.0,
            ge=0,
            description="Front-to-back ratio A_m.",
            json_schema_extra={"unit": "dB", "description_pt": "Razão frente-costas A_m."},
        )
        max_gain_dbi: float = Field(
            8.0,
            description="Maximum directional gain G_max.",
            json_schema_extra={"unit": "dBi", "description_pt": "Ganho direcional máximo G_max."},
        )

    params: Params

    def gain_db(self, theta_deg: np.ndarray, phi_deg: np.ndarray, orientation_deg: np.ndarray) -> np.ndarray:
        p = self.params
        alpha = np.asarray(orientation_deg, dtype=float)[:, 0][:, None]
        phi_rel = (np.asarray(phi_deg, dtype=float) - alpha + 180.0) % 360.0 - 180.0
        a = np.minimum(12.0 * (phi_rel / p.hpbw_deg) ** 2, p.max_attenuation_db)
        return p.max_gain_dbi - a
