"""Static UEs (reference/minimal component), optionally with a *virtual* velocity.

``mobility.md`` §4.1 (eq. M-1): positions never change. With ``virtual_velocity=True`` the
velocity is ``s·(cos φ, sin φ, 0)`` with φ ~ U[0, 2π) and s = ``speed_kmh``, so that fading
models get a Doppler shift for "quasi-static" UEs (TR 38.901 §7.5 step 1f requires a speed and
direction for every UT even in drop-based evaluations).

PT-BR: UEs estáticos (componente de referência/mínimo), opcionalmente com velocidade *virtual*.

``mobility.md`` §4.1 (eq. M-1): as posições nunca mudam. Com ``virtual_velocity=True`` a velocidade é
``s·(cos φ, sin φ, 0)`` com φ ~ U[0, 2π) e s = ``speed_kmh``, para que os modelos de desvanecimento tenham
desvio Doppler em UEs "quase estáticos" (a TR 38.901 §7.5 passo 1f exige rapidez e direção para todo UT mesmo
em avaliações baseadas em realizações).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register


@register(
    "mobility",
    "static",
    summary="UEs never move; optional virtual velocity (uniform direction, fixed speed) for Doppler.",
    summary_pt=("UEs nunca se movem; velocidade virtual opcional (direção uniforme, módulo fixo) para Doppler."),
    references=["3GPP TR 38.901 V17.0.0 §7.5 step 1f, Tab. 7.2-1 (UT speed 3 km/h)"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"virtual_velocity": False}, {"speed_kmh": 30.0}],
)
class Static(Component):
    """Static UEs.

    PT-BR: UEs estáticos.
    """

    class Params(ParamsModel):
        virtual_velocity: bool = Field(
            True,
            description="Report a non-zero velocity (Doppler) although positions are fixed (TR 38.901 §7.5 step 1f).",
            json_schema_extra={
                "description_pt": (
                    "Informa uma velocidade não nula (Doppler) embora as "
                    "posições sejam fixas (TR 38.901 §7.5, passo 1f)."
                )
            },
        )
        speed_kmh: float = Field(
            3.0,
            ge=0,
            le=500,
            description="Virtual speed (TR 38.901 Tab. 7.2-1: 3 km/h).",
            json_schema_extra={
                "unit": "km/h",
                "description_pt": "Velocidade virtual (TR 38.901 Tabela 7.2-1: 3 km/h).",
            },
        )

    params: Params

    def init_velocity(self, ue_pos_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = np.asarray(ue_pos_m).shape[0]
        if not self.params.virtual_velocity:
            return np.zeros((n, 3))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        s = self.params.speed_kmh / 3.6
        return np.column_stack([s * np.cos(phi), s * np.sin(phi), np.zeros(n)])

    def update(
        self, ue_pos_m: np.ndarray, ue_vel_mps: np.ndarray, dt_s: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        return ue_pos_m, ue_vel_mps
