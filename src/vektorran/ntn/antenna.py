"""Satellite beam antenna: circular-aperture (Bessel) pattern of TR 38.811 §6.4.1 + the UE antenna.

``G(ψ) = G_max · 4 |J1(k a sin ψ) / (k a sin ψ)|²`` (``G_max`` for ψ = 0), with ψ the angle between
the beam boresight and the satellite→UE direction, ``k = 2π f_c / c`` and ``a`` the aperture radius
(TR 38.811 §6.4.1, normalised to the peak gain of TR 38.821 Tables 6.1.1.1-1/-2). The
pattern has true nulls: the gain is floored at ``G_max − floor_db``; beyond 90° off boresight (or
for a UE below the satellite horizon) the floor applies.

The engine hands GCS angles of the flat geometry; the component maps them back to the exact
spherical geometry: ``φ`` is the azimuth of the UE seen from the nadir and the ground distance is
``s = (h_sat − h_ut) / tan(θ − 90°)`` (:mod:`vektorran.ntn.geometry`); the boresight of each beam
comes from the cell orientation ``(α, β)`` that ``deployment/ntn_beams`` sets. The altitude is the
cell height of the bound layout (else ``altitude_km`` / the orbit preset).

UE antenna (TR 38.821 Table 6.1.1.1-3): handheld 0 dBi omni; VSAT 39.7 dBi dish pointed at the
satellite. All beams of one satellite reach a UE through the same direction, so the UE gain is the
same on every link and is added as a constant.

PT-BR: Antena dos feixes do satélite: padrão de abertura circular (Bessel) da TR 38.811 §6.4.1 + a antena do UE.

``G(ψ) = G_max · 4 |J1(k a sin ψ) / (k a sin ψ)|²`` (``G_max`` para ψ = 0), com ψ o ângulo entre o apontamento do
feixe e a direção satélite→UE, ``k = 2π f_c / c`` e ``a`` o raio da abertura (TR 38.811 §6.4.1, normalizado ao
ganho de pico das Tabelas 6.1.1.1-1/-2 da TR 38.821). O padrão tem nulos verdadeiros: o ganho tem piso em
``G_max − floor_db``; além de 90° fora do apontamento (ou para um UE abaixo do horizonte do satélite) vale o piso.

O motor entrega ângulos GCS da geometria plana; o componente os leva de volta à geometria esférica exata: ``φ`` é o
azimute do UE visto do nadir e a distância no solo é ``s = (h_sat − h_ut) / tan(θ − 90°)``
(:mod:`vektorran.ntn.geometry`); o apontamento de cada feixe vem da orientação ``(α, β)`` da célula que
``deployment/ntn_beams`` define. A altitude é a altura da célula do layout ligado (senão ``altitude_km`` / o
preset da órbita).

Antena do UE (TR 38.821 Tabela 6.1.1.1-3): handheld 0 dBi omni; VSAT 39,7 dBi, antena parabólica apontada para o
satélite. Todos os feixes de um satélite chegam a um UE pela mesma direção, então o ganho do UE é o mesmo em
todo enlace e é somado como constante.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.special import j1

from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register
from vektorran.ntn import geometry as geo
from vektorran.ntn.presets import ALTITUDE_KM, UE_PRESETS, band_of, satellite_preset


def bessel_gain_db(psi_deg: np.ndarray, ka: float, g_max_dbi: float, floor_db: float = 80.0) -> np.ndarray:
    """Circular-aperture gain [dBi] at ``psi_deg`` off boresight (TR 38.811 §6.4.1), floored at G_max − floor_db.

    PT-BR: Ganho [dBi] de abertura circular a ``psi_deg`` fora do apontamento (TR 38.811 §6.4.1), com piso em
    G_max − floor_db.
    """
    psi = np.radians(np.asarray(psi_deg, dtype=float))
    x = ka * np.sin(np.clip(psi, 0.0, np.pi / 2))
    small = np.abs(x) < 1e-9
    xs = np.where(small, 1.0, x)
    rel = np.where(small, 1.0, 4.0 * (j1(xs) / xs) ** 2)
    g = g_max_dbi + 10.0 * np.log10(np.maximum(rel, 1e-30))
    g = np.maximum(g, g_max_dbi - floor_db)
    return np.where(psi > np.pi / 2, g_max_dbi - floor_db, g)


def hpbw_deg(ka: float) -> float:
    """3 dB beamwidth of the pattern: ``2 asin(1.6163 / ka)`` (J1-pattern half-power point x = 1.6163).

    PT-BR: Largura de feixe de 3 dB do padrão: ``2 asin(1.6163 / ka)`` (meia potência do padrão J1 em x = 1.6163).
    """
    return math.degrees(2.0 * math.asin(min(1.6163 / ka, 1.0)))


@register(
    "antenna",
    "ntn_satellite",
    summary="Satellite beam antenna: Bessel circular-aperture pattern (TR 38.811 §6.4.1) on the exact spherical "
    "geometry, plus a handheld (0 dBi) or VSAT (39.7 dBi) UE gain (TR 38.821 Table 6.1.1.1-3).",
    summary_pt=(
        "Antena de feixe do satélite: diagrama de abertura circular de Bessel (TR 38.811 "
        "§6.4.1) na geometria esférica exata, mais ganho do UE portátil (0 dBi) ou VSAT "
        "(39.7 dBi) (TR 38.821 Tabela 6.1.1.1-3)."
    ),
    description=__doc__ or "",
    references=[
        "3GPP TR 38.811 V15.4.0 §6.4.1 (satellite antenna pattern)",
        "3GPP TR 38.821 V16.2.0 Tables 6.1.1.1-1/-2 (aperture, G_max), 6.1.1.1-3 (UE antennas)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"orbit": "leo1200", "ue_antenna": "handheld"},
        {"orbit": "geo", "band": "ka", "ue_antenna": "vsat"},
        {"aperture_m": 1.0, "g_max_dbi": 24.0, "floor_db": 60.0},
    ],
)
class NtnSatelliteAntenna(Component):
    """Bessel satellite pattern + UE gain.

    PT-BR: Padrão de Bessel do satélite + ganho do UE.
    """

    class Params(ParamsModel):
        orbit: Literal["leo600", "leo1200", "geo"] = Field(
            "leo600",
            description="Orbit preset (aperture, G_max).",
            json_schema_extra={"description_pt": "Predefinição de órbita (preset) (abertura, G_max)."},
        )
        param_set: Literal["set1", "set2"] = Field(
            "set1",
            description="TR 38.821 satellite parameter set.",
            json_schema_extra={"description_pt": "Conjunto de parâmetros de satélite do TR 38.821."},
        )
        band: Literal["auto", "s", "ka"] = Field(
            "auto",
            description="Preset band (auto: from the carrier).",
            json_schema_extra={"description_pt": "Banda da predefinição (auto: a partir da portadora)."},
        )
        aperture_m: float | None = Field(
            None,
            gt=0,
            description="Aperture diameter (None: preset).",
            json_schema_extra={"unit": "m", "description_pt": "Diâmetro da abertura (None: predefinição)."},
        )
        g_max_dbi: float | None = Field(
            None,
            description="Peak gain (None: preset).",
            json_schema_extra={"unit": "dBi", "description_pt": "Ganho de pico (None: predefinição)."},
        )
        altitude_km: float | None = Field(
            None, gt=0, description="Altitude without a bound layout (None: orbit preset).",
            json_schema_extra={
                "unit": "km",
                "description_pt": "Altitude sem layout associado (None: predefinição de órbita).",
            },
        )  # fmt: skip
        floor_db: float = Field(
            80.0,
            gt=0,
            description="Gain floor below the peak.",
            json_schema_extra={"unit": "dB", "description_pt": "Piso de ganho abaixo do pico."},
        )
        ue_antenna: Literal["handheld", "vsat"] = Field(
            "handheld", description="UE antenna type.", json_schema_extra={"description_pt": "Tipo de antena do UE."}
        )
        ue_gain_dbi: float | None = Field(
            None,
            description="Override of the UE antenna gain.",
            json_schema_extra={"unit": "dBi", "description_pt": "Substitui o ganho da antena do UE."},
        )
        ue_height_m: float = Field(
            1.5,
            gt=0,
            description="UE height used to invert the flat zenith angle.",
            json_schema_extra={
                "unit": "m",
                "description_pt": "Altura do UE usada para inverter o ângulo zenital plano.",
            },
        )

    params: Params

    def reset(self, info) -> None:
        super().reset(info)
        p = self.params
        fc_ghz = info.fc_hz / 1e9
        band = band_of(fc_ghz) if p.band == "auto" else p.band
        try:
            pre = satellite_preset(p.orbit, p.param_set, band)
            ap, g = pre.aperture_m, pre.g_max_dbi
        except KeyError:
            if p.aperture_m is None or p.g_max_dbi is None:
                raise
            ap, g = p.aperture_m, p.g_max_dbi
        self.aperture_m = float(p.aperture_m if p.aperture_m is not None else ap)
        self.g_max_dbi = float(p.g_max_dbi if p.g_max_dbi is not None else g)
        self.ka = 2.0 * math.pi * info.fc_hz / geo.SPEED_OF_LIGHT * self.aperture_m / 2.0
        ue = UE_PRESETS[p.ue_antenna]
        self.ue_gain_dbi = float(ue.gain_dbi if p.ue_gain_dbi is None else p.ue_gain_dbi)

    @property
    def hpbw_deg(self) -> float:
        return hpbw_deg(self.ka)

    def _altitude(self, n_c: int) -> np.ndarray:
        lay = self.layout
        if lay is not None and np.shape(lay.cell_pos_m)[0] == n_c:
            return np.asarray(lay.cell_pos_m, dtype=float)[:, 2]
        p = self.params
        h = 1e3 * (p.altitude_km if p.altitude_km is not None else ALTITUDE_KM[p.orbit])
        return np.full(n_c, h)

    def off_axis_deg(self, theta_deg: np.ndarray, phi_deg: np.ndarray, orientation_deg: np.ndarray) -> np.ndarray:
        """[C,U] angle ψ between each beam boresight and the satellite→UE direction (NaN below the horizon).

        PT-BR: [C,U] ângulo ψ entre o apontamento de cada feixe e a direção satélite→UE (NaN abaixo do horizonte).
        """
        th = np.asarray(theta_deg, dtype=float)
        ph = np.radians(np.asarray(phi_deg, dtype=float))
        n_c = th.shape[0]
        h = self._altitude(n_c)[:, None]
        dh = np.maximum(h - self.params.ue_height_m, 1e-3)
        tan_t = np.tan(np.radians(th - 90.0))
        s = np.where(tan_t > 0, dh / np.where(tan_t > 0, tan_t, 1.0), np.inf)
        g = s / geo.EARTH_RADIUS_M
        ru = geo.EARTH_RADIUS_M + self.params.ue_height_m
        rs = geo.EARTH_RADIUS_M + h
        ue = np.stack([ru * np.sin(g) * np.cos(ph), ru * np.sin(g) * np.sin(ph), ru * np.cos(g)], axis=-1)
        rel = ue - np.stack([np.zeros_like(rs), np.zeros_like(rs), rs], axis=-1)
        visible = np.isfinite(s) & (rs * np.cos(g) >= ru)  # satellite above the UE horizon / PT: acima do horizonte
        rel = rel / np.linalg.norm(np.where(np.isfinite(rel), rel, 1.0), axis=-1, keepdims=True)
        o = np.asarray(orientation_deg, dtype=float)
        b = geo.direction_from_orientation(o[:, 0], o[:, 1])[:, None, :]
        cos_psi = np.clip(np.sum(np.where(np.isfinite(rel), rel, 0.0) * b, axis=-1), -1.0, 1.0)
        return np.where(visible, np.degrees(np.arccos(cos_psi)), np.nan)

    def gain_db(self, theta_deg: np.ndarray, phi_deg: np.ndarray, orientation_deg: np.ndarray) -> np.ndarray:
        psi = self.off_axis_deg(theta_deg, phi_deg, orientation_deg)
        g = bessel_gain_db(np.where(np.isfinite(psi), psi, 180.0), self.ka, self.g_max_dbi, self.params.floor_db)
        return g + self.ue_gain_dbi
