"""NTN tapped-delay-line fading: the NTN-TDL-A/B (NLOS) and NTN-TDL-C/D (LOS) profiles of
TR 38.811 V15.4.0 §6.9.2 (Tables 6.9.2-1..4) on the TDL engine of ``fading/tdl``.

Normalised delays are scaled by ``ds_desired_ns`` (§6.9.2 as TR 38.901 §7.7.3); the LOS profiles C
and D keep a specular tap at delay 0 (K = 10.224 dB and 11.707 dB) that can be rescaled with
``k_desired_db`` (TR 38.901 §7.7.6). Doppler: the UE speed (as ``fading/tdl``) plus, optionally, a
fraction ``sat_doppler_residual`` of the satellite-induced Doppler of the serving link
(:func:`vektorran.ntn.geometry.doppler_hz`), which models the part of the satellite motion that the
UE pre-compensation (TS 38.300 §16.14.1) leaves: it speeds up the channel ageing seen by delayed
CSI. The default 0 assumes perfect pre-compensation.

PT-BR: Desvanecimento tapped-delay-line NTN: os perfis NTN-TDL-A/B (NLOS) e NTN-TDL-C/D (LOS) da TR 38.811
V15.4.0 §6.9.2 (Tabelas 6.9.2-1..4) sobre o motor TDL de ``fading/tdl``.

Os atrasos normalizados são escalados por ``ds_desired_ns`` (§6.9.2 como a TR 38.901 §7.7.3); os perfis LOS C e
D mantêm um tap especular no atraso 0 (K = 10,224 dB e 11,707 dB) que pode ser reescalado com ``k_desired_db``
(TR 38.901 §7.7.6). Doppler: a velocidade do UE (como em ``fading/tdl``) mais, opcionalmente, uma fração
``sat_doppler_residual`` do Doppler induzido pelo satélite no enlace servidor
(:func:`vektorran.ntn.geometry.doppler_hz`), que modela a parte do movimento do satélite que a pré-compensação do
UE (TS 38.300 §16.14.1) deixa: ela acelera o envelhecimento do canal visto pela CSI atrasada. O valor padrão 0 supõe
pré-compensação perfeita.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.channel.fading.tdl import TdlFading
from vektorran.channel.fading.tdl_data import TdlProfile
from vektorran.core.registry import register
from vektorran.ntn import geometry as geo

# (normalised delay, power dB) of the Rayleigh taps; LOS power [dB] at delay 0 (None = NLOS)
# PT: (atraso normalizado, potência dB) dos taps de Rayleigh; potência LOS [dB] no atraso 0 (None = NLOS)
_NTN_TDL: dict[str, tuple[tuple[tuple[float, float], ...], float | None]] = {
    "A": (((0.0, 0.0), (1.0811, -4.675), (2.8416, -6.482)), None),  # Table 6.9.2-1 / Tabela 6.9.2-1
    "B": (((0.0, 0.0), (0.7249, -1.973), (0.7410, -4.332), (5.7392, -11.914)), None),  # Table 6.9.2-2
    "C": (((0.0, -10.618), (14.8124, -23.373)), -0.394),  # Table 6.9.2-3 (K = 10.224 dB)
    "D": (((0.0, -11.991), (0.5596, -9.887), (7.3340, -16.771)), -0.284),  # Table 6.9.2-4 (K = 11.707 dB)
}


def ntn_tdl_profile(name: str, k_desired_db: float | None = None) -> TdlProfile:
    """Normalised NTN-TDL profile (total power 1, unit-DS delays) with optional K-factor rescaling.

    PT-BR: Perfil NTN-TDL normalizado (potência total 1, atrasos com DS unitário) com reescala opcional do fator K.
    """
    if name == "flat":
        return TdlProfile("flat", np.zeros(1), np.ones(1), 0.0)
    taps, los_db = _NTN_TDL[name]
    arr = np.asarray(taps, dtype=float)
    d, p_db = arr[:, 0].copy(), arr[:, 1].copy()
    if k_desired_db is not None and los_db is not None:
        k_model = los_db - 10.0 * math.log10(float(np.sum(10 ** (p_db / 10))))
        p_db = p_db - k_desired_db + k_model
    p = 10 ** (p_db / 10)
    los_lin = 0.0 if los_db is None else 10 ** (los_db / 10)
    tot = float(p.sum()) + los_lin
    prof = TdlProfile(f"NTN-TDL-{name}", d, p / tot, los_lin / tot)
    ds = prof.rms_delay_spread()
    return TdlProfile(prof.name, d / ds, prof.powers, prof.los_power) if ds > 0 else prof


@register(
    "fading",
    "ntn_tdl",
    summary="NTN-TDL-A/B/C/D (TR 38.811 §6.9.2) with DS scaling and Zheng–Xiao Doppler from the UE speed plus an "
    "optional residual satellite Doppler; per-RB SISO gain, top-k detailed beams.",
    summary_pt=(
        "NTN-TDL-A/B/C/D (TR 38.811 §6.9.2) com reescala do DS e Doppler de "
        "Zheng–Xiao a partir da velocidade do UE, mais Doppler residual do satélite "
        "opcional; ganho SISO por RB, top-k feixes detalhados."
    ),
    description=__doc__ or "",
    references=[
        "3GPP TR 38.811 V15.4.0 §6.9.2, Tables 6.9.2-1..4 (NTN-TDL-A..D)",
        "3GPP TR 38.901 V17.0.0 §7.7.3 (DS scaling), §7.7.6 (K-factor scaling)",
        "3GPP TS 38.300 V17 §16.14.1 (UE Doppler pre-compensation)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"tdl_profile": "C", "ds_desired_ns": 30, "speed_kmh": 3},
        {"tdl_profile": "B", "speed_kmh": 120, "top_k_cells": 2},
        {"profile_los": "D", "k_desired_db": 8.0, "sat_doppler_residual": 0.001},
        {"tdl_profile": "flat"},
    ],
)
class NtnTdlFading(TdlFading):
    """TDL fading with the NTN profiles (see module docstring).

    PT-BR: Desvanecimento TDL com os perfis NTN (ver a docstring do módulo).
    """

    class Params(TdlFading.Params):
        tdl_profile: Literal["auto", "A", "B", "C", "D", "flat"] = Field(
            "auto",
            description="NTN-TDL profile; auto = profile_los for LOS links, profile_nlos otherwise.",
            json_schema_extra={
                "description_pt": "Perfil NTN-TDL; auto = profile_los para enlaces LOS, profile_nlos nos demais."
            },
        )
        profile_nlos: Literal["A", "B"] = Field(
            "A",
            description="NTN profile of NLOS links (auto).",
            json_schema_extra={"description_pt": "Perfil NTN dos enlaces NLOS (auto)."},
        )
        profile_los: Literal["C", "D"] = Field(  # type: ignore[assignment]
            "C",
            description="NTN profile of LOS links (auto).",
            json_schema_extra={"description_pt": "Perfil NTN dos enlaces LOS (auto)."},
        )
        ds_source: Literal["fixed"] = Field(
            "fixed",
            description="DS: ds_desired_ns (NTN delay spreads are fixed).",
            json_schema_extra={"description_pt": "DS: ds_desired_ns (os espalhamentos de atraso em NTN são fixos)."},
        )
        ds_desired_ns: float = Field(
            100.0,
            gt=0,
            le=10000,
            description="Delay spread of the scaled profile.",
            json_schema_extra={"unit": "ns", "description_pt": "Espalhamento de atraso do perfil reescalado."},
        )
        top_k_cells: int | None = Field(
            4,
            ge=1,
            description="Detailed beams per UE (strongest); None = all.",
            json_schema_extra={"description_pt": "Feixes detalhados por UE (os mais fortes); None = todos."},
        )
        sat_doppler_residual: float = Field(
            0.0,
            ge=0.0,
            le=1.0,
            description="Fraction of the satellite Doppler left after UE pre-compensation.",
            json_schema_extra={
                "description_pt": "Fração do Doppler do satélite que resta após a pré-compensação no UE."
            },
        )
        heading_deg: float = Field(
            0.0,
            description="Direction of the satellite motion in the plane.",
            json_schema_extra={"unit": "deg", "description_pt": "Direção do movimento do satélite no plano."},
        )
        geostationary: bool | None = Field(
            None,
            description="No satellite motion (None: altitude > 30000 km).",
            json_schema_extra={"description_pt": "Sem movimento do satélite (None: altitude > 30000 km)."},
        )

    params: Params

    def _profile(self, name: str) -> TdlProfile:
        prof = self._profiles.get(name)
        if prof is None:
            prof = ntn_tdl_profile(name, self.params.k_desired_db if name in ("C", "D") else None)
            self._profiles[name] = prof
        return prof

    def _doppler(self, links: Any, n_u: int) -> np.ndarray:
        fd = super()._doppler(links, n_u)
        p = self.params
        lay = self.layout
        pos = getattr(links, "ue_pos_m", None)
        if p.sat_doppler_residual <= 0.0 or lay is None or pos is None:
            return fd
        info = self.info
        assert info is not None
        h = float(np.max(np.asarray(lay.cell_pos_m, dtype=float)[:, 2]))
        geo_sat = h > 30e6 if p.geostationary is None else p.geostationary
        speed = 0.0 if geo_sat else None
        f_sat = geo.doppler_hz(np.asarray(pos, dtype=float), h, info.fc_hz, p.heading_deg, speed)
        return fd + p.sat_doppler_residual * np.abs(f_sat)
