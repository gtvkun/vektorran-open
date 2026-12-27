"""Elevation-dependent tables of 3GPP TR 38.811 V15.4.0 §6.6 (NTN large scale).

* LOS probability: Table 6.6.1-1 (dense urban, urban, suburban/rural), elevations 10°…90°.
* Shadow fading σ_SF (LOS, NLOS) and clutter loss CL (NLOS) for the S-band and the Ka-band:
  Table 6.6.2-1 (dense urban), Table 6.6.2-2 (urban), Table 6.6.2-3 (suburban and rural).
* Gaseous (atmospheric) absorption, §6.6.4: ``PL_g = A_zenith(f) / sin ε`` (valid for
  ε ≥ 10°). ``A_zenith`` is a coarse piecewise-linear reading of the ITU-R P.676 standard
  atmosphere (7.5 g/m³ water vapour) used only when no value is given; below 6 GHz it is a few
  hundredths of a dB (§6.6.4 allows neglecting it below 10 GHz). Pass an explicit value for studies
  where it matters.

Between tabulated elevations the value is linearly interpolated (``interp="linear"``, default) or
taken at the nearest tabulated elevation (``"nearest"``); elevations are clamped to [10°, 90°].

PT-BR: Tabelas dependentes da elevação da 3GPP TR 38.811 V15.4.0 §6.6 (grande escala NTN).

* Probabilidade de LOS: Tabela 6.6.1-1 (urbano denso, urbano, suburbano/rural), elevações 10°…90°.
* Sombreamento σ_SF (LOS, NLOS) e perda de clutter CL (NLOS) para as bandas S e Ka: Tabela 6.6.2-1 (urbano denso),
  Tabela 6.6.2-2 (urbano), Tabela 6.6.2-3 (suburbano e rural).
* Absorção gasosa (atmosférica), §6.6.4: ``PL_g = A_zenith(f) / sin ε`` (válida para ε ≥ 10°).
  ``A_zenith`` é uma leitura linear por partes, grosseira, da atmosfera padrão da ITU-R P.676 (7,5 g/m³ de vapor
  d'água), usada apenas quando nenhum valor é dado; abaixo de 6 GHz vale alguns centésimos de dB (a §6.6.4 permite
  desprezá-la abaixo de 10 GHz). Passe um valor explícito em estudos em que ela importe.

Entre elevações tabeladas o valor é interpolado linearmente (``interp="linear"``, padrão) ou tomado na elevação
tabelada mais próxima (``"nearest"``); as elevações são limitadas a [10°, 90°].
"""

from __future__ import annotations

from typing import Literal

import numpy as np

NtnScenario = Literal["dense_urban", "urban", "suburban_rural"]
Interp = Literal["linear", "nearest"]

#: Tabulated elevations [deg] / PT: elevações tabeladas [graus].
ELEVATIONS_DEG = np.arange(10.0, 91.0, 10.0)

# Table 6.6.1-1: LOS probability [%] / PT: Tabela 6.6.1-1: probabilidade de LOS [%]
_P_LOS = {
    "dense_urban": (28.2, 33.1, 39.8, 46.8, 53.7, 61.2, 73.8, 82.0, 98.1),
    "urban": (24.6, 38.6, 49.3, 61.3, 72.6, 80.5, 91.9, 96.8, 99.2),
    "suburban_rural": (78.2, 86.9, 91.9, 92.9, 93.5, 94.0, 94.9, 95.2, 99.8),
}

# Tables 6.6.2-1..3: (σ_SF LOS, σ_SF NLOS, CL NLOS) [dB] per band, elevations 10°..90°
# PT: Tabelas 6.6.2-1..3: (σ_SF LOS, σ_SF NLOS, CL NLOS) [dB] por banda, elevações 10°..90°
_SF_CL: dict[tuple[str, str], tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]] = {
    ("dense_urban", "s"): (
        (3.5, 3.4, 2.9, 3.0, 3.1, 2.7, 2.5, 2.3, 1.2),
        (15.5, 13.9, 12.4, 11.7, 10.6, 10.5, 10.1, 9.2, 9.2),
        (34.3, 30.9, 29.0, 27.7, 26.8, 26.2, 25.8, 25.5, 25.5),
    ),
    ("dense_urban", "ka"): (
        (2.9, 2.4, 2.7, 2.4, 2.4, 2.7, 2.6, 2.8, 0.6),
        (17.1, 17.1, 15.6, 14.6, 14.2, 12.6, 12.1, 12.3, 12.3),
        (44.3, 39.9, 37.5, 35.8, 34.6, 33.8, 33.3, 33.0, 32.9),
    ),
    ("urban", "s"): (
        (4.0,) * 9,
        (6.0,) * 9,
        (34.3, 30.9, 29.0, 27.7, 26.8, 26.2, 25.8, 25.5, 25.5),
    ),
    ("urban", "ka"): (
        (4.0,) * 9,
        (6.0,) * 9,
        (44.3, 39.9, 37.5, 35.8, 34.6, 33.8, 33.3, 33.0, 32.9),
    ),
    ("suburban_rural", "s"): (
        (1.79, 1.14, 1.14, 0.92, 1.42, 1.56, 0.85, 0.72, 0.72),
        (8.93, 9.08, 8.78, 10.25, 10.56, 10.74, 10.17, 11.52, 11.52),
        (19.52, 18.17, 18.42, 18.28, 18.63, 17.68, 16.50, 16.30, 16.30),
    ),
    ("suburban_rural", "ka"): (
        (1.9, 1.6, 1.9, 2.3, 2.7, 3.1, 3.0, 3.6, 0.4),
        (10.7, 10.0, 11.2, 11.6, 11.8, 10.8, 10.8, 10.8, 10.8),
        (29.5, 24.6, 21.9, 20.0, 18.7, 17.8, 17.2, 16.9, 16.8),
    ),
}

# coarse zenith gaseous attenuation [dB] (frequency GHz, A_zenith dB), see module docstring
# PT: atenuação gasosa zenital grosseira [dB] (frequência GHz, A_zenith dB), ver a docstring do módulo
_GAS_ZENITH = (
    (1.0, 0.03),
    (2.0, 0.035),
    (4.0, 0.04),
    (10.0, 0.06),
    (15.0, 0.10),
    (20.0, 0.30),
    (22.2, 0.50),
    (25.0, 0.35),
    (30.0, 0.25),
    (40.0, 0.35),
    (50.0, 2.0),
)


def _lookup(table: tuple[float, ...], elevation_deg: np.ndarray, interp: str) -> np.ndarray:
    e = np.clip(np.asarray(elevation_deg, dtype=float), 10.0, 90.0)
    vals = np.asarray(table, dtype=float)
    if interp == "nearest":
        idx = np.clip(np.floor((e - 10.0) / 10.0 + 0.5), 0, 8).astype(np.int64)
        return vals[idx]
    if interp != "linear":
        raise ValueError("interp must be 'linear' or 'nearest'")
    return np.interp(e, ELEVATIONS_DEG, vals)


def p_los(scenario: str, elevation_deg: np.ndarray, interp: str = "linear") -> np.ndarray:
    """LOS probability in [0, 1] (Table 6.6.1-1).

    PT-BR: Probabilidade de LOS em [0, 1] (Tabela 6.6.1-1).
    """
    return _lookup(_P_LOS[scenario], elevation_deg, interp) / 100.0


def sigma_sf_db(
    scenario: str, band: str, los: np.ndarray, elevation_deg: np.ndarray, interp: str = "linear"
) -> np.ndarray:
    """Shadow-fading standard deviation [dB] of LOS/NLOS links (Tables 6.6.2-1..3).

    PT-BR: Desvio padrão do sombreamento [dB] de enlaces LOS/NLOS (Tabelas 6.6.2-1..3).
    """
    t_los, t_nlos, _ = _SF_CL[(scenario, band)]
    return np.where(
        np.asarray(los, dtype=bool), _lookup(t_los, elevation_deg, interp), _lookup(t_nlos, elevation_deg, interp)
    )


def clutter_loss_db(scenario: str, band: str, elevation_deg: np.ndarray, interp: str = "linear") -> np.ndarray:
    """Clutter loss [dB] of an NLOS link (Tables 6.6.2-1..3; 0 for LOS links, applied by the caller).

    PT-BR: Perda de clutter [dB] de um enlace NLOS (Tabelas 6.6.2-1..3; 0 para enlaces LOS, aplicado pelo chamador).
    """
    return _lookup(_SF_CL[(scenario, band)][2], elevation_deg, interp)


def gas_zenith_db(fc_ghz: float) -> float:
    """Coarse zenith gaseous attenuation [dB] at ``fc_ghz`` (see module docstring).

    PT-BR: Atenuação gasosa zenital grosseira [dB] em ``fc_ghz`` (ver a docstring do módulo).
    """
    f = np.array([p[0] for p in _GAS_ZENITH])
    a = np.array([p[1] for p in _GAS_ZENITH])
    return float(np.interp(fc_ghz, f, a))


def gas_loss_db(a_zenith_db: float, elevation_deg: np.ndarray) -> np.ndarray:
    """``PL_g = A_zenith / sin ε`` with ε clamped to ≥ 10° (TR 38.811 §6.6.4).

    PT-BR: ``PL_g = A_zenith / sin ε`` com ε limitado a ≥ 10° (TR 38.811 §6.6.4).
    """
    e = np.radians(np.clip(np.asarray(elevation_deg, dtype=float), 10.0, 90.0))
    return a_zenith_db / np.sin(e)
