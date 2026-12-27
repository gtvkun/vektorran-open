"""Satellite and UE reference parameters of the NTN system-level evaluations.

Satellite parameter sets of 3GPP TR 38.821 V16 §6.1.1.1: Table 6.1.1.1-1 (set-1) and Table
6.1.1.1-2 (set-2) for the S-band (2 GHz) and the Ka-band (20 GHz downlink); UV-plane beam spacing
of Table 6.1.1.1-6 for the LEO S-band sets; UE characteristics of Table 6.1.1.1-3. Ka-band set-2 is
not tabulated here: give the parameters explicitly. The beam spacing of the sets without a
tabulated value is ``sin(HPBW)·√3/2`` (adjacent beams cross at the 3 dB contour, which is how the
tabulated LEO values relate to the beamwidth).

PT-BR: Parâmetros de referência de satélite e de UE das avaliações em nível de sistema de NTN.

Conjuntos de parâmetros de satélite da 3GPP TR 38.821 V16 §6.1.1.1: Tabela 6.1.1.1-1 (set-1) e Tabela
6.1.1.1-2 (set-2) para a banda S (2 GHz) e a banda Ka (20 GHz no enlace de descida, DL); espaçamento dos feixes no plano
UV da Tabela 6.1.1.1-6 para os conjuntos LEO em banda S; características de UE da Tabela 6.1.1.1-3. O set-2 em
banda Ka não está tabelado aqui: dê os parâmetros explicitamente. O espaçamento dos conjuntos sem valor
tabelado é ``sin(HPBW)·√3/2`` (feixes adjacentes se cruzam no contorno de 3 dB, que é como os valores LEO
tabelados se relacionam com a largura de feixe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Orbit = Literal["leo600", "leo1200", "geo"]
ParamSet = Literal["set1", "set2"]
Band = Literal["s", "ka"]
UeAntenna = Literal["handheld", "vsat"]

#: Altitude of each orbit [km] (TR 38.821 Table 6.1.1.1-1/-2).
# PT: Altitude de cada órbita [km] (TR 38.821 Tabela 6.1.1.1-1/-2).
ALTITUDE_KM: dict[str, float] = {"leo600": 600.0, "leo1200": 1200.0, "geo": 35786.0}


@dataclass(frozen=True)
class SatellitePreset:
    """One column of TR 38.821 Table 6.1.1.1-1/-2 (one orbit, set and band).

    PT-BR: Uma coluna da TR 38.821 Tabela 6.1.1.1-1/-2 (uma órbita, conjunto e banda).
    """

    orbit: str
    param_set: str
    band: str
    altitude_km: float
    eirp_dbw_per_mhz: float
    g_max_dbi: float
    hpbw_deg: float
    aperture_m: float
    beam_diameter_km: float
    uv_spacing: float | None = None

    @property
    def beam_spacing_uv(self) -> float:
        """UV-plane spacing of adjacent beam centres (Table 6.1.1.1-6, else ``sin(HPBW)·√3/2``).

        PT-BR: Espaçamento no plano UV entre centros de feixes adjacentes (Tabela 6.1.1.1-6, senão
        ``sin(HPBW)·√3/2``).
        """
        if self.uv_spacing is not None:
            return self.uv_spacing
        return math.sin(math.radians(self.hpbw_deg)) * math.sqrt(3.0) / 2.0

    def tx_power_dbm(self, bandwidth_mhz: float) -> float:
        """Conducted power per beam over ``bandwidth_mhz``: EIRP density + 10log10(B) − G_max (dBW → dBm).

        PT-BR: Potência conduzida por feixe sobre ``bandwidth_mhz``: densidade de EIRP + 10log10(B) − G_max
        (dBW → dBm).
        """
        return self.eirp_dbw_per_mhz + 10.0 * math.log10(bandwidth_mhz) + 30.0 - self.g_max_dbi


# (orbit, set, band) -> (EIRP dBW/MHz, G_max dBi, HPBW deg, aperture m, beam diameter km, UV spacing)
# PT: (órbita, conjunto, banda) -> (EIRP dBW/MHz, G_max dBi, HPBW graus, abertura m, diâmetro do feixe km,
# espaçamento UV)
_TABLE: dict[tuple[str, str, str], tuple[float, float, float, float, float, float | None]] = {
    # Table 6.1.1.1-1 (set-1), S-band / Tabela 6.1.1.1-1 (set-1), banda S
    ("geo", "set1", "s"): (59.0, 51.0, 0.4011, 22.0, 250.0, None),
    ("leo1200", "set1", "s"): (40.0, 30.0, 4.4127, 2.0, 90.0, 0.0668),
    ("leo600", "set1", "s"): (34.0, 30.0, 4.4127, 2.0, 50.0, 0.0668),
    # Table 6.1.1.1-1 (set-1), Ka-band (DL) / Tabela 6.1.1.1-1 (set-1), banda Ka (DL)
    ("geo", "set1", "ka"): (40.0, 58.5, 0.1765, 5.0, 110.0, None),
    ("leo1200", "set1", "ka"): (10.0, 38.5, 1.7647, 0.5, 40.0, None),
    ("leo600", "set1", "ka"): (4.0, 38.5, 1.7647, 0.5, 20.0, None),
    # Table 6.1.1.1-2 (set-2), S-band / Tabela 6.1.1.1-2 (set-2), banda S
    ("geo", "set2", "s"): (53.5, 45.5, 0.7353, 12.0, 450.0, None),
    ("leo1200", "set2", "s"): (34.0, 24.0, 8.8259, 1.0, 180.0, 0.1334),
    ("leo600", "set2", "s"): (28.0, 24.0, 8.8259, 1.0, 90.0, 0.1334),
}


def satellite_preset(orbit: str, param_set: str = "set1", band: str = "s") -> SatellitePreset:
    """The TR 38.821 parameters of ``(orbit, param_set, band)``; ``KeyError`` if not tabulated.

    PT-BR: Os parâmetros da TR 38.821 de ``(orbit, param_set, band)``; ``KeyError`` se não tabelado.
    """
    key = (orbit, param_set, band)
    if key not in _TABLE:
        raise KeyError(f"no TR 38.821 preset for orbit={orbit!r}, set={param_set!r}, band={band!r}")
    eirp, g, hpbw, ap, diam, uv = _TABLE[key]
    return SatellitePreset(orbit, param_set, band, ALTITUDE_KM[orbit], eirp, g, hpbw, ap, diam, uv)


def band_of(fc_ghz: float) -> Band:
    """``"s"`` below 6 GHz, ``"ka"`` otherwise (the two bands of TR 38.811 Tables 6.6.2-1..3).

    PT-BR: ``"s"`` abaixo de 6 GHz, ``"ka"`` acima (as duas bandas das Tabelas 6.6.2-1..3 da TR 38.811).
    """
    return "s" if fc_ghz < 6.0 else "ka"


@dataclass(frozen=True)
class UePreset:
    """UE characteristics of TR 38.821 Table 6.1.1.1-3.

    PT-BR: Características de UE da TR 38.821 Tabela 6.1.1.1-3.
    """

    name: str
    gain_dbi: float
    noise_figure_db: float
    antenna_temperature_k: float
    tx_power_dbm: float
    aperture_m: float | None = None


#: Handheld (S-band, omni, linear polarisation) and VSAT (Ka-band, 60 cm dish, circular polarisation).
# PT: Handheld (banda S, omni, polarização linear) e VSAT (banda Ka, antena de 60 cm, polarização circular).
UE_PRESETS: dict[str, UePreset] = {
    "handheld": UePreset("handheld", 0.0, 7.0, 290.0, 23.0),
    "vsat": UePreset("vsat", 39.7, 1.2, 150.0, 33.0, 0.6),
}
