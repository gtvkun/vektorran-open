"""NR numerology and channel bandwidth → N_RB (``docs/specs/phy_tables.md`` §3–§4).

Sources: 3GPP TS 38.211 §4.2 (Tab. 4.2-1), §4.3 (Tab. 4.3.2-1/-2); TS 38.101-1 Tab. 5.3.2-1
(FR1) and TS 38.101-2 Tab. 5.3.2-1 (FR2) — maximum transmission bandwidth configuration.
Pure functions/constants: no state, no RNG.

PT-BR: Numerologia NR e largura de banda do canal → N_RB (``docs/specs/phy_tables.md`` §3–§4).

Fontes: 3GPP TS 38.211 §4.2 (Tab. 4.2-1), §4.3 (Tab. 4.3.2-1/-2); TS 38.101-1 Tab. 5.3.2-1 (FR1) e
TS 38.101-2 Tab. 5.3.2-1 (FR2) — configuração de largura de banda máxima de transmissão. Funções/constantes
puras: sem estado, sem RNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = ["N_RB_FR1", "N_RB_FR2", "Numerology", "ms_to_slots", "n_rb", "rbg_size_nominal"]


@dataclass(frozen=True)
class Numerology:
    """Numerology μ (TS 38.211 §4.2): Δf = 15·2^μ kHz.

    PT-BR: Numerologia μ (TS 38.211 §4.2): Δf = 15·2^μ kHz.
    """

    mu: int
    cp: Literal["normal", "extended"] = "normal"

    def __post_init__(self) -> None:
        if not 0 <= self.mu <= 6:
            raise ValueError(f"numerology mu must be in 0..6, got {self.mu}")
        if self.cp == "extended" and self.mu != 2:
            raise ValueError("extended CP is only defined for mu = 2 (TS 38.211 Tab. 4.2-1)")

    @property
    def scs_khz(self) -> float:
        return 15.0 * 2**self.mu

    @property
    def scs_hz(self) -> float:
        return self.scs_khz * 1e3

    @property
    def slots_per_subframe(self) -> int:
        return 2**self.mu

    @property
    def slots_per_frame(self) -> int:
        return 10 * 2**self.mu

    @property
    def slot_duration_s(self) -> float:
        return 1e-3 / 2**self.mu

    @property
    def symbols_per_slot(self) -> int:
        """14 (normal CP) or 12 (extended CP), TS 38.211 Tab. 4.3.2-1/-2.

        PT-BR: 14 (CP normal) ou 12 (CP estendido), TS 38.211 Tab. 4.3.2-1/-2.
        """
        return 12 if self.cp == "extended" else 14

    @property
    def rb_bandwidth_hz(self) -> float:
        """12 subcarriers (TS 38.211 §4.4.4.1).

        PT-BR: 12 subportadoras (TS 38.211 §4.4.4.1).
        """
        return 12.0 * self.scs_hz

    def ms_to_slots(self, t_ms: float, mode: Literal["ceil", "floor", "round"] = "ceil") -> int:
        """Convert milliseconds into slots (1 ms = 2^μ slots); ``round`` = floor(x + 0.5).

        PT-BR: Converte milissegundos em slots (1 ms = 2^μ slots); ``round`` = floor(x + 0.5).
        """
        return int(ms_to_slots(t_ms, self.mu, mode))


def ms_to_slots(t_ms: float | np.ndarray, mu: int, mode: Literal["ceil", "floor", "round"] = "ceil") -> np.ndarray:
    """Vectorized ms → slots for numerology ``mu`` (normal CP: 2^μ slots per ms, TS 38.211 §4.3.2).

    ``ceil``/``floor`` use a 1e-9 tolerance against float noise; ``round`` = floor(x + 0.5).
    Returns int64 (0-d array for scalar input).

    PT-BR: Conversão vetorizada ms → slots para a numerologia ``mu`` (CP normal: 2^μ slots por ms, TS 38.211 §4.3.2).

    ``ceil``/``floor`` usam tolerância de 1e-9 contra ruído de ponto flutuante; ``round`` = floor(x + 0.5).
    Devolve int64 (array 0-d para entrada escalar).
    """
    x = np.asarray(t_ms, dtype=float) * float(2**mu)
    if mode == "ceil":
        f = np.ceil(x - 1e-9)
    elif mode == "floor":
        f = np.floor(x + 1e-9)
    elif mode == "round":
        f = np.floor(x + 0.5)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return f.astype(np.int64)


_BW_FR1 = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100)
_NA = None
#: TS 38.101-1 V17.7.0 Tab. 5.3.2-1: {scs_khz: {bw_mhz: N_RB}}.
# PT: TS 38.101-1 V17.7.0 Tab. 5.3.2-1: {scs_khz: {bw_mhz: N_RB}}.
N_RB_FR1: dict[int, dict[int, int | None]] = {
    15: dict(zip(_BW_FR1, (25, 52, 79, 106, 133, 160, 188, 216, 242, 270, _NA, _NA, _NA, _NA, _NA), strict=True)),
    30: dict(zip(_BW_FR1, (11, 24, 38, 51, 65, 78, 92, 106, 119, 133, 162, 189, 217, 245, 273), strict=True)),
    60: dict(zip(_BW_FR1, (_NA, 11, 18, 24, 31, 38, 44, 51, 58, 65, 79, 93, 107, 121, 135), strict=True)),
}
#: TS 38.101-2 V17.7.0 Tab. 5.3.2-1.
# PT: TS 38.101-2 V17.7.0 Tab. 5.3.2-1.
N_RB_FR2: dict[int, dict[int, int | None]] = {
    60: {50: 66, 100: 132, 200: 264, 400: _NA},
    120: {50: 32, 100: 66, 200: 132, 400: 264},
}


def n_rb(bw_mhz: float, scs_khz: float, fr: Literal["FR1", "FR2"] = "FR1") -> int:
    """Maximum transmission bandwidth configuration N_RB; ``ValueError`` for N/A combinations.

    PT-BR: Configuração de largura de banda máxima de transmissão N_RB; ``ValueError`` para combinações N/A.
    """
    table = N_RB_FR1 if fr == "FR1" else N_RB_FR2 if fr == "FR2" else None
    if table is None:
        raise ValueError(f"unknown frequency range {fr!r}")
    row = table.get(round(scs_khz))
    if row is None:
        raise ValueError(f"SCS {scs_khz} kHz not defined in {fr}")
    if float(bw_mhz) != round(bw_mhz) or round(bw_mhz) not in row:
        raise ValueError(f"bandwidth {bw_mhz} MHz not defined in {fr} for SCS {scs_khz} kHz")
    val = row[round(bw_mhz)]
    if val is None:
        raise ValueError(f"{bw_mhz} MHz with SCS {scs_khz} kHz is N/A in {fr}")
    return val


def rbg_size_nominal(bwp_size_prb: int, config: Literal[1, 2] = 1) -> int:
    """Nominal RBG size P (TS 38.214 V17.5.0 Tab. 5.1.2.2.1-1).

    PT-BR: Tamanho nominal de RBG P (TS 38.214 V17.5.0 Tab. 5.1.2.2.1-1).
    """
    if not 1 <= bwp_size_prb <= 275:
        raise ValueError("BWP size must be in 1..275 PRB")
    for upper, p1, p2 in ((36, 2, 4), (72, 4, 8), (144, 8, 16), (275, 16, 16)):
        if bwp_size_prb <= upper:
            return p1 if config == 1 else p2
    raise AssertionError("unreachable")  # pragma: no cover
