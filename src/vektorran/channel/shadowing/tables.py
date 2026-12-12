"""Shadow-fading parameters of 3GPP TR 38.901 V17.0.0 (values as in ``docs/specs/shadowing.md``).

* σ_SF [dB]: Tab. 7.4.1-1 (LOS/NLOS, optional NLOS) and Tab. 7.5-6 (O2I column).
* Horizontal correlation distances [m] of the large-scale parameters: Tab. 7.5-6.
* RMa LOS breakpoint distance: Tab. 7.4.1-1 note 5, d_BP = 2π h_BS h_UT f_c / c.

Scenario names: ``uma``, ``umi`` (Street Canyon), ``rma``, ``inh_office``.
States: ``"LOS"``, ``"NLOS"``, ``"O2I"`` (index 0, 1, 2).

PT-BR: Parâmetros de sombreamento da 3GPP TR 38.901 V17.0.0 (valores como em ``docs/specs/shadowing.md``).

* σ_SF [dB]: Tab. 7.4.1-1 (LOS/NLOS, NLOS opcional) e Tab. 7.5-6 (coluna O2I).
* Distâncias de correlação horizontal [m] dos parâmetros de grande escala: Tab. 7.5-6.
* Distância de breakpoint LOS do RMa: Tab. 7.4.1-1 nota 5, d_BP = 2π h_BS h_UT f_c / c.

Nomes de cenários: ``uma``, ``umi`` (Street Canyon), ``rma``, ``inh_office``. Estados: ``"LOS"``, ``"NLOS"``,
``"O2I"`` (índice 0, 1, 2).
"""

from __future__ import annotations

import math

SCENARIOS = ("uma", "umi", "rma", "inh_office")
STATES = ("LOS", "NLOS", "O2I")
LOS, NLOS, O2I = 0, 1, 2
SPEED_OF_LIGHT = 299_792_458.0

#: σ_SF [dB]. RMa LOS is (d2D <= d_BP, d2D > d_BP); ``None`` = not applicable.
# PT: σ_SF [dB]. RMa LOS é (d2D <= d_BP, d2D > d_BP); ``None`` = não se aplica.
SIGMA_SF_DB: dict[str, dict[str, float | tuple[float, float] | None]] = {
    "uma": {"LOS": 4.0, "NLOS": 6.0, "O2I": 7.0, "NLOS_opt": 7.8},
    "umi": {"LOS": 4.0, "NLOS": 7.82, "O2I": 7.0, "NLOS_opt": 8.2},
    "rma": {"LOS": (4.0, 6.0), "NLOS": 8.0, "O2I": 8.0, "NLOS_opt": None},
    "inh_office": {"LOS": 3.0, "NLOS": 8.03, "O2I": None, "NLOS_opt": 8.29},
}

#: Horizontal correlation distance [m] per LSP (Tab. 7.5-6). ``None`` = N/A.
# PT: Distância de correlação horizontal [m] por LSP (Tab. 7.5-6). ``None`` = N/A.
DCOR_M: dict[str, dict[str, dict[str, float | None]]] = {
    "umi": {
        "LOS": {"DS": 7, "ASD": 8, "ASA": 8, "SF": 10, "K": 15, "ZSA": 12, "ZSD": 12},
        "NLOS": {"DS": 10, "ASD": 10, "ASA": 9, "SF": 13, "K": None, "ZSA": 10, "ZSD": 10},
        "O2I": {"DS": 10, "ASD": 11, "ASA": 17, "SF": 7, "K": None, "ZSA": 25, "ZSD": 25},
    },
    "uma": {
        "LOS": {"DS": 30, "ASD": 18, "ASA": 15, "SF": 37, "K": 12, "ZSA": 15, "ZSD": 15},
        "NLOS": {"DS": 40, "ASD": 50, "ASA": 50, "SF": 50, "K": None, "ZSA": 50, "ZSD": 50},
        "O2I": {"DS": 10, "ASD": 11, "ASA": 17, "SF": 7, "K": None, "ZSA": 25, "ZSD": 25},
    },
    "rma": {
        "LOS": {"DS": 50, "ASD": 25, "ASA": 35, "SF": 37, "K": 40, "ZSA": 15, "ZSD": 15},
        "NLOS": {"DS": 36, "ASD": 30, "ASA": 40, "SF": 120, "K": None, "ZSA": 50, "ZSD": 50},
        "O2I": {"DS": 36, "ASD": 30, "ASA": 40, "SF": 120, "K": None, "ZSA": 50, "ZSD": 50},
    },
    "inh_office": {
        "LOS": {"DS": 8, "ASD": 7, "ASA": 5, "SF": 10, "K": 4, "ZSA": 4, "ZSD": 4},
        "NLOS": {"DS": 5, "ASD": 3, "ASA": 3, "SF": 6, "K": None, "ZSA": 4, "ZSD": 4},
    },
}


def rma_breakpoint_m(h_bs_m: float, h_ut_m: float, fc_hz: float) -> float:
    """RMa breakpoint distance d_BP = 2π h_BS h_UT f_c / c (Tab. 7.4.1-1 note 5).

    PT-BR: Distância de breakpoint do RMa d_BP = 2π h_BS h_UT f_c / c (Tab. 7.4.1-1 nota 5).
    """
    return 2.0 * math.pi * h_bs_m * h_ut_m * fc_hz / SPEED_OF_LIGHT


def sigma_sf_db(scenario: str, state: str, *, beyond_breakpoint: bool = False, optional: bool = False) -> float:
    """σ_SF [dB] for a scenario/state (O2I falls back to NLOS where N/A, e.g. InH).

    PT-BR: σ_SF [dB] para um cenário/estado (O2I recai em NLOS onde N/A, p.ex. InH).
    """
    tab = SIGMA_SF_DB[scenario]
    if state == "O2I" and tab["O2I"] is None:
        state = "NLOS"
    if state == "NLOS" and optional and tab["NLOS_opt"] is not None:
        state = "NLOS_opt"
    v = tab[state]
    if isinstance(v, tuple):
        return v[1] if beyond_breakpoint else v[0]
    assert v is not None
    return float(v)


def dcor_m(scenario: str, state: str, lsp: str = "SF") -> float:
    """Correlation distance [m] of ``lsp`` (O2I falls back to NLOS where N/A, e.g. InH).

    PT-BR: Distância de correlação [m] de ``lsp`` (O2I recai em NLOS onde N/A, p.ex. InH).
    """
    tab = DCOR_M[scenario]
    if state not in tab:
        state = "NLOS"
    v = tab[state][lsp]
    if v is None:
        raise KeyError(f"{lsp} correlation distance not applicable for {scenario}/{state}")
    return float(v)
