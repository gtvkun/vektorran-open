"""Tapped-delay-line profiles of 3GPP TR 38.901 V17.0.0 §7.7.2 (Tab. 7.7.2-1..5) and the
delay-spread statistics of Tab. 7.5-6 needed to scale them (§7.7.3, eq. 7.7-1).

Each profile is a :class:`TdlProfile` with *normalized* delays (multiply by the desired
DS in seconds), linear powers normalized to a total of 1 (the tables themselves do not
sum to 0 dB) and, for TDL-D/E, the specular LOS component at the first tap's delay.

PT-BR: Perfis tapped-delay-line da 3GPP TR 38.901 V17.0.0 §7.7.2 (Tab. 7.7.2-1..5) e as estatísticas de
espalhamento de atraso da Tab. 7.5-6 necessárias para escaloná-los (§7.7.3, eq. 7.7-1).

Cada perfil é um :class:`TdlProfile` com atrasos *normalizados* (multiplicar pelo DS desejado em segundos),
potências lineares normalizadas para total 1 (as próprias tabelas não somam 0 dB) e, para TDL-D/E, a componente
LOS especular no atraso do primeiro tap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# (normalized delay, power dB) — Tab. 7.7.2-1 (A), -2 (B), -3 (C): all taps Rayleigh.
# PT: (atraso normalizado, potência dB) — Tab. 7.7.2-1 (A), -2 (B), -3 (C): todos os taps Rayleigh.
_TDL_A = [
    (0.0000, -13.4), (0.3819, 0.0), (0.4025, -2.2), (0.5868, -4.0), (0.4610, -6.0), (0.5375, -8.2),
    (0.6708, -9.9), (0.5750, -10.5), (0.7618, -7.5), (1.5375, -15.9), (1.8978, -6.6), (2.2242, -16.7),
    (2.1718, -12.4), (2.4942, -15.2), (2.5119, -10.8), (3.0582, -11.3), (4.0810, -12.7), (4.4579, -16.2),
    (4.5695, -18.3), (4.7966, -18.9), (5.0066, -16.6), (5.3043, -19.9), (9.6586, -29.7),
]  # fmt: skip
_TDL_B = [
    (0.0000, 0.0), (0.1072, -2.2), (0.2155, -4.0), (0.2095, -3.2), (0.2870, -9.8), (0.2986, -1.2),
    (0.3752, -3.4), (0.5055, -5.2), (0.3681, -7.6), (0.3697, -3.0), (0.5700, -8.9), (0.5283, -9.0),
    (1.1021, -4.8), (1.2756, -5.7), (1.5474, -7.5), (1.7842, -1.9), (2.0169, -7.6), (2.8294, -12.2),
    (3.0219, -9.8), (3.6187, -11.4), (4.1067, -14.9), (4.2790, -9.2), (4.7834, -11.3),
]  # fmt: skip
_TDL_C = [
    (0.0, -4.4), (0.2099, -1.2), (0.2219, -3.5), (0.2329, -5.2), (0.2176, -2.5), (0.6366, 0.0),
    (0.6448, -2.2), (0.6560, -3.9), (0.6584, -7.4), (0.7935, -7.1), (0.8213, -10.7), (0.9336, -11.1),
    (1.2285, -5.1), (1.3083, -6.8), (2.1704, -8.7), (2.7105, -13.2), (4.2589, -13.9), (4.6003, -13.9),
    (5.4902, -15.8), (5.6077, -17.1), (6.3065, -16.0), (6.6374, -15.7), (7.0427, -21.6), (8.6523, -22.8),
]  # fmt: skip
# Tab. 7.7.2-4 (D) and -5 (E): first entry = LOS (specular) power at delay 0; the
# remaining list = Rayleigh taps (the first of them also at delay 0).
# PT: Tab. 7.7.2-4 (D) e -5 (E): primeira entrada = potência LOS (especular) no atraso 0; a lista restante = taps de
# Rayleigh (o primeiro deles também no atraso 0).
_TDL_D_LOS = -0.2
_TDL_D = [
    (0.0, -13.5), (0.035, -18.8), (0.612, -21.0), (1.363, -22.8), (1.405, -17.9), (1.804, -20.1),
    (2.596, -21.9), (1.775, -22.9), (4.042, -27.8), (7.937, -23.6), (9.424, -24.8), (9.708, -30.0),
    (12.525, -27.7),
]  # fmt: skip
_TDL_E_LOS = -0.03
_TDL_E = [
    (0.0, -22.03), (0.5133, -15.8), (0.5440, -18.1), (0.5630, -19.8), (0.5440, -22.9), (0.7112, -22.4),
    (1.9092, -18.6), (1.9293, -20.8), (1.9589, -22.6), (2.6426, -22.3), (3.7136, -25.6), (5.4524, -20.2),
    (12.0034, -29.8), (20.6519, -29.2),
]  # fmt: skip

PROFILE_NAMES = ("A", "B", "C", "D", "E", "flat")


@dataclass(frozen=True)
class TdlProfile:
    """Normalized TDL: ``delays`` [L] (unit DS), ``powers`` [L] linear Rayleigh tap powers,
    ``los_power`` linear specular power at ``delays[0]`` (0 for NLOS). Total power = 1.

    PT-BR: TDL normalizado: ``delays`` [L] (DS unitário), ``powers`` [L] potências lineares dos taps de Rayleigh,
    ``los_power`` potência especular linear em ``delays[0]`` (0 para NLOS). Potência total = 1.
    """

    name: str
    delays: np.ndarray
    powers: np.ndarray
    los_power: float = 0.0

    @property
    def n_taps(self) -> int:
        return int(self.delays.size)

    def rms_delay_spread(self) -> float:
        """RMS delay spread of the normalized profile (LOS included at its delay).

        PT-BR: Espalhamento de atraso RMS do perfil normalizado (LOS incluído no seu atraso).
        """
        p = np.append(self.powers, self.los_power)
        d = np.append(self.delays, self.delays[0])
        p = p / p.sum()
        m = float(np.sum(p * d))
        return math.sqrt(max(float(np.sum(p * d * d)) - m * m, 0.0))

    def k_factor_db(self) -> float:
        """K_model = P_LOS − 10log10(Σ Rayleigh powers) (eq. 7.7.6-1); −inf for NLOS.

        PT-BR: K_model = P_LOS − 10log10(Σ potências de Rayleigh) (eq. 7.7.6-1); −inf para NLOS.
        """
        if self.los_power <= 0:
            return -math.inf
        return 10 * math.log10(self.los_power) - 10 * math.log10(float(self.powers.sum()))


def _raw(name: str) -> tuple[np.ndarray, np.ndarray, float | None]:
    tabs = {"A": (_TDL_A, None), "B": (_TDL_B, None), "C": (_TDL_C, None), "D": (_TDL_D, _TDL_D_LOS),
            "E": (_TDL_E, _TDL_E_LOS), "flat": ([(0.0, 0.0)], None)}  # fmt: skip
    taps, los_db = tabs[name]
    arr = np.asarray(taps, dtype=float)
    return arr[:, 0].copy(), arr[:, 1].copy(), los_db


def raw_table_total_db(name: str) -> float:
    """Total power [dB] of a table as published (before normalization).

    PT-BR: Potência total [dB] de uma tabela como publicada (antes da normalização).
    """
    _, p_db, los_db = _raw(name)
    tot = float(np.sum(10 ** (p_db / 10)))
    if los_db is not None:
        tot += 10 ** (los_db / 10)
    return 10 * math.log10(tot)


def tdl_profile(name: str, k_desired_db: float | None = None) -> TdlProfile:
    """Normalized TDL profile ``name`` in A..E (or ``flat``: one Rayleigh tap).

    With ``k_desired_db`` (TDL-D/E only, §7.7.6 eq. 7.7.6-2) the Rayleigh taps are rescaled
    ``P_n,scaled = P_n,model − K_desired + K_model`` and the delays divided by the new RMS
    delay spread (so the profile keeps unit DS).

    PT-BR: Perfil TDL normalizado ``name`` em A..E (ou ``flat``: um tap de Rayleigh).

    Com ``k_desired_db`` (apenas TDL-D/E, §7.7.6 eq. 7.7.6-2) os taps de Rayleigh são reescalonados
    ``P_n,scaled = P_n,model − K_desired + K_model`` e os atrasos divididos pelo novo espalhamento de atraso RMS
    (para que o perfil mantenha DS unitário).
    """
    if name not in PROFILE_NAMES:
        raise ValueError(f"unknown TDL profile {name!r}")
    d, p_db, los_db = _raw(name)
    los_lin = 0.0 if los_db is None else 10 ** (los_db / 10)
    if k_desired_db is not None and los_db is not None:
        k_model = los_db - 10 * math.log10(float(np.sum(10 ** (p_db / 10))))
        p_db = p_db - k_desired_db + k_model
    p = 10 ** (p_db / 10)
    tot = p.sum() + los_lin
    prof = TdlProfile(name, d, p / tot, los_lin / tot)
    if k_desired_db is not None and los_db is not None:
        ds = prof.rms_delay_spread()
        prof = TdlProfile(name, d / ds, prof.powers, prof.los_power)
    return prof


# ------------------------------------------------------------------------------ DS (Tab. 7.5-6)
def ds_lognormal_params(scenario: str, state: str, fc_ghz: float) -> tuple[float, float]:
    """(µ_lgDS, σ_lgDS) with DS in seconds (TR 38.901 Tab. 7.5-6 Part 1).

    Frequency rules: UMa and InH use fc = 6 GHz below 6 GHz (notes 6); UMi uses fc = 2 GHz
    below 2 GHz (note 7). ``state`` in LOS/NLOS/O2I (O2I of InH falls back to NLOS).

    PT-BR: (µ_lgDS, σ_lgDS) com DS em segundos (TR 38.901 Tab. 7.5-6 Parte 1).

    Regras de frequência: UMa e InH usam fc = 6 GHz abaixo de 6 GHz (nota 6); UMi usa fc = 2 GHz abaixo de 2 GHz
    (nota 7). ``state`` em LOS/NLOS/O2I (O2I de InH recai em NLOS).
    """
    if scenario == "uma":
        f = max(fc_ghz, 6.0)
        lf = math.log10(f)
        return {"LOS": (-6.955 - 0.0963 * lf, 0.66), "NLOS": (-6.28 - 0.204 * lf, 0.39), "O2I": (-6.62, 0.32)}[state]
    if scenario == "umi":
        f = max(fc_ghz, 2.0)
        lf1 = math.log10(1 + f)
        return {
            "LOS": (-0.24 * lf1 - 7.14, 0.38),
            "NLOS": (-0.24 * lf1 - 6.83, 0.16 * lf1 + 0.28),
            "O2I": (-6.62, 0.32),
        }[state]
    if scenario == "rma":
        return {"LOS": (-7.49, 0.55), "NLOS": (-7.43, 0.48), "O2I": (-7.47, 0.24)}[state]
    if scenario == "inh_office":
        f = max(fc_ghz, 6.0)
        lf1 = math.log10(1 + f)
        if state == "LOS":
            return (-0.01 * lf1 - 7.692, 0.18)
        return (-0.28 * lf1 - 7.173, 0.10 * lf1 + 0.055)
    raise ValueError(f"unknown scenario {scenario!r}")
