"""Large-scale parameter (LSP) statistics of 3GPP TR 38.901 V17.0.0 (values as transcribed in
``docs/specs/fading.md`` §3.2 and ``docs/specs/shadowing.md`` §5.2).

* Log-normal parameters (µ_lgX, σ_lgX) of DS [s], ASD, ASA, ZSA [deg] and the Ricean K-factor
  (µ_K, σ_K) [dB]: Tab. 7.5-6 Parts 1 and 2.
* ZSD log-normal parameters and the ZOD offset: Tab. 7.5-7 (UMa), 7.5-8 (UMi), 7.5-9 (RMa),
  7.5-10 (InH-Office); they depend on the link (d2D, h_UT, h_BS).
* Cross-correlation matrices in the order of §7.5 step 4:
  ``s_M = [SF, K, DS, ASD, ASA, ZSD, ZSA]`` (K rows/columns only for LOS).

Frequency rules (Tab. 7.5-6 notes 6/7, Tab. 7.5-7..10 note 4): UMa and InH use fc = 6 GHz below
6 GHz; UMi uses fc = 2 GHz below 2 GHz. fc in GHz, angles in degrees, d2D in metres.

An optional ``version="2016"`` (:data:`TABLE_VERSIONS`) selects the TR 38.900 V14.0.0 values of
the 2016 calibration campaigns (UMa/UMi O2I column and InH-Office column; calibration only).

PT-BR: Estatísticas dos parâmetros de grande escala (LSP) da 3GPP TR 38.901 V17.0.0 (valores como transcritos em
``docs/specs/fading.md`` §3.2 e ``docs/specs/shadowing.md`` §5.2).

* Parâmetros log-normais (µ_lgX, σ_lgX) de DS [s], ASD, ASA, ZSA [graus] e o fator K de Rice (µ_K, σ_K) [dB]:
  Tab. 7.5-6 Partes 1 e 2.
* Parâmetros log-normais de ZSD e o offset de ZOD: Tab. 7.5-7 (UMa), 7.5-8 (UMi), 7.5-9 (RMa), 7.5-10
  (InH-Office); dependem do enlace (d2D, h_UT, h_BS).
* Matrizes de correlação cruzada na ordem do passo 4 da §7.5: ``s_M = [SF, K, DS, ASD, ASA, ZSD, ZSA]``
  (linhas/colunas de K só para LOS).

Regras de frequência (Tab. 7.5-6 notas 6/7, Tab. 7.5-7..10 nota 4): UMa e InH usam fc = 6 GHz abaixo de 6 GHz;
UMi usa fc = 2 GHz abaixo de 2 GHz. fc em GHz, ângulos em graus, d2D em metros.

Um ``version="2016"`` opcional (:data:`TABLE_VERSIONS`) seleciona os valores da TR 38.900 V14.0.0 das campanhas de
calibração de 2016 (coluna O2I de UMa/UMi e coluna InH-Office; só para calibração).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

#: LSP order of the correlated vector (TR 38.901 §7.5 step 4).
# PT: Ordem dos LSPs no vetor correlacionado (TR 38.901 §7.5 passo 4).
LSP_ORDER: tuple[str, ...] = ("SF", "K", "DS", "ASD", "ASA", "ZSD", "ZSA")
STATES: tuple[str, ...] = ("LOS", "NLOS", "O2I")


def _fc(scenario: str, fc_ghz: float) -> float:
    if scenario in ("uma", "inh_office"):
        return max(fc_ghz, 6.0)
    if scenario == "umi":
        return max(fc_ghz, 2.0)
    return fc_ghz


def lognormal_params(scenario: str, state: str, fc_ghz: float, version: str = "v17") -> dict[str, tuple[float, float]]:
    """(µ_lgX, σ_lgX) for X in DS (s), ASD, ASA, ZSA (deg) — Tab. 7.5-6.

    ``state`` in LOS/NLOS/O2I (InH has no O2I column: falls back to NLOS). ``version`` is a
    :data:`TABLE_VERSIONS` entry; ``"2016"`` changes only the InH-Office values (TR 38.900
    V14.0.0 Tab. 7.5-6 Part-2).

    PT-BR: (µ_lgX, σ_lgX) para X em DS (s), ASD, ASA, ZSA (graus) — Tab. 7.5-6.

    ``state`` em LOS/NLOS/O2I (InH não tem coluna O2I: recai em NLOS). ``version`` é uma entrada de
    :data:`TABLE_VERSIONS`; ``"2016"`` muda só os valores de InH-Office (TR 38.900 V14.0.0 Tab. 7.5-6 Parte 2).
    """
    _check_version(version)
    f = _fc(scenario, fc_ghz)
    if scenario == "umi":
        L = math.log10(1.0 + f)
        tab = {
            "LOS": {
                "DS": (-0.24 * L - 7.14, 0.38),
                "ASD": (-0.05 * L + 1.21, 0.41),
                "ASA": (-0.08 * L + 1.73, 0.014 * L + 0.28),
                "ZSA": (-0.1 * L + 0.73, -0.04 * L + 0.34),
            },
            "NLOS": {
                "DS": (-0.24 * L - 6.83, 0.16 * L + 0.28),
                "ASD": (-0.23 * L + 1.53, 0.11 * L + 0.33),
                "ASA": (-0.08 * L + 1.81, 0.05 * L + 0.3),
                "ZSA": (-0.04 * L + 0.92, -0.07 * L + 0.41),
            },
            "O2I": {"DS": (-6.62, 0.32), "ASD": (1.25, 0.42), "ASA": (1.76, 0.16), "ZSA": (1.01, 0.43)},
        }
    elif scenario == "uma":
        lf = math.log10(f)
        tab = {
            "LOS": {
                "DS": (-6.955 - 0.0963 * lf, 0.66),
                "ASD": (1.06 + 0.1114 * lf, 0.28),
                "ASA": (1.81, 0.20),
                "ZSA": (0.95, 0.16),
            },
            "NLOS": {
                "DS": (-6.28 - 0.204 * lf, 0.39),
                "ASD": (1.5 - 0.1144 * lf, 0.28),
                "ASA": (2.08 - 0.27 * lf, 0.11),
                "ZSA": (-0.3236 * lf + 1.512, 0.16),
            },
            "O2I": {"DS": (-6.62, 0.32), "ASD": (1.25, 0.42), "ASA": (1.76, 0.16), "ZSA": (1.01, 0.43)},
        }
    elif scenario == "rma":
        tab = {
            "LOS": {"DS": (-7.49, 0.55), "ASD": (0.90, 0.38), "ASA": (1.52, 0.24), "ZSA": (0.47, 0.40)},
            "NLOS": {"DS": (-7.43, 0.48), "ASD": (0.95, 0.45), "ASA": (1.52, 0.13), "ZSA": (0.58, 0.37)},
            "O2I": {"DS": (-7.47, 0.24), "ASD": (0.67, 0.18), "ASA": (1.66, 0.21), "ZSA": (0.93, 0.22)},
        }
    elif scenario == "inh_office":
        L = math.log10(1.0 + f)
        tab = {
            "LOS": {
                "DS": (-0.01 * L - 7.692, 0.18),
                "ASD": (1.60, 0.18),
                "ASA": (-0.19 * L + 1.781, 0.12 * L + 0.119),
                "ZSA": (-0.26 * L + 1.44, -0.04 * L + 0.264),
            },
            "NLOS": {
                "DS": (-0.28 * L - 7.173, 0.10 * L + 0.055),
                "ASD": (1.62, 0.25),
                "ASA": (-0.11 * L + 1.863, 0.12 * L + 0.059),
                "ZSA": (-0.15 * L + 1.387, -0.09 * L + 0.746),
            },
        }
        if version == "2016":
            # TR 38.900 V14.0.0 (June 2016) Tab. 7.5-6 Part-2, Indoor-Office
            # PT: TR 38.900 V14.0.0 (junho de 2016) Tab. 7.5-6 Parte 2, Indoor-Office
            tab = {
                "LOS": {
                    "DS": (-0.01 * L - 7.79, -0.16 * L + 0.50),
                    "ASD": (1.60, 0.18),
                    "ASA": (-0.19 * L + 1.86, 0.12 * L),
                    "ZSA": (-0.26 * L + 1.21, -0.04 * L + 0.17),
                },
                "NLOS": {
                    "DS": (-0.28 * L - 7.29, 0.10 * L + 0.11),
                    "ASD": (1.49, 0.17),
                    "ASA": (-0.11 * L + 1.80, 0.12 * L),
                    "ZSA": (-0.15 * L + 1.04, -0.09 * L + 0.24),
                },
            }
        tab["O2I"] = tab["NLOS"]
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    return tab[state]


#: (µ_K, σ_K) [dB] of LOS links (Tab. 7.5-6).
# PT: (µ_K, σ_K) [dB] de enlaces LOS (Tab. 7.5-6).
K_FACTOR_DB: dict[str, tuple[float, float]] = {
    "umi": (9.0, 5.0),
    "uma": (9.0, 3.5),
    "rma": (7.0, 4.0),
    "inh_office": (7.0, 4.0),
}


def k_factor_db(scenario: str, fc_ghz: float, version: str = "v17") -> tuple[float, float]:
    """(µ_K, σ_K) [dB] of LOS links (Tab. 7.5-6). With ``version="2016"`` InH-Office uses the
    frequency-dependent K of TR 38.900 V14.0.0 (µ_K = 0.84 log10(1+fc) + 2.12,
    σ_K = −0.58 log10(1+fc) + 6.19); every other case is :data:`K_FACTOR_DB`.

    PT-BR: (µ_K, σ_K) [dB] de enlaces LOS (Tab. 7.5-6). Com ``version="2016"`` o InH-Office usa o K dependente
    da frequência da TR 38.900 V14.0.0 (µ_K = 0,84 log10(1+fc) + 2,12, σ_K = −0,58 log10(1+fc) + 6,19); todos os
    outros casos são :data:`K_FACTOR_DB`.
    """
    _check_version(version)
    if version == "2016" and scenario == "inh_office":
        L = math.log10(1.0 + _fc(scenario, fc_ghz))
        return 0.84 * L + 2.12, -0.58 * L + 6.19
    return K_FACTOR_DB[scenario]


def zsd_params(
    scenario: str,
    los: np.ndarray,
    d2d_m: np.ndarray,
    h_ut_m: np.ndarray,
    h_bs_m: np.ndarray,
    fc_ghz: float,
    o2i: np.ndarray | None = None,
    version: str = "v17",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(µ_lgZSD, σ_lgZSD, µ_offset,ZOD [deg]) per link (Tab. 7.5-7..10).

    ``los`` is the LOS state of the (outdoor part of the) link (note 5: O2I links use the
    parameters of the outdoor LOS/NLOS state, except RMa which has its own O2I column).
    ``version="2016"`` changes only InH-Office (TR 38.900 V14.0.0 Tab. 7.5-10).

    PT-BR: (µ_lgZSD, σ_lgZSD, µ_offset,ZOD [graus]) por enlace (Tab. 7.5-7..10).

    ``los`` é o estado LOS da parte (externa) do enlace (nota 5: enlaces O2I usam os parâmetros do estado LOS/NLOS
    externo, exceto RMa, que tem coluna O2I própria). ``version="2016"`` muda só o InH-Office (TR 38.900 V14.0.0
    Tab. 7.5-10).
    """
    _check_version(version)
    los = np.asarray(los, dtype=bool)
    d2d = np.asarray(d2d_m, dtype=float)
    hut = np.asarray(h_ut_m, dtype=float)
    hbs = np.asarray(h_bs_m, dtype=float)
    d2d, hut, hbs, los = np.broadcast_arrays(d2d, hut, hbs, los)
    o2i_b = np.zeros(los.shape, dtype=bool) if o2i is None else np.broadcast_to(np.asarray(o2i, dtype=bool), los.shape)
    if scenario == "uma":
        f = max(fc_ghz, 6.0)
        lf = math.log10(f)
        mu = np.where(
            los,
            np.maximum(-0.5, -2.1 * d2d / 1000 - 0.01 * (hut - 1.5) + 0.75),
            np.maximum(-0.5, -2.1 * d2d / 1000 - 0.01 * (hut - 1.5) + 0.9),
        )
        sg = np.where(los, 0.40, 0.49)
        a = 0.208 * lf - 0.782
        b = 25.0
        c = -0.13 * lf + 2.03
        e = 7.66 * lf - 5.96
        off_n = e - 10 ** (a * np.log10(np.maximum(b, d2d)) + c - 0.07 * (hut - 1.5))
        off = np.where(los, 0.0, off_n)
    elif scenario == "umi":
        mu = np.where(
            los,
            np.maximum(-0.21, -14.8 * d2d / 1000 + 0.01 * np.abs(hut - hbs) + 0.83),
            np.maximum(-0.5, -3.1 * d2d / 1000 + 0.01 * np.maximum(hut - hbs, 0.0) + 0.2),
        )
        sg = np.full(los.shape, 0.35)
        off = np.where(los, 0.0, -(10 ** (-1.5 * np.log10(np.maximum(10.0, d2d)) + 3.3)))
    elif scenario == "rma":
        nl = ~los | o2i_b
        mu = np.where(
            nl,
            np.maximum(-1.0, -0.19 * d2d / 1000 - 0.01 * (hut - 1.5) + 0.28),
            np.maximum(-1.0, -0.17 * d2d / 1000 - 0.01 * (hut - 1.5) + 0.22),
        )
        sg = np.where(nl, 0.30, 0.34)
        # arctan taken in radians and converted to degrees (TR 38.901 V17.0.0 Tab. 7.5-9, eq. 7.5-19)
        # PT: arctan tomado em radianos e convertido para graus (TR 38.901 V17.0.0 Tab. 7.5-9, eq. 7.5-19)
        dd = np.maximum(d2d, 1e-3)
        off_n = np.degrees(np.arctan((35.0 - 3.5) / dd) - np.arctan((35.0 - 1.5) / dd))
        off = np.where(nl, off_n, 0.0)
    elif scenario == "inh_office":
        f = max(fc_ghz, 6.0)
        L = math.log10(1.0 + f)
        if version == "2016":
            # TR 38.900 V14.0.0 Tab. 7.5-10 / PT: TR 38.900 V14.0.0 Tab. 7.5-10
            mu = np.where(los, -1.43 * L + 2.25, 1.37)
            sg = np.where(los, 0.13 * L + 0.15, 0.38)
        else:
            mu = np.where(los, -1.43 * L + 2.228, 1.08)
            sg = np.where(los, 0.13 * L + 0.30, 0.36)
        off = np.zeros(los.shape)
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    return np.asarray(mu, dtype=float), np.asarray(sg, dtype=float), np.asarray(off, dtype=float)


# ----------------------------------------------------------------------------- cross-correlation / correlação cruzada
_PAIRS = (
    ("ASD", "DS"), ("ASA", "DS"), ("ASA", "SF"), ("ASD", "SF"), ("DS", "SF"), ("ASD", "ASA"),
    ("ASD", "K"), ("ASA", "K"), ("DS", "K"), ("SF", "K"),
    ("ZSD", "SF"), ("ZSA", "SF"), ("ZSD", "K"), ("ZSA", "K"), ("ZSD", "DS"), ("ZSA", "DS"),
    ("ZSD", "ASD"), ("ZSA", "ASD"), ("ZSD", "ASA"), ("ZSA", "ASA"), ("ZSD", "ZSA"),
)  # fmt: skip
_N = None  # N/A (K pairs of NLOS/O2I) / PT: N/A (pares com K em NLOS/O2I)
# Tab. 7.5-6, one tuple per (scenario, state) in the order of _PAIRS.
# PT: Tab. 7.5-6, uma tupla por (cenário, estado) na ordem de _PAIRS.
_XCORR: dict[tuple[str, str], tuple[float | None, ...]] = {
    ("umi", "LOS"): (0.5, 0.8, -0.4, -0.5, -0.4, 0.4, -0.2, -0.3, -0.7, 0.5,
                     0, 0, 0, 0, 0, 0.2, 0.5, 0.3, 0, 0, 0),
    ("umi", "NLOS"): (0, 0.4, -0.4, 0, -0.7, 0, _N, _N, _N, _N,
                      0, 0, _N, _N, -0.5, 0, 0.5, 0.5, 0, 0.2, 0),
    ("umi", "O2I"): (0.4, 0.4, 0, 0.2, -0.5, 0, _N, _N, _N, _N,
                     0, 0, _N, _N, -0.6, -0.2, -0.2, 0, 0, 0.5, 0.5),
    ("uma", "LOS"): (0.4, 0.8, -0.5, -0.5, -0.4, 0, 0, -0.2, -0.4, 0,
                     0, -0.8, 0, 0, -0.2, 0, 0.5, 0, -0.3, 0.4, 0),
    ("uma", "NLOS"): (0.4, 0.6, 0, -0.6, -0.4, 0.4, _N, _N, _N, _N,
                      0, -0.4, _N, _N, -0.5, 0, 0.5, -0.1, 0, 0, 0),
    ("uma", "O2I"): (0.4, 0.4, 0, 0.2, -0.5, 0, _N, _N, _N, _N,
                     0, 0, _N, _N, -0.6, -0.2, -0.2, 0, 0, 0.5, 0.5),
    ("rma", "LOS"): (0, 0, 0, 0, -0.5, 0, 0, 0, 0, 0,
                     0.01, -0.17, 0, -0.02, -0.05, 0.27, 0.73, -0.14, -0.20, 0.24, -0.07),
    ("rma", "NLOS"): (-0.4, 0, 0, 0.6, -0.5, 0, _N, _N, _N, _N,
                      -0.04, -0.25, _N, _N, -0.10, -0.40, 0.42, -0.27, -0.18, 0.26, -0.27),
    ("rma", "O2I"): (0, 0, 0, 0, 0, -0.7, _N, _N, _N, _N,
                     0, 0, _N, _N, 0, 0, 0.66, 0.47, -0.55, -0.22, 0),
    ("inh_office", "LOS"): (0.6, 0.8, -0.5, -0.4, -0.8, 0.4, 0, 0, -0.5, 0.5,
                            0.2, 0.3, 0, 0.1, 0.1, 0.2, 0.5, 0, 0, 0.5, 0),
    ("inh_office", "NLOS"): (0.4, 0, -0.4, 0, -0.5, 0, _N, _N, _N, _N,
                             0, 0, _N, _N, -0.27, -0.06, 0.35, 0.23, -0.08, 0.43, 0.42),
}  # fmt: skip


#: Table versions: ``"v17"`` (TR 38.901 V17.0.0, default) and ``"2016"`` (TR 38.900 V14.0.0, June
#: 2016, the parameter set of the RAN1#85 calibration campaigns R1-165974/R1-165975; calibration
#: only). They differ in the O2I column of UMa/UMi (cross-correlations below, cluster ASA/ZSA in
#: ``fading/cluster_tables.py``) and in the whole InH-Office column (LSP statistics, K-factor,
#: ZSD, cross-correlations, cluster parameters, LSP correlation distances).
#: PT: Versões das tabelas: ``"v17"`` (TR 38.901 V17.0.0, padrão) e ``"2016"`` (TR 38.900 V14.0.0, junho
#: de 2016, conjunto usado nas campanhas de calibração do RAN1#85; só para calibração). Diferem na coluna O2I
#: de UMa/UMi e em toda a coluna InH-Office.
TABLE_VERSIONS: tuple[str, ...] = ("v17", "2016")
_O2I_2016 = (0.4, 0, 0.53, 0, -0.5, 0, _N, _N, _N, _N,
             0, 0.4, _N, _N, 0, -0.53, 0, 0.42, 0, 0, 0)  # fmt: skip
# TR 38.900 V14.0.0 Tab. 7.5-6 Part-2, InH-Office (signs as printed; the LOS matrix is not
# positive definite, see cholesky_factor).
# PT: TR 38.900 V14.0.0 Tab. 7.5-6 Parte 2, InH-Office (sinais como impressos; a matriz LOS não é
# positiva definida, ver cholesky_factor).
_XCORR_2016: dict[tuple[str, str], tuple[float | None, ...]] = {
    ("umi", "O2I"): _O2I_2016,
    ("uma", "O2I"): _O2I_2016,
    ("inh_office", "LOS"): (0.6, 0.8, 0.5, 0.4, 0.8, 0.4, 0, 0, -0.5, 0.5,
                            0.2, -0.1, 0, 0.1, 0.1, 0.2, 0.2, 0.2, 0.1, 0.3, 0.2),
    ("inh_office", "NLOS"): (0.4, 0, 0.4, 0, 0.5, 0, _N, _N, _N, _N,
                             0, -0.1, _N, _N, -0.1, -0.1, 0.3, 0.2, 0.1, 0, 0.4),
}  # fmt: skip


def _check_version(version: str) -> None:
    if version not in TABLE_VERSIONS:
        raise ValueError(f"unknown table version {version!r}; expected one of {TABLE_VERSIONS}")


def _state_key(scenario: str, state: str) -> tuple[str, str]:
    if scenario == "inh_office" and state == "O2I":
        state = "NLOS"
    return scenario, state


@lru_cache(maxsize=64)
def correlation_matrix(scenario: str, state: str, version: str = "v17") -> np.ndarray:
    """7×7 cross-correlation matrix in :data:`LSP_ORDER` (K row/column = identity for
    NLOS/O2I, where K does not exist). Read-only.

    PT-BR: Matriz de correlação cruzada 7×7 em :data:`LSP_ORDER` (linha/coluna de K = identidade para NLOS/O2I, onde K
    não existe). Somente leitura.
    """
    _check_version(version)
    key = _state_key(scenario, state)
    vals = _XCORR_2016.get(key, _XCORR[key]) if version == "2016" else _XCORR[key]
    idx = {n: i for i, n in enumerate(LSP_ORDER)}
    c = np.eye(len(LSP_ORDER))
    for (a, b), v in zip(_PAIRS, vals, strict=True):
        if v is None:
            continue
        c[idx[a], idx[b]] = c[idx[b], idx[a]] = float(v)
    c.flags.writeable = False
    return c


def active_lsps(state: str) -> tuple[int, ...]:
    """Indices (into :data:`LSP_ORDER`) of the LSPs that exist in ``state`` (K only in LOS).

    PT-BR: Índices (em :data:`LSP_ORDER`) dos LSPs que existem em ``state`` (K só em LOS).
    """
    return tuple(range(7)) if state == "LOS" else (0, 2, 3, 4, 5, 6)


@lru_cache(maxsize=64)
def cholesky_factor(scenario: str, state: str, version: str = "v17") -> np.ndarray:
    """Lower-triangular L with L Lᵀ = C (7×7; K row zero-mixing for NLOS/O2I). Read-only.

    Every ``"v17"`` matrix is positive definite. The ``"2016"`` InH-Office LOS matrix as printed
    in TR 38.900 V14.0.0 is not (smallest eigenvalue ≈ −0.29); it is replaced by the nearest
    positive-definite correlation matrix (eigenvalues clipped at 1e-3, unit diagonal restored), as
    a simulator must do to draw from it.

    PT-BR: L triangular inferior com L Lᵀ = C (7×7; linha de K sem mistura para NLOS/O2I). Somente leitura.

    Toda matriz ``"v17"`` é positiva definida. A matriz LOS de InH-Office ``"2016"`` como impressa na TR 38.900
    V14.0.0 não é (menor autovalor ≈ −0,29); ela é substituída pela matriz de correlação positiva definida mais
    próxima (autovalores cortados em 1e-3, diagonal unitária restaurada), como um simulador precisa fazer para
    sortear a partir dela.
    """
    c = correlation_matrix(scenario, state, version)
    act = list(active_lsps(_state_key(scenario, state)[1]))
    sub = c[np.ix_(act, act)]
    if version == "2016" and np.linalg.eigvalsh(sub).min() <= 0.0:
        sub = nearest_correlation(sub)
    ls = np.linalg.cholesky(sub)
    out = np.zeros((7, 7))
    out[np.ix_(act, act)] = ls
    if 1 not in act:
        out[1, 1] = 1.0  # unused K component (keeps the vector well defined)
        # PT: componente K não usada (mantém o vetor bem definido)
    out.flags.writeable = False
    return out


def nearest_correlation(c: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Positive-definite correlation matrix close to the symmetric matrix ``c``: eigenvalues
    clipped at ``floor``, then rescaled to a unit diagonal.

    PT-BR: Matriz de correlação positiva definida próxima da matriz simétrica ``c``: autovalores cortados em
    ``floor`` e depois reescalada para diagonal unitária.
    """
    w, v = np.linalg.eigh(np.asarray(c, dtype=float))
    a = (v * np.maximum(w, floor)) @ v.T
    d = np.sqrt(np.diag(a))
    out = a / np.outer(d, d)
    return np.asarray((out + out.T) / 2.0)


def min_eigenvalue(scenario: str, state: str, version: str = "v17") -> float:
    """Smallest eigenvalue of the cross-correlation matrix of the existing LSPs (integrity
    check of the transcription, ``shadowing.md`` §5.2).

    PT-BR: Menor autovalor da matriz de correlação cruzada dos LSPs existentes (verificação de integridade da
    transcrição, ``shadowing.md`` §5.2).
    """
    c = correlation_matrix(scenario, state, version)
    act = list(active_lsps(_state_key(scenario, state)[1]))
    return float(np.linalg.eigvalsh(c[np.ix_(act, act)]).min())
