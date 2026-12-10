"""BICM mutual information of square QAM (QPSK … 1024QAM) — tables and inverse
(``docs/specs/link_abstraction.md`` §4.2, §6.4).

Definition (normative in the simulator): constellation X with |X| = 2^m, unit mean energy,
Gray labelling, noise CN(0, 1/γ):

    I_m(γ) = 1 − (1/m) Σ_k E[ log2( Σ_{x'} e^{−γ|y−x'|²} / Σ_{x': b_k(x')=b_k(x)} e^{−γ|y−x'|²} ) ]

(Caire, Taricco & Biglieri, IEEE Trans. IT 44(3), 1998). For square QAM with a Gray label
separable in I/Q (TS 38.211 §5.1 mappings are reported to be Gray per axis — CONFERIR), every
bit only depends on one real dimension, so the expectation reduces *exactly* to a 1-D
√M-PAM problem (per-dimension energy ½, noise variance 1/(2γ)), integrated here with
Gauss–Hermite quadrature (``N_GH`` nodes, deterministic).

Also tabulated (for the finite-blocklength normal approximation, Polyanskiy–Poor–Verdú
2010 applied to the BICM information density, Martinez et al. 2009):
``C_m(γ) = m·I_m(γ)`` [bit/symbol] and ``V_m(γ) = Var[Σ_k i_k]`` [bit²/symbol], where I and Q
are independent so the symbol variance is twice the per-dimension one.

Tables are computed once per process (≈0.5 s for all orders) on the grid
γ_dB ∈ [−20, 40] step 0.05 dB and cached.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

__all__ = [
    "MI_SNR_DB",
    "QM_SUPPORTED",
    "BicmTable",
    "bicm_capacity",
    "bicm_mi",
    "bicm_mi_inverse_db",
    "bicm_table",
    "bicm_variance",
    "pam_gray_levels",
]

#: Common SNR grid [dB] of the tables.
MI_SNR_DB: np.ndarray = np.round(np.arange(-20.0, 40.0 + 1e-9, 0.05), 10)
MI_SNR_DB.flags.writeable = False
_S0, _STEP = float(MI_SNR_DB[0]), 0.05
QM_SUPPORTED: tuple[int, ...] = (2, 4, 6, 8, 10)
N_GH = 48
BICM_FILE = Path(__file__).resolve().parent / "abstraction" / "data" / "bicm_mi.npz"


def pam_gray_levels(qm: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension √M-PAM levels (energy ½ per dimension) and their Gray labels
    [n_levels, m/2] (binary-reflected Gray code)."""
    if qm not in QM_SUPPORTED:
        raise ValueError(f"unsupported modulation order Qm={qm}; supported {QM_SUPPORTED}")
    mb = qm // 2
    n = 2**mb
    j = np.arange(n)
    d = np.sqrt(3.0 / (2.0 * (n * n - 1)))  # PAM energy d²(n²−1)/3 = ½
    levels = (2 * j - (n - 1)) * d
    gray = j ^ (j >> 1)
    bits = (gray[:, None] >> np.arange(mb)[None, ::-1]) & 1
    return levels, bits.astype(bool)


def _compute(qm: int, snr_db: np.ndarray, n_gh: int = N_GH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I per coded bit, C bits/symbol, V bits²/symbol) on ``snr_db``."""
    levels, bits = pam_gray_levels(qm)
    n_lev, mb = bits.shape
    t, w = np.polynomial.hermite.hermgauss(n_gh)
    w = w / np.sqrt(np.pi)  # E[f(Z)] = Σ w_g f(√2 σ t_g), Z ~ N(0, σ²)
    groups = np.zeros((n_lev, 2 * mb))  # column 2k+b selects levels with bit k == b
    for k in range(mb):
        groups[:, 2 * k] = ~bits[:, k]
        groups[:, 2 * k + 1] = bits[:, k]
    mean_out = np.empty(snr_db.size)
    var_out = np.empty(snr_db.size)
    chunk = max(1, int(4e6 // (n_lev * n_gh * n_lev)))
    for s0 in range(0, snr_db.size, chunk):
        g = 10.0 ** (snr_db[s0 : s0 + chunk] / 10.0)  # [S]
        sigma = np.sqrt(1.0 / (2.0 * g))  # per-dimension noise std
        noise = np.sqrt(2.0) * sigma[:, None] * t[None, :]  # [S,G]
        y = levels[None, :, None] + noise[:, None, :]  # [S,j,G]
        metric = -g[:, None, None, None] * (y[..., None] - levels[None, None, None, :]) ** 2  # [S,j,G,j']
        # the transmitted level's own term is ≥ e^{-t_g²} relative to the max: no underflow
        e = np.exp(metric - metric.max(axis=-1, keepdims=True))
        sums = e @ groups  # [S,j,G,2·mb]: Σ over levels whose bit k equals b
        s_all = sums[..., 0] + sums[..., 1]
        dens = np.zeros(s_all.shape)
        for k in range(mb):
            s_same = np.where(bits[:, k][None, :, None], sums[..., 2 * k + 1], sums[..., 2 * k])
            dens += 1.0 + np.log2(s_same / s_all)  # information density of bit k
        # expectation over levels (uniform) and noise (GH weights)
        e1 = np.einsum("sjg,g->s", dens, w) / n_lev
        e2 = np.einsum("sjg,g->s", dens**2, w) / n_lev
        mean_out[s0 : s0 + chunk] = e1
        var_out[s0 : s0 + chunk] = np.maximum(e2 - e1**2, 0.0)
    mi = np.clip(mean_out / mb, 0.0, 1.0)
    return mi, 2.0 * mean_out, 2.0 * var_out


@dataclass(frozen=True)
class BicmTable:
    """Tabulated BICM quantities of one modulation order on :data:`MI_SNR_DB`."""

    qm: int
    mi: np.ndarray  # [S] I per coded bit, non-decreasing
    cap: np.ndarray  # [S] C = m·I bits/symbol
    var: np.ndarray  # [S] V bits²/symbol
    inv_mi: np.ndarray  # strictly increasing subset of mi (for inversion)
    inv_db: np.ndarray  # matching SNR [dB]


def compute_raw(qm: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uncached (I, C, V) on :data:`MI_SNR_DB` (used to build ``bicm_mi.npz``)."""
    return _compute(qm, np.asarray(MI_SNR_DB))


def _from_file(qm: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Precomputed table shipped in ``phy/abstraction/data/bicm_mi.npz`` (written by
    ``scripts/gen_curves_analytic.py``); ignored unless grid and quadrature order match."""
    if not BICM_FILE.is_file():
        return None
    try:
        with np.load(BICM_FILE, allow_pickle=False) as z:
            if int(z["n_gh"]) != N_GH or not np.array_equal(z["snr_db"], MI_SNR_DB) or f"mi_{qm}" not in z.files:
                return None
            return z[f"mi_{qm}"].copy(), z[f"cap_{qm}"].copy(), z[f"var_{qm}"].copy()
    except (OSError, KeyError, ValueError):  # pragma: no cover - corrupt file → recompute
        return None


@cache
def bicm_table(qm: int) -> BicmTable:
    """Cached :class:`BicmTable` for ``qm`` ∈ {2,4,6,8,10}."""
    if qm not in QM_SUPPORTED:
        raise ValueError(f"unsupported modulation order Qm={qm}; supported {QM_SUPPORTED}")
    raw = _from_file(qm)
    mi, cap, var = raw if raw is not None else compute_raw(qm)
    mi = np.maximum.accumulate(mi)  # remove quadrature noise at saturation
    keep = np.r_[True, np.diff(mi) > 1e-13]
    for a in (mi, cap, var):
        a.flags.writeable = False
    return BicmTable(qm, mi, cap, var, mi[keep].copy(), MI_SNR_DB[keep].copy())


def _interp_grid(table: np.ndarray, snr_db: np.ndarray) -> np.ndarray:
    """Linear interpolation on the uniform grid (clamped at the edges; NaN → NaN)."""
    x = np.asarray(snr_db, dtype=np.float64)
    pos = np.clip((np.nan_to_num(x, nan=_S0, posinf=1e9, neginf=-1e9) - _S0) / _STEP, 0.0, table.size - 1.0)
    i0 = np.minimum(pos.astype(np.int64), table.size - 2)
    f = pos - i0
    out = table[i0] * (1.0 - f) + table[i0 + 1] * f
    return np.where(np.isnan(x), np.nan, out)


def bicm_mi(snr_db: np.ndarray | float, qm: int) -> np.ndarray:
    """I_m(γ) per coded bit ∈ [0, 1] (γ in dB; clamped to the table range)."""
    return _interp_grid(bicm_table(qm).mi, np.asarray(snr_db))


def bicm_capacity(snr_db: np.ndarray | float, qm: int) -> np.ndarray:
    """C_m(γ) = m·I_m(γ) [bit/symbol]."""
    return _interp_grid(bicm_table(qm).cap, np.asarray(snr_db))


def bicm_variance(snr_db: np.ndarray | float, qm: int) -> np.ndarray:
    """V_m(γ): variance of the BICM information density per symbol [bit²]."""
    return _interp_grid(bicm_table(qm).var, np.asarray(snr_db))


def bicm_mi_inverse_db(mi: np.ndarray | float, qm: int) -> np.ndarray:
    """I_m^{-1}: SNR [dB] with the given MI per bit (clamped to [I(−20 dB), I(40 dB) − 1e−9]).
    Exact inverse of the piecewise-linear :func:`bicm_mi` where that is strictly increasing."""
    tab = bicm_table(qm)
    x = np.clip(np.asarray(mi, dtype=np.float64), tab.inv_mi[0], tab.inv_mi[-1] - 1e-9)
    return np.interp(x, tab.inv_mi, tab.inv_db)
