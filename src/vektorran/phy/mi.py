"""BICM mutual information of square QAM (QPSK … 1024QAM) — tables and inverse
(``docs/specs/link_abstraction.md`` §4.2, §6.4).

Definition (normative in the simulator): constellation X with |X| = 2^m, unit mean energy,
Gray labelling, noise CN(0, 1/γ):

    I_m(γ) = 1 − (1/m) Σ_k E[ log2( Σ_{x'} e^{−γ|y−x'|²} / Σ_{x': b_k(x')=b_k(x)} e^{−γ|y−x'|²} ) ]

(Caire, Taricco & Biglieri, IEEE Trans. IT 44(3), 1998). For square QAM with a Gray label
separable in I/Q (the TS 38.211 V17.4.0 §5.1.3–5.1.5 mappings are Gray per axis), every
bit only depends on one real dimension, so the expectation reduces *exactly* to a 1-D
√M-PAM problem (per-dimension energy ½, noise variance 1/(2γ)), integrated here with
Gauss–Hermite quadrature (``N_GH`` nodes, deterministic).

Also tabulated (for the finite-blocklength normal approximation, Polyanskiy–Poor–Verdú
2010 applied to the BICM information density, Martinez et al. 2009):
``C_m(γ) = m·I_m(γ)`` [bit/symbol] and ``V_m(γ) = Var[Σ_k i_k]`` [bit²/symbol], where I and Q
are independent so the symbol variance is twice the per-dimension one.

Tables are computed once per process (≈0.5 s for all orders) on the grid
γ_dB ∈ [−20, 40] step 0.05 dB and cached.

PT-BR: Informação mútua BICM de QAM quadrada (QPSK … 1024QAM) — tabelas e inversa
(``docs/specs/link_abstraction.md`` §4.2, §6.4).

Definição (normativa no simulador): constelação X com |X| = 2^m, energia média unitária, rotulação Gray, ruído
CN(0, 1/γ), conforme a fórmula acima (Caire, Taricco & Biglieri, IEEE Trans. IT 44(3), 1998). Para QAM
quadrada com rotulação Gray separável em I/Q (os mapeamentos da TS 38.211 V17.4.0 §5.1.3–5.1.5 são Gray por
eixo), cada bit depende apenas de uma dimensão real, então a esperança se reduz *exatamente* a um problema 1-D de
√M-PAM (energia ½ por dimensão, variância do ruído 1/(2γ)), integrado aqui com quadratura de Gauss–Hermite
(``N_GH`` nós, determinística).

Também tabelados (para a aproximação normal de blocklength finito, Polyanskiy–Poor–Verdú 2010 aplicada à
densidade de informação BICM, Martinez et al. 2009): ``C_m(γ) = m·I_m(γ)`` [bit/símbolo] e
``V_m(γ) = Var[Σ_k i_k]`` [bit²/símbolo], onde I e Q são independentes, então a variância por símbolo é o dobro
da por dimensão.

As tabelas são calculadas uma vez por processo (≈0.5 s para todas as ordens) na grade γ_dB ∈ [−20, 40] com
passo de 0.05 dB e guardadas em cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from vektorran.phy._fastnp import uclip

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
# PT: Grade comum de SNR [dB] das tabelas.
MI_SNR_DB: np.ndarray = np.round(np.arange(-20.0, 40.0 + 1e-9, 0.05), 10)
MI_SNR_DB.flags.writeable = False
_S0, _STEP = float(MI_SNR_DB[0]), 0.05
QM_SUPPORTED: tuple[int, ...] = (2, 4, 6, 8, 10)
N_GH = 48
BICM_FILE = Path(__file__).resolve().parent / "abstraction" / "data" / "bicm_mi.npz"


def pam_gray_levels(qm: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension √M-PAM levels (energy ½ per dimension) and their Gray labels
    [n_levels, m/2] (binary-reflected Gray code).

    PT-BR: Níveis √M-PAM por dimensão (energia ½ por dimensão) e seus rótulos Gray [n_levels, m/2] (código Gray
    binário refletido).
    """
    if qm not in QM_SUPPORTED:
        raise ValueError(f"unsupported modulation order Qm={qm}; supported {QM_SUPPORTED}")
    mb = qm // 2
    n = 2**mb
    j = np.arange(n)
    d = np.sqrt(3.0 / (2.0 * (n * n - 1)))  # PAM energy d²(n²−1)/3 = ½ / PT: energia PAM d²(n²−1)/3 = ½
    levels = (2 * j - (n - 1)) * d
    gray = j ^ (j >> 1)
    bits = (gray[:, None] >> np.arange(mb)[None, ::-1]) & 1
    return levels, bits.astype(bool)


def _compute(qm: int, snr_db: np.ndarray, n_gh: int = N_GH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I per coded bit, C bits/symbol, V bits²/symbol) on ``snr_db``.

    PT-BR: (I por bit codificado, C bits/símbolo, V bits²/símbolo) em ``snr_db``.
    """
    levels, bits = pam_gray_levels(qm)
    n_lev, mb = bits.shape
    t, w = np.polynomial.hermite.hermgauss(n_gh)
    w = w / np.sqrt(np.pi)  # E[f(Z)] = Σ w_g f(√2 σ t_g), Z ~ N(0, σ²)
    groups = np.zeros((n_lev, 2 * mb))  # column 2k+b selects levels with bit k == b
    # PT: a coluna 2k+b seleciona os níveis com bit k == b
    for k in range(mb):
        groups[:, 2 * k] = ~bits[:, k]
        groups[:, 2 * k + 1] = bits[:, k]
    mean_out = np.empty(snr_db.size)
    var_out = np.empty(snr_db.size)
    chunk = max(1, int(4e6 // (n_lev * n_gh * n_lev)))
    for s0 in range(0, snr_db.size, chunk):
        g = 10.0 ** (snr_db[s0 : s0 + chunk] / 10.0)  # [S]
        sigma = np.sqrt(1.0 / (2.0 * g))  # per-dimension noise std / PT: desvio-padrão do ruído por dimensão
        noise = np.sqrt(2.0) * sigma[:, None] * t[None, :]  # [S,G]
        y = levels[None, :, None] + noise[:, None, :]  # [S,j,G]
        metric = -g[:, None, None, None] * (y[..., None] - levels[None, None, None, :]) ** 2  # [S,j,G,j']
        # the transmitted level's own term is ≥ e^{-t_g²} relative to the max: no underflow
        # PT: o termo do próprio nível transmitido é ≥ e^{-t_g²} relativo ao máximo: sem underflow
        e = np.exp(metric - metric.max(axis=-1, keepdims=True))
        sums = e @ groups  # [S,j,G,2·mb]: Σ over levels whose bit k equals b
        # PT: [S,j,G,2·mb]: Σ sobre os níveis cujo bit k é igual a b
        s_all = sums[..., 0] + sums[..., 1]
        dens = np.zeros(s_all.shape)
        for k in range(mb):
            s_same = np.where(bits[:, k][None, :, None], sums[..., 2 * k + 1], sums[..., 2 * k])
            dens += 1.0 + np.log2(s_same / s_all)  # information density of bit k / PT: densidade de informação do bit k
        # expectation over levels (uniform) and noise (GH weights)
        # PT: esperança sobre os níveis (uniforme) e o ruído (pesos GH)
        e1 = np.einsum("sjg,g->s", dens, w) / n_lev
        e2 = np.einsum("sjg,g->s", dens**2, w) / n_lev
        mean_out[s0 : s0 + chunk] = e1
        var_out[s0 : s0 + chunk] = np.maximum(e2 - e1**2, 0.0)
    mi = np.clip(mean_out / mb, 0.0, 1.0)
    return mi, 2.0 * mean_out, 2.0 * var_out


@dataclass(frozen=True)
class BicmTable:
    """Tabulated BICM quantities of one modulation order on :data:`MI_SNR_DB`.

    PT-BR: Grandezas BICM tabeladas de uma ordem de modulação em :data:`MI_SNR_DB`.
    """

    qm: int
    mi: np.ndarray  # [S] I per coded bit, non-decreasing / PT: [S] I por bit codificado, não decrescente
    cap: np.ndarray  # [S] C = m·I bits/symbol / PT: [S] C = m·I bits/símbolo
    var: np.ndarray  # [S] V bits²/symbol / PT: [S] V bits²/símbolo
    inv_mi: np.ndarray  # strictly increasing subset of mi (for inversion)
    # PT: subconjunto estritamente crescente de mi (para a inversão)
    inv_db: np.ndarray  # matching SNR [dB] / PT: SNR [dB] correspondente


def compute_raw(qm: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uncached (I, C, V) on :data:`MI_SNR_DB` (used to build ``bicm_mi.npz``).

    PT-BR: (I, C, V) sem cache em :data:`MI_SNR_DB` (usado para construir ``bicm_mi.npz``).
    """
    return _compute(qm, np.asarray(MI_SNR_DB))


def _from_file(qm: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Precomputed table shipped in ``phy/abstraction/data/bicm_mi.npz`` (written by
    ``scripts/gen_curves_analytic.py``); ignored unless grid and quadrature order match.

    PT-BR: Tabela pré-calculada distribuída em ``phy/abstraction/data/bicm_mi.npz`` (escrita por
    ``scripts/gen_curves_analytic.py``); ignorada a menos que a grade e a ordem da quadratura coincidam.
    """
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
    """Cached :class:`BicmTable` for ``qm`` ∈ {2,4,6,8,10}.

    PT-BR: :class:`BicmTable` em cache para ``qm`` ∈ {2,4,6,8,10}.
    """
    if qm not in QM_SUPPORTED:
        raise ValueError(f"unsupported modulation order Qm={qm}; supported {QM_SUPPORTED}")
    raw = _from_file(qm)
    mi, cap, var = raw if raw is not None else compute_raw(qm)
    mi = np.maximum.accumulate(mi)  # remove quadrature noise at saturation
    # PT: remove o ruído de quadratura na saturação
    keep = np.r_[True, np.diff(mi) > 1e-13]
    for a in (mi, cap, var):
        a.flags.writeable = False
    return BicmTable(qm, mi, cap, var, mi[keep].copy(), MI_SNR_DB[keep].copy())


def _interp_grid(table: np.ndarray, snr_db: np.ndarray) -> np.ndarray:
    """Linear interpolation on the uniform grid (clamped at the edges; NaN → NaN).

    PT-BR: Interpolação linear na grade uniforme (saturada nas bordas; NaN → NaN).
    """
    x = np.asarray(snr_db, dtype=np.float64)
    # fmax/fmin send NaN to the lower edge and +-inf to the edges: the same positions as mapping NaN/inf to
    # finite values before clipping, without the extra passes of nan_to_num/clip
    # PT: fmax/fmin levam NaN à borda inferior e +-inf às bordas: as mesmas posições de mapear NaN/inf para
    # PT: valores finitos antes de cortar, sem as passadas extras de nan_to_num/clip
    pos = np.fmin(np.fmax((x - _S0) / _STEP, 0.0), table.size - 1.0)
    i0 = np.minimum(pos.astype(np.int64), table.size - 2)
    f = pos - i0
    out = table[i0] * (1.0 - f) + table[i0 + 1] * f
    return np.where(np.isnan(x), np.nan, out)


def bicm_mi(snr_db: np.ndarray | float, qm: int) -> np.ndarray:
    """I_m(γ) per coded bit ∈ [0, 1] (γ in dB; clamped to the table range).

    PT-BR: I_m(γ) por bit codificado ∈ [0, 1] (γ em dB; saturado na faixa da tabela).
    """
    return _interp_grid(bicm_table(qm).mi, np.asarray(snr_db))


def bicm_capacity(snr_db: np.ndarray | float, qm: int) -> np.ndarray:
    """C_m(γ) = m·I_m(γ) [bit/symbol].

    PT-BR: C_m(γ) = m·I_m(γ) [bit/símbolo].
    """
    return _interp_grid(bicm_table(qm).cap, np.asarray(snr_db))


def bicm_variance(snr_db: np.ndarray | float, qm: int) -> np.ndarray:
    """V_m(γ): variance of the BICM information density per symbol [bit²].

    PT-BR: V_m(γ): variância da densidade de informação BICM por símbolo [bit²].
    """
    return _interp_grid(bicm_table(qm).var, np.asarray(snr_db))


def bicm_mi_inverse_db(mi: np.ndarray | float, qm: int) -> np.ndarray:
    """I_m^{-1}: SNR [dB] with the given MI per bit (clamped to [I(−20 dB), I(40 dB) − 1e−9]).
    Exact inverse of the piecewise-linear :func:`bicm_mi` where that is strictly increasing.

    PT-BR: I_m^{-1}: SNR [dB] com a MI por bit dada (saturada em [I(−20 dB), I(40 dB) − 1e−9]). Inversa exata da
    :func:`bicm_mi` linear por partes onde ela é estritamente crescente.
    """
    tab = bicm_table(qm)
    x = uclip(np.asarray(mi, dtype=np.float64), tab.inv_mi[0], tab.inv_mi[-1] - 1e-9)
    return np.interp(x, tab.inv_mi, tab.inv_db)
