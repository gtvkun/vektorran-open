"""Analytic BLER (finite-blocklength normal approximation for BICM) and the builders of
the embedded ``analytic-v1`` curveset (``docs/specs/link_abstraction.md`` §6.4, §4.4).

    BLER(γ) ≈ Q( (N_s·C_m(γ') − k + ½·log2 N_s) / sqrt(N_s·V_m(γ')) ),   γ'_dB = γ_dB − Δ

Y. Polyanskiy, H. V. Poor, S. Verdú, "Channel coding rate in the finite blocklength regime",
IEEE Trans. IT 56(5), 2010 (normal approximation), applied to the BICM information density
(A. Martinez et al., IEEE Trans. IT 55(6), 2009). Δ = implementation gap of practical LDPC
decoding (default 1 dB, validated against Sionna NR LDPC reference points: mean fitted Δ 0.96 dB,
SNR error of BLER 10 % within ±0.3 dB over 28 cases — ``validation/link_abstraction_check.py``,
``docs/standards_check.md`` item 31).

PT-BR: BLER analítica (aproximação normal de blocklength finito para BICM) e os construtores do curveset embutido
``analytic-v1`` (``docs/specs/link_abstraction.md`` §6.4, §4.4), conforme a fórmula acima.

Y. Polyanskiy, H. V. Poor, S. Verdú, "Channel coding rate in the finite blocklength regime", IEEE Trans. IT
56(5), 2010 (aproximação normal), aplicada à densidade de informação BICM (A. Martinez et al., IEEE Trans. IT
55(6), 2009). Δ = gap de implementação da decodificação LDPC prática (padrão 1 dB, validado contra pontos de
referência LDPC do NR simulados com o Sionna: Δ ajustado médio de 0,96 dB, erro de SNR de BLER 10 % dentro de
±0,3 dB em 28 casos — ``validation/link_abstraction_check.py``, ``docs/standards_check.md`` item 31).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from vektorran.phy.abstraction.esm import esm_rows
from vektorran.phy.mi import bicm_capacity, bicm_variance
from vektorran.phy.tables import MODCODS, crc_length, tbs_from_rate

__all__ = [
    "DEFAULT_REF_N_PRB",
    "AnalyticCurves",
    "bler_normal_approx",
    "build_analytic_curves",
    "calibrate_eesm_beta",
    "freq_selective_sinr",
    "snr_at_bler",
]

DEFAULT_REF_N_PRB: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 273)


def bler_normal_approx(
    snr_db: np.ndarray | float,
    qm: np.ndarray | int,
    n_s: np.ndarray | float,
    k_bits: np.ndarray | float,
    gap_db: float = 0.0,
) -> np.ndarray:
    """Normal-approximation BLER of a block of ``n_s`` QAM symbols carrying ``k_bits``
    information bits (TBS + CRC). Broadcasting; result in [0, 1], never NaN (NaN SNR → 1).

    PT-BR: BLER por aproximação normal de um bloco de ``n_s`` símbolos QAM carregando ``k_bits`` bits de informação
    (TBS + CRC). Com broadcasting; resultado em [0, 1], nunca NaN (SNR NaN → 1).
    """
    snr = np.asarray(snr_db, dtype=np.float64) - gap_db
    qm_a = np.asarray(qm)
    n_s = np.maximum(np.asarray(n_s, dtype=np.float64), 1.0)
    k = np.asarray(k_bits, dtype=np.float64)
    shape = np.broadcast_shapes(snr.shape, qm_a.shape, n_s.shape, k.shape)
    snr_b, qm_b = np.broadcast_to(snr, shape), np.broadcast_to(qm_a, shape)
    cap = np.zeros(shape)
    var = np.zeros(shape)
    for q in np.unique(qm_b):
        sel = qm_b == q
        cap[sel] = bicm_capacity(snr_b[sel], int(q))
        var[sel] = bicm_variance(snr_b[sel], int(q))
    num = n_s * cap - k + 0.5 * np.log2(n_s)
    den = np.sqrt(n_s * np.maximum(var, 1e-30))
    p = 0.5 * erfc(num / den / np.sqrt(2.0))
    p = np.where(np.isnan(snr_b), 1.0, p)
    return np.clip(np.nan_to_num(p, nan=1.0), 0.0, 1.0)


def snr_at_bler(
    target: float, qm: int, n_s: float, k_bits: float, gap_db: float = 0.0, lo_db: float = -30.0, hi_db: float = 50.0
) -> float:
    """SNR [dB] at which :func:`bler_normal_approx` equals ``target`` (bisection to 1e-4 dB;
    the BLER is non-increasing in SNR). Used to compare against reference link-level curves.
    Raises ``ValueError`` if ``[lo_db, hi_db]`` does not bracket the target
    (BLER(lo_db) > target > BLER(hi_db)), e.g. a block whose TBS cannot fit.

    PT-BR: SNR [dB] em que :func:`bler_normal_approx` vale ``target`` (bisseção até 1e-4 dB; a BLER é não
    crescente em SNR). Usado para comparar com curvas de referência em nível de enlace. Levanta ``ValueError`` se
    ``[lo_db, hi_db]`` não cerca o alvo (BLER(lo_db) > target > BLER(hi_db)), p.ex. um bloco cujo TBS não cabe.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    lo, hi = float(lo_db), float(hi_db)
    b_lo = float(bler_normal_approx(lo, qm, n_s, k_bits, gap_db))
    b_hi = float(bler_normal_approx(hi, qm, n_s, k_bits, gap_db))
    if not b_lo > target > b_hi:
        raise ValueError(f"[{lo}, {hi}] dB does not bracket BLER = {target} (BLER {b_lo:.3g} .. {b_hi:.3g})")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(bler_normal_approx(mid, qm, n_s, k_bits, gap_db)) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-4:
            break
    return 0.5 * (lo + hi)


@dataclass
class AnalyticCurves:
    snr_db: np.ndarray  # [S]
    bler: np.ndarray  # [M,K,S]
    n_re: np.ndarray  # [M,K]
    tbs: np.ndarray  # [M,K]
    ref_n_prb: np.ndarray  # [K]


def build_analytic_curves(
    snr_db: np.ndarray,
    ref_n_prb: tuple[int, ...] = DEFAULT_REF_N_PRB,
    nre_prb: int = 132,
    gap_db: float = 1.0,
) -> AnalyticCurves:
    """BLER[M,K,S] for every unified modcod (:data:`vektorran.phy.tables.MODCODS`) and
    reference allocation (ν = 1, N_RE = N'_RE·n_PRB, TBS of TS 38.214 §5.1.3.2).

    PT-BR: BLER[M,K,S] para todo modcod unificado (:data:`vektorran.phy.tables.MODCODS`) e alocação de referência
    (ν = 1, N_RE = N'_RE·n_PRB, TBS da TS 38.214 §5.1.3.2).
    """
    qm = MODCODS[:, 0]
    rate = MODCODS[:, 1] / 1024.0
    nprb = np.asarray(ref_n_prb, dtype=np.int64)
    n_re = (nre_prb * nprb)[None, :] * np.ones((qm.size, 1), dtype=np.int64)
    tbs = tbs_from_rate(n_re, rate[:, None], qm[:, None], 1)
    k = tbs + crc_length(tbs)
    bler = bler_normal_approx(
        np.asarray(snr_db)[None, None, :], qm[:, None, None].astype(int), n_re[..., None], k[..., None], gap_db
    )
    bler = np.minimum.accumulate(bler, axis=-1)  # enforce non-increasing in SNR / PT: impõe não crescente em SNR
    return AnalyticCurves(np.asarray(snr_db, dtype=np.float64), bler, n_re.astype(np.int64), tbs, nprb)


def freq_selective_sinr(
    rng: np.random.Generator,
    n_real: int,
    n_rb: int = 16,
    rb_bw_hz: float = 360e3,
    rms_delay_s: float = 300e-9,
    n_taps: int = 12,
) -> np.ndarray:
    """[n_real, n_rb] per-RB power gains (mean 1) of a Rayleigh channel with exponential
    power-delay profile (taps every rms/2, E[|H|²] = 1). Used only for EESM β calibration
    (deviation from spec §4.4, which prescribes TDL-C: not available in the core yet).

    PT-BR: [n_real, n_rb] ganhos de potência por RB (média 1) de um canal Rayleigh com perfil potência-atraso
    exponencial (taps a cada rms/2, E[|H|²] = 1). Usado apenas na calibração do β do EESM (desvio da especificação §4.4,
    que prescreve TDL-C: ainda não disponível no núcleo).
    """
    tau = np.arange(n_taps) * rms_delay_s / 2.0
    p = np.exp(-tau / rms_delay_s)
    p /= p.sum()
    h = (rng.standard_normal((n_real, n_taps)) + 1j * rng.standard_normal((n_real, n_taps))) * np.sqrt(p / 2.0)
    f = (np.arange(n_rb) + 0.5) * rb_bw_hz
    hf = h @ np.exp(-2j * np.pi * tau[:, None] * f[None, :])
    return np.abs(hf) ** 2


def calibrate_eesm_beta(
    curve_bler: Callable[[np.ndarray, int, int], np.ndarray],
    rng: np.random.Generator,
    n_real: int = 200,
    n_rb: int = 16,
    beta_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """EESM β per modcod fitted to MIESM (spec §4.4 option (b)).

    ``curve_bler(snr_db [P], modcod int, n_re int) -> BLER [P]`` (the AWGN curves).
    Returns (β [M], RMSE [M] of γ_eff,EESM − γ_eff,MIESM in dB over the fitted points).

    PT-BR: β do EESM por modcod ajustado ao MIESM (especificação §4.4 opção (b)).

    ``curve_bler(snr_db [P], modcod int, n_re int) -> BLER [P]`` (as curvas AWGN). Retorna (β [M], RMSE [M] de
    γ_eff,EESM − γ_eff,MIESM em dB sobre os pontos ajustados).
    """
    if beta_grid is None:
        beta_grid = np.logspace(np.log10(0.1), np.log10(200.0), 120)
    gains = freq_selective_sinr(rng, n_real, n_rb)
    n_re = 132 * n_rb
    snr_grid = np.arange(-20.0, 40.0 + 1e-9, 1.0)
    betas = np.zeros(MODCODS.shape[0])
    rmse = np.zeros(MODCODS.shape[0])
    rows = np.repeat(np.arange(n_real * snr_grid.size), n_rb)
    n_rows = n_real * snr_grid.size
    for m, (qm, _, _) in enumerate(MODCODS):
        g = (10 ** (snr_grid / 10))[:, None, None] * gains[None]  # [S,R,B]
        vals = g.reshape(-1)
        ref = esm_rows(vals, rows, n_rows, "miesm", qm_row=np.full(n_rows, int(qm)))
        ref_db = 10 * np.log10(ref)
        b_ref = curve_bler(ref_db, m, n_re)
        use = (b_ref >= 1e-3) & (b_ref <= 0.9)
        if not use.any():
            betas[m], rmse[m] = np.nan, np.nan
            continue
        sel_rows = np.flatnonzero(use)
        sub_vals = g.reshape(n_rows, n_rb)[sel_rows].reshape(-1)
        sub_rows = np.repeat(np.arange(sel_rows.size), n_rb)
        lref = np.log10(b_ref[use])

        def cost(beta: float, sub_vals: np.ndarray = sub_vals, sub_rows: np.ndarray = sub_rows,
                 lref: np.ndarray = lref, m: int = m, n: int = sel_rows.size) -> float:  # fmt: skip
            e = esm_rows(sub_vals, sub_rows, n, "eesm", beta_row=np.full(n, beta))
            b = curve_bler(10 * np.log10(e), m, n_re)
            return float(np.mean((np.log10(np.maximum(b, 1e-12)) - lref) ** 2))

        costs = np.array([cost(b) for b in beta_grid])
        i = int(np.argmin(costs))
        lo, hi = beta_grid[max(i - 1, 0)], beta_grid[min(i + 1, beta_grid.size - 1)]
        for _ in range(30):  # golden-section refinement / PT: refinamento por seção áurea
            c1, c2 = hi - (hi - lo) / 1.618034, lo + (hi - lo) / 1.618034
            if cost(c1) < cost(c2):
                hi = c2
            else:
                lo = c1
        beta = 0.5 * (lo + hi)
        e = esm_rows(sub_vals, sub_rows, sel_rows.size, "eesm", beta_row=np.full(sel_rows.size, beta))
        betas[m] = beta
        rmse[m] = float(np.sqrt(np.mean((10 * np.log10(e) - ref_db[use]) ** 2)))
    return betas, rmse
