"""Batched linear MIMO algebra: post-equalization SINR of MMSE/ZF/MRC receivers, eigen (SVD)
precoding, ZF/RZF multi-user precoding and codebook capacity (``docs/specs/link_abstraction.md``
§3.2, ``docs/specs/antenna.md`` §4.7).

Conventions: matrices are the two trailing axes, every leading axis is a batch axis.
``A`` [...,R,N] = received stream signatures (column n = √p_n·H·w_n), ``K`` [...,R,R] =
noise-plus-interference covariance (Hermitian positive definite) or a scalar/[...] white power.

* LMMSE (Tse & Viswanath, *Fundamentals of Wireless Communication*, 2005, §8.3.3):
  ``γ_n = 1/[(I + Aᴴ K⁻¹ A)⁻¹]_nn − 1`` (per stream, all other streams as interference).
* Linear filter ``g_n`` (ZF ``G = A⁺``; MRC ``G = Aᴴ``; Paulraj, Nabar & Gore, *Introduction to
  Space-Time Wireless Communications*, 2003, §7):
  ``γ_n = |g_n a_n|² / (g_n (A Aᴴ − a_n a_nᴴ + K) g_nᴴ)``.
* Eigen-beamforming: right singular vectors of H (Telatar, Eur. Trans. Telecom. 1999).
* ZF/RZF precoding: ``W = Hᴴ (H Hᴴ + αI)⁻¹`` with unit-norm columns (Peel, Hochwald &
  Swindlehurst, IEEE Trans. Commun. 53(1), 2005; α = 0 → ZF).

PT-BR: Álgebra MIMO linear em lote: SINR pós-equalização de receptores MMSE/ZF/MRC, precodificação eigen (SVD),
precodificação multiusuário ZF/RZF e capacidade de codebook (``docs/specs/link_abstraction.md`` §3.2,
``docs/specs/antenna.md`` §4.7).

Convenções: as matrizes são os dois últimos eixos, todo eixo inicial é um eixo de lote. ``A`` [...,R,N] =
assinaturas dos fluxos recebidos (coluna n = √p_n·H·w_n), ``K`` [...,R,R] = covariância de ruído mais
interferência (hermitiana positiva definida) ou uma potência branca escalar/[...].

* LMMSE (Tse & Viswanath, *Fundamentals of Wireless Communication*, 2005, §8.3.3):
  ``γ_n = 1/[(I + Aᴴ K⁻¹ A)⁻¹]_nn − 1`` (por fluxo, todos os outros fluxos como interferência).
* Filtro linear ``g_n`` (ZF ``G = A⁺``; MRC ``G = Aᴴ``; Paulraj, Nabar & Gore, *Introduction to Space-Time
  Wireless Communications*, 2003, §7): ``γ_n = |g_n a_n|² / (g_n (A Aᴴ − a_n a_nᴴ + K) g_nᴴ)``.
* Conformação de feixe por autovetores (eigen-beamforming): vetores singulares à direita de H (Telatar, Eur. Trans.
  Telecom. 1999).
* Precodificação ZF/RZF: ``W = Hᴴ (H Hᴴ + αI)⁻¹`` com colunas de norma unitária (Peel, Hochwald &
  Swindlehurst, IEEE Trans. Commun. 53(1), 2005; α = 0 → ZF).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "bmm",
    "capacity_bits",
    "inv_small",
    "linear_filter_sinr",
    "mmse_sinr",
    "mmse_sinr_white",
    "rzf_precoder",
    "stream_sinr",
    "svd_precoder",
]

_EPS = 1e-30


def _herm(x: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(x, -1, -2))


def bmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batched ``a @ b`` (broadcast leading axes). For a small contraction dimension (≤ 8) it
    is evaluated as a sum of broadcast outer products, much faster than NumPy's stacked
    small-matrix ``matmul``; otherwise ``matmul``.

    PT-BR: ``a @ b`` em lote (difunde os eixos iniciais). Para uma dimensão de contração pequena (≤ 8) é avaliado como
    soma de produtos externos difundidos, bem mais rápido que o ``matmul`` empilhado de matrizes pequenas do NumPy;
    caso contrário ``matmul``.
    """
    k = a.shape[-1]
    if k > 8 or (a.shape[-2] * b.shape[-1] > 64):
        return a @ b
    dt = np.result_type(a, b)
    shape = (*np.broadcast_shapes(a.shape[:-2], b.shape[:-2]), a.shape[-2], b.shape[-1])
    out = np.multiply(a[..., :, 0, None], b[..., None, 0, :], dtype=dt)
    if out.shape != shape:
        out = np.broadcast_to(out, shape).copy()
    if k > 1:  # in-place accumulation (same operations and order as Σ_i a_i b_i, fewer temporaries)
        # PT: acumulação in-place (mesmas operações e ordem que Σ_i a_i b_i, menos temporários)
        tmp = np.empty(shape, dtype=dt)
        for i in range(1, k):
            np.multiply(a[..., :, i, None], b[..., None, i, :], out=tmp, dtype=dt)
            out += tmp
    return out


def inv_small(m: np.ndarray) -> np.ndarray:
    """Batched inverse, closed form for 1×1 and 2×2.

    PT-BR: Inversa em lote, forma fechada para 1×1 e 2×2.
    """
    n = m.shape[-1]
    if n == 1:
        return 1.0 / m
    if n == 2:
        a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
        det = a * d - b * c
        out = np.empty_like(m)
        out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = d, -b, -c, a
        return out / det[..., None, None]
    return np.linalg.inv(m)


def mmse_sinr(A: np.ndarray, K: np.ndarray) -> np.ndarray:
    """[...,N] LMMSE post-equalization SINR of every stream; ``A`` [...,R,N], ``K`` [...,R,R].

    PT-BR: [...,N] SINR pós-equalização LMMSE de cada fluxo; ``A`` [...,R,N], ``K`` [...,R,R].
    """
    ki_a = bmm(inv_small(K), A) if K.shape[-1] <= 2 else np.linalg.solve(K, A)  # K⁻¹A  [...,R,N]
    n = A.shape[-1]
    m = np.eye(n) + bmm(_herm(A), ki_a)  # I + Aᴴ K⁻¹ A
    d = np.real(np.diagonal(inv_small(m), axis1=-2, axis2=-1))
    return np.maximum(1.0 / np.maximum(d, _EPS) - 1.0, 0.0)


def mmse_sinr_white(A: np.ndarray, sigma2: np.ndarray | float = 1.0) -> np.ndarray:
    """[...,N] LMMSE SINR with white noise ``σ²`` [...] (or scalar): uses the N×N form only.

    PT-BR: [...,N] SINR LMMSE com ruído branco ``σ²`` [...] (ou escalar): usa apenas a forma N×N.
    """
    s2 = np.asarray(sigma2, dtype=np.float64)
    n = A.shape[-1]
    m = np.eye(n) + bmm(_herm(A), A) / s2[..., None, None]
    d = np.real(np.diagonal(inv_small(m), axis1=-2, axis2=-1))
    return np.maximum(1.0 / np.maximum(d, _EPS) - 1.0, 0.0)


def linear_filter_sinr(G: np.ndarray, A: np.ndarray, K: np.ndarray) -> np.ndarray:
    """[...,N] SINR of the linear receiver with rows ``G`` [...,N,R] for streams ``A`` [...,R,N]
    and noise-plus-interference ``K`` [...,R,R]: γ_n = |g_n a_n|²/(g_n(AAᴴ − a_n a_nᴴ + K)g_nᴴ).

    PT-BR: [...,N] SINR do receptor linear com linhas ``G`` [...,N,R] para os fluxos ``A`` [...,R,N] e ruído mais
    interferência ``K`` [...,R,R]: γ_n = |g_n a_n|²/(g_n(AAᴴ − a_n a_nᴴ + K)g_nᴴ).
    """
    ga = bmm(G, A)  # [...,N,N]
    sig = np.abs(np.diagonal(ga, axis1=-2, axis2=-1)) ** 2
    tot_streams = np.sum(np.abs(ga) ** 2, axis=-1)  # Σ_j |g_n a_j|²
    noise = np.real(np.einsum("...nr,...rs,...ns->...n", G, K, np.conj(G)))
    den = tot_streams - sig + noise
    return np.where(den > 0, sig / np.maximum(den, _EPS), 0.0)


def stream_sinr(A: np.ndarray, K: np.ndarray, receiver: str = "mmse", cond_max: float = 1e8) -> np.ndarray:
    """[...,N] per-stream SINR of ``receiver`` (``mmse`` | ``zf`` | ``mrc``).

    ZF uses the pseudo-inverse of ``A`` (exact nulling when N ≤ R); streams of an
    ill-conditioned ``AᴴA`` (cond > ``cond_max``, spec §3.2) get SINR 0.

    PT-BR: [...,N] SINR por fluxo do ``receiver`` (``mmse`` | ``zf`` | ``mrc``).

    O ZF usa a pseudo-inversa de ``A`` (anulação exata quando N ≤ R); fluxos de um ``AᴴA`` mal condicionado
    (cond > ``cond_max``, especificação §3.2) recebem SINR 0.
    """
    if receiver == "mmse":
        return mmse_sinr(A, K)
    if receiver == "mrc":
        return linear_filter_sinr(_herm(A), A, K)
    if receiver == "zf":
        gram = _herm(A) @ A
        n = A.shape[-1]
        if n <= A.shape[-2]:
            ok = np.linalg.cond(gram) <= cond_max
            gi = np.linalg.inv(np.where(ok[..., None, None], gram, np.eye(n)))
            G = gi @ _herm(A)
            out = linear_filter_sinr(G, A, K)
            return np.where(ok[..., None], out, 0.0)
        G = np.linalg.pinv(A)
        return linear_filter_sinr(G, A, K)
    raise ValueError(f"unknown receiver {receiver!r} (mmse, zf, mrc)")


def svd_precoder(H: np.ndarray, rank: int) -> np.ndarray:
    """[...,T,rank] right singular vectors of ``H`` [...,R,T] (strongest first; unit norm).

    PT-BR: [...,T,rank] vetores singulares à direita de ``H`` [...,R,T] (o mais forte primeiro; norma unitária).
    """
    _, _, vh = np.linalg.svd(H, full_matrices=True)
    v = _herm(vh)  # [...,T,T]
    return v[..., :rank]


def rzf_precoder(Heff: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """[...,T,N] (regularized) zero-forcing precoder for the stacked effective channels ``Heff``
    [...,N,T] (row n = stream n): ``W = Hᴴ(HHᴴ + α·tr(HHᴴ)/N·I)⁻¹``, columns normalized to 1.
    α = 0 → ZF (pseudo-inverse; N ≤ T required for nulling).

    PT-BR: [...,T,N] pré-codificador zero-forcing (regularizado) para os canais efetivos empilhados ``Heff`` [...,N,T]
    (linha n = fluxo n): ``W = Hᴴ(HHᴴ + α·tr(HHᴴ)/N·I)⁻¹``, colunas normalizadas para 1. α = 0 → ZF (pseudo-inversa;
    N ≤ T necessário para anulação).
    """
    n = Heff.shape[-2]
    hh = Heff @ _herm(Heff)
    if alpha > 0:
        scale = np.real(np.trace(hh, axis1=-2, axis2=-1)) / n
        hh = hh + (alpha * scale)[..., None, None] * np.eye(n)
        w = _herm(Heff) @ np.linalg.inv(hh)
    else:
        w = np.linalg.pinv(Heff)
    nrm = np.linalg.norm(w, axis=-2, keepdims=True)
    return w / np.maximum(nrm, _EPS)


def capacity_bits(sinr: np.ndarray, max_se: float | None = None, axis: int | tuple[int, ...] = -1) -> np.ndarray:
    """Σ log2(1+γ) over ``axis`` (per-stream spectral efficiency truncated at ``max_se``).

    PT-BR: Σ log2(1+γ) sobre ``axis`` (eficiência espectral por fluxo truncada em ``max_se``).
    """
    c = np.log2(1.0 + np.maximum(sinr, 0.0))
    if max_se is not None:
        c = np.minimum(c, max_se)
    return np.sum(c, axis=axis)
