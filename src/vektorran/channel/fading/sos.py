"""Sum-of-sinusoids Rayleigh processes (Zheng & Xiao 2003) for tapped-delay-line fading.

Each Rayleigh tap ``l`` of a link evolves as (``fading.md`` eq. F-19)

    a_l(t) = sqrt(P_l/N) Σ_k [cos(2π f_D t cos α_k + φ_k) + j cos(2π f_D t sin α_k + ψ_k)],
    α_k = (2πk − π + ϑ)/(4N),  k = 1..N,

with ϑ, φ_k, ψ_k ~ U[−π, π) per (link, tap). E|a_l|² = P_l exactly and, because ϑ makes
α_k cover [0, π/2] uniformly, the ensemble autocorrelation is exactly P_l·J0(2π f_D τ)
for any N (Jakes/Clarke spectrum, TR 38.901 §7.7.2); N only controls how ergodic a single
realization is. The specular LOS tap of TDL-D/E is ``sqrt(P_LOS) e^{j(2π f_S t + φ_0)}``
with f_S = 0.7 f_D (§7.7.2).

Random parameters come from :func:`hash_uniform` keyed by (link id, tap, k): a link always
gets the same process, independently of which other links are simulated or when it was
added. The state is kept as unit phasors ``Z = e^{jθ}`` advanced by a per-slot rotation
``R = e^{j2π f_D Δt cos/sin α}`` (one complex multiply per sinusoid and slot instead of
cos evaluations), which keeps the process continuous across slots and across changes of
the UE speed.

PT-BR: Processos de Rayleigh por soma de senoides (Zheng & Xiao 2003) para desvanecimento tapped-delay-line.

Cada tap de Rayleigh ``l`` de um enlace evolui conforme a eq. F-19 de ``fading.md`` (fórmulas acima), com ϑ,
φ_k, ψ_k ~ U[−π, π) por (enlace, tap). E|a_l|² = P_l exatamente e, como ϑ faz α_k cobrir [0, π/2]
uniformemente, a autocorrelação de ensemble é exatamente P_l·J0(2π f_D τ) para qualquer N (espectro de
Jakes/Clarke, TR 38.901 §7.7.2); N controla apenas quão ergódica é uma única realização. O tap LOS especular de
TDL-D/E é ``sqrt(P_LOS) e^{j(2π f_S t + φ_0)}`` com f_S = 0.7 f_D (§7.7.2).

Os parâmetros aleatórios vêm de :func:`hash_uniform` indexado por (id do enlace, tap, k): um enlace sempre
recebe o mesmo processo, independentemente de quais outros enlaces são simulados ou de quando ele foi
adicionado. O estado é mantido como fasores unitários ``Z = e^{jθ}`` avançados por uma rotação por slot
``R = e^{j2π f_D Δt cos/sin α}`` (uma multiplicação complexa por senoide e slot em vez de avaliar cossenos), o
que mantém o processo contínuo entre slots e entre mudanças de velocidade do UE.
"""

from __future__ import annotations

import numpy as np

from vektorran.channel.shadowing.fields import hash_uniform

_TWO_PI = 2.0 * np.pi
_SALT_THETA, _SALT_PHASE, _SALT_LOS = 101, 102, 103


def zx_directions(seed: int, link_id: np.ndarray, n_taps: int, n_sin: int) -> np.ndarray:
    """[K, L, 2, N] float32: (cos α_k, sin α_k) of eq. F-19 per (link, tap).

    PT-BR: [K, L, 2, N] float32: (cos α_k, sin α_k) da eq. F-19 por (enlace, tap).
    """
    lid = np.asarray(link_id, dtype=np.uint64)
    taps = np.arange(n_taps, dtype=np.uint64)
    theta = (hash_uniform(seed, _SALT_THETA, lid[:, None], taps[None, :]) * 2.0 - 1.0) * np.pi  # [K,L]
    k = np.arange(1, n_sin + 1, dtype=float)
    alpha = (2 * np.pi * k[None, None, :] - np.pi + theta[:, :, None]) / (4.0 * n_sin)  # [K,L,N]
    return np.stack([np.cos(alpha), np.sin(alpha)], axis=2).astype(np.float32)


def zx_phases(seed: int, link_id: np.ndarray, n_taps: int, n_sin: int) -> np.ndarray:
    """[K, L, 2, N] float64 initial phases (φ_k for I, ψ_k for Q) in [−π, π).

    PT-BR: [K, L, 2, N] float64 fases iniciais (φ_k para I, ψ_k para Q) em [−π, π).
    """
    lid = np.asarray(link_id, dtype=np.uint64)
    u = hash_uniform(
        seed,
        _SALT_PHASE,
        lid[:, None, None, None],
        np.arange(n_taps, dtype=np.uint64)[None, :, None, None],
        np.arange(2, dtype=np.uint64)[None, None, :, None],
        np.arange(n_sin, dtype=np.uint64)[None, None, None, :],
    )
    return (u * 2.0 - 1.0) * np.pi


def los_phase(seed: int, link_id: np.ndarray) -> np.ndarray:
    """[K] initial phase φ_0 of the specular LOS tap.

    PT-BR: [K] fase inicial φ_0 do tap LOS especular.
    """
    return (hash_uniform(seed, _SALT_LOS, np.asarray(link_id, dtype=np.uint64)) * 2.0 - 1.0) * np.pi


def exact_phasors(directions: np.ndarray, phases: np.ndarray, fd_hz: np.ndarray, t_s: float) -> np.ndarray:
    """``e^{j(2π f_D t dir + phase)}`` [K,L,2,N] complex64 (phase computed in float64).

    PT-BR: ``e^{j(2π f_D t dir + phase)}`` [K,L,2,N] complex64 (fase calculada em float64).
    """
    w = (_TWO_PI * np.asarray(fd_hz, dtype=float) * float(t_s))[:, None, None, None]
    ph = np.mod(w * directions.astype(np.float64) + phases, _TWO_PI)
    return np.exp(1j * ph).astype(np.complex64)


def rotation(directions: np.ndarray, fd_hz: np.ndarray, dt_s: float) -> np.ndarray:
    """Per-step rotation ``e^{j2π f_D Δt dir}`` [K,L,2,N] complex64.

    PT-BR: Rotação por passo ``e^{j2π f_D Δt dir}`` [K,L,2,N] complex64.
    """
    w = (_TWO_PI * np.asarray(fd_hz, dtype=float) * float(dt_s))[:, None, None, None]
    return np.exp(1j * (w * directions.astype(np.float64))).astype(np.complex64)


def tap_amplitudes(phasors: np.ndarray, powers: np.ndarray) -> np.ndarray:
    """a [K, L] complex64 from the phasors and the tap powers P_l [L] (eq. F-19).

    PT-BR: a [K, L] complex64 a partir dos fasores e das potências dos taps P_l [L] (eq. F-19).
    """
    k, n_taps, _, n = phasors.shape
    # Σ_k Re(Z): view the complex64 array as interleaved float32 (re, im) pairs
    # PT: Σ_k Re(Z): enxerga o array complex64 como pares float32 (re, im) intercalados
    zv = phasors.reshape(-1, n).view(np.float32).reshape(-1, n, 2)
    s = np.einsum("kni->k", zv[:, :, :1]).reshape(k, n_taps, 2)
    amp = np.sqrt(np.asarray(powers, dtype=np.float32) / np.float32(n))
    return (s[..., 0] * amp + 1j * (s[..., 1] * amp)).astype(np.complex64)


def rayleigh_process(
    seed: int, link_id: np.ndarray, fd_hz: np.ndarray, t_s: np.ndarray, n_sin: int = 16, n_taps: int = 1
) -> np.ndarray:
    """Exact evaluation of the unit-power processes: [K, L, T] complex (reference/tests).

    PT-BR: Avaliação exata dos processos de potência unitária: [K, L, T] complexo (referência/testes).
    """
    d = zx_directions(seed, link_id, n_taps, n_sin)
    ph = zx_phases(seed, link_id, n_taps, n_sin)
    out = np.empty((len(link_id), n_taps, len(t_s)), dtype=np.complex128)
    for i, t in enumerate(np.asarray(t_s, dtype=float)):
        out[:, :, i] = tap_amplitudes(exact_phasors(d, ph, fd_hz, t), np.ones(n_taps))
    return out
