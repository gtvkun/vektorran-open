"""Far-field cascaded BS→RIS→UE power gain (``docs/specs/ris.md`` §3).

Free-space model of Tang et al. (IEEE TWC 2021, general model, Theorem 1) in the far field of every element
(element distances ≈ the centre distances ``d_1`` (BS–RIS) and ``d_2`` (RIS–UE), patterns evaluated at the centre
angles)::

    P_r / P_t = G_t G_r · G d_x d_y λ² / (64 π³) · F(θ_in) F(θ_out) · A² / (d_1² d_2²) · |AF|²
    AF        = Σ_n a_n b_n e^{jθ_n}            (``a_n``, ``b_n``: plane-wave phases, ``ris.geometry``)

``G_t`` is the BS antenna gain towards the panel (the scenario ``antenna`` component), ``G_r = 1`` (0 dBi UE, as
the direct link of the engine), ``F(θ) = cos^q θ`` the element power pattern (0 behind the panel), ``G`` the
element gain (default ``4π d_x d_y / λ²``, which turns the formula into the physical-optics plate-scattering
result ``G_t G_r S² cos θ_in cos θ_out / (16 π² d_1² d_2²)`` for ``q = 1`` and coherent phases, ``S = N d_x d_y``)
and ``A`` the reflection amplitude. With coherent phases ``|AF|² = N²`` (the ``N²`` law of ``ris.md`` §3.2).

PT-BR: Ganho de potência em cascata BS→RIS→UE em campo distante (``docs/specs/ris.md`` §3).

Modelo de espaço livre de Tang et al. (IEEE TWC 2021, modelo geral, Teorema 1) no campo distante de todo
elemento (distâncias dos elementos ≈ as distâncias do centro ``d_1`` (BS–RIS) e ``d_2`` (RIS–UE), diagramas
avaliados nos ângulos do centro) — fórmula acima. ``G_t`` é o ganho da antena da BS na direção do painel (o
componente ``antenna`` do cenário), ``G_r = 1`` (UE de 0 dBi, como o enlace direto do motor), ``F(θ) = cos^q θ`` o
diagrama de potência do elemento (0 atrás do painel), ``G`` o ganho do elemento (padrão ``4π d_x d_y / λ²``, que
transforma a fórmula no resultado de espalhamento por placa da óptica física
``G_t G_r S² cos θ_in cos θ_out / (16 π² d_1² d_2²)`` para ``q = 1`` e fases coerentes, ``S = N d_x d_y``) e ``A`` a
amplitude de reflexão. Com fases coerentes ``|AF|² = N²`` (a lei ``N²`` de ``ris.md`` §3.2).
"""

from __future__ import annotations

import numpy as np

from vektorran.channel.pathloss.tr38901 import umi_los_db

Array = np.ndarray


def element_pattern(cos_theta: Array, q: float) -> Array:
    """Element power pattern ``F(θ) = cos^q θ`` for ``cos θ > 0`` (front half-space), else 0.

    PT-BR: Diagrama de potência do elemento ``F(θ) = cos^q θ`` para ``cos θ > 0`` (semiespaço frontal), senão 0.
    """
    c = np.asarray(cos_theta, dtype=float)
    return np.where(c > 0.0, np.maximum(c, 0.0) ** q, 0.0)


def element_gain_lin(dx_m: float, dy_m: float, lam_m: float, gain_db: float | None) -> float:
    """Element gain ``G`` (linear): ``4π d_x d_y / λ²`` (aperture of one element) or ``10^{gain_db/10}``.

    PT-BR: Ganho do elemento ``G`` (linear): ``4π d_x d_y / λ²`` (abertura de um elemento) ou ``10^{gain_db/10}``.
    """
    if gain_db is not None:
        return float(10.0 ** (gain_db / 10.0))
    return float(4.0 * np.pi * dx_m * dy_m / lam_m**2)


def hop_excess_db(d2d_m: Array, d3d_m: Array, h_tx_m: Array, h_rx_m: Array, fc_ghz: float, model: str) -> Array:
    """Extra loss of one hop over free space: 0 (``none``) or TR 38.901 UMi-LOS (Table 7.4.1-1) − FSPL
    (ITU-R P.525-4), clipped at 0.

    PT-BR: Perda extra de um salto sobre o espaço livre: 0 (``none``) ou UMi-LOS do TR 38.901 (Tabela 7.4.1-1) −
    FSPL (ITU-R P.525-4), limitada em 0.
    """
    d3 = np.maximum(np.asarray(d3d_m, dtype=float), 1.0)
    if model == "none":
        return np.zeros_like(d3)
    d2 = np.maximum(np.asarray(d2d_m, dtype=float), 1.0)
    h1 = np.maximum(np.asarray(h_tx_m, dtype=float), 1.5)
    h2 = np.maximum(np.asarray(h_rx_m, dtype=float), 1.5)
    hi, lo = np.maximum(h1, h2), np.minimum(h1, h2)
    pl = umi_los_db(d2, d3, hi, lo, fc_ghz)
    fspl = 32.45 + 20.0 * np.log10(fc_ghz) + 20.0 * np.log10(d3)
    return np.maximum(pl - fspl, 0.0)


def cascade_scale(
    g_bs_lin: Array,
    d1_m: Array,
    cos_in: Array,
    d2_m: Array,
    cos_out: Array,
    *,
    lam_m: float,
    dx_m: float,
    dy_m: float,
    q: float = 1.0,
    element_gain: float | None = None,
    amplitude: float = 1.0,
) -> Array:
    """[C,U] power gain of the cascaded path **per unit** ``|AF|²`` (module docstring): ``g_bs_lin`` [C] BS gain
    towards the panel, ``d1_m`` / ``cos_in`` [C], ``d2_m`` / ``cos_out`` [U]. Multiply by ``|AF|²`` (``N²`` when
    coherent).

    PT-BR: [C,U] ganho de potência do caminho em cascata **por unidade** de ``|AF|²`` (docstring do módulo):
    ``g_bs_lin`` [C] ganho da BS na direção do painel, ``d1_m`` / ``cos_in`` [C], ``d2_m`` / ``cos_out`` [U].
    Multiplique por ``|AF|²`` (``N²`` quando coerente).
    """
    g_e = element_gain if element_gain is not None else element_gain_lin(dx_m, dy_m, lam_m, None)
    k0 = g_e * dx_m * dy_m * lam_m**2 / (64.0 * np.pi**3) * amplitude**2
    tx = np.asarray(g_bs_lin, dtype=float) * element_pattern(cos_in, q) / np.asarray(d1_m, dtype=float) ** 2
    rx = element_pattern(cos_out, q) / np.asarray(d2_m, dtype=float) ** 2
    return k0 * tx[:, None] * rx[None, :]


def array_factor_power(a: Array, b: Array, w: Array) -> Array:
    """``|AF|²`` [C,U] with ``AF[c,u] = Σ_n a[c,n] b[u,n] w[·,n]``: ``a`` [C,N], ``b`` [U,N], ``w`` [N] (one
    configuration) or [U,N] (per UE) unit-modulus weights ``e^{jθ}``. One BLAS product: O(C·U·N).

    PT-BR: ``|AF|²`` [C,U] com ``AF[c,u] = Σ_n a[c,n] b[u,n] w[·,n]``: ``a`` [C,N], ``b`` [U,N], ``w`` [N] (uma
    configuração) ou [U,N] (por UE) pesos de módulo unitário ``e^{jθ}``. Um produto BLAS: O(C·U·N).
    """
    bw = b * (w[None, :] if w.ndim == 1 else w)
    af = a @ bw.T
    return af.real**2 + af.imag**2


def fraunhofer_m(aperture_m: float, lam_m: float) -> float:
    """Fraunhofer (far-field) distance ``2 D² / λ``.

    PT-BR: Distância de Fraunhofer (campo distante) ``2 D² / λ``.
    """
    return 2.0 * aperture_m**2 / lam_m
