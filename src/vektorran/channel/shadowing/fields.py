"""Spatially correlated Gaussian random fields and counter-based random numbers.

Public utilities shared by the shadowing and fading components (``shadowing.md`` §2):

* :class:`CorrelatedFieldBank` — lazily created, keyed, stationary N(0,1) fields with the
  exponential autocorrelation ``R(d) = exp(-d/d_cor)`` of TR 38.901 §7.4.4 (eq. 7.4-5).
  Default method: circulant embedding on a regular grid (Dietrich & Newsam 1997; Wood &
  Chan 1994) + bilinear interpolation normalized to unit variance (``shadowing.md`` eq. S-2).
  Option ``"sos"``: sum of sinusoids with wave numbers drawn from the radial spectral
  density of the 2-D exponential covariance (``shadowing.md`` §4.4); unbounded area.
  Option ``"auto"``: circulant when the grid at the requested resolution fits in
  ``max_grid_points``, otherwise sos (small d_cor over large areas, e.g. O2I d_cor = 7 m).

  Accuracy note: the variance normalization of eq. (S-2) restores unit variance between
  grid nodes but scales the covariance by the same factor, so the correlation between
  off-grid points is slightly higher than ``exp(-d/d_cor)`` (measured, d_cor = 50 m: +0.04
  at 10 m with resolution_factor 10, +0.02 with 20). The sos method is exact in the
  ensemble at every distance.
* :func:`hash_uniform` / :func:`hash_normal` — counter-based (stateless) random numbers
  from a 64-bit seed and integer counters (SplitMix64 finalizer, Steele et al. 2014). Used
  where a value must depend only on *what* it describes (link, tap, ...) and not on the
  order in which values are requested.

Same key + same base seed -> the same field, independently of creation order (the field
seed is derived from a stable digest of the key with ``numpy.random.SeedSequence``).

PT-BR: Campos aleatórios gaussianos espacialmente correlacionados e números aleatórios baseados em contador.

Utilitários públicos compartilhados pelos componentes de sombreamento e desvanecimento (``shadowing.md`` §2):

* :class:`CorrelatedFieldBank` — campos N(0,1) estacionários, indexados e criados sob demanda, com a
  autocorrelação exponencial ``R(d) = exp(-d/d_cor)`` da TR 38.901 §7.4.4 (eq. 7.4-5). Método default:
  circulant embedding em grade regular (Dietrich & Newsam 1997; Wood & Chan 1994) + interpolação bilinear
  normalizada para variância unitária (``shadowing.md`` eq. S-2). Opção ``"sos"``: soma de senoides com números
  de onda sorteados da densidade espectral radial da covariância exponencial 2-D (``shadowing.md`` §4.4); área
  ilimitada. Opção ``"auto"``: circulant quando a grade na resolução pedida cabe em ``max_grid_points``, senão
  sos (d_cor pequeno sobre áreas grandes, p.ex. O2I d_cor = 7 m).

  Nota de precisão: a normalização de variância da eq. (S-2) restaura a variância unitária entre os nós da
  grade, mas escala a covariância pelo mesmo fator, então a correlação entre pontos fora da grade fica um pouco
  acima de ``exp(-d/d_cor)`` (medido, d_cor = 50 m: +0.04 a 10 m com resolution_factor 10, +0.02 com 20). O
  método sos é exato no ensemble em qualquer distância.
* :func:`hash_uniform` / :func:`hash_normal` — números aleatórios baseados em contador (sem estado) a partir de
  uma semente de 64 bits e contadores inteiros (finalizador SplitMix64, Steele et al. 2014). Usados onde um
  valor deve depender apenas *do que* ele descreve (enlace, tap, ...) e não da ordem em que os valores são
  pedidos.

Mesma chave + mesma semente base -> o mesmo campo, independentemente da ordem de criação (a semente do campo é
derivada de um digest estável da chave com ``numpy.random.SeedSequence``).
"""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Hashable
from typing import Any, Literal

import numpy as np
import scipy.fft as sfft
from scipy.special import ndtr, ndtri

__all__ = [
    "CirculantField",
    "CorrelatedFieldBank",
    "FieldResolutionWarning",
    "SosField",
    "bilinear_variance",
    "exact_exponential_field",
    "hash_normal",
    "hash_u64",
    "hash_uniform",
    "stable_key_words",
]

Method = Literal["circulant", "sos", "auto"]


class FieldResolutionWarning(UserWarning):
    """The grid step was enlarged because the field would exceed ``max_grid_points``.

    PT-BR: O passo da grade foi aumentado porque o campo excederia ``max_grid_points``.
    """


# =============================================================================== hashing
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 output function applied element-wise (uint64, wrapping arithmetic).

    PT-BR: Função de saída do SplitMix64 aplicada elemento a elemento (uint64, aritmética com overflow).
    """
    z = x + _GOLDEN
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


def hash_u64(seed: int, *counters: Any) -> np.ndarray:
    """uint64 hash of ``seed`` and integer counters (broadcast together).

    PT-BR: Hash uint64 de ``seed`` e contadores inteiros (difundidos juntos).
    """
    with np.errstate(over="ignore"):
        h = _splitmix64(np.array([seed & 0xFFFFFFFFFFFFFFFF], dtype=np.uint64))
        for c in counters:  # broadcasting grows progressively (cheap leading stages)
            # PT: a difusão cresce progressivamente (estágios iniciais baratos)
            p = np.atleast_1d(np.asarray(c)).astype(np.uint64)
            h = _splitmix64(h ^ (p * _M1))
    return h


def hash_uniform(seed: int, *counters: Any) -> np.ndarray:
    """U(0,1) (open interval, 53-bit) from ``seed`` and integer counters.

    PT-BR: U(0,1) (intervalo aberto, 53 bits) a partir de ``seed`` e contadores inteiros.
    """
    h = hash_u64(seed, *counters)
    return ((h >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)


def hash_normal(seed: int, *counters: Any) -> np.ndarray:
    """N(0,1) from ``seed`` and integer counters (inverse-CDF of :func:`hash_uniform`).

    PT-BR: N(0,1) a partir de ``seed`` e contadores inteiros (CDF inversa de :func:`hash_uniform`).
    """
    return ndtri(hash_uniform(seed, *counters))


def _canon(key: Any) -> Any:
    if isinstance(key, tuple | list):
        return tuple(_canon(k) for k in key)
    if isinstance(key, np.generic):
        return key.item()
    return key


def stable_key_words(key: Hashable) -> list[int]:
    """Four 32-bit words of a process-independent digest of ``key`` (ints, str, tuples).

    PT-BR: Quatro palavras de 32 bits de um digest de ``key`` independente do processo (ints, str, tuplas).
    """
    d = hashlib.blake2b(repr(_canon(key)).encode(), digest_size=16).digest()
    return [int.from_bytes(d[i : i + 4], "little") for i in range(0, 16, 4)]


# =============================================================================== helpers / auxiliares
def bilinear_variance(fx: np.ndarray, fy: np.ndarray, rho1: float, rho2: float) -> np.ndarray:
    """``w^T R w`` of eq. (S-2) for bilinear weights at fractional offsets ``fx, fy``.

    ``rho1 = exp(-step/d_cor)`` (axis neighbours), ``rho2 = exp(-sqrt(2) step/d_cor)``
    (diagonal neighbours).

    PT-BR: ``w^T R w`` da eq. (S-2) para pesos bilineares nos offsets fracionários ``fx, fy``.

    ``rho1 = exp(-step/d_cor)`` (vizinhos no eixo), ``rho2 = exp(-sqrt(2) step/d_cor)`` (vizinhos na diagonal).
    """
    w00 = (1 - fx) * (1 - fy)
    w10 = fx * (1 - fy)
    w01 = (1 - fx) * fy
    w11 = fx * fy
    return (
        w00 * w00
        + w10 * w10
        + w01 * w01
        + w11 * w11
        + 2 * rho1 * (w00 * w10 + w00 * w01 + w10 * w11 + w01 * w11)
        + 2 * rho2 * (w00 * w11 + w10 * w01)
    )


def exact_exponential_field(xy: np.ndarray, dcor: float, rng: np.random.Generator) -> np.ndarray:
    """Reference sampler (Cholesky, exact at the points; O(N^3)): N(0,1) with
    ``Cov = exp(-||x_u - x_v|| / dcor)`` (``shadowing.md`` §4.3).

    PT-BR: Amostrador de referência (Cholesky, exato nos pontos; O(N^3)): N(0,1) com ``Cov = exp(-||x_u - x_v|| /
    dcor)``
    (``shadowing.md`` §4.3).
    """
    xy = np.asarray(xy, dtype=float)[:, :2]
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    r = np.exp(-d / dcor) + 1e-10 * np.eye(len(xy))
    return np.linalg.cholesky(r) @ rng.standard_normal(len(xy))


# =============================================================================== fields / campos
class CirculantField:
    """One realization on a regular grid (float32) + normalized bilinear interpolation.

    PT-BR: Uma realização em grade regular (float32) + interpolação bilinear normalizada.
    """

    def __init__(self, x0: float, y0: float, step: float, dcor: float, values: np.ndarray):
        self.x0, self.y0, self.step, self.dcor = float(x0), float(y0), float(step), float(dcor)
        self.values = values
        self.nx, self.ny = values.shape
        self._rho1 = math.exp(-self.step / self.dcor)
        self._rho2 = math.exp(-math.sqrt(2.0) * self.step / self.dcor)

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        gx = np.clip((xy[..., 0] - self.x0) / self.step, 0.0, self.nx - 1.0)
        gy = np.clip((xy[..., 1] - self.y0) / self.step, 0.0, self.ny - 1.0)
        ix = np.minimum(np.floor(gx).astype(np.int64), self.nx - 2)
        iy = np.minimum(np.floor(gy).astype(np.int64), self.ny - 2)
        fx = gx - ix
        fy = gy - iy
        v = self.values
        num = (
            (1 - fx) * (1 - fy) * v[ix, iy]
            + fx * (1 - fy) * v[ix + 1, iy]
            + (1 - fx) * fy * v[ix, iy + 1]
            + fx * fy * v[ix + 1, iy + 1]
        )
        return num / np.sqrt(bilinear_variance(fx, fy, self._rho1, self._rho2))


class SosField:
    """Sum-of-sinusoids field (``shadowing.md`` §4.4); exact covariance in the ensemble.

    PT-BR: Campo por soma de senoides (``shadowing.md`` §4.4); covariância exata no ensemble.
    """

    def __init__(self, dcor: float, rng: np.random.Generator, n_sinusoids: int = 1000):
        self.dcor = float(dcor)
        n = int(n_sinusoids)
        u = rng.random(n)
        k = np.sqrt((1.0 - u) ** -2 - 1.0) / self.dcor
        ang = rng.uniform(0.0, 2 * np.pi, n)
        self.kx, self.ky = k * np.cos(ang), k * np.sin(ang)
        self.phase = rng.uniform(0.0, 2 * np.pi, n)
        self.amp = math.sqrt(2.0 / n)

    @property
    def nbytes(self) -> int:
        return int(self.kx.nbytes * 3)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        flat = xy.reshape(-1, xy.shape[-1])
        out = np.empty(flat.shape[0])
        for s in range(0, flat.shape[0], 2048):
            x = flat[s : s + 2048, 0:1]
            y = flat[s : s + 2048, 1:2]
            out[s : s + 2048] = self.amp * np.cos(x * self.kx + y * self.ky + self.phase).sum(axis=1)
        return out.reshape(xy.shape[:-1])


class CorrelatedFieldBank:
    """Keyed bank of N(0,1) fields with exponential autocorrelation (``shadowing.md`` §2).

    ``area_bbox = (x_min, y_min, x_max, y_max)`` [m] is the region covered by grid fields
    (queries outside are clamped to the border). ``rng`` (or an explicit integer ``seed``)
    provides the base seed; each field's generator is derived from the base seed and a
    stable digest of ``(key, d_cor)``, so fields do not depend on creation order.

    PT-BR: Banco indexado de campos N(0,1) com autocorrelação exponencial (``shadowing.md`` §2).

    ``area_bbox = (x_min, y_min, x_max, y_max)`` [m] é a região coberta pelos campos em grade (consultas fora dela
    são saturadas na borda). ``rng`` (ou uma ``seed`` inteira explícita) fornece a semente base; o gerador de cada
    campo é derivado da semente base e de um digest estável de ``(key, d_cor)``, então os campos não dependem da
    ordem de criação.
    """

    def __init__(
        self,
        area_bbox: tuple[float, float, float, float] | np.ndarray,
        rng: np.random.Generator | None = None,
        method: Method = "circulant",
        resolution_factor: float = 10.0,
        *,
        seed: int | None = None,
        max_grid_points: int = 4_000_000,
        padding_factor: float = 4.0,
        n_sinusoids: int = 1000,
    ):
        x0, y0, x1, y1 = (float(v) for v in area_bbox)
        if not (x1 >= x0 and y1 >= y0):
            raise ValueError(f"invalid area_bbox {area_bbox}")
        if method not in ("circulant", "sos", "auto"):
            raise ValueError(f"unknown method {method!r}")
        if seed is None:
            if rng is None:
                raise ValueError("give rng or seed")
            seed = int(rng.integers(0, 2**63 - 1))
        self.bbox = (x0, y0, x1, y1)
        self.seed = int(seed)
        self.method: Method = method
        self.resolution_factor = float(resolution_factor)
        self.max_grid_points = int(max_grid_points)
        self.padding_factor = float(padding_factor)
        self.n_sinusoids = int(n_sinusoids)
        self._fields: dict[tuple[Any, float], CirculantField | SosField] = {}
        self._eigs: dict[tuple[int, int, float], np.ndarray] = {}

    # ------------------------------------------------------------------ queries / consultas
    def normal(self, key: Hashable, dcor: float, xy: np.ndarray) -> np.ndarray:
        """N(0,1) values of field ``key`` (autocorrelation ``exp(-d/dcor)``) at ``xy[...,2]``.

        PT-BR: Valores N(0,1) do campo ``key`` (autocorrelação ``exp(-d/dcor)``) em ``xy[...,2]``.
        """
        return self.field(key, dcor)(np.asarray(xy, dtype=float)[..., :2])

    def uniform(self, key: Hashable, dcor: float, xy: np.ndarray) -> np.ndarray:
        """U(0,1) marginals: ``Phi(normal(key, dcor, xy))``.

        PT-BR: Marginais U(0,1): ``Phi(normal(key, dcor, xy))``.
        """
        return ndtr(self.normal(key, dcor, xy))

    def field(self, key: Hashable, dcor: float) -> CirculantField | SosField:
        dcor = float(dcor)
        if not dcor > 0:
            raise ValueError("dcor must be > 0")
        ck = (_canon(key), dcor)
        f = self._fields.get(ck)
        if f is None:
            gen = np.random.Generator(
                np.random.PCG64(
                    np.random.SeedSequence([self.seed & 0xFFFFFFFF, self.seed >> 32, *stable_key_words(ck)])
                )
            )
            f = self._make_sos(dcor, gen) if self.field_method(dcor) == "sos" else self._make_circulant(dcor, gen)
            self._fields[ck] = f
        return f

    @property
    def n_fields(self) -> int:
        return len(self._fields)

    @property
    def nbytes(self) -> int:
        return sum(f.nbytes for f in self._fields.values())

    def clear(self) -> None:
        self._fields.clear()
        self._eigs.clear()

    # ------------------------------------------------------------------ generators / geradores
    def _make_sos(self, dcor: float, gen: np.random.Generator) -> SosField:
        return SosField(dcor, gen, self.n_sinusoids)

    def field_method(self, dcor: float) -> str:
        """Generator used for a field of correlation distance ``dcor``.

        PT-BR: Gerador usado para um campo com distância de correlação ``dcor``.
        """
        if self.method != "auto":
            return self.method
        _, nx, ny = self.grid_shape(dcor, capped=False)
        return "circulant" if nx * ny <= self.max_grid_points else "sos"

    def grid_shape(self, dcor: float, capped: bool = True) -> tuple[float, int, int]:
        """(step, nx, ny) of the grid used for ``dcor`` (after the ``max_grid_points`` cap).

        PT-BR: (step, nx, ny) da grade usada para ``dcor`` (após o limite ``max_grid_points``).
        """
        x0, y0, x1, y1 = self.bbox
        step = dcor / self.resolution_factor
        nx = max(2, math.ceil((x1 - x0) / step) + 1)
        ny = max(2, math.ceil((y1 - y0) / step) + 1)
        if capped and nx * ny > self.max_grid_points:
            step *= math.sqrt(nx * ny / self.max_grid_points) * 1.001
            nx = max(2, math.ceil((x1 - x0) / step) + 1)
            ny = max(2, math.ceil((y1 - y0) / step) + 1)
            warnings.warn(
                f"field d_cor={dcor} m: grid step enlarged to {step:.3g} m "
                f"(resolution factor {dcor / step:.2f}) to respect max_grid_points",
                FieldResolutionWarning,
                stacklevel=4,
            )
        return step, nx, ny

    def _make_circulant(self, dcor: float, gen: np.random.Generator) -> CirculantField:
        step, nx, ny = self.grid_shape(dcor)
        pad = math.ceil(self.padding_factor * dcor / step)
        px = sfft.next_fast_len(nx + pad)
        py = sfft.next_fast_len(ny + pad)
        ekey = (px, py, round(step / dcor, 12))
        sq = self._eigs.get(ekey)
        if sq is None:
            i = np.arange(px)
            j = np.arange(py)
            di = np.minimum(i, px - i).astype(float)
            dj = np.minimum(j, py - j).astype(float)
            c = np.exp(-(step / dcor) * np.hypot(di[:, None], dj[None, :]))  # eq. (S-1)
            lam = np.maximum(sfft.fft2(c, workers=-1).real, 0.0)  # clip tiny negative eigenvalues
            # PT: corta autovalores negativos minúsculos
            # mean(lam) is the variance of the clipped field; rescale to exactly 1
            # PT: mean(lam) é a variância do campo cortado; reescala para exatamente 1
            sq = np.sqrt(lam / (px * py * lam.mean()))
            self._eigs[ekey] = sq
        z = gen.standard_normal((px, py)) + 1j * gen.standard_normal((px, py))
        f = sfft.fft2(sq * z, workers=-1)
        values = np.ascontiguousarray(f.real[:nx, :ny], dtype=np.float32)
        x0, y0, _, _ = self.bbox
        return CirculantField(x0, y0, step, dcor, values)
