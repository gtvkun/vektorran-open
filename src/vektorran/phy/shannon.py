"""Truncated-Shannon link abstraction and link adaptation (reference/minimal components).

* Effective SINR: capacity-equivalent mean over the allocated RBs/layers,
  ``γ_eff = 2^{mean log2(1+γ)} - 1`` (mutual-information averaging with the Gaussian-input
  capacity as information measure).
* Link adaptation: ``TBS = ⌊N'_RE · N_RB · ν · (1-η) · min(log2(1+γ_eff·10^{(Δ_OLLA-Δ_bo)/10}), S_max)⌋``
  with overhead η, back-off Δ_bo and maximum spectral efficiency S_max (attenuated and
  truncated Shannon bound, Mogensen et al., IEEE VTC-Spring 2007, eq. (1)). MCS is not
  used (``mcs = modcod = -1``).
* BLER: a TB fails only if its size exceeds the Shannon capacity ``N_RE·ν·log2(1+γ_eff)`` of
  the *actual* effective SINR (outage, BLER ∈ {0,1}); no BLER curve.

PT-BR: Abstração e adaptação de enlace por Shannon truncado (componentes de referência/mínimos).

* SINR efetiva: média equivalente em capacidade sobre os RBs/camadas alocados,
  ``γ_eff = 2^{mean log2(1+γ)} - 1`` (média de informação mútua com a capacidade de entrada gaussiana como
  medida de informação).
* Adaptação de enlace: ``TBS = ⌊N'_RE · N_RB · ν · (1-η) · min(log2(1+γ_eff·10^{(Δ_OLLA-Δ_bo)/10}), S_max)⌋``
  com sobrecarga η, back-off Δ_bo e eficiência espectral máxima S_max (limitante de Shannon atenuado e truncado,
  Mogensen et al., IEEE VTC-Spring 2007, eq. (1)). O MCS não é usado (``mcs = modcod = -1``).
* BLER: um TB falha apenas se o seu tamanho excede a capacidade de Shannon ``N_RE·ν·log2(1+γ_eff)`` da SINR
  efetiva *real* (outage, BLER ∈ {0,1}); sem curva de BLER.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import CsiReport, RbEstimate
from vektorran.core.registry import register
from vektorran.core.state import lin2db
from vektorran.phy.la_base import LinkAdaptationBase

_REFS = [
    "P. Mogensen et al., 'LTE Capacity Compared to the Shannon Bound', IEEE VTC2007-Spring, eq. (1)",
    "C. E. Shannon, 'A Mathematical Theory of Communication', Bell Syst. Tech. J., 1948",
]


def capacity_mean_sinr(sinr_lin: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """[U] capacity-equivalent effective SINR (linear) over the masked entries of
    [U,B] or [U,B,L] arrays (0 where nothing is masked). Only masked entries are evaluated.

    PT-BR: [U] SINR efetiva equivalente em capacidade (linear) sobre as entradas mascaradas de arrays [U,B] ou [U,B,L]
    (0 onde nada está mascarado). Apenas as entradas mascaradas são avaliadas.
    """
    n_u = mask.shape[0]
    sb = np.broadcast_to(sinr_lin, mask.shape)
    if sb.ndim > 1 and all(st == 0 for st in sb.strides[1:]):  # frequency-flat (broadcast view)
        # PT: plano em frequência (visão difundida)
        col = np.maximum(sb.reshape(n_u, -1)[:, 0] if sb.size else np.zeros(n_u), 0.0)
        return np.where(mask.reshape(n_u, -1).any(axis=1), col, 0.0)
    m2 = mask.reshape(n_u, -1)
    rows, cols = np.nonzero(m2)
    out = np.zeros(n_u)
    if rows.size == 0:
        return out
    s2 = np.broadcast_to(sinr_lin, mask.shape).reshape(n_u, -1)
    c = np.log2(1.0 + np.maximum(s2[rows, cols], 0.0))
    n = np.bincount(rows, minlength=n_u)
    tot = np.bincount(rows, weights=c, minlength=n_u)
    nz = n > 0
    out[nz] = np.exp2(tot[nz] / n[nz]) - 1.0
    return out


@register(
    "link_abstraction",
    "shannon",
    summary="Capacity-averaged effective SINR; outage-only BLER (0/1) against Shannon capacity.",
    summary_pt=(
        "SINR efetiva pela média de capacidade; BLER apenas de "
        "indisponibilidade (outage) (0/1) em relação à capacidade de Shannon."
    ),
    references=_REFS,
    status="experimental",
    author="VektorRAN contributors",
)
class ShannonAbstraction(Component):
    """Shannon link-to-system mapping.

    PT-BR: Mapeamento enlace-sistema por Shannon.
    """

    class Params(ParamsModel):
        tolerance: float = Field(
            1e-9,
            ge=0,
            description="Relative rate tolerance before outage.",
            json_schema_extra={"description_pt": "Tolerância relativa de taxa antes da indisponibilidade."},
        )

    params: Params

    def effective_sinr(self, sinr_layer_lin: np.ndarray, mask: np.ndarray, modcod: np.ndarray) -> np.ndarray:
        eff = capacity_mean_sinr(sinr_layer_lin, mask)
        has = mask.reshape(mask.shape[0], -1).any(axis=1)
        out = np.full(mask.shape[0], np.nan)
        out[has] = lin2db(eff[has])
        return out

    def bler(
        self,
        sinr_eff_db: np.ndarray,
        modcod: np.ndarray,
        n_re: np.ndarray,
        harq_state: Any = None,
        *,
        tbs_bits: np.ndarray | None = None,
        layers: np.ndarray | None = None,
    ) -> np.ndarray:
        sinr_eff_db = np.asarray(sinr_eff_db, dtype=float)
        if tbs_bits is None:
            return np.zeros(sinr_eff_db.shape)
        nu = np.maximum(np.asarray(layers if layers is not None else 1), 1)
        g = np.where(np.isfinite(sinr_eff_db), 10.0 ** (np.nan_to_num(sinr_eff_db, nan=-300.0) / 10.0), 0.0)
        cap = np.asarray(n_re) * nu * np.log2(1.0 + g)
        fail = (np.asarray(tbs_bits) > cap * (1.0 + self.params.tolerance)) & (np.asarray(tbs_bits) > 0)
        return fail.astype(float)

    def decode(self, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return rng.random(np.shape(p)) >= p


@register(
    "link_adaptation",
    "shannon",
    summary="TBS from the truncated/attenuated Shannon bound of the CSI SINR (no MCS, no OLLA).",
    summary_pt="TBS a partir do limite de Shannon truncado/atenuado da SINR da CSI (sem MCS, sem OLLA).",
    references=_REFS,
    status="experimental",
    author="VektorRAN contributors",
)
class ShannonLinkAdaptation(LinkAdaptationBase):
    """Shannon-bound link adaptation; needs ``csi.sinr_rb_lin``.

    PT-BR: Adaptação de enlace pelo limitante de Shannon; precisa de ``csi.sinr_rb_lin``.
    """

    class Params(ParamsModel):
        max_se_bps_hz: float = Field(
            5.5547,
            gt=0,
            description="Max spectral efficiency per layer (64QAM, TS 38.214 Table 5.1.3.1-1).",
            json_schema_extra={
                "description_pt": "Eficiência espectral máxima por camada (64QAM, TS 38.214 Tabela 5.1.3.1-1).",
                "unit": "bit/s/Hz",
            },
        )
        overhead: float = Field(
            0.0,
            ge=0,
            lt=1,
            description="Fraction of REs lost to overhead.",
            json_schema_extra={"description_pt": "Fração de REs perdida com overhead."},
        )
        backoff_db: float = Field(
            0.0,
            ge=0,
            description="SINR back-off.",
            json_schema_extra={"description_pt": "Recuo (back-off) de SINR.", "unit": "dB"},
        )

    params: Params

    def _adj(self, csi: CsiReport) -> np.ndarray:
        """γ_adj [U,B] (linear); keeps broadcast (frequency-flat) views cheap.

        PT-BR: γ_adj [U,B] (linear); mantém baratas as visões difundidas (planas em frequência).
        """
        assert self.info is not None, "reset(info) must be called first"
        s = csi.sinr_rb_lin
        if s is None:
            raise ValueError("ShannonLinkAdaptation needs CSI with sinr_rb_lin")
        k = 10.0 ** ((self.offset_db - self.params.backoff_db) / 10.0)
        if s.ndim == 2 and s.shape[1] > 1 and s.strides[1] == 0:  # keep frequency-flat views flat
            # PT: mantém planas as visões planas em frequência
            return np.broadcast_to(s[:, :1] * k[:, None], s.shape)
        return s * k[:, None]

    def _se(self, g: np.ndarray) -> np.ndarray:
        return np.minimum(np.log2(1.0 + g), self.params.max_se_bps_hz)

    def rb_estimates(self, csi: CsiReport, layers: np.ndarray) -> RbEstimate:
        assert self.info is not None
        g = self._adj(csi)
        n_u, n_b = g.shape
        flat = n_b > 1 and g.strides[1] == 0
        col = g[:, :1] if flat else g
        nu = np.maximum(np.asarray(layers, dtype=np.float64), 1.0)[:, None]
        bits = self.info.n_re_per_rb * nu * (1.0 - self.params.overhead) * self._se(col)
        sinr_db = lin2db(col)
        if flat:
            bits = np.broadcast_to(bits, (n_u, n_b))
            sinr_db = np.broadcast_to(sinr_db, (n_u, n_b))
        return RbEstimate(sinr_db=sinr_db, mcs=np.broadcast_to(np.int16(-1), (n_u, n_b)), bits=bits)

    def select(self, csi: CsiReport, rbs: np.ndarray, layers: np.ndarray) -> np.ndarray:
        return np.full(rbs.shape[0], -1, dtype=np.int16)

    def sinr_estimate_db(self, csi: CsiReport, rbs: np.ndarray) -> np.ndarray:
        eff = capacity_mean_sinr(self._adj(csi), rbs)
        out = np.full(rbs.shape[0], np.nan)
        has = rbs.any(axis=1)
        out[has] = lin2db(eff[has])
        return out

    def tbs(self, mcs: np.ndarray, rbs: np.ndarray, layers: np.ndarray, csi: CsiReport) -> np.ndarray:
        assert self.info is not None
        n_rb = rbs.sum(axis=1)
        eff = capacity_mean_sinr(self._adj(csi), rbs)
        bits = self.info.n_re_per_rb * n_rb * np.maximum(layers, 1) * (1.0 - self.params.overhead) * self._se(eff)
        return np.where(n_rb > 0, np.floor(bits), 0).astype(np.int64)
