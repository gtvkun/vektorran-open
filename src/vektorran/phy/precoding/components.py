"""Registered ``precoder`` components (interfaces v1.2, ``docs/INTERFACES.md`` "Changes in v1.2").

Single-user (``phy.precoder``), called by the engine as ``weights(H, csi, ues=, layers=)`` with
``H`` [K,B,R,T] the slot's serving channel of the scheduled UEs; return W [K,B',T,L_max] with
unit-norm columns for ``l < layers[k]`` and zero columns beyond:

* ``type1`` — Type I single-panel codebook (TS 38.214 §5.2.2.2.1) with the **reported** PMI
  (``csi.pmi`` [U] wideband or [U,S] per sub-band, delayed CSI); ignores ``H``.
* ``svd`` — eigen-beamforming: right singular vectors of the slot's channel per RB or of the
  wideband covariance (ideal CSIT, upper bound; Telatar 1999).

Multi-user (``phy.mimo.mu_precoder``), ``weights(Heff [G,N,T]) -> [G,T,N]`` on stacked effective
channels (one row per co-scheduled stream):

* ``zf`` — zero forcing (pseudo-inverse); ``rzf`` — regularized ZF (Peel, Hochwald &
  Swindlehurst, IEEE Trans. Commun. 53(1), 2005).

PT-BR: Componentes ``precoder`` registrados (interfaces v1.2, ``docs/INTERFACES.md`` "Changes in v1.2").

Monousuário (``phy.precoder``), chamado pelo motor como ``weights(H, csi, ues=, layers=)`` com ``H`` [K,B,R,T]
o canal servidor do slot dos UEs escalonados; devolve W [K,B',T,L_max] com colunas de norma unitária para
``l < layers[k]`` e colunas zero além disso:

* ``type1`` — codebook Type I de painel único (TS 38.214 §5.2.2.2.1) com o PMI **reportado** (``csi.pmi`` [U]
  wideband ou [U,S] por sub-banda, CSI atrasada); ignora ``H``.
* ``svd`` — eigen-beamforming: vetores singulares à direita do canal do slot por RB ou da covariância wideband
  (CSIT ideal, limite superior; Telatar 1999).

Multiusuário (``phy.mimo.mu_precoder``), ``weights(Heff [G,N,T]) -> [G,T,N]`` sobre canais efetivos empilhados
(uma linha por fluxo co-escalonado):

* ``zf`` — zero forcing (pseudo-inversa); ``rzf`` — ZF regularizado (Peel, Hochwald & Swindlehurst, IEEE
  Trans. Commun. 53(1), 2005).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.antenna.codebook import codebook_for
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register
from vektorran.phy.cqi import subband_index
from vektorran.phy.precoding.linear import rzf_precoder, svd_precoder

__all__ = ["RzfPrecoder", "SvdPrecoder", "TypeIPrecoder", "ZfPrecoder"]


def _ues_layers(H: np.ndarray, csi: Any, ues: Any, layers: Any) -> tuple[np.ndarray, np.ndarray]:
    k = H.shape[0]
    u = np.arange(k) if ues is None else np.asarray(ues, dtype=np.int64)
    if layers is None:
        ri = getattr(csi, "ri", None)
        layers = np.asarray(ri)[u] if ri is not None else np.ones(k)
    return u, np.maximum(np.asarray(layers, dtype=np.int64), 1)


@register(
    "precoder",
    "type1",
    summary="Type I single-panel codebook precoder (TS 38.214 §5.2.2.2.1, mode 1, ranks 1-4) with the reported PMI.",
    description=(
        "W = codebook matrix of the PMI reported in the (delayed) CSI for the transmission rank; if the rank "
        "differs from the reported RI the beam (i11, i12) is kept. Sub-band PMI ([U,S]) is expanded to RBs. "
        "UEs without a PMI (-1) use PMI 0."
    ),
    references=["3GPP TS 38.214 V17 §5.2.2.2.1 (Tab. 5.2.2.2.1-1..-4)"],
    status="tested",
    author="VektorRAN contributors",
)
class TypeIPrecoder(Component):
    """Codebook (PMI) precoder.

    PT-BR: Precoder por codebook (PMI).
    """

    class Params(ParamsModel):
        pass

    params: Params

    def weights(self, H: np.ndarray, csi: Any, ues: Any = None, layers: Any = None) -> np.ndarray:
        assert self.info is not None, "reset(info) must be called first"
        cb = codebook_for(self.info.ports)
        u, nu = _ues_layers(H, csi, ues, layers)
        nu = np.minimum(nu, cb.max_rank)
        k, t = u.size, cb.n_ports
        pmi_all = getattr(csi, "pmi", None)
        pmi: np.ndarray = np.zeros(k, dtype=np.int64) if pmi_all is None else np.asarray(pmi_all)[u].astype(np.int64)
        ri_all = getattr(csi, "ri", None)
        ri = nu.copy() if ri_all is None else np.clip(np.asarray(ri_all)[u].astype(np.int64), 1, cb.max_rank)
        if pmi.ndim == 2:  # sub-band PMI -> per RB / PT: PMI de sub-banda -> por RB
            n_b = H.shape[1] if H.ndim >= 4 else self.info.n_rb
            size = getattr(csi, "subband_size_rb", None) or n_b
            sb, _ = subband_index(n_b, int(size))
            pmi = pmi[:, np.minimum(sb, pmi.shape[1] - 1)]  # [K,B]
        else:
            pmi = pmi[:, None]  # [K,1]
        l_max = int(nu.max()) if k else 1
        out = np.zeros((k, pmi.shape[1], t, l_max), dtype=np.complex128)
        for r in np.unique(nu):
            sel = nu == r
            p = cb.convert(pmi[sel], ri[sel][:, None], r) if np.any(ri[sel] != r) else np.maximum(pmi[sel], 0)
            p = np.minimum(p, cb.n_pmi(int(r)) - 1)
            out[sel, :, :, :r] = cb.matrices(int(r))[p]
        return out


@register(
    "precoder",
    "svd",
    summary="Eigen-beamforming: right singular vectors of the slot's channel (ideal CSIT upper bound).",
    references=["E. Telatar, 'Capacity of multi-antenna Gaussian channels', Eur. Trans. Telecom. 10(6), 1999"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"granularity": "wideband"}],
)
class SvdPrecoder(Component):
    """SVD/eigen precoder (equal power per layer).

    PT-BR: Precoder SVD/eigen (potência igual por camada).
    """

    class Params(ParamsModel):
        granularity: Literal["rb", "wideband"] = Field(
            "rb", description="One SVD per RB, or the eigenvectors of the wideband covariance Σ_b H_bᴴH_b."
        )

    params: Params

    def weights(self, H: np.ndarray, csi: Any, ues: Any = None, layers: Any = None) -> np.ndarray:
        H = np.asarray(H)
        if H.ndim == 3:  # [K,R,T] -> [K,1,R,T]
            H = H[:, None]
        _, nu = _ues_layers(H, csi, ues, layers)
        t = H.shape[-1]
        nu = np.minimum(nu, min(H.shape[-2], t))
        if self.params.granularity == "wideband":
            cov = np.einsum("kbrt,kbrs->kts", np.conj(H), H)
            _, vec = np.linalg.eigh(cov)
            v = vec[:, None, :, ::-1]  # [K,1,T,T] descending eigenvalues
            # PT: [K,1,T,T] autovalores em ordem decrescente
        else:
            v = svd_precoder(H, t)  # [K,B,T,T]
        l_max = int(nu.max()) if nu.size else 1
        w = np.array(v[..., :l_max], dtype=np.complex128)
        keep = np.arange(l_max)[None, :] < nu[:, None]  # [K,L]
        return w * keep[:, None, None, :]


class _MuBase(Component):
    _alpha = 0.0

    def weights(self, H: np.ndarray, csi: Any = None) -> np.ndarray:
        return rzf_precoder(np.asarray(H), self._alpha)


@register(
    "precoder",
    "zf",
    summary="Zero-forcing multi-user precoder on stacked effective channels (unit-norm columns).",
    references=["C. B. Peel, B. M. Hochwald, A. L. Swindlehurst, IEEE Trans. Commun. 53(1), 2005"],
    status="tested",
    author="VektorRAN contributors",
)
class ZfPrecoder(_MuBase):
    """W = H⁺ (columns normalized).

    PT-BR: W = H⁺ (colunas normalizadas).
    """

    class Params(ParamsModel):
        pass

    params: Params


@register(
    "precoder",
    "rzf",
    summary="Regularized zero-forcing (MMSE-like) multi-user precoder, W = Hᴴ(HHᴴ + α·tr/N·I)⁻¹.",
    references=["C. B. Peel, B. M. Hochwald, A. L. Swindlehurst, IEEE Trans. Commun. 53(1), 2005"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"alpha": 0.5}],
)
class RzfPrecoder(_MuBase):
    """Regularized ZF.

    PT-BR: ZF regularizado.
    """

    class Params(ParamsModel):
        alpha: float = Field(0.1, ge=0, le=100, description="Regularization relative to the mean channel power.")

    params: Params

    def reset(self, info: Any) -> None:
        super().reset(info)
        self._alpha = float(self.params.alpha)

    def weights(self, H: np.ndarray, csi: Any = None) -> np.ndarray:
        return rzf_precoder(np.asarray(H), float(self.params.alpha))
