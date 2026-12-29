"""Registered ``precoder`` components (interfaces v1.2, ``docs/INTERFACES.md`` "Changes in v1.2").

Single-user (``phy.precoder``), called by the engine as ``weights(H, csi, ues=, layers=)`` with
``H`` [K,B,R,T] the slot's serving channel of the scheduled UEs; return W [K,B',T,L_max] with
unit-norm columns for ``l < layers[k]`` and zero columns beyond:

* ``type1`` — Type I single-panel codebook (TS 38.214 §5.2.2.2.1) with the **reported** PMI
  (``csi.pmi`` [U] wideband or [U,S] per sub-band, delayed CSI); ignores ``H``.
* ``svd`` — eigen-beamforming: right singular vectors of the slot's channel per RB or of the
  wideband covariance (ideal CSIT, upper bound; Telatar 1999).
* ``dft_grid`` — analog-like rank-1 beam: the oversampled 2D DFT beam (co-phased on dual-polarized ports) with
  the largest wideband received power on the slot's channel (ideal beam search).

Multi-user (``phy.mimo.mu_precoder``), ``weights(Heff [G,N,T]) -> [G,T,N]`` on stacked effective
channels (one row per co-scheduled stream):

* ``zf`` — zero forcing (pseudo-inverse); ``rzf`` — regularized ZF (Peel, Hochwald &
  Swindlehurst, IEEE Trans. Commun. 53(1), 2005).

PT-BR: Componentes ``precoder`` registrados (interfaces v1.2, ``docs/INTERFACES.md`` "Changes in v1.2").

Monousuário (``phy.precoder``), chamado pelo motor como ``weights(H, csi, ues=, layers=)`` com ``H`` [K,B,R,T]
o canal servidor do slot dos UEs escalonados; retorna W [K,B',T,L_max] com colunas de norma unitária para
``l < layers[k]`` e colunas zero além disso:

* ``type1`` — codebook Type I de painel único (TS 38.214 §5.2.2.2.1) com o PMI **reportado** (``csi.pmi`` [U]
  wideband ou [U,S] por sub-banda, CSI atrasada); ignora ``H``.
* ``svd`` — conformação de feixe por autovetores: vetores singulares à direita do canal do slot por RB ou da covariância
  wideband (CSIT ideal, limite superior; Telatar 1999).
* ``dft_grid`` — feixe de rank 1 do tipo analógico: o feixe DFT 2D sobreamostrado de um arranjo de polarização
  única com a maior potência recebida de banda larga no canal do slot (busca ideal de feixe).

Multiusuário (``phy.mimo.mu_precoder``), ``weights(Heff [G,N,T]) -> [G,T,N]`` sobre canais efetivos empilhados
(uma linha por fluxo co-escalonado):

* ``zf`` — zero forcing (pseudo-inversa); ``rzf`` — ZF regularizado (Peel, Hochwald & Swindlehurst, IEEE
  Trans. Commun. 53(1), 2005).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

from vektorran.antenna.codebook import cellscan_grid, codebook_for, dft_grid
from vektorran.core.component import Component, ParamsModel
from vektorran.core.registry import register
from vektorran.phy.cqi import subband_index
from vektorran.phy.precoding.linear import rzf_precoder, svd_precoder

__all__ = [
    "CellScanPrecoder",
    "DftGridPrecoder",
    "RzfPrecoder",
    "SvdPrecoder",
    "TypeIPrecoder",
    "ZfPrecoder",
    "best_dft_beam",
]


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
    summary_pt=(
        "Precodificador com codebook Type I de painel único (TS 38.214 "
        "§5.2.2.2.1, modo 1, postos 1-4) com o PMI reportado."
    ),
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

    PT-BR: Pré-codificador por codebook (PMI).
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
    summary_pt=(
        "Beamforming por autovetores: vetores singulares à direita do canal do slot (limite superior com CSIT ideal)."
    ),
    references=["E. Telatar, 'Capacity of multi-antenna Gaussian channels', Eur. Trans. Telecom. 10(6), 1999"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"granularity": "wideband"}],
)
class SvdPrecoder(Component):
    """SVD/eigen precoder (equal power per layer).

    PT-BR: Pré-codificador SVD/eigen (potência igual por camada).
    """

    class Params(ParamsModel):
        granularity: Literal["rb", "wideband"] = Field(
            "rb",
            description="One SVD per RB, or the eigenvectors of the wideband covariance Σ_b H_bᴴH_b.",
            json_schema_extra={
                "description_pt": "Uma SVD por RB, ou os autovetores da covariância de banda larga Σ_b H_bᴴH_b."
            },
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


def best_dft_beam(H: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """[K] index of the beam of ``grid`` [T,NB] with the largest Σ_{b,r} |H_b w|² for ``H`` [K,B,R,T] (NaN rows → 0).

    PT-BR: [K] índice do feixe de ``grid`` [T,NB] com a maior Σ_{b,r} |H_b w|² para ``H`` [K,B,R,T] (linhas NaN → 0).
    """
    H = np.asarray(H)
    if H.ndim == 3:
        H = H[:, None]
    cov = np.einsum("kbrt,kbrs->kts", np.conj(H), H)  # Σ H^H H [K,T,T]
    gain = np.einsum("tn,kts,sn->kn", np.conj(grid), cov, grid).real  # w^H C w [K,NB]
    gain = np.where(np.isfinite(gain), gain, -np.inf)
    return np.argmax(gain, axis=1)


@register(
    "precoder",
    "dft_grid",
    summary="Rank-1 ideal beam search: best oversampled 2D DFT beam (wideband power), co-phased if dual-pol.",
    summary_pt=(
        "Busca ideal de feixe de posto 1: melhor feixe DFT 2D sobreamostrado "
        "(potência em banda larga), com co-fase se dupla polarização."
    ),
    description=(
        "W[k] = v_{l,m} of TS 38.214 §5.2.2.2.1 (N1O1 x N2O2 grid of phy.mimo; with phy.mimo.n_pol = 2 "
        "each beam on both polarizations with co-phasing j^p, p = 0..3) maximizing Σ_b ‖H_b v‖² on the "
        "scheduled UE's actual channel of the slot; the same "
        "beam on every RB (analog-like, one beam per UE). Interfering cells transmit the beam of their own "
        "scheduled UE (MIMO path). Rank 1 only."
    ),
    references=["3GPP TS 38.214 V17 §5.2.2.2.1 (DFT vectors v_{l,m})", "3GPP TR 38.901 V17.0.0 §7.5 (channel)"],
    status="experimental",
    author="VektorRAN contributors",
)
class DftGridPrecoder(Component):
    """Best DFT beam per scheduled UE (ideal CSIT, rank 1).

    PT-BR: Melhor feixe DFT por UE escalonado (CSIT ideal, rank 1).
    """

    class Params(ParamsModel):
        pass

    params: Params

    def weights(self, H: np.ndarray, csi: Any, ues: Any = None, layers: Any = None) -> np.ndarray:
        assert self.info is not None, "reset(info) must be called first"
        assert self.info.ports is not None, "dft precoder needs SystemInfo.ports"
        grid = dft_grid(self.info.ports)
        best = best_dft_beam(H, grid)
        return grid.T[best][:, None, :, None].astype(np.complex128)  # [K,1,T,1]


@register(
    "precoder",
    "cellscan_grid",
    summary=(
        "Ideal cell-scan beam search: best of N1·N2 directional beams (x4 co-phasings if dual-pol; zenith x azimuth "
        "grid), held per period."
    ),
    summary_pt=(
        "Busca ideal de feixe por varredura da célula: melhor de N1·N2 feixes "
        "direcionais (x4 co-fases se dupla polarização; grade zênite x "
        "azimute), mantido por período."
    ),
    description=(
        "N1 x N2 array (phy.mimo.n_pol = 1; n_pol = 2: co-phased on both polarizations). Beam set of "
        "antenna.codebook.cellscan_grid: zenith "
        "(180/N2)·k + 90/N2, azimuth 180·s/N1 − 90 deg, w = exp(−j2π r̂·d)/√T with the element spacings d_h, d_v. "
        "Per UE, the beam with the largest wideband received power Σ_b ‖H_b w‖² on its actual serving channel is "
        "chosen at the first use in each period of period_slots slots and held in between; interfering cells "
        "transmit the beam of their own scheduled UE (MIMO path). Rank 1."
    ),
    references=["3GPP TR 38.901 V17.0.0 §7.3 (array response), §7.5 (channel)"],
    status="experimental",
    author="VektorRAN contributors",
    examples=[{"d_v": 0.8, "period_slots": 10}],
)
class CellScanPrecoder(Component):
    """Cell-scan beam search with a periodic update (ideal CSIT at the update, rank 1): the best of N1·N2
    directional beams (x4 co-phasings if dual-pol; zenith x azimuth grid).

    The beam of a UE is chosen at its first scheduling in each period of ``period_slots`` slots (epoch
    ``slot // period_slots``), on the *unwhitened* serving channel ``H`` (maximum received power), and held
    for the rest of the period. The hold is per UE and is **not** reset when the serving cell changes (handover
    inside a period keeps the old beam index until the next period); with a static association, as in the
    cross-simulator scenario, this never happens.

    PT-BR: Busca de feixe por varredura de célula com atualização periódica (CSIT ideal na atualização, rank 1): o
    melhor de N1·N2 feixes direcionais (x4 co-fases se dupla polarização; grade zênite x azimute).
    O feixe de um UE é escolhido no seu primeiro escalonamento em cada período de ``period_slots`` slots (época
    ``slot // period_slots``), sobre o canal servidor ``H`` *não branqueado* (máxima potência recebida), e mantido
    no restante do período. A retenção é por UE e **não** é reiniciada quando a célula servidora muda (handover
    dentro de um período mantém o índice antigo até o período seguinte); com associação estática, como no cenário
    de comparação entre simuladores, isso nunca acontece.
    """

    class Params(ParamsModel):
        d_h: float = Field(
            0.5,
            gt=0,
            le=10,
            description="Horizontal element spacing.",
            json_schema_extra={"description_pt": "Espaçamento horizontal entre elementos.", "unit": "lambda"},
        )
        d_v: float = Field(
            0.5,
            gt=0,
            le=10,
            description="Vertical element spacing.",
            json_schema_extra={"description_pt": "Espaçamento vertical entre elementos.", "unit": "lambda"},
        )
        period_slots: int = Field(
            10,
            ge=1,
            description="Beam update period (first use in each period).",
            json_schema_extra={"description_pt": "Período de atualização do feixe (primeiro uso em cada período)."},
        )

    params: Params

    def reset(self, info: Any) -> None:
        super().reset(info)
        self._slot = 0
        self._beam = np.full(int(info.n_ues), -1, dtype=np.int64)
        self._epoch = np.full(int(info.n_ues), -1, dtype=np.int64)

    def observe(self, report: Any) -> None:
        self._slot = int(report.slot) + 1

    def grid(self) -> np.ndarray:
        """[T, NB] beam weights of the configured array.

        PT-BR: [T, NB] pesos dos feixes do arranjo configurado.
        """
        assert self.info is not None, "reset(info) must be called first"
        ports = self.info.ports
        if ports is None:
            raise ValueError("cellscan_grid needs the MIMO path (a port layout)")
        p = self.params
        return cellscan_grid(int(ports.n1), int(ports.n2), float(p.d_h), float(p.d_v), int(ports.n_pol))

    def weights(self, H: np.ndarray, csi: Any, ues: Any = None, layers: Any = None) -> np.ndarray:
        grid = self.grid()
        H = np.asarray(H)
        u = np.arange(H.shape[0]) if ues is None else np.asarray(ues, dtype=np.int64)
        epoch = self._slot // self.params.period_slots
        stale = (self._epoch[u] != epoch) | (self._beam[u] < 0)
        if stale.any():
            self._beam[u[stale]] = best_dft_beam(H[stale], grid)
            self._epoch[u[stale]] = epoch
        return grid.T[self._beam[u]][:, None, :, None].astype(np.complex128)  # [K,1,T,1]


class _MuBase(Component):
    _alpha = 0.0

    def weights(self, H: np.ndarray, csi: Any = None) -> np.ndarray:
        return rzf_precoder(np.asarray(H), self._alpha)


@register(
    "precoder",
    "zf",
    summary="Zero-forcing multi-user precoder on stacked effective channels (unit-norm columns).",
    summary_pt=(
        "Precodificador multiusuário zero-forcing sobre os canais efetivos empilhados (colunas de norma unitária)."
    ),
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
    summary_pt="Precodificador multiusuário zero-forcing regularizado (tipo MMSE), W = Hᴴ(HHᴴ + α·tr/N·I)⁻¹.",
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
        alpha: float = Field(
            0.1,
            ge=0,
            le=100,
            description="Regularization relative to the mean channel power.",
            json_schema_extra={"description_pt": "Regularização relativa à potência média do canal."},
        )

    params: Params

    def reset(self, info: Any) -> None:
        super().reset(info)
        self._alpha = float(self.params.alpha)

    def weights(self, H: np.ndarray, csi: Any = None) -> np.ndarray:
        return rzf_precoder(np.asarray(H), float(self.params.alpha))
