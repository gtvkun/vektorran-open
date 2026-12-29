"""MIMO CSI: RI / PMI (Type I single-panel codebook) / CQI (``docs/specs/csi_harq_la.md`` §3.6,
``docs/specs/antenna.md`` §4.6–4.7), with the period/offset/delay/sub-band machinery of ``csi/cqi``.

Input: ``SinrMeasurement.h_white`` [U,B,R,T] (interfaces v1.2, serving channel whitened by the
noise + interference). For every rank ν ≤ ``ri_max`` and codebook matrix W (unit-norm columns,
power 1/ν per layer) the per-RB, per-layer SINR of the UE receiver (``info.receiver``) is
``γ_b,l = SINR_l(h_white,b·W/√ν, I)``.

1. PMI pre-selection on the wideband covariance R̄ = mean_b HᴴH:
   ``log det(I + WᴴR̄W/ν)`` (Jensen bound of the capacity), best ``pmi_candidates`` kept;
2. exact per-RB capacity of the candidates ``Σ_b,l min(log2(1+γ_b,l), S_max)`` (Shannon truncated
   at the max spectral efficiency of the CQI table) → PMI*(ν) (ties → lowest index);
3. RI = argmax_ν capacity(ν, PMI*(ν)) (ties → lowest rank) — truncated-capacity rule (the spec's
   ν·eff(CQI_wb(ν)) rule is equivalent up to the CQI quantization);
4. optional sub-band PMI (``pmi_subband``): per sub-band best candidate at rank RI;
5. CQI from the per-RB *per-layer* equivalent SINR ``2^{mean_l log2(1+γ_b,l)} − 1`` (one codeword
   over the RI layers, TS 38.214 §5.2.2.1), as in ``csi/cqi``.

Without ``h_white`` (SISO path) the component behaves exactly like ``csi/cqi`` (rank 1, no PMI).

PT-BR: CSI MIMO: RI / PMI (codebook Type I de painel único) / CQI (``docs/specs/csi_harq_la.md`` §3.6,
``docs/specs/antenna.md`` §4.6–4.7), com a maquinaria de período/offset/atraso/sub-banda de ``csi/cqi``.

Entrada: ``SinrMeasurement.h_white`` [U,B,R,T] (interfaces v1.2, canal servidor branqueado pelo ruído +
interferência). Para todo rank ν ≤ ``ri_max`` e matriz de codebook W (colunas de norma unitária, potência 1/ν
por camada) a SINR por RB e por camada do receptor do UE (``info.receiver``) é
``γ_b,l = SINR_l(h_white,b·W/√ν, I)``.

1. Pré-seleção de PMI pela covariância de banda larga R̄ = mean_b HᴴH: ``log det(I + WᴴR̄W/ν)`` (limitante de
   Jensen da capacidade), mantendo os ``pmi_candidates`` melhores;
2. capacidade exata por RB dos candidatos ``Σ_b,l min(log2(1+γ_b,l), S_max)`` (Shannon truncado na eficiência
   espectral máxima da tabela CQI) → PMI*(ν) (empates → menor índice);
3. RI = argmax_ν capacidade(ν, PMI*(ν)) (empates → menor rank) — regra de capacidade truncada (a regra
   ν·eff(CQI_wb(ν)) da especificação é equivalente a menos da quantização do CQI);
4. PMI de sub-banda opcional (``pmi_subband``): melhor candidato por sub-banda no rank RI;
5. CQI a partir da SINR equivalente por RB *por camada* ``2^{mean_l log2(1+γ_b,l)} − 1`` (um codeword sobre as
   RI camadas, TS 38.214 §5.2.2.1), como em ``csi/cqi``.

Sem ``h_white`` (caminho SISO) o componente se comporta exatamente como ``csi/cqi`` (rank 1, sem PMI).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from vektorran.antenna.codebook import codebook_for
from vektorran.core.interfaces import SinrMeasurement
from vektorran.core.registry import register
from vektorran.phy.cqi import subband_index
from vektorran.phy.csi_3gpp import CqiCsi
from vektorran.phy.precoding.linear import bmm, mmse_sinr_white, stream_sinr
from vektorran.phy.tables import CQI_TABLES

__all__ = ["MimoCsi", "layer_sinr"]

_EPS = 1e-30  # as in phy.precoding.linear / PT: como em phy.precoding.linear


def layer_sinr(hw: np.ndarray, W: np.ndarray, receiver: str = "mmse") -> np.ndarray:
    """Per-layer SINR [...,ν] of ``hw`` [...,R,T] (whitened) with precoder ``W`` [...,T,ν]
    (unit-norm columns, power 1/ν per layer).

    PT-BR: SINR por camada [...,ν] de ``hw`` [...,R,T] (branqueado) com o pré-codificador ``W`` [...,T,ν] (colunas de
    norma unitária, potência 1/ν por camada).
    """
    nu = W.shape[-1]
    a = bmm(hw, W) / np.sqrt(nu)
    if receiver == "mmse":
        return mmse_sinr_white(a)
    r = hw.shape[-2]
    return stream_sinr(a, np.broadcast_to(np.eye(r), (*a.shape[:-2], r, r)), receiver)


def _layer_sinr_mmse2(hw: np.ndarray, wc: np.ndarray) -> np.ndarray:
    """Rank-2 MMSE :func:`layer_sinr` of ``hw`` [U,B,R,T] with per-UE candidate precoders ``wc``
    [U,c,T,2] → [U,c,B,2]. The same element-wise operations, in the same order, as
    ``layer_sinr(hw[:, None], wc[:, :, None], "mmse")`` (so the result is bit-identical), but on
    one contiguous [U,c,B] array per matrix entry instead of stacks of 2×2 matrices, which
    avoids NumPy's per-matrix overhead.

    PT-BR: :func:`layer_sinr` MMSE de rank 2 de ``hw`` [U,B,R,T] com pré-codificadores candidatos por UE ``wc``
    [U,c,T,2] → [U,c,B,2]. As mesmas operações elemento a elemento, na mesma ordem, de ``layer_sinr(hw[:, None],
    wc[:, :, None], "mmse")`` (o resultado é idêntico bit a bit), mas sobre um array [U,c,B] contíguo por entrada da
    matriz em vez de pilhas de matrizes 2×2, o que evita o custo por matriz do NumPy.
    """
    n_r, n_t, nu = hw.shape[2], hw.shape[3], wc.shape[-1]
    h = np.ascontiguousarray(np.moveaxis(hw, (2, 3), (0, 1)))[:, :, :, None, :]  # [R,T,U,1,B]
    w = np.ascontiguousarray(np.moveaxis(wc, (2, 3), (0, 1)))[:, :, :, :, None]  # [T,ν,U,c,1]
    sq = np.sqrt(nu)
    # A = H W / √ν (bmm: Σ_t accumulated in order t = 0..T−1)
    # PT: A = H W / √ν (bmm: Σ_t acumulado na ordem t = 0..T−1)
    a = []
    for r in range(n_r):
        row = []
        for j in range(nu):
            o = np.multiply(h[r, 0], w[0, j])
            tmp = np.empty_like(o)
            for t in range(1, n_t):
                np.multiply(h[r, t], w[t, j], out=tmp)
                o += tmp
            row.append(o / sq)
        a.append(row)
    ac = [[np.conj(x) for x in row] for row in a]
    # M = I + AᴴA / σ² (σ² = 1, as in mmse_sinr_white); diagonal of M⁻¹ by the closed 2×2 form
    # PT: M = I + AᴴA / σ² (σ² = 1, como em mmse_sinr_white); diagonal de M⁻¹ pela forma fechada 2×2
    s2 = np.asarray(1.0, dtype=np.float64)
    eye = np.eye(nu)
    m = {}
    for i in range(nu):
        for j in range(nu):
            o = np.multiply(ac[0][i], a[0][j])
            for r in range(1, n_r):
                o += ac[r][i] * a[r][j]
            m[i, j] = eye[i, j] + o / s2
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    d = (np.real(m[1, 1] / det), np.real(m[0, 0] / det))
    return np.stack([np.maximum(1.0 / np.maximum(x, _EPS) - 1.0, 0.0) for x in d], axis=-1)


@register(
    "csi",
    "mimo",
    summary="RI/PMI (Type I codebook) + CQI by capacity, with period/offset/delay and optional sub-band PMI.",
    summary_pt=(
        "RI/PMI (codebook Type I) + CQI por capacidade, com período/offset/atraso e PMI por sub-banda opcional."
    ),
    description=(
        "Rank and PMI by truncated Shannon capacity of the per-layer post-receiver SINR (wideband covariance "
        "pre-selection, exact per-RB evaluation of the best candidates); CQI of the chosen (RI, PMI) from the "
        "per-layer capacity-equivalent SINR as csi/cqi. Falls back to csi/cqi in the SISO path."
    ),
    references=[
        "3GPP TS 38.214 V17 §5.2.2.1 (CQI), §5.2.2.2.1 (Type I single-panel codebook)",
        "D. Tse, P. Viswanath, Fundamentals of Wireless Communication, 2005, §8.3 (MMSE SINR)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"pmi_subband": True, "period_slots": 5, "delay_slots": 2}, {"mode": "perfect"}],
)
class MimoCsi(CqiCsi):
    """CSI with RI/PMI selection.

    PT-BR: CSI com seleção de RI/PMI.
    """

    class Params(CqiCsi.Params):
        ri_max: int | None = Field(
            None,
            ge=1,
            le=4,
            description="Max rank (None: min(R, T, max_layers, 4)).",
            json_schema_extra={"description_pt": "Posto máximo (None: min(R, T, max_layers, 4))."},
        )
        pmi_subband: bool = Field(
            False,
            description="Report one PMI per CSI sub-band (rank = wideband RI).",
            json_schema_extra={"description_pt": "Reporta um PMI por sub-banda de CSI (posto = RI de banda larga)."},
        )
        pmi_candidates: int = Field(
            4,
            ge=1,
            le=64,
            description="PMIs per rank evaluated exactly per RB.",
            json_schema_extra={"description_pt": "PMIs por posto avaliados de forma exata por RB."},
        )
        max_se: float | None = Field(
            None, gt=0, description="Per-layer spectral-efficiency cap (None: max of the CQI table).",
            json_schema_extra={
                "description_pt": "Limite de eficiência espectral por camada (None: máximo da tabela de CQI).",
                "unit": "bit/s/Hz",
            },
        )  # fmt: skip

    params: Params

    def _pmi_width(self) -> int:
        return self.n_subbands if (self.params.pmi_subband and self.subband_size) else 1

    def reset(self, info: Any) -> None:
        super().reset(info)
        self.cb = codebook_for(info.ports)
        lim = min(info.n_rx, info.n_tx, info.max_layers, 4, self.cb.max_rank)
        self.ri_max = lim if self.params.ri_max is None else min(self.params.ri_max, lim)
        tab = CQI_TABLES[self.params.cqi_table]
        self.max_se = float(self.params.max_se or np.nanmax(tab[:, 2]))  # CQI 0 row is NaN / PT: a linha do CQI 0 é NaN

    def measure(self, slot: int, meas: SinrMeasurement, rng: Any = None) -> None:
        hw = meas.h_white
        if hw is None:
            super().measure(slot, meas, rng)
            return
        ue = self.measuring(slot)
        if ue.size == 0:
            return
        ri, pmi, s = self.select(np.asarray(hw)[ue])
        self._enqueue(slot, ue, s, ri.astype(np.int8), pmi)

    # ------------------------------------------------------------------ selection / seleção
    def select(self, hw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(RI [U'], PMI [U'] or [U',S], per-RB per-layer equivalent SINR [U',B]) for whitened
        channels ``hw`` [U',B,R,T].

        PT-BR: (RI [U'], PMI [U'] ou [U',S], SINR equivalente por RB e por camada [U',B]) para canais branqueados ``hw``
        [U',B,R,T].
        """
        assert self.info is not None
        rec = self.info.receiver
        n_u, n_b = hw.shape[0], hw.shape[1]
        cov = np.einsum("ubrt,ubrs->uts", np.conj(hw), hw) / n_b  # [U',T,T]
        best_cap = np.full(n_u, -np.inf)
        ri = np.ones(n_u, dtype=np.int64)
        best_pmi = np.zeros(n_u, dtype=np.int64)
        cand_caps: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        uu = np.arange(n_u)
        for nu in range(1, self.ri_max + 1):
            W = self.cb.matrices(nu)  # [P,T,ν]
            m = np.einsum("ptl,uts,psk->uplk", np.conj(W), cov, W) / nu  # [U',P,ν,ν]
            score = np.real(np.linalg.slogdet(np.eye(nu) + m)[1])
            n_c = min(self.params.pmi_candidates, W.shape[0])
            cand = np.argsort(-score, axis=1, kind="stable")[:, :n_c]  # [U',c]
            if nu == 2 and rec == "mmse":  # same values, faster layout / PT: mesmos valores, layout mais rápido
                g = _layer_sinr_mmse2(hw, W[cand])
            else:
                g = layer_sinr(hw[:, None], W[cand][:, :, None], rec)  # [U',c,B,ν]
            c_rb = np.sum(np.minimum(np.log2(1.0 + g), self.max_se), axis=-1)  # [U',c,B]
            cap = c_rb.sum(axis=-1)
            j = np.argmax(cap, axis=1)
            cap_nu = cap[uu, j]
            cand_caps[nu] = (cand, c_rb, g)
            better = cap_nu > best_cap + 1e-9
            best_cap = np.where(better, cap_nu, best_cap)
            ri = np.where(better, nu, ri)
            best_pmi = np.where(better, cand[uu, j], best_pmi)
        # equivalent per-layer SINR and (sub-band) PMI at the chosen rank
        # PT: SINR equivalente por camada e PMI (de sub-banda) no rank escolhido
        s = np.empty((n_u, n_b))
        pmi_out: np.ndarray = best_pmi
        sb_on = self.params.pmi_subband and self.subband_size
        if sb_on:
            assert self.subband_size is not None
            sb, _ = subband_index(n_b, int(self.subband_size))
            pmi_out = np.zeros((n_u, self.n_subbands), dtype=np.int64)
        for nu in np.unique(ri):
            sel = np.flatnonzero(ri == nu)
            cand, c_rb, g = cand_caps[int(nu)]
            if sb_on:
                sums = np.stack([c_rb[sel][:, :, sb == k].sum(axis=2) for k in range(self.n_subbands)], axis=2)
                jb = np.argmax(sums, axis=1)  # [U'',S]
                pmi_out[sel] = np.take_along_axis(cand[sel], jb, axis=1)
                jrb = jb[:, sb]  # [U'',B]
                gg = np.take_along_axis(g[sel], jrb[:, None, :, None], axis=1)[:, 0]  # [U'',B,ν]
            else:
                jw = np.argmax(np.where(cand[sel] == best_pmi[sel, None], 1, 0), axis=1)
                gg = g[sel, jw]  # [U'',B,ν]
            s[sel] = np.exp2(np.mean(np.log2(1.0 + gg), axis=-1)) - 1.0
        return ri, pmi_out, s
