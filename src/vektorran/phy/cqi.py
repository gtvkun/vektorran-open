"""CQI selection by BLER target, sub-band layout and differential sub-band CQI
(``docs/specs/link_abstraction.md`` §7, ``docs/specs/csi_harq_la.md`` §3.4–§3.5).

TS 38.214 §5.2.2.1: the UE reports the *highest* CQI such that a PDSCH on the CSI reference
resource with that CQI's modulation and code rate would have a TB BLER ≤ 0.1 (CQI tables 1/2)
or ≤ 10⁻⁵ (table 3). Here: γ_eff = ESM(γ over the RBs of the band/sub-band, Qm of the CQI),
BLER = AWGN curve of the CQI's modcod for N_RE,ref = N'_RE·|RBs|.

PT-BR: Seleção de CQI por alvo de BLER, layout de sub-bandas e CQI diferencial de sub-banda
(``docs/specs/link_abstraction.md`` §7, ``docs/specs/csi_harq_la.md`` §3.4–§3.5).

TS 38.214 §5.2.2.1: o UE reporta o *maior* CQI tal que um PDSCH no recurso de referência de CSI com a
modulação e taxa de código desse CQI teria BLER de TB ≤ 0.1 (tabelas CQI 1/2) ou ≤ 10⁻⁵ (tabela 3). Aqui:
γ_eff = ESM(γ sobre os RBs da banda/sub-banda, Qm do CQI), BLER = curva AWGN do modcod do CQI para
N_RE,ref = N'_RE·|RBs|.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from vektorran.phy.abstraction.curveset import CurveSet
from vektorran.phy.abstraction.esm import esm_rows, lin2db_safe
from vektorran.phy.tables import CQI_TABLES, CQI_TO_MODCOD

__all__ = [
    "CqiMapper",
    "default_bler_target",
    "default_subband_size",
    "differential_decode",
    "differential_encode",
    "subband_index",
]


def default_bler_target(cqi_table: int) -> float:
    """0.1 for CQI tables 1/2, 1e−5 for table 3 (TS 38.214 §5.2.2.1).

    PT-BR: 0.1 para as tabelas CQI 1/2, 1e−5 para a tabela 3 (TS 38.214 §5.2.2.1).
    """
    return 1e-5 if cqi_table == 3 else 0.1


def default_subband_size(n_rb: int) -> int | None:
    """Smaller sub-band size of TS 38.214 Tab. 5.2.1.4-2 (None below 24 PRB: wideband only).

    PT-BR: Menor tamanho de sub-banda da TS 38.214 Tab. 5.2.1.4-2 (None abaixo de 24 PRB: só wideband).
    """
    if n_rb < 24:
        return None
    if n_rb <= 72:
        return 4
    if n_rb <= 144:
        return 8
    return 16


def subband_index(n_rb: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(sub-band of each RB [B], RBs per sub-band [S]); the last sub-band may be smaller.

    PT-BR: (sub-banda de cada RB [B], RBs por sub-banda [S]); a última sub-banda pode ser menor.
    """
    sb = np.arange(n_rb) // size
    return sb, np.bincount(sb)


def differential_encode(cqi_sb: np.ndarray, cqi_wb: np.ndarray) -> np.ndarray:
    """2-bit sub-band differential (TS 38.214 Tab. 5.2.2.1-1): 0→0, 1→1, ≥2→2, ≤−1→3.

    PT-BR: Diferencial de sub-banda de 2 bits (TS 38.214 Tab. 5.2.2.1-1): 0→0, 1→1, ≥2→2, ≤−1→3.
    """
    d = np.asarray(cqi_sb, dtype=np.int64) - np.asarray(cqi_wb, dtype=np.int64)[..., None]
    return np.select([d <= -1, d == 0, d == 1], [3, 0, 1], default=2).astype(np.int8)


def differential_decode(code: np.ndarray, cqi_wb: np.ndarray) -> np.ndarray:
    """gNB reconstruction (modelling choice): 0→+0, 1→+1, 2→+2, 3→−1, clipped to [0, 15].

    PT-BR: Reconstrução no gNB (escolha de modelagem): 0→+0, 1→+1, 2→+2, 3→−1, cortado em [0, 15].
    """
    off = np.array([0, 1, 2, -1], dtype=np.int64)[np.asarray(code, dtype=np.int64)]
    return np.clip(np.asarray(cqi_wb, dtype=np.int64)[..., None] + off, 0, 15).astype(np.int16)


class CqiMapper:
    """Vectorized CQI = max{q : BLER(ESM(γ, Qm_q), modcod_q, N_RE,ref) ≤ target}.

    PT-BR: CQI vetorizado = max{q : BLER(ESM(γ, Qm_q), modcod_q, N_RE,ref) ≤ target}.
    """

    def __init__(
        self,
        curves: CurveSet,
        cqi_table: int = 1,
        bler_target: float | None = None,
        esm: Literal["miesm", "eesm"] = "miesm",
        eesm_beta: np.ndarray | None = None,
        nre_prb: int = 132,
        interp: Literal["log", "probit"] = "probit",
    ) -> None:
        self.interp = interp
        self.curves = curves
        self.table = cqi_table
        self.target = default_bler_target(cqi_table) if bler_target is None else float(bler_target)
        self.esm = esm
        self.nre_prb = int(nre_prb)
        self.modcod = CQI_TO_MODCOD[cqi_table][1:]  # [15] for CQI 1..15 / PT: [15] para CQI 1..15
        self.qm = CQI_TABLES[cqi_table][1:, 0].astype(np.int64)
        if esm == "eesm":
            if eesm_beta is None:
                eesm_beta = curves.eesm_beta
            if eesm_beta is None:
                raise ValueError("EESM CQI mapping needs β per modcod")
            self.beta = np.asarray(eesm_beta)[self.modcod]

    def effective_db(self, vals: np.ndarray, rows: np.ndarray, n_rows: int) -> np.ndarray:
        """[n_rows, 15] effective SINR [dB] of each group for each CQI's modulation/β.

        PT-BR: [n_rows, 15] SINR efetiva [dB] de cada grupo para a modulação/β de cada CQI.
        """
        out = np.empty((n_rows, 15))
        if self.esm == "miesm":
            for q in np.unique(self.qm):
                e = lin2db_safe(esm_rows(vals, rows, n_rows, "miesm", qm_row=np.full(n_rows, q)))
                out[:, self.qm == q] = e[:, None]
        else:
            for i in range(15):
                out[:, i] = lin2db_safe(esm_rows(vals, rows, n_rows, "eesm", beta_row=np.full(n_rows, self.beta[i])))
        return out

    def cqi(
        self, vals: np.ndarray, rows: np.ndarray, n_rows: int, n_rb_row: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """(CQI [n_rows] int16 in 0..15, effective SINR [n_rows, 15] dB) of each group.

        PT-BR: (CQI [n_rows] int16 em 0..15, SINR efetiva [n_rows, 15] dB) de cada grupo.
        """
        eff = self.effective_db(vals, rows, n_rows)
        n_re = (self.nre_prb * np.asarray(n_rb_row, dtype=np.float64))[:, None]
        p = self.curves.bler_db(eff, self.modcod[None, :], n_re, interp=self.interp)
        ok = p <= self.target
        q = np.where(ok.any(axis=1), 15 - np.argmax(ok[:, ::-1], axis=1), 0)
        return q.astype(np.int16), eff

    def cqi_matrix(
        self, sinr_lin: np.ndarray, subband_size: int | None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Wideband CQI [U], sub-band CQI [U,S] (None if ``subband_size`` is None) and the
        wideband effective SINR [U,15] [dB] of a per-RB SINR matrix [U,B] (linear).

        PT-BR: CQI wideband [U], CQI de sub-banda [U,S] (None se ``subband_size`` for None) e a SINR efetiva wideband
        [U,15]
        [dB] de uma matriz de SINR por RB [U,B] (linear).
        """
        s = np.maximum(np.asarray(sinr_lin, dtype=np.float64), 0.0)
        n_u, n_b = s.shape
        vals = s.reshape(-1)
        rows_wb = np.repeat(np.arange(n_u), n_b)
        cqi_wb, eff_wb = self.cqi(vals, rows_wb, n_u, np.full(n_u, n_b))
        if subband_size is None:
            return cqi_wb, None, eff_wb
        sb, size = subband_index(n_b, subband_size)
        n_s = size.size
        rows_sb = (np.arange(n_u)[:, None] * n_s + sb[None, :]).reshape(-1)
        cqi_sb, _ = self.cqi(vals, rows_sb, n_u * n_s, np.tile(size, n_u))
        return cqi_wb, cqi_sb.reshape(n_u, n_s), eff_wb
