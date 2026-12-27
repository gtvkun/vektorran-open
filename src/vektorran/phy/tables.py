"""CQI/MCS tables, unified modcod set and Transport Block Size (``docs/specs/phy_tables.md``).

Sources
-------
* CQI tables 1/2/3: 3GPP TS 38.214 §5.2.2.1, Tab. 5.2.2.1-2/-3/-4.
* MCS tables 1/2/3 (PDSCH): TS 38.214 §5.1.3.1, Tab. 5.1.3.1-1/-2/-3; table 4 (PUSCH with
  transform precoding): TS 38.214 §6.1.4.1, Tab. 6.1.4.1-1 (q = 2).
* TBS: TS 38.214 §5.1.3.2 (steps 1–4, Tab. 5.1.3.2-1).
* CRC length, LDPC base graph, code-block segmentation: TS 38.212 §7.2.1, §7.2.2, §5.2.2.
* DMRS REs per PRB: TS 38.211 §7.4.1.1 (type 1: 6 REs / CDM group / symbol; type 2: 4).

Everything here is pure and vectorized (NumPy broadcasting); the standard's ``round`` is
implemented as ``floor(x + 0.5)``.

PT-BR: Tabelas CQI/MCS, conjunto unificado de modcods e Transport Block Size (``docs/specs/phy_tables.md``).

Fontes:

* Tabelas CQI 1/2/3: 3GPP TS 38.214 §5.2.2.1, Tab. 5.2.2.1-2/-3/-4.
* Tabelas MCS 1/2/3 (PDSCH): TS 38.214 §5.1.3.1, Tab. 5.1.3.1-1/-2/-3; tabela 4 (PUSCH com transform
  precoding): TS 38.214 §6.1.4.1, Tab. 6.1.4.1-1 (q = 2).
* TBS: TS 38.214 §5.1.3.2 (passos 1–4, Tab. 5.1.3.2-1).
* Comprimento do CRC, base graph LDPC, segmentação em code blocks: TS 38.212 §7.2.1, §7.2.2, §5.2.2.
* REs de DMRS por PRB: TS 38.211 §7.4.1.1 (tipo 1: 6 REs / grupo CDM / símbolo; tipo 2: 4).

Tudo aqui é puro e vetorizado (broadcasting do NumPy); o ``round`` da norma é implementado como
``floor(x + 0.5)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from vektorran.phy._fastnp import uclip
from vektorran.phy.numerology import Numerology, n_rb  # re-export (spec §2) / PT: reexportação (spec §2)

__all__ = [
    "CQI_TABLES",
    "CQI_TO_MODCOD",
    "MCS_TABLES",
    "MCS_TO_MODCOD",
    "MCS_VALID_MAX",
    "MODCODS",
    "TBS_TABLE_SMALL",
    "Numerology",
    "TbsInfo",
    "bits_per_rb_table",
    "code_block_segmentation",
    "cqi_params",
    "crc_length",
    "ldpc_base_graph",
    "mcs_params",
    "modcod_params",
    "n_dmrs_prb",
    "n_rb",
    "n_re_per_prb",
    "tbs",
    "tbs_from_rate",
    "tbs_scalar",
]

_NAN = np.nan

# ----------------------------------------------------------------------------- CQI tables
# rows: (Qm, R*1024); row 0 = out of range.
# PT: tabelas CQI — linhas: (Qm, R*1024); linha 0 = fora da faixa.
_CQI_RAW: dict[int, list[tuple[int, float]]] = {
    1: [(2, 78), (2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 490), (4, 616),
        (6, 466), (6, 567), (6, 666), (6, 772), (6, 873), (6, 948)],
    2: [(2, 78), (2, 193), (2, 449), (4, 378), (4, 490), (4, 616), (6, 466), (6, 567), (6, 666),
        (6, 772), (6, 873), (8, 711), (8, 797), (8, 885), (8, 948)],
    3: [(2, 30), (2, 50), (2, 78), (2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378),
        (4, 490), (4, 616), (6, 466), (6, 567), (6, 666), (6, 772)],
}  # fmt: skip

# ----------------------------------------------------------------------------- MCS tables
# valid rows (Qm, R*1024), then the Qm of the reserved rows.
# PT: tabelas MCS — linhas válidas (Qm, R*1024), depois o Qm das linhas reservadas.
_MCS_RAW: dict[int, tuple[list[tuple[int, float]], list[int]]] = {
    1: (
        [(2, 120), (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602),
         (2, 679), (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616), (4, 658), (6, 438),
         (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873),
         (6, 910), (6, 948)],
        [2, 4, 6],
    ),
    2: (
        [(2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 434), (4, 490), (4, 553),
         (4, 616), (4, 658), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772),
         (6, 822), (6, 873), (8, 682.5), (8, 711), (8, 754), (8, 797), (8, 841), (8, 885),
         (8, 916.5), (8, 948)],
        [2, 4, 6, 8],
    ),
    3: (
        [(2, 30), (2, 40), (2, 50), (2, 64), (2, 78), (2, 99), (2, 120), (2, 157), (2, 193),
         (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602), (4, 340), (4, 378), (4, 434),
         (4, 490), (4, 553), (4, 616), (6, 438), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666),
         (6, 719), (6, 772)],
        [2, 4, 6],
    ),
}  # fmt: skip


def _table(
    rows: Sequence[tuple[float, float]], head: Sequence[tuple[float, float]], tail_qm: Sequence[int]
) -> np.ndarray:
    arr = [(q, r, q * r / 1024.0) for q, r in [*head, *rows]]
    arr += [(q, _NAN, _NAN) for q in tail_qm]
    return np.array(arr, dtype=np.float64)


#: {table: [16, 3]} columns (Qm, R×1024, efficiency); row 0 (out of range) is NaN.
# PT: {tabela: [16, 3]} colunas (Qm, R×1024, eficiência); a linha 0 (fora da faixa) é NaN.
CQI_TABLES: dict[int, np.ndarray] = {t: _table(rows, [(_NAN, _NAN)], []) for t, rows in _CQI_RAW.items()}
#: {table: [32, 3]} columns (Qm, R×1024, efficiency); reserved rows have R = NaN (Qm kept).
# PT: {tabela: [32, 3]} colunas (Qm, R×1024, eficiência); linhas reservadas têm R = NaN (Qm mantido).
MCS_TABLES: dict[int, np.ndarray] = {t: _table(rows, [], tail) for t, (rows, tail) in _MCS_RAW.items()}
#: Highest non-reserved MCS index per table.
# PT: Maior índice MCS não reservado por tabela.
MCS_VALID_MAX: dict[int, int] = {t: len(rows) - 1 for t, (rows, _) in _MCS_RAW.items()}

for _t in MCS_TABLES.values():
    _t.flags.writeable = False
for _t in CQI_TABLES.values():
    _t.flags.writeable = False

# ----------------------------------------------------------------------------- unified modcods
# Union of all valid (Qm, R×1024) pairs of the 3 CQI and 3 MCS tables, sorted by
# efficiency then Qm (link_abstraction.md §5.3). Row index = modcod id.
# PT: modcods unificados — união de todos os pares válidos (Qm, R×1024) das 3 tabelas CQI e 3 tabelas MCS,
# ordenados por eficiência e depois por Qm (link_abstraction.md §5.3). Índice da linha = id do modcod.
_pairs = sorted(
    {(int(q), float(r)) for rows in _CQI_RAW.values() for q, r in rows}
    | {(int(q), float(r)) for rows, _ in _MCS_RAW.values() for q, r in rows},
    key=lambda p: (p[0] * p[1], p[0]),
)
#: [M, 3] (Qm, R×1024, efficiency) of the unified modcod set.
# PT: [M, 3] (Qm, R×1024, eficiência) do conjunto unificado de modcods.
MODCODS: np.ndarray = np.array([(q, r, q * r / 1024.0) for q, r in _pairs], dtype=np.float64)
MODCODS.flags.writeable = False
_PAIR_ID = {p: i for i, p in enumerate(_pairs)}


def _map(table: np.ndarray) -> np.ndarray:
    out = np.full(table.shape[0], -1, dtype=np.int32)
    for i, (q, r, _) in enumerate(table):
        if np.isfinite(r):
            out[i] = _PAIR_ID[(int(q), float(r))]
    return out


#: {table: [32]} MCS index -> modcod id (-1 reserved).
# PT: {tabela: [32]} índice MCS -> id do modcod (-1 reservado).
MCS_TO_MODCOD: dict[int, np.ndarray] = {t: _map(v) for t, v in MCS_TABLES.items()}
#: {table: [16]} CQI index -> modcod id (-1 for CQI 0).
# PT: {tabela: [16]} índice CQI -> id do modcod (-1 para CQI 0).
CQI_TO_MODCOD: dict[int, np.ndarray] = {t: _map(v) for t, v in CQI_TABLES.items()}

# ----------------------------------------------------------------------------- PUSCH (uplink, v1.4)
# MCS table 4 = TS 38.214 Table 6.1.4.1-1 (PUSCH with transform precoding / DFT-s-OFDM, 64QAM)
# with q = 2 (tp-pi2BPSK not configured): rows 0..27 valid, 28..31 reserved (Qm q, 2, 4, 6).
# Every (Qm, R) pair is already in the unified modcod set (it is table 1 without (6, 438)),
# so the BLER curves of the DL tables apply. CP-OFDM PUSCH uses tables 1..3 (TS 38.214 §6.1.4.1).
# PT: PUSCH (UL, v1.4) — tabela MCS 4 = TS 38.214 Tabela 6.1.4.1-1 (PUSCH com transform precoding /
# DFT-s-OFDM, 64QAM) com q = 2 (tp-pi2BPSK não configurado): linhas 0..27 válidas, 28..31 reservadas (Qm q, 2,
# 4, 6). Todo par (Qm, R) já está no conjunto unificado de modcods (é a tabela 1 sem (6, 438)), então as curvas
# de BLER das tabelas de DL valem. O PUSCH CP-OFDM usa as tabelas 1..3 (TS 38.214 §6.1.4.1).
_MCS_UL_TP: tuple[list[tuple[int, float]], list[int]] = (
    [(2, 120), (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602),
     (2, 679), (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616), (4, 658), (6, 466),
     (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873), (6, 910),
     (6, 948)],
    [2, 2, 4, 6],
)  # fmt: skip
MCS_TABLES[4] = _table(_MCS_UL_TP[0], [], _MCS_UL_TP[1])
MCS_TABLES[4].flags.writeable = False
MCS_VALID_MAX[4] = len(_MCS_UL_TP[0]) - 1
MCS_TO_MODCOD[4] = _map(MCS_TABLES[4])

#: TS 38.214 Tab. 5.1.3.2-1 (TBS for N_info ≤ 3824).
# PT: TS 38.214 Tab. 5.1.3.2-1 (TBS para N_info ≤ 3824).
TBS_TABLE_SMALL: np.ndarray = np.array(
    [24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176,
     184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480,
     504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064,
     1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
     1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792, 2856,
     2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824],
    dtype=np.int64,
)  # fmt: skip
TBS_TABLE_SMALL.flags.writeable = False


# ----------------------------------------------------------------------------- lookups / consultas
def _lookup(table: np.ndarray, idx: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
    i = np.asarray(idx)
    bad = (i < 0) | (i >= table.shape[0])
    ic = uclip(i, 0, table.shape[0] - 1)
    qm = np.where(bad, np.nan, table[ic, 0])
    r = np.where(bad, np.nan, table[ic, 1] / 1024.0)
    return qm, r


def mcs_params(mcs: np.ndarray | int, table: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (Qm, R) of MCS indices (R already divided by 1024; NaN for reserved/invalid).

    PT-BR: (Qm, R) vetorizado de índices MCS (R já dividido por 1024; NaN para reservados/inválidos).
    """
    return _lookup(MCS_TABLES[table], mcs)


def cqi_params(cqi: np.ndarray | int, table: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (Qm, R) of CQI indices (NaN for CQI 0).

    PT-BR: (Qm, R) vetorizado de índices CQI (NaN para CQI 0).
    """
    return _lookup(CQI_TABLES[table], cqi)


def modcod_params(modcod: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (Qm, R) of unified modcod ids (NaN for -1).

    PT-BR: (Qm, R) vetorizado de ids de modcod unificados (NaN para -1).
    """
    return _lookup(MODCODS, modcod)


# ----------------------------------------------------------------------------- REs / DMRS
def n_dmrs_prb(dmrs_type: int = 1, dmrs_symbols: int = 1, cdm_groups_no_data: int = 2) -> int:
    """N_DMRS^PRB = symbols · (6 | 4) · CDM groups without data (phy_tables.md §7.2).

    PT-BR: N_DMRS^PRB = símbolos · (6 | 4) · grupos CDM sem dados (phy_tables.md §7.2).
    """
    if dmrs_type not in (1, 2):
        raise ValueError("dmrs_type must be 1 or 2")
    max_groups = 2 if dmrs_type == 1 else 3
    if not 1 <= cdm_groups_no_data <= max_groups:
        raise ValueError(f"dmrs_cdm_groups_no_data must be in 1..{max_groups} for type {dmrs_type}")
    if not 1 <= dmrs_symbols <= 4:
        raise ValueError("dmrs_symbols must be in 1..4")
    return dmrs_symbols * (6 if dmrs_type == 1 else 4) * cdm_groups_no_data


def n_re_per_prb(n_symb_sh: int = 12, n_dmrs_prb: int = 12, n_oh_prb: int = 0) -> int:
    """min(156, 12·N_symb^sh − N_DMRS^PRB − N_oh^PRB) (TS 38.214 §5.1.3.2 step 1).

    PT-BR: min(156, 12·N_symb^sh − N_DMRS^PRB − N_oh^PRB) (TS 38.214 §5.1.3.2 passo 1).
    """
    return int(min(156, 12 * n_symb_sh - n_dmrs_prb - n_oh_prb))


# ----------------------------------------------------------------------------- TBS
def tbs_from_rate(
    n_re: np.ndarray | float, rate: np.ndarray | float, qm: np.ndarray | float, layers: np.ndarray | float = 1
) -> np.ndarray:
    """TBS (int64) from N_RE (total, all PRBs), code rate R, Qm and ν (TS 38.214 §5.1.3.2
    steps 2–4). Broadcasting; NaN rate/Qm or N_info ≤ 0 → 0.

    PT-BR: TBS (int64) a partir de N_RE (total, todos os PRBs), taxa de código R, Qm e ν (TS 38.214 §5.1.3.2 passos
    2–4). Com broadcasting; taxa/Qm NaN ou N_info ≤ 0 → 0.
    """
    n_re = np.asarray(n_re, dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    qm = np.asarray(qm, dtype=np.float64)
    nu = np.asarray(layers, dtype=np.float64)
    n_info = n_re * rate * qm * nu
    valid = np.isfinite(n_info) & (n_info > 0)
    n_info = np.where(valid, n_info, 1.0)
    small = n_info <= 3824
    # step 3
    # PT: passo 3
    n_s = np.maximum(3.0, np.floor(np.log2(np.maximum(n_info, 1.0))) - 6.0)
    p_s = np.exp2(n_s)
    ni_s = np.maximum(24.0, p_s * np.floor(n_info / p_s))
    idx = uclip(np.searchsorted(TBS_TABLE_SMALL, ni_s, side="left"), 0, TBS_TABLE_SMALL.size - 1)
    tbs_s = TBS_TABLE_SMALL[idx]
    # step 4
    # PT: passo 4
    x = np.maximum(n_info - 24.0, 1.0)
    n_l = np.floor(np.log2(x)) - 5.0
    p_l = np.exp2(n_l)
    ni_l = np.maximum(3840.0, p_l * np.floor(x / p_l + 0.5))
    c_low = np.ceil((ni_l + 24.0) / 3816.0)
    c_high = np.ceil((ni_l + 24.0) / 8424.0)
    rate_b = np.broadcast_to(rate, ni_l.shape)
    tbs_l = np.where(
        rate_b <= 0.25,
        8.0 * c_low * np.ceil((ni_l + 24.0) / (8.0 * c_low)) - 24.0,
        np.where(
            ni_l > 8424.0,
            8.0 * c_high * np.ceil((ni_l + 24.0) / (8.0 * c_high)) - 24.0,
            8.0 * np.ceil((ni_l + 24.0) / 8.0) - 24.0,
        ),
    )
    out = np.where(small, tbs_s, tbs_l)
    return np.where(valid, out, 0).astype(np.int64)


def tbs(
    n_prb: np.ndarray | int,
    mcs: np.ndarray | int,
    layers: np.ndarray | int = 1,
    table: int = 1,
    n_symb_sh: int = 12,
    n_dmrs_prb: int = 12,
    n_oh_prb: int = 0,
    *,
    nre_prb: int | None = None,
) -> np.ndarray:
    """Vectorized TBS [bits] (TS 38.214 §5.1.3.2). ``nre_prb`` overrides N'_RE per PRB
    (e.g. ``SystemInfo.n_re_per_rb``). Reserved/invalid MCS or ``n_prb = 0`` → 0.

    PT-BR: TBS vetorizado [bits] (TS 38.214 §5.1.3.2). ``nre_prb`` substitui N'_RE por PRB (p.ex.
    ``SystemInfo.n_re_per_rb``). MCS reservado/inválido ou ``n_prb = 0`` → 0.
    """
    nre = n_re_per_prb(n_symb_sh, n_dmrs_prb, n_oh_prb) if nre_prb is None else min(156, int(nre_prb))
    qm, r = mcs_params(mcs, table)
    return tbs_from_rate(nre * np.asarray(n_prb, dtype=np.float64), r, qm, layers)


def crc_length(tbs_bits: np.ndarray | int) -> np.ndarray:
    """TB CRC length L: 24 if A > 3824 else 16 (TS 38.212 §7.2.1).

    PT-BR: Comprimento do CRC do TB L: 24 se A > 3824, senão 16 (TS 38.212 §7.2.1).
    """
    return np.where(np.asarray(tbs_bits) > 3824, 24, 16)


def ldpc_base_graph(a: int, rate: float) -> Literal[1, 2]:
    """LDPC base graph (TS 38.212 §7.2.2).

    PT-BR: Base graph LDPC (TS 38.212 §7.2.2).
    """
    if a <= 292 or (a <= 3824 and rate <= 0.67) or rate <= 0.25:
        return 2
    return 1


def code_block_segmentation(b: int, bg: int) -> tuple[int, int, int]:
    """(C, K', K_cb) for B = A + L bits (TS 38.212 §5.2.2; K_b/Z_c/filler not modelled).

    PT-BR: (C, K', K_cb) para B = A + L bits (TS 38.212 §5.2.2; K_b/Z_c/filler não modelados).
    """
    k_cb = 8448 if bg == 1 else 3840
    if b <= k_cb:
        return 1, b, k_cb
    c = -(-b // (k_cb - 24))
    b_prime = b + 24 * c
    return int(c), int(b_prime // c), k_cb


@dataclass(frozen=True)
class TbsInfo:
    """Scalar TBS breakdown (``tbs_scalar``).

    PT-BR: Detalhamento escalar do TBS (``tbs_scalar``).
    """

    n_re: int
    n_info: float
    n_info_q: float
    tbs: int
    C: int
    base_graph: int
    crc_bits: int
    rate: float
    qm: int
    layers: int

    @property
    def coded_bits(self) -> int:
        """G = N_RE·Qm·ν.

        PT-BR: G = N_RE·Qm·ν.
        """
        return self.n_re * self.qm * self.layers

    @property
    def effective_rate(self) -> float:
        """(TBS + L + 24·C·(C>1)) / G (phy_tables.md §7.6).

        PT-BR: (TBS + L + 24·C·(C>1)) / G (phy_tables.md §7.6).
        """
        g = self.coded_bits
        extra = 24 * self.C if self.C > 1 else 0
        return (self.tbs + self.crc_bits + extra) / g if g > 0 else float("inf")


def tbs_scalar(
    n_prb: int,
    mcs: int,
    layers: int = 1,
    table: int = 1,
    n_symb_sh: int = 12,
    n_dmrs_prb: int = 12,
    n_oh_prb: int = 0,
    *,
    rate: float | None = None,
    qm: int | None = None,
) -> TbsInfo:
    """Full scalar TBS computation with intermediate values (for tests/debugging). ``rate``/``qm``
    override the MCS table (spec test T9).

    PT-BR: Cálculo escalar completo do TBS com valores intermediários (para testes/depuração). ``rate``/``qm``
    substituem a tabela MCS (teste T9 da especificação).
    """
    nre_prb = n_re_per_prb(n_symb_sh, n_dmrs_prb, n_oh_prb)
    n_re = nre_prb * int(n_prb)
    if rate is None or qm is None:
        q_a, r_a = mcs_params(mcs, table)
        qm_f, rate_f = float(q_a), float(r_a)
    else:
        qm_f, rate_f = float(qm), float(rate)
    n_info = n_re * rate_f * qm_f * layers
    t = int(tbs_from_rate(n_re, rate_f, qm_f, layers))
    if n_info <= 0 or not np.isfinite(n_info):
        return TbsInfo(n_re, 0.0, 0.0, 0, 0, 2, 0, rate_f, int(qm_f) if np.isfinite(qm_f) else 0, layers)
    if n_info <= 3824:
        n = max(3, int(np.floor(np.log2(n_info))) - 6)
        n_info_q = max(24.0, 2.0**n * np.floor(n_info / 2.0**n))
    else:
        n = int(np.floor(np.log2(n_info - 24))) - 5
        n_info_q = max(3840.0, 2.0**n * np.floor((n_info - 24) / 2.0**n + 0.5))
    crc = int(crc_length(t))
    bg = ldpc_base_graph(t, rate_f)
    c, _, _ = code_block_segmentation(t + crc, bg)
    return TbsInfo(n_re, float(n_info), float(n_info_q), t, c, bg, crc, rate_f, int(qm_f), layers)


def bits_per_rb_table(
    table: int = 1,
    n_symb_sh: int = 12,
    n_dmrs_prb: int = 12,
    n_oh_prb: int = 0,
    layers_max: int = 8,
    *,
    nre_prb: int | None = None,
) -> np.ndarray:
    """[32, layers_max] N'_RE·Qm·R·ν (no TBS quantization; reserved MCS → 0) (§8).

    PT-BR: [32, layers_max] N'_RE·Qm·R·ν (sem quantização do TBS; MCS reservado → 0) (§8).
    """
    nre = n_re_per_prb(n_symb_sh, n_dmrs_prb, n_oh_prb) if nre_prb is None else min(156, int(nre_prb))
    eff = np.nan_to_num(MCS_TABLES[table][:, 0] * MCS_TABLES[table][:, 1] / 1024.0, nan=0.0)
    return nre * eff[:, None] * np.arange(1, layers_max + 1, dtype=np.float64)[None, :]
