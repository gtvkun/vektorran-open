"""phy/numerology + phy/tables (docs/specs/phy_tables.md)."""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.phy.numerology import Numerology, n_rb, rbg_size_nominal
from vektorran.phy.tables import (
    CQI_TABLES,
    CQI_TO_MODCOD,
    MCS_TABLES,
    MCS_TO_MODCOD,
    MCS_VALID_MAX,
    MODCODS,
    TBS_TABLE_SMALL,
    bits_per_rb_table,
    code_block_segmentation,
    crc_length,
    ldpc_base_graph,
    mcs_params,
    n_dmrs_prb,
    n_re_per_prb,
    tbs,
    tbs_from_rate,
    tbs_scalar,
)


# ----------------------------------------------------------------------------- numerology
@pytest.mark.parametrize("mu", range(7))
def test_numerology(mu: int) -> None:
    n = Numerology(mu)
    assert n.scs_khz == 15 * 2**mu
    assert n.slots_per_frame == 10 * 2**mu and n.slots_per_subframe == 2**mu
    assert n.slot_duration_s == pytest.approx(1e-3 / 2**mu)
    assert n.symbols_per_slot == 14
    assert n.rb_bandwidth_hz == 12 * n.scs_hz


def test_numerology_extended_cp_and_ms_to_slots() -> None:
    assert Numerology(2, "extended").symbols_per_slot == 12
    with pytest.raises(ValueError):
        Numerology(1, "extended")
    with pytest.raises(ValueError):
        Numerology(7)
    assert Numerology(1).ms_to_slots(100) == 200
    assert Numerology(3).ms_to_slots(0.5) == 4
    assert Numerology(0).ms_to_slots(0.3, "ceil") == 1
    assert Numerology(0).ms_to_slots(0.3, "floor") == 0
    assert Numerology(0).ms_to_slots(2.5, "round") == 3


def test_n_rb() -> None:
    assert n_rb(20, 15) == 106 and n_rb(100, 30) == 273 and n_rb(10, 60) == 11 and n_rb(5, 30) == 11
    assert n_rb(400, 120, "FR2") == 264 and n_rb(50, 60, "FR2") == 66
    for bad in ((60, 15, "FR1"), (5, 60, "FR1"), (400, 60, "FR2"), (7, 15, "FR1"), (20, 120, "FR1")):
        with pytest.raises(ValueError):
            n_rb(*bad)
    assert rbg_size_nominal(36) == 2 and rbg_size_nominal(37, 2) == 8 and rbg_size_nominal(275) == 16


# ----------------------------------------------------------------------------- CQI / MCS
@pytest.mark.parametrize("t", [1, 2, 3])
def test_cqi_tables(t: int) -> None:
    tab = CQI_TABLES[t]
    assert tab.shape == (16, 3) and np.all(np.isnan(tab[0]))
    eff = tab[1:, 2]
    assert np.all(np.abs(tab[1:, 0] * tab[1:, 1] / 1024 - eff) < 5e-4)
    assert np.all(np.diff(eff) > 0), "CQI efficiency strictly increasing"


@pytest.mark.parametrize("t", [1, 2, 3])
def test_mcs_tables(t: int) -> None:
    tab = MCS_TABLES[t]
    v = MCS_VALID_MAX[t]
    assert tab.shape == (32, 3) and v == (27 if t == 2 else 28)
    assert np.all(np.isfinite(tab[: v + 1, 1])) and np.all(np.isnan(tab[v + 1 :, 1]))
    assert np.all(np.isin(tab[v + 1 :, 0], [2, 4, 6, 8]))
    # efficiency non-decreasing within −0.005 (Tab. 1 MCS 16 → 17 dips by 0.0039)
    assert np.all(np.diff(tab[: v + 1, 2]) > -0.005)
    _qm, r = mcs_params(np.arange(32), t)
    assert np.all(np.isnan(r[v + 1 :])) and np.isnan(mcs_params(-1, t)[0])


def test_spec_values_spot_checks() -> None:
    assert tuple(MCS_TABLES[1][28, :2]) == (6, 948)
    assert tuple(MCS_TABLES[2][20, :2]) == (8, 682.5) and tuple(MCS_TABLES[2][26, :2]) == (8, 916.5)
    assert tuple(MCS_TABLES[3][0, :2]) == (2, 30) and tuple(CQI_TABLES[3][1, :2]) == (2, 30)
    assert tuple(CQI_TABLES[2][15, :2]) == (8, 948)
    assert TBS_TABLE_SMALL.size == 93 and TBS_TABLE_SMALL[0] == 24 and TBS_TABLE_SMALL[-1] == 3824
    assert np.all(np.diff(TBS_TABLE_SMALL) > 0)


def test_unified_modcods() -> None:
    eff = MODCODS[:, 2]
    assert np.all(np.diff(eff) >= 0)
    pairs = {(q, r) for q, r, _ in MODCODS}
    assert len(pairs) == MODCODS.shape[0], "deduplicated"
    for t in (1, 2, 3):
        for table, mapping in ((MCS_TABLES[t], MCS_TO_MODCOD[t]), (CQI_TABLES[t], CQI_TO_MODCOD[t])):
            for row, mc in zip(table, mapping, strict=True):
                if np.isfinite(row[1]):
                    assert tuple(MODCODS[mc, :2]) == (row[0], row[1])
                else:
                    assert mc == -1


# ----------------------------------------------------------------------------- TBS
CASES = [  # n_symb, n_dmrs, n_oh, n_prb, table, mcs, layers, n_re, n_info, n_info_q, tbs, C
    (14, 12, 0, 1, 1, 0, 1, 156, 36.5625, 32, 32, 1),
    (14, 12, 0, 10, 1, 0, 1, 1560, 365.625, 360, 368, 1),
    (14, 12, 0, 24, 3, 0, 1, 3744, 219.375, 216, 224, 1),
    (14, 12, 0, 52, 1, 13, 1, 8112, 15526.875, 15616, 15624, 2),
    (12, 12, 0, 50, 1, 15, 1, 6600, 15881.25, 15872, 15880, 2),
    (14, 12, 0, 273, 1, 0, 1, 42588, 9981.5625, 9984, 9984, 3),
    (14, 12, 0, 106, 1, 28, 2, 16536, 183704.625, 184320, 184424, 22),
    (14, 12, 0, 273, 2, 27, 4, 42588, 1261669.5, 1277952, 1277992, 152),
]


@pytest.mark.parametrize("case", CASES, ids=[f"T{i + 1}" for i in range(len(CASES))])
def test_tbs_cases(case: tuple) -> None:
    s, d, o, n, t, m, nu, n_re, n_info, n_info_q, exp, c = case
    info = tbs_scalar(n, m, nu, t, s, d, o)
    assert info.n_re == n_re and info.n_info == pytest.approx(n_info) and info.n_info_q == n_info_q
    assert info.tbs == exp and info.C == c
    assert int(tbs(n, m, nu, t, s, d, o)) == exp


def test_tbs_t9_explicit_rate() -> None:
    info = tbs_scalar(100, 0, 1, 1, 14, 24, 6, rate=0.3008, qm=2)
    assert info.n_re == 13800 and info.n_info == pytest.approx(8302.08) and info.n_info_q == 8192
    assert info.tbs == 8192 and info.C == 1
    assert int(tbs_from_rate(13800, 0.3008, 2, 1)) == 8192


def test_tbs_vectorized_broadcast_and_zero() -> None:
    n_prb = np.arange(0, 274)[:, None, None]
    mcs = np.arange(32)[None, :, None]
    nu = np.arange(1, 5)[None, None, :]
    out = tbs(n_prb, mcs, nu, 1)
    assert out.shape == (274, 32, 4) and out.dtype == np.int64
    assert np.all(out[0] == 0) and np.all(out[:, 29:] == 0)
    v = out[1:, :29]
    assert np.all(v % 8 == 0)  # P2
    assert np.all(np.diff(out[:, :29], axis=0) >= 0)  # P1 in n_prb
    assert np.all(np.diff(out[:, :29], axis=2) >= 0)  # P1 in ν
    # matches the scalar path everywhere
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, m, k = int(rng.integers(1, 274)), int(rng.integers(0, 29)), int(rng.integers(1, 5))
        assert tbs_scalar(n, m, k).tbs == out[n, m, k - 1]
    assert int(tbs(5, -1)) == 0


def test_tbs_large_divisibility_p3() -> None:
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(400):
        t = int(rng.integers(1, 4))
        n, m, k = int(rng.integers(1, 274)), int(rng.integers(0, MCS_VALID_MAX[t] + 1)), int(rng.integers(1, 5))
        info = tbs_scalar(n, m, k, t)
        if info.n_info <= 3824:
            continue
        if info.rate <= 0.25:
            c = -(-(info.n_info_q + 24) // 3816)
        elif info.n_info_q > 8424:
            c = -(-(info.n_info_q + 24) // 8424)
        else:
            c = 1
        assert (info.tbs + 24) % (8 * int(c)) == 0
        checked += 1
    assert checked > 100


def test_crc_bg_segmentation() -> None:
    assert list(crc_length(np.array([3824, 3825]))) == [16, 24]
    assert ldpc_base_graph(292, 0.9) == 2 and ldpc_base_graph(293, 0.9) == 1
    assert ldpc_base_graph(3824, 0.67) == 2 and ldpc_base_graph(3825, 0.5) == 1
    assert ldpc_base_graph(10000, 0.25) == 2 and ldpc_base_graph(10000, 0.26) == 1
    assert code_block_segmentation(8448, 1)[0] == 1
    assert code_block_segmentation(8449, 1)[0] == 2
    assert code_block_segmentation(3841, 2)[0] == 2
    # C of the segmentation equals C of the TBS step 4
    for case in CASES:
        s, d, o, n, t, m, nu, *_, c = case
        assert tbs_scalar(n, m, nu, t, s, d, o).C == c


def test_overhead_and_bits_per_rb() -> None:
    assert n_dmrs_prb() == 12 and n_dmrs_prb(2, 1, 3) == 12 and n_dmrs_prb(2, 2, 1) == 8
    with pytest.raises(ValueError):
        n_dmrs_prb(1, 1, 3)
    assert n_re_per_prb() == 132 and n_re_per_prb(14, 12, 0) == 156 and n_re_per_prb(14, 0, 0) == 156
    b = bits_per_rb_table()
    assert b.shape == (32, 8)
    assert b[28, 0] == pytest.approx(733.21875) and b[28, 3] == pytest.approx(4 * 733.21875)
    assert np.all(b[29:] == 0)
    info = tbs_scalar(10, 13, 1)
    assert info.coded_bits == 1320 * 4 and 0 < info.effective_rate < 1
