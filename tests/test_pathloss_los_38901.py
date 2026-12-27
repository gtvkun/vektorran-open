"""Tests of docs/specs/pathloss_los.md §6 (numerical tables, statistics and properties)."""

import numpy as np
import pytest

from vektorran.channel.los.tr38901 import (
    LosInhOffice,
    LosRma,
    LosUma,
    LosUmi,
    c_prime_uma,
    p_los_inh_mixed,
    p_los_inh_open,
    p_los_rma,
    p_los_uma,
    p_los_umi,
    sample_site_shared,
)
from vektorran.channel.pathloss.o2i import o2i_loss_db, pl_tw_high_db, pl_tw_low_db
from vektorran.channel.pathloss.tr38901 import (
    PathlossInhOffice,
    PathlossInhOfficeOptional,
    PathlossRma,
    PathlossUma,
    PathlossUmaOptional,
    PathlossUmi,
    PathlossUmiOptional,
    breakpoint_rma_m,
    breakpoint_uma_umi_m,
    uma_c,
    uma_los_db,
    uma_nlos_prime_db,
)
from vektorran.core.interfaces import Layout
from vektorran.testing import assert_contracts

D2D = np.array([10, 20, 50, 100, 200, 300, 500, 700, 1000, 2000, 5000.0])
PL_CLASSES = [
    PathlossUma,
    PathlossUmaOptional,
    PathlossUmi,
    PathlossUmiOptional,
    PathlossRma,
    PathlossInhOffice,
    PathlossInhOfficeOptional,
]
LOS_CLASSES = [LosUma, LosUmi, LosRma, LosInhOffice]


def _pl(cls, h_bs, h_ut, fc, los, d2d=D2D, **kw):
    m = cls(kw)
    d3d = np.sqrt(d2d**2 + (h_bs - h_ut) ** 2)
    out = m.compute(d2d[None], d3d[None], np.array([h_bs]), np.full(d2d.size, h_ut), fc, np.full((1, d2d.size), los))
    return out[0]


@pytest.mark.parametrize("cls", PL_CLASSES, ids=lambda c: c.name)
def test_pathloss_contracts(cls):
    res = assert_contracts("pathloss", cls)
    assert all(r.passed for r in res), "\n".join(str(r) for r in res if not r.passed)


@pytest.mark.parametrize("cls", LOS_CLASSES, ids=lambda c: c.name)
def test_los_contracts(cls):
    res = assert_contracts("los", cls)
    assert all(r.passed for r in res), "\n".join(str(r) for r in res if not r.passed)


# ----------------------------------------------------------------------------- 6.1 UMi
UMI = {
    (3.5, True): [66.76, 71.36, 79.09, 85.31, 91.61, 98.24, 107.11, 112.96, 119.15, 131.19, 147.11],
    (3.5, False): [73.46, 81.19, 94.18, 104.64, 115.23, 121.44, 129.26, 134.42, 139.89, 150.52, 164.56],
    (28.0, True): [84.82, 89.42, 97.15, 103.38, 109.67, 113.37, 118.02, 121.09, 124.34, 132.10, 148.02],
    (28.0, False): [92.69, 100.42, 113.42, 123.88, 134.46, 140.67, 148.50, 153.66, 159.13, 169.75, 183.80],
}


@pytest.mark.parametrize(("fc", "los"), list(UMI))
def test_umi_table(fc, los):
    assert np.allclose(_pl(PathlossUmi, 10.0, 1.5, fc, los), UMI[(fc, los)], atol=0.01)


def test_umi_breakpoints_and_high_ut():
    assert abs(breakpoint_uma_umi_m(10, 1.5, 3.5) - 210.0) < 1e-9
    assert abs(breakpoint_uma_umi_m(10, 1.5, 28.0) - 1680.0) < 1e-9
    assert abs(breakpoint_uma_umi_m(10, 7.5, 3.5) - 2730.0) < 1e-9
    d = np.array([50.0, 200.0, 500.0])
    assert np.allclose(_pl(PathlossUmi, 10.0, 7.5, 3.5, True, d), [78.97, 91.60, 99.96], atol=0.01)
    assert np.allclose(_pl(PathlossUmi, 10.0, 7.5, 3.5, False, d), [92.18, 113.42, 127.46], atol=0.01)


# ----------------------------------------------------------------------------- 6.2 UMa
UMA = {
    (3.5, True): [69.84, 71.65, 77.21, 83.14, 89.57, 93.41, 98.27, 103.22, 109.41, 121.45, 137.37],
    (3.5, False): [79.42, 82.63, 92.51, 103.04, 114.46, 121.28, 129.92, 135.62, 141.67, 153.43, 168.98],
    (28.0, True): [87.90, 89.71, 95.27, 101.20, 107.63, 111.47, 116.33, 119.54, 122.95, 129.57, 139.18],
    (28.0, False): [97.48, 100.69, 110.57, 121.10, 132.52, 139.34, 147.98, 153.68, 159.73, 171.49, 187.04],
}


@pytest.mark.parametrize(("fc", "los"), list(UMA))
def test_uma_table(fc, los):
    # h_UT = 1.5 m -> C = 0 -> h_E = 1 m deterministically, also with an rng
    m = PathlossUma()
    d3d = np.sqrt(D2D**2 + 23.5**2)
    out = m.compute(
        D2D[None],
        d3d[None],
        np.array([25.0]),
        np.full(11, 1.5),
        fc,
        np.full((1, 11), los),
        rng=np.random.default_rng(0),
    )
    assert np.allclose(out[0], UMA[(fc, los)], atol=0.01)


def test_uma_high_ut_fixed_he():
    assert abs(breakpoint_uma_umi_m(25, 1.5, 3.5) - 560.0) < 1e-9
    assert abs(breakpoint_uma_umi_m(25, 1.5, 28.0) - 4480.0) < 1e-9
    assert abs(breakpoint_uma_umi_m(25.0, 22.5, 3.5, 12.0) - 6370.0) < 1e-9
    d = np.array([50.0, 200.0, 500.0])
    d3d = np.sqrt(d**2 + 2.5**2)
    los = uma_los_db(d, d3d, 25.0, 22.5, 3.5, 12.0)
    nlos = np.maximum(los, uma_nlos_prime_db(d3d, 22.5, 3.5))
    assert np.allclose(los, [76.27, 89.50, 98.26], atol=0.01)
    assert np.allclose(nlos, [78.24, 101.75, 117.30], atol=0.01)


# ----------------------------------------------------------------------------- 6.3 h_E
C_TABLE = [
    (16.5, 10, 0.0, 1.0),
    (16.5, 50, 0.0232, 0.9773),
    (16.5, 100, 0.1329, 0.8827),
    (16.5, 200, 0.5458, 0.6469),
    (16.5, 450, 1.1743, 0.4599),
    (16.5, 1000, 0.3294, 0.7522),
    (22.5, 50, 0.1037, 0.9061),
    (22.5, 100, 0.5942, 0.6273),
    (22.5, 200, 2.4408, 0.2906),
    (22.5, 450, 5.2511, 0.1600),
    (22.5, 1000, 1.4730, 0.4044),
    (12.0, 200, 0.0, 1.0),
]


@pytest.mark.parametrize(("h", "d", "c", "p1"), C_TABLE)
def test_uma_c_and_p_he1(h, d, c, p1):
    cc = float(uma_c(d, h))
    assert abs(cc - c) < 1e-4 and abs(1 / (1 + cc) - p1) < 1e-4


def test_uma_he_statistics_and_site_sharing():
    m = PathlossUma()
    n = 100_000

    def he_of(d2d, h_ut, seed):
        return m._h_e(d2d, h_ut, m._keys(d2d.shape, np.random.default_rng(seed), None, None))

    he = he_of(np.full((1, n), 200.0), np.full((1, n), 22.5), 1)
    assert abs(np.mean(he == 1.0) - 0.2906) < 0.005
    for v in (12.0, 15.0, 18.0, 21.0):
        assert abs(np.mean(he == v) - 0.1774) < 0.005
    m._seed = None
    he13 = he_of(np.full((1, 1000), 200.0), np.full((1, 1000), 13.5), 1)
    assert set(np.unique(he13)) <= {1.0, 12.0}
    # co-sited cells share h_E (layout bound)
    m.bind(Layout(np.zeros((3, 3)), np.zeros(3), np.zeros(3, int), np.zeros((50, 3)), np.zeros(50, bool)))
    he = he_of(np.full((3, 50), 200.0), np.full((1, 50), 22.5), 2)
    assert np.array_equal(he[0], he[1]) and np.array_equal(he[0], he[2])
    assert m._h_e(np.full((3, 50), 200.0), np.full((1, 50), 22.5), None) == 1.0


def test_random_parts_fixed_per_ue_across_partial_updates():
    # v1.1: h_E (per site, UE) and the O2I draw (per UE) depend only on (seed, site, ue_idx)
    m = PathlossUma()
    m.reset(None)
    rng = np.random.default_rng(3)
    n_c, n_u = 6, 40
    d2d = np.tile(np.linspace(50, 900, n_u), (n_c, 1))
    h_bs, h_ut = np.full(n_c, 25.0), np.full(n_u, 22.5)
    d3d = np.sqrt(d2d**2 + (h_bs[:, None] - h_ut[None, :]) ** 2)
    los = np.zeros((n_c, n_u), bool)
    ind = np.ones(n_u, bool)
    site = np.arange(n_c) // 3
    kw = dict(rng=rng, indoor=ind, d2d_in_m=np.full(n_u, 5.0), o2i_high_loss=np.zeros(n_u, bool), cell_site=site)
    full = m.compute(d2d, d3d, h_bs, h_ut, 3.5, los, ue_idx=np.arange(n_u), **kw)
    cols = np.array([3, 17, 29])
    part = m.compute(
        d2d[:, cols],
        d3d[:, cols],
        h_bs,
        h_ut[cols],
        3.5,
        los[:, cols],
        ue_idx=cols,
        **{**kw, "indoor": ind[cols], "d2d_in_m": np.full(3, 5.0), "o2i_high_loss": np.zeros(3, bool)},
    )
    np.testing.assert_allclose(part, full[:, cols])
    assert np.ptp(full[0] - m.compute(d2d, d3d, h_bs, h_ut, 3.5, los)[0]) > 0  # random part present


# ----------------------------------------------------------------------------- 6.4 RMa
RMA = {
    (0.7, True): [60.30, 61.28, 65.17, 70.22, 76.17, 79.85, 84.63, 87.89, 93.38, 105.42, 121.33],
    (0.7, False): [60.30, 62.01, 69.28, 78.69, 89.66, 96.34, 104.84, 110.47, 116.44, 128.07, 143.44],
    (3.5, True): [74.28, 75.26, 79.15, 84.20, 90.15, 93.83, 98.61, 101.87, 105.46, 113.02, 125.97],
    (3.5, False): [74.28, 75.99, 83.26, 92.67, 103.64, 110.32, 118.82, 124.45, 130.42, 142.05, 157.42],
}


@pytest.mark.parametrize(("fc", "los"), list(RMA))
def test_rma_table(fc, los):
    assert np.allclose(_pl(PathlossRma, 35.0, 1.5, fc, los), RMA[(fc, los)], atol=0.01)


def test_rma_breakpoint():
    assert abs(breakpoint_rma_m(35, 1.5, 0.7) - 769.69) < 0.01
    assert abs(breakpoint_rma_m(35, 1.5, 3.5) - 3848.45) < 0.01


# ----------------------------------------------------------------------------- 6.5 InH
INH_D = np.array([1, 2, 5, 10, 20, 30, 50, 80, 100, 150.0])
INH = {
    (3.5, True): [43.28, 48.49, 55.37, 60.58, 65.79, 68.84, 72.67, 76.20, 77.88, 80.93],
    (3.5, False): [43.28, 48.49, 57.62, 69.15, 80.68, 87.42, 95.92, 103.74, 107.45, 114.19],
    (28.0, True): [61.34, 66.55, 73.44, 78.64, 83.85, 86.90, 90.74, 94.27, 95.94, 98.99],
    (28.0, False): [61.34, 66.55, 80.10, 91.63, 103.16, 109.91, 118.40, 126.22, 129.93, 136.68],
}


@pytest.mark.parametrize(("fc", "los"), list(INH))
def test_inh_table(fc, los):
    m = PathlossInhOffice()
    out = m.compute(INH_D[None], INH_D[None], np.array([3.0]), np.full(10, 3.0), fc, np.full((1, 10), los))
    assert np.allclose(out[0], INH[(fc, los)], atol=0.01)


def test_inh_d3d_clamp():
    m = PathlossInhOffice()
    a = m.compute(np.array([[0.1]]), np.array([[0.2]]), np.array([3.0]), np.array([3.0]), 3.5, np.array([[True]]))
    assert abs(a[0, 0] - 43.28) < 0.01


# ----------------------------------------------------------------------------- 6.6 LOS probability
PLOS_D = np.array([5, 10, 18, 20, 30, 50, 100, 200, 300, 500, 1000, 2000.0])
PLOS = {
    "umi": [1, 1, 1, 0.9574, 0.7738, 0.5196, 0.2310, 0.0935, 0.0602, 0.0360, 0.0180, 0.0090],
    "rma": [1, 1, 0.9920, 0.9900, 0.9802, 0.9608, 0.9139, 0.8270, 0.7483, 0.6126, 0.3716, 0.1367],
    1.5: [1, 1, 1, 0.9728, 0.8485, 0.6494, 0.3477, 0.1280, 0.0680, 0.0363, 0.0180, 0.0090],
    16.5: [1, 1, 1, 0.9746, 0.8533, 0.6645, 0.3939, 0.1979, 0.1324, 0.0783, 0.0239, 0.0090],
    22.5: [1, 1, 1, 0.9807, 0.8702, 0.7167, 0.5543, 0.4406, 0.3558, 0.2239, 0.0445, 0.0091],
}


def test_p_los_tables():
    assert np.allclose(p_los_umi(PLOS_D), PLOS["umi"], atol=1e-4)
    assert np.allclose(p_los_rma(PLOS_D), PLOS["rma"], atol=1e-4)
    for h in (1.5, 16.5, 22.5):
        assert np.allclose(p_los_uma(PLOS_D, h), PLOS[h], atol=1e-4), h
    assert abs(float(c_prime_uma(16.5)) - 0.20706) < 1e-5 and abs(float(c_prime_uma(22.5)) - 0.92595) < 1e-5
    # through the component interface ([C,U] with h_UT per UE)
    p = LosUma().p_los(np.tile(PLOS_D, (2, 1)), np.full(2, 25.0), np.full(12, 22.5), np.zeros(12, bool))
    assert p.shape == (2, 12) and np.allclose(p[1], PLOS[22.5], atol=1e-4)


INH_PD = np.array([0.5, 1.2, 2, 5, 6.5, 10, 20, 49, 50, 80, 100.0])
INH_MIXED = [1, 1, 0.8435, 0.4455, 0.3200, 0.2874, 0.2115, 0.0869, 0.0843, 0.0336, 0.0182]
INH_OPEN = [1, 1, 1, 1, 0.9790, 0.9318, 0.8091, 0.5372, 0.5375, 0.4664, 0.4244]


def test_p_los_inh():
    assert np.allclose(p_los_inh_mixed(INH_PD), INH_MIXED, atol=1e-4)
    assert np.allclose(p_los_inh_open(INH_PD), INH_OPEN, atol=1e-4)
    m = LosInhOffice(variant="open")
    assert np.allclose(m.p_los(INH_PD[None], np.array([3.0]), np.ones(11), np.zeros(11, bool))[0], INH_OPEN, atol=1e-4)


def test_los_sampling_statistics_and_site_sharing():
    m = LosUmi()
    prob = m.p_los(np.full((1, 100_000), 50.0), np.array([10.0]), np.full(100_000, 1.5), np.zeros(100_000, bool))
    los = m.sample(prob, np.random.default_rng(0), np.array([0]))
    assert abs(los.mean() - 0.5196) < 0.005
    prob = np.full((6, 2000), 0.5)
    los = sample_site_shared(prob, np.random.default_rng(1), np.repeat([0, 1], 3))
    assert np.array_equal(los[0], los[2]) and np.array_equal(los[3], los[5]) and not np.array_equal(los[0], los[3])
    a = sample_site_shared(prob, np.random.default_rng(3), np.repeat([0, 1], 3))
    b = sample_site_shared(prob, np.random.default_rng(3), np.repeat([0, 1], 3))
    assert np.array_equal(a, b)


# ----------------------------------------------------------------------------- 6.7 O2I
def test_o2i_tables():
    f = np.array([0.7, 3.5, 6.0, 28.0, 70.0])
    assert np.allclose(pl_tw_low_db(f), [10.237, 12.698, 13.402, 17.829, 26.229], atol=1e-3)
    assert np.allclose(pl_tw_high_db(f), [17.747, 26.850, 30.693, 37.949, 50.549], atol=1e-3)
    det = o2i_loss_db(3.5, np.array([5.0, 10.0]), np.array([False, True]), None, np.array([True, True]), None)
    assert np.allclose(det, [15.198, 31.850], atol=1e-3)


def test_o2i_statistics():
    n = 100_000
    rng = np.random.default_rng(0)
    low = o2i_loss_db(3.5, np.zeros(n), np.zeros(n, bool), None, np.ones(n, bool), rng)
    assert abs(low.mean() - 12.698) < 0.03 and abs(low.std() - 4.4) < 0.03
    car = o2i_loss_db(3.5, None, None, np.ones(n, bool), np.zeros(n, bool), rng)
    assert abs(car.mean() - 9.0) < 0.04 and abs(car.std() - 5.0) < 0.04
    d_in = rng.uniform(0, 25, n)
    t = o2i_loss_db(3.5, d_in, None, None, np.ones(n, bool), rng, model="tr36873")
    assert abs(t.mean() - 26.25) < 0.05 and abs(t.std() - 3.608) < 0.03
    out = o2i_loss_db(3.5, np.zeros(4), np.ones(4, bool), np.zeros(4, bool), np.zeros(4, bool), rng)
    assert np.all(out == 0.0)


def test_compute_adds_o2i_per_ue():
    m = PathlossUma()
    d2d = np.full((2, 3), 100.0)
    d3d = np.sqrt(d2d**2 + 23.5**2)
    los = np.ones((2, 3), bool)
    base = m.compute(d2d, d3d, np.full(2, 25.0), np.full(3, 1.5), 3.5, los)
    pl = m.compute(
        d2d,
        d3d,
        np.full(2, 25.0),
        np.full(3, 1.5),
        3.5,
        los,
        indoor=np.array([True, True, False]),
        d2d_in_m=np.array([5.0, 10.0, 0.0]),
        o2i_high_loss=np.array([False, True, False]),
        in_car=np.array([False, False, True]),
    )
    assert np.allclose(pl - base, [[15.198, 31.850, 9.0]] * 2, atol=1e-3)
    # RMa: high loss not applicable -> low loss used
    r = PathlossRma()
    d3r = np.sqrt(d2d**2 + 33.5**2)
    b = r.compute(d2d, d3r, np.full(2, 35.0), np.full(3, 1.5), 3.5, los)
    p = r.compute(
        d2d,
        d3r,
        np.full(2, 35.0),
        np.full(3, 1.5),
        3.5,
        los,
        indoor=np.ones(3, bool),
        d2d_in_m=np.zeros(3),
        o2i_high_loss=np.ones(3, bool),
    )
    assert np.allclose(p - b, 12.698, atol=1e-3)


def test_d2d_clamp():
    a = _pl(PathlossUma, 25.0, 1.5, 3.5, True, np.array([2.0, 10.0]))
    assert abs(a[0] - a[1]) < 1e-12


# ----------------------------------------------------------------------------- 4.11 sigma
def test_sigma_sf():
    d = np.array([[100.0, 5000.0]])
    los = np.array([[True, False]])
    assert np.allclose(PathlossUma().sigma_sf_db(d, los), [[4.0, 6.0]])
    assert np.allclose(PathlossUmaOptional().sigma_sf_db(d, los), [[4.0, 7.8]])
    assert np.allclose(PathlossUmi().sigma_sf_db(d, los), [[4.0, 7.82]])
    assert np.allclose(PathlossUmiOptional().sigma_sf_db(d, los), [[4.0, 8.2]])
    assert np.allclose(PathlossInhOffice().sigma_sf_db(d, los), [[3.0, 8.03]])
    assert np.allclose(PathlossInhOfficeOptional().sigma_sf_db(d, los), [[3.0, 8.29]])
    r = PathlossRma().sigma_sf_db(np.array([[100.0, 5000.0, 100.0]]), np.array([[True, True, False]]), fc_ghz=0.7)
    assert np.allclose(r, [[4.0, 6.0, 8.0]])
    ind = np.array([True, False])
    assert np.allclose(PathlossUma(o2i_model="tr36873").sigma_sf_db(d, los, ind), [[7.0, 6.0]])
    assert np.allclose(PathlossUma(o2i_sigma_from_lsp=True).sigma_sf_db(d, los, ind), [[7.0, 6.0]])
    assert np.allclose(PathlossRma(o2i_sigma_from_lsp=True).sigma_sf_db(d, los, ind), [[8.0, 8.0]])

    # item 44 of docs/standards_check.md: O2I UEs report the Tab. 7.5-6 σ_SF by default, as drawn
    # by the shadowing kinds; the outdoor-state value only on request; InH has no O2I state
    # PT: item 44 do docs/standards_check.md: UEs O2I reportam o σ_SF da Tab. 7.5-6 por padrão, como
    # sorteado pelos kinds de sombreamento; o valor do estado outdoor apenas a pedido; InH não tem estado O2I
    assert np.allclose(PathlossUma().sigma_sf_db(d, los, ind), [[7.0, 6.0]])
    assert np.allclose(PathlossUmi().sigma_sf_db(d, los, ind), [[7.0, 7.82]])
    assert np.allclose(PathlossUma(o2i_sigma_from_lsp=False).sigma_sf_db(d, los, ind), [[4.0, 6.0]])
    assert np.allclose(PathlossInhOffice().sigma_sf_db(d, los, ind), [[3.0, 8.03]])
    # the TR 36.873 option applies to UMa/UMi only / PT: a opção TR 36.873 vale só para UMa/UMi
    assert np.allclose(PathlossInhOffice(o2i_model="tr36873").sigma_sf_db(d, los, ind), [[3.0, 8.03]])
    assert np.allclose(PathlossUmi(o2i_model="tr36873").sigma_sf_db(d, los, ind), [[7.0, 7.82]])


# ----------------------------------------------------------------------------- 6.8 properties
@pytest.mark.parametrize(
    ("cls", "h_bs", "fc", "expected"),
    [
        (PathlossUma, 25.0, 3.5, 99.35),
        (PathlossUmi, 10.0, 3.5, 92.06),
        (PathlossUma, 25.0, 28.0, 137.27),
        (PathlossUmi, 10.0, 28.0, 129.07),
    ],
)
def test_breakpoint_continuity(cls, h_bs, fc, expected):
    dbp = float(breakpoint_uma_umi_m(h_bs, 1.5, fc))
    d = np.array([dbp * (1 - 1e-9), dbp * (1 + 1e-9)])
    pl = _pl(cls, h_bs, 1.5, fc, True, d)
    assert abs(pl[0] - pl[1]) < 0.01 and abs(pl[0] - expected) < 0.01
    dense = np.linspace(10, 5000, 5001)
    assert np.all(np.diff(_pl(cls, h_bs, 1.5, fc, True, dense)) > 0)


def test_rma_continuity_and_nlos_ge_los():
    for fc in (0.7, 3.5):
        dbp = float(breakpoint_rma_m(35, 1.5, fc))
        pl = _pl(PathlossRma, 35.0, 1.5, fc, True, np.array([dbp - 1e-6, dbp + 1e-6]))
        assert abs(pl[0] - pl[1]) < 0.05
    dense = np.linspace(10, 5000, 2000)
    for cls, hb in ((PathlossUma, 25.0), (PathlossUmi, 10.0), (PathlossRma, 35.0), (PathlossInhOffice, 3.0)):
        for fc in (0.7, 3.5, 28.0):
            assert np.all(_pl(cls, hb, 1.5, fc, False, dense) >= _pl(cls, hb, 1.5, fc, True, dense))


def test_p_los_properties():
    d = np.linspace(0, 5000, 20001)
    for f in (p_los_umi, p_los_rma, p_los_inh_mixed):
        p = f(d)
        assert np.all((p >= 0) & (p <= 1)) and np.all(np.diff(p) <= 1e-15)
    p = p_los_inh_open(d)
    assert np.all((p >= 0) & (p <= 1))
    for h in (1.5, 13.0, 16.5, 22.5, 30.0):
        p = p_los_uma(d, h)
        assert np.all((p >= 0) & (p <= 1))
