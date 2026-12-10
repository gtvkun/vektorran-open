"""Tests of the TDL / block fading components (fading.md §7)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.special import j0

from vektorran.channel.fading.block import BlockFading
from vektorran.channel.fading.sos import rayleigh_process
from vektorran.channel.fading.tdl import CdlSisoStub, TdlFading
from vektorran.channel.fading.tdl_data import ds_lognormal_params, raw_table_total_db, tdl_profile
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info, make_links

C0 = 299_792_458.0


def _speed_kmh_for(fd_hz: float, fc_hz: float = 3.5e9) -> float:
    return fd_hz * C0 / fc_hz * 3.6


def _setup(cls, n_cells=3, n_ues=12, n_rb=8, numerology=0, seed=0, los=None, **params):
    info = make_info(n_cells, n_ues, n_rb, numerology=numerology)
    links = make_links(info, np.random.default_rng(seed))
    if los is not None:
        links.los = np.full(links.los.shape, los)
    comp = cls(params)
    comp.reset(info)
    return info, links, comp


def _gain(comp, links, info, t, rng):
    g = comp.channel(links, t, rng).dense(info.n_cells, info.n_ues, info.n_rb)
    return np.broadcast_to(g, (info.n_cells, info.n_ues, g.shape[-1]))


# ----------------------------------------------------------------------------- tables
@pytest.mark.parametrize(
    ("name", "total_db", "ds", "k_db"),
    [
        ("A", 5.40, 1.0001, None),
        ("B", 8.51, 1.0000, None),
        ("C", 7.69, 1.0000, None),
        ("D", 0.32, 0.9937, 8.985),
        ("E", 0.46, 1.0002, 9.271),
    ],
)
def test_tdl_tables_normalization_ds_and_k(name, total_db, ds, k_db):
    # T1/T2
    assert raw_table_total_db(name) == pytest.approx(total_db, abs=0.01)
    p = tdl_profile(name)
    assert p.powers.sum() + p.los_power == pytest.approx(1.0, abs=1e-12)
    assert p.rms_delay_spread() == pytest.approx(ds, abs=1e-3)
    if k_db is not None:
        assert p.k_factor_db() == pytest.approx(k_db, abs=0.005)
        los_vs_first = 10 * math.log10(p.los_power / p.powers[0])
        assert los_vs_first == pytest.approx({"D": 13.3, "E": 22.0}[name], abs=0.01)


def test_k_factor_scaling_of_tdl_d():
    # T2: K = 9 dB -> first Rayleigh tap −13.515 dB (relative to the LOS-table scale), unit DS after scaling
    p = tdl_profile("D", k_desired_db=9.0)
    assert p.k_factor_db() == pytest.approx(9.0, abs=1e-9)
    assert p.rms_delay_spread() == pytest.approx(1.0, abs=1e-9)
    raw_los = 10 ** (-0.2 / 10)
    assert 10 * math.log10(p.powers[0] / p.los_power * raw_los) == pytest.approx(-13.515, abs=1e-3)
    unscaled = tdl_profile("D")
    from vektorran.channel.fading.tdl_data import TdlProfile

    pre = TdlProfile("D", unscaled.delays, p.powers, p.los_power)
    assert pre.rms_delay_spread() == pytest.approx(0.9922, abs=1e-4)


def test_ds_statistics_of_tab_7_5_6():
    # T11: UMa NLOS at 3.5 GHz uses fc = 6 GHz -> median DS 363.9 ns
    mu, sg = ds_lognormal_params("uma", "NLOS", 3.5)
    assert 10**mu * 1e9 == pytest.approx(363.9, rel=2e-3)
    assert sg == 0.39
    assert ds_lognormal_params("umi", "NLOS", 1.0) == ds_lognormal_params("umi", "NLOS", 2.0)


# ----------------------------------------------------------------------------- contracts
@pytest.mark.parametrize("cls", [TdlFading, CdlSisoStub, BlockFading])
def test_fading_components_pass_contracts(cls):
    assert assert_contracts("fading", cls)


# ----------------------------------------------------------------------------- statistics
def test_mean_power_is_one():
    # T3: average over links, RBs and (decorrelated) times
    info, links, comp = _setup(TdlFading, n_cells=3, n_ues=300, n_rb=20, numerology=1, speed_kmh=120, top_k_cells=None)
    rng = np.random.default_rng(0)
    m = np.mean([_gain(comp, links, info, t, rng).mean() for t in np.arange(0, 0.2, 0.01)])
    assert abs(m - 1.0) < 0.03


def test_per_rb_gain_is_exponential_for_nlos():
    # T4: KS against Exp(1), one RB per independent link
    info, links, comp = _setup(TdlFading, n_cells=3, n_ues=4000, n_rb=8, los=False, top_k_cells=None)
    g = _gain(comp, links, info, 0.0, np.random.default_rng(1))[:, :, 3].ravel()
    assert stats.kstest(g, "expon").pvalue > 0.01


@pytest.mark.parametrize(
    ("fd", "tau", "expected"), [(10, 1e-3, 0.9990), (10, 10e-3, 0.9037), (10, 24e-3, 0.5074), (100, 1e-3, 0.9037)]
)
def test_sum_of_sinusoids_autocorrelation_is_j0(fd, tau, expected):
    # T5: ensemble autocorrelation of the complex process, N_s = 32, 2000 realizations
    a = rayleigh_process(
        seed=5, link_id=np.arange(2000), fd_hz=np.full(2000, float(fd)), t_s=np.array([0.3, 0.3 + tau]), n_sin=32
    )[:, 0, :]
    rho = np.real(np.mean(a[:, 0] * np.conj(a[:, 1]))) / np.mean(np.abs(a[:, 0]) ** 2)
    assert j0(2 * np.pi * fd * tau) == pytest.approx(expected, abs=1e-4)  # spec table = J0
    assert abs(rho - expected) < 0.03
    assert abs(np.mean(np.abs(a) ** 2) - 1.0) < 0.05


def test_component_power_autocorrelation_follows_j0_squared():
    # flat Rayleigh through the component, stepped slot by slot (phasor rotation path)
    fd = 10.0
    info, links, comp = _setup(
        TdlFading, n_cells=1, n_ues=3000, n_rb=1, tdl_profile="flat", speed_kmh=_speed_kmh_for(fd)
    )
    rng = np.random.default_rng(2)
    seq = [_gain(comp, links, info, k * 1e-3, rng)[0, :, 0].copy() for k in range(25)]
    for lag in (5, 10, 24):
        rho = np.corrcoef(seq[0], seq[lag])[0, 1]
        assert abs(rho - j0(2 * np.pi * fd * lag * 1e-3) ** 2) < 0.06


def test_stepwise_evolution_equals_direct_evaluation():
    # continuous evolution: rotating the phasors slot by slot == building the process at t directly
    kw = dict(n_cells=3, n_ues=20, n_rb=12, numerology=1, speed_kmh=60.0, top_k_cells=2)
    info, links, a = _setup(TdlFading, **kw)
    rng = np.random.default_rng(3)
    for k in range(400):
        ga = _gain(a, links, info, k * info.slot_duration_s, rng)
    _, _, b = _setup(TdlFading, **kw)
    gb = _gain(b, links, info, 399 * info.slot_duration_s, np.random.default_rng(3))
    np.testing.assert_allclose(ga, gb, rtol=2e-3, atol=2e-4)


def test_frequency_correlation_matches_power_delay_profile():
    # T6: corr(|H_b|², |H_b+m|²) = |Σ P_l e^{-j2πΔf τ_l}|² (Rayleigh), DS = 100 ns, RB = 360 kHz
    info, links, comp = _setup(
        TdlFading,
        n_cells=2,
        n_ues=3000,
        n_rb=20,
        numerology=1,
        los=False,
        tdl_profile="A",
        ds_source="fixed",
        ds_desired_ns=100,
        top_k_cells=None,
    )
    g = _gain(comp, links, info, 0.0, np.random.default_rng(4)).reshape(-1, info.n_rb)
    p = tdl_profile("A")
    tau = p.delays * 100e-9
    for m in (1, 3, 6, 14):
        df = m * 12 * info.scs_hz
        expected = abs(np.sum(p.powers * np.exp(-2j * np.pi * df * tau))) ** 2
        assert abs(np.corrcoef(g[:, 0], g[:, m])[0, 1] - expected) < 0.04


def test_higher_speed_decorrelates_faster():
    rng = np.random.default_rng(5)
    rhos = []
    for v in (3.0, 120.0):
        info, links, comp = _setup(TdlFading, n_cells=1, n_ues=2000, n_rb=1, tdl_profile="flat", speed_kmh=v)
        g0 = _gain(comp, links, info, 0.0, rng)[0, :, 0].copy()
        g1 = _gain(comp, links, info, 5e-3, rng)[0, :, 0]
        rhos.append(np.corrcoef(g0, g1)[0, 1])
    assert rhos[0] > 0.95 > rhos[1]


def test_static_ues_have_constant_channel_and_cached_output():
    _, links, comp = _setup(TdlFading, n_ues=12)
    rng = np.random.default_rng(6)
    g0 = comp.channel(links, 0.0, rng).gain
    g1 = comp.channel(links, 1e-3, rng).gain  # same (cached) object
    np.testing.assert_array_equal(g0, g1)
    assert not g1.flags.writeable


# ----------------------------------------------------------------------------- top-k / reproducibility
def test_top_k_links_and_mean_gain_elsewhere():
    info, links, comp = _setup(TdlFading, n_cells=6, n_ues=40, n_rb=10, top_k_cells=2, speed_kmh=3)
    g = _gain(comp, links, info, 0.0, np.random.default_rng(7))
    assert comp.n_detailed_links() == 2 * 40
    top = np.argsort(-links.rx_rb_mw, axis=0)[:2]
    detailed = np.zeros(links.rx_rb_mw.shape, dtype=bool)
    detailed[top, np.arange(40)] = True
    assert np.all(g[~detailed] == 1.0)
    assert np.all(np.ptp(g[detailed], axis=-1) > 0)  # frequency selective


def test_link_process_independent_of_selection_and_reproducible():
    # T17 + order independence: a link's channel does not depend on which other links are detailed
    kw = dict(n_cells=6, n_ues=30, n_rb=6, speed_kmh=30)
    info, links, a = _setup(TdlFading, top_k_cells=1, **kw)
    _, _, b = _setup(TdlFading, top_k_cells=None, **kw)
    _, _, c = _setup(TdlFading, top_k_cells=1, **kw)
    for k in range(3):
        t = k * 1e-3
        ga = _gain(a, links, info, t, np.random.default_rng(8))
        gb = _gain(b, links, info, t, np.random.default_rng(8))
        gc = _gain(c, links, info, t, np.random.default_rng(8))
    np.testing.assert_array_equal(ga, gc)
    best = np.argmax(links.rx_rb_mw, axis=0)
    u = np.arange(30)
    np.testing.assert_allclose(ga[best, u], gb[best, u], rtol=1e-5)


def test_selection_follows_large_scale_updates():
    info, links, comp = _setup(TdlFading, n_cells=6, n_ues=10, n_rb=4, top_k_cells=1, speed_kmh=3)
    rng = np.random.default_rng(9)
    comp.channel(links, 0.0, rng)
    old = np.argmax(links.rx_rb_mw[:, 0])
    new = (old + 1) % 6
    links.rx_rb_mw[new, 0] = 10 * links.rx_rb_mw[:, 0].max()
    links.serving_cell[0] = new  # re-association follows the large scale
    links.version += 1
    g = _gain(comp, links, info, 1e-3, rng)
    assert np.ptp(g[new, 0]) > 0 and np.all(g[old, 0] == 1.0)


def test_serving_cell_always_detailed_and_sparse_output():
    # v1.1: the serving link is in the top-k even if it is not the strongest
    info, links, comp = _setup(TdlFading, n_cells=6, n_ues=10, n_rb=4, top_k_cells=1, speed_kmh=3)
    weakest = np.argmin(links.rx_rb_mw, axis=0)
    links.serving_cell = weakest.astype(np.int32)
    fo = comp.channel(links, 0.0, np.random.default_rng(1))
    assert fo.is_sparse and fo.gain.shape == (10, 4)
    assert set(zip(fo.cells.tolist(), fo.ues.tolist(), strict=True)) == set(
        zip(weakest.tolist(), range(10), strict=True)
    )
    dense = TdlFading({"top_k_cells": 1, "speed_kmh": 3, "output": "dense"})
    dense.reset(info)
    g = dense.channel(links, 0.0, np.random.default_rng(1)).gain
    np.testing.assert_allclose(fo.dense(6, 10, 4), g)


def test_lsp_delay_spread_is_lognormal_per_site():
    info, links, comp = _setup(
        TdlFading, n_cells=3, n_ues=4000, n_rb=4, los=False, ds_source="lsp", top_k_cells=None, scenario="uma"
    )
    comp.channel(links, 0.0, np.random.default_rng(10))
    bank = comp._banks["A"]
    ds = np.array([comp._ds_of_code(int(c)) for c in bank.ds_code])
    mu, sg = ds_lognormal_params("uma", "NLOS", info.fc_ghz)
    assert np.median(ds) == pytest.approx(10**mu, rel=0.05)
    assert np.std(np.log10(ds)) == pytest.approx(sg, abs=0.02)
    # co-sited cells (same site in the fixture layout: none bound -> one site per cell) share nothing
    assert len(np.unique(bank.ds_code)) > 20


# ----------------------------------------------------------------------------- block fading
def test_block_fading_structure_and_statistics():
    # T15
    info, links, comp = _setup(
        BlockFading, n_cells=3, n_ues=4000, n_rb=24, numerology=1, block_rbs=6, block_time_s=2e-3
    )
    rng = np.random.default_rng(11)
    g = _gain(comp, links, info, 0.0, rng)
    blocks = g.reshape(3, 4000, 4, 6)
    assert np.all(np.ptp(blocks, axis=-1) == 0)  # constant inside a block
    flat = g[:, :, ::6].reshape(-1, 4)
    assert abs(np.corrcoef(flat[:, 0], flat[:, 1])[0, 1]) < 0.02
    assert abs(g.mean() - 1.0) < 0.01
    same = _gain(comp, links, info, 1.5e-3, rng)
    np.testing.assert_array_equal(same, g)
    nxt = _gain(comp, links, info, 2.0e-3, rng)
    assert abs(np.corrcoef(nxt[:, :, 0].ravel(), g[:, :, 0].ravel())[0, 1]) < 0.02


def test_block_fading_auto_sizes_and_rice():
    info, links, comp = _setup(BlockFading, n_cells=1, n_ues=5, n_rb=50, numerology=1, speed_kmh=3.0)
    # 3 km/h @ 3.5 GHz: f_D = 9.72 Hz -> T_c = 43.5 ms; DS 100 ns -> B_c = 2 MHz -> 6 RBs of 360 kHz
    assert comp.block_time_per_ue(links, 5)[0] == pytest.approx(0.0435, rel=5e-3)
    assert comp.rbs_per_block() == 6
    info, links, comp = _setup(BlockFading, n_cells=2, n_ues=20000, n_rb=1, los=True, los_k_db=9.0)
    g = _gain(comp, links, info, 0.0, np.random.default_rng(12))
    k = 10**0.9
    assert abs(g.mean() - 1.0) < 0.02
    assert g.var() == pytest.approx((1 + 2 * k) / (1 + k) ** 2, rel=0.08)  # Rice power variance
