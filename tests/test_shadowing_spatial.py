"""Tests of the correlated-field bank and the log-normal shadowing components (shadowing.md §6)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vektorran.channel.shadowing.fields import (
    CorrelatedFieldBank,
    bilinear_variance,
    exact_exponential_field,
    hash_normal,
    hash_uniform,
)
from vektorran.channel.shadowing.lognormal import IidShadowing, SpatialShadowing
from vektorran.channel.shadowing.tables import rma_breakpoint_m, sigma_sf_db
from vektorran.core.interfaces import Layout
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info

BBOX = (0.0, 0.0, 2000.0, 2000.0)


def _pairs(rng: np.random.Generator, n: int, dist: float, lo: float = 100.0, hi: float = 1900.0):
    a = rng.uniform(lo, hi, (n, 2))
    ang = rng.uniform(0, 2 * np.pi, n)
    return a, a + dist * np.column_stack([np.cos(ang), np.sin(ang)])


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


# ----------------------------------------------------------------------------- hashing
def test_hash_rng_is_deterministic_uniform_and_order_free():
    u = hash_uniform(7, np.arange(200_000))
    assert np.all((u > 0) & (u < 1))
    assert abs(u.mean() - 0.5) < 0.005 and abs(u.var() - 1 / 12) < 0.002
    np.testing.assert_array_equal(hash_uniform(7, np.arange(10, 20)), u[10:20])
    z = hash_normal(3, np.arange(100_000), 5)
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02
    assert abs(_corr(hash_normal(3, np.arange(50_000), 1), hash_normal(3, np.arange(50_000), 2))) < 0.02


# ----------------------------------------------------------------------------- bank
def test_bilinear_normalization_value_at_cell_centre():
    # T5: w^T R w at the cell centre with step = d_cor/10 = (4 + 8ρ1 + 4ρ2)/16 = 0.91945
    # (the spec quotes 0.9190; the exact value of its own formula is 0.919450)
    v = bilinear_variance(np.array(0.5), np.array(0.5), math.exp(-0.1), math.exp(-0.1 * math.sqrt(2)))
    assert abs(float(v) - 0.91945) < 1e-4
    # at a grid node no correction is needed
    assert float(bilinear_variance(np.array(0.0), np.array(0.0), 0.9, 0.8)) == pytest.approx(1.0)


def test_field_mean_and_unit_variance_everywhere():
    # T1/T5: unit variance at random (off-grid) points thanks to the normalized interpolation
    rng = np.random.default_rng(0)
    vals = []
    for s in range(40):
        bank = CorrelatedFieldBank(BBOX, seed=s)
        vals.append(bank.normal("f", 50.0, rng.uniform(0, 2000, (2000, 2))))
    z = np.concatenate(vals)
    assert abs(z.mean()) < 0.05
    assert abs(z.var() - 1.0) < 0.05


@pytest.mark.parametrize("dist", [10.0, 50.0, 100.0])
def test_field_autocorrelation_is_exponential(dist):
    # T2: rho(d) = exp(-d/d_cor), d_cor = 50 m (resolution factor 20, see fields.py accuracy note)
    rng = np.random.default_rng(1)
    xs, ys = [], []
    for s in range(30):
        bank = CorrelatedFieldBank(BBOX, seed=100 + s, resolution_factor=20)
        a, b = _pairs(rng, 1500, dist)
        xs.append(bank.normal("sf", 50.0, a))
        ys.append(bank.normal("sf", 50.0, b))
    rho = _corr(np.concatenate(xs), np.concatenate(ys))
    assert abs(rho - math.exp(-dist / 50.0)) < 0.03, rho


def test_circulant_matches_cholesky_reference_and_sos():
    # T6: empirical correlation per distance bin, circulant vs exact Cholesky; sos at d_cor
    rng = np.random.default_rng(2)
    pts = rng.uniform(200, 800, (300, 2))
    d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    iu = np.triu_indices(len(pts), 1)
    bins = [(5, 15), (20, 40), (45, 60), (80, 120)]

    def binned(samples: np.ndarray) -> np.ndarray:
        c = np.corrcoef(samples, rowvar=False)[iu]
        return np.array([c[(d[iu] >= lo) & (d[iu] < hi)].mean() for lo, hi in bins])

    ref = binned(np.stack([exact_exponential_field(pts, 50.0, rng) for _ in range(300)]))
    circ = binned(
        np.stack([CorrelatedFieldBank((0, 0, 1000, 1000), seed=s).normal("k", 50.0, pts) for s in range(300)])
    )
    assert np.max(np.abs(circ - ref)) < 0.06, (circ, ref)
    # sos: rho(d_cor) = e^-1
    rho = []
    for s in range(20):
        bank = CorrelatedFieldBank(BBOX, seed=s, method="sos", n_sinusoids=1000)
        a, b = _pairs(rng, 2000, 50.0)
        rho.append((bank.normal("k", 50.0, a), bank.normal("k", 50.0, b)))
    x = np.concatenate([r[0] for r in rho])
    y = np.concatenate([r[1] for r in rho])
    assert abs(_corr(x, y) - math.exp(-1)) < 0.04


def test_fields_do_not_depend_on_creation_order_and_keys_are_independent():
    # T14
    xy = np.random.default_rng(3).uniform(0, 2000, (500, 2))
    b1 = CorrelatedFieldBank(BBOX, seed=9)
    za1 = b1.normal(("SF", 0, 1, 0), 50.0, xy)
    zb1 = b1.normal(("SF", 1, 1, 0), 50.0, xy)
    b2 = CorrelatedFieldBank(BBOX, seed=9)
    zb2 = b2.normal(("SF", np.int64(1), 1, 0), 50.0, xy)  # numpy ints are canonicalized
    za2 = b2.normal(("SF", 0, 1, 0), 50.0, xy)
    np.testing.assert_array_equal(za1, za2)
    np.testing.assert_array_equal(zb1, zb2)
    assert abs(_corr(za1, zb1)) < 0.2  # different keys -> independent fields
    assert not np.array_equal(za1, CorrelatedFieldBank(BBOX, seed=10).normal(("SF", 0, 1, 0), 50.0, xy))
    u = b1.uniform(("LOS", 0), 50.0, xy)
    assert np.all((u > 0) & (u < 1))


def test_grid_cap_enlarges_step_with_warning():
    bank = CorrelatedFieldBank(BBOX, seed=0, max_grid_points=10_000)
    with pytest.warns(UserWarning, match="enlarged"):
        step, nx, ny = bank.grid_shape(10.0)
    assert nx * ny <= 10_500 and step > 1.0
    auto = CorrelatedFieldBank(BBOX, seed=0, method="auto", max_grid_points=10_000)
    assert auto.field_method(10.0) == "sos" and auto.field_method(500.0) == "circulant"


# ----------------------------------------------------------------------------- component helpers
def _layout(n_sites: int, n_ues: int, rng: np.random.Generator, spread: float = 2000.0) -> Layout:
    sites = rng.uniform(0, spread, (n_sites, 2))
    cell_pos = np.column_stack([np.repeat(sites, 3, axis=0), np.full(3 * n_sites, 25.0)])
    ue = np.column_stack([rng.uniform(0, spread, (n_ues, 2)), np.full(n_ues, 1.5)])
    return Layout(
        cell_pos_m=cell_pos,
        cell_azimuth_deg=np.tile([30.0, 150.0, 270.0], n_sites),
        cell_site=np.repeat(np.arange(n_sites), 3),
        ue_pos_m=ue,
        ue_indoor=np.zeros(n_ues, dtype=bool),
    )


def _make(cls, n_sites=2, seed=0, **params):
    info = make_info(n_cells=3 * n_sites, n_ues=10)
    comp = cls(params)
    comp.bind(_layout(n_sites, 10, np.random.default_rng(seed)))
    comp.reset(info)
    return comp


def _sample(comp, pos, los_value=False, rng_seed=0, **kw):
    n_c = comp.layout.n_cells
    los = np.full((n_c, len(pos)), los_value)
    return comp.sample(np.column_stack([pos, np.full(len(pos), 1.5)]), los, np.random.default_rng(rng_seed), **kw)


# ----------------------------------------------------------------------------- components
@pytest.mark.parametrize("cls", [SpatialShadowing, IidShadowing])
def test_shadowing_components_pass_contracts(cls):
    assert assert_contracts("shadowing", cls)


@pytest.mark.parametrize(
    ("scenario", "los", "dcor", "dist"),
    [("uma", False, 50.0, 10.0), ("uma", True, 37.0, 10.0), ("umi", True, 10.0, 5.0)],
)
def test_sf_correlation_between_nearby_ues(scenario, los, dcor, dist):
    # T3
    rng = np.random.default_rng(4)
    xs, ys = [], []
    for s in range(10):
        comp = _make(SpatialShadowing, n_sites=1, scenario=scenario)
        a, b = _pairs(rng, 1000, dist)
        xs.append(_sample(comp, a, los, rng_seed=s)[0])
        ys.append(_sample(comp, b, los, rng_seed=s)[0])
    rho = _corr(np.concatenate(xs), np.concatenate(ys))
    assert abs(rho - math.exp(-dist / dcor)) < 0.03, rho


@pytest.mark.parametrize(
    ("scenario", "los", "sigma"), [("uma", False, 6.0), ("umi", False, 7.82), ("inh_office", True, 3.0)]
)
def test_sf_standard_deviation_per_scenario(scenario, los, sigma):
    # T4: points far apart (>> d_cor), many drops
    vals = []
    grid = np.stack(np.meshgrid(np.linspace(150, 1850, 12), np.linspace(150, 1850, 12)), -1).reshape(-1, 2)
    for s in range(30):
        comp = _make(SpatialShadowing, n_sites=1, scenario=scenario)
        vals.append(_sample(comp, grid, los, rng_seed=s)[0])
    sd = float(np.concatenate(vals).std())
    assert abs(sd - sigma) < 0.025 * sigma + 0.05, sd


def test_o2i_sigma_and_rma_breakpoint():
    comp = _make(SpatialShadowing, scenario="uma")
    sig = comp.sigma_db(np.array([[True, False, True]]), np.array([False, False, True]))
    np.testing.assert_allclose(sig, [[4.0, 6.0, 7.0]])
    inh = _make(SpatialShadowing, scenario="inh_office")  # O2I not applicable indoors
    np.testing.assert_allclose(inh.sigma_db(np.array([[True, False]]), np.array([True, True])), [[3.0, 8.03]])
    rma = _make(SpatialShadowing, scenario="rma")
    dbp = rma_breakpoint_m(35.0, 1.5, rma.info.fc_hz)
    sig = rma.sigma_db(
        np.array([[True, True]]), None, np.array([[dbp - 1, dbp + 1]]), np.array([35.0]), np.array([1.5, 1.5])
    )
    np.testing.assert_allclose(sig, [[4.0, 6.0]])
    assert sigma_sf_db("uma", "NLOS", optional=True) == 7.8


def test_inter_site_independence_and_correlation():
    # T7
    rng = np.random.default_rng(5)
    for rho_cfg, target, tol in ((0.0, 0.0, 0.03), (0.5, 0.5, 0.05)):
        xs, ys = [], []
        for s in range(10):
            comp = _make(SpatialShadowing, n_sites=2, inter_site_corr=rho_cfg)
            sf = _sample(comp, rng.uniform(100, 1900, (1000, 2)), rng_seed=s)
            xs.append(sf[0])
            ys.append(sf[3])
        assert abs(_corr(np.concatenate(xs), np.concatenate(ys)) - target) < tol


@pytest.mark.parametrize("cls", [SpatialShadowing, IidShadowing])
def test_co_sited_sectors_identical_and_same_point_same_value(cls):
    # T8 + determinism by position / UE index
    comp = _make(cls, n_sites=2)
    pos = np.random.default_rng(6).uniform(100, 1900, (50, 2))
    sf = _sample(comp, pos, ue_idx=np.arange(50))
    np.testing.assert_array_equal(sf[0], sf[1])
    np.testing.assert_array_equal(sf[0], sf[2])
    assert not np.array_equal(sf[0], sf[3])
    again = _sample(comp, pos[10:20], rng_seed=99, ue_idx=np.arange(10, 20))  # rng is not consumed again
    np.testing.assert_array_equal(again, sf[:, 10:20])


def test_floors_are_independent():
    # T9
    rng = np.random.default_rng(7)
    xs, ys = [], []
    for s in range(10):
        comp = _make(SpatialShadowing, n_sites=1)
        pos = rng.uniform(100, 1900, (500, 2))
        both = np.vstack([pos, pos])
        floor = np.r_[np.ones(500, int), np.full(500, 3)]
        sf = _sample(comp, both, rng_seed=s, floor=floor)
        xs.append(sf[0, :500])
        ys.append(sf[0, 500:])
    assert abs(_corr(np.concatenate(xs), np.concatenate(ys))) < 0.04


def test_temporal_consistency_of_a_moving_ue():
    # T12: increments follow 2σ²(1 − e^{−h/d_cor}) (sos: exact in the ensemble at any h)
    rng = np.random.default_rng(8)
    sigma, dcor = 6.0, 50.0
    for h, tol in ((1.0, 0.12), (10.0, 0.10)):
        incs = []
        for s in range(30):
            comp = _make(SpatialShadowing, n_sites=1, method="sos")
            a, b = _pairs(rng, 1000, h)
            incs.append(_sample(comp, b, rng_seed=s)[0] - _sample(comp, a, rng_seed=s)[0])
        expected = 2 * sigma**2 * (1 - math.exp(-h / dcor))
        assert abs(np.mean(np.concatenate(incs) ** 2) / expected - 1) < tol
    comp = _make(SpatialShadowing, n_sites=1)
    a, b = _pairs(rng, 1000, 0.1)
    d = _sample(comp, b)[0] - _sample(comp, a)[0]
    assert np.max(np.abs(d)) < 1.0  # 10 cm step never jumps


def test_iid_shadowing_statistics():
    comp = _make(IidShadowing, n_sites=2, scenario="umi")
    pos = np.random.default_rng(9).uniform(0, 2000, (20000, 2))
    sf = _sample(comp, pos, ue_idx=np.arange(20000))
    assert abs(sf[0].std() - 7.82) < 0.15
    assert abs(_corr(sf[0], sf[3])) < 0.03
