"""Tests of docs/specs/mobility.md §6 (T1–T10, T12–T14) for the mobility models."""

import numpy as np
import pytest
from scipy.stats import chisquare

from vektorran.core.interfaces import Layout
from vektorran.deployment.geometry import in_hex_cluster, nearest_site_distance, rectangle_polygon
from vektorran.deployment.tr38901 import Hex38901
from vektorran.mobility.models import Linear, RandomDirection, RandomWalk, doppler_hz
from vektorran.mobility.static import Static
from vektorran.testing import assert_contracts

MODELS = [Static, Linear, RandomWalk, RandomDirection]


def _layout(pos, poly=None, wrap=None, indoor=None):
    n = pos.shape[0]
    return Layout(
        cell_pos_m=np.array([[0.0, 0.0, 10.0]]),
        cell_azimuth_deg=np.zeros(1),
        cell_site=np.zeros(1, dtype=int),
        ue_pos_m=pos,
        ue_indoor=np.zeros(n, bool) if indoor is None else indoor,
        site_pos_m=np.array([[0.0, 0.0, 10.0]]),
        area_polygon_m=poly,
        wrap_offsets_m=wrap,
    )


def _square_pos(n, rng, side=100.0):
    return np.column_stack([rng.uniform(0, side, n), rng.uniform(0, side, n), np.full(n, 1.5)])


def _run(model, pos, n_steps, dt, seed=1, layout=None):
    model.bind(layout if layout is not None else _layout(pos))
    rng = np.random.default_rng(seed)
    vel = model.init_velocity(pos, rng)
    p = pos
    for _ in range(n_steps):
        p, vel = model.update(p, vel, dt, rng)
    return p, vel


@pytest.mark.parametrize("cls", MODELS, ids=lambda c: c.name)
def test_contracts(cls):
    res = assert_contracts("mobility", cls)
    assert all(r.passed for r in res), "\n".join(str(r) for r in res if not r.passed)


def test_t1_static_virtual_velocity():
    pos = _square_pos(50, np.random.default_rng(0))
    m = Static(virtual_velocity=True)
    p, v = _run(m, pos, 1000, 1e-3)
    assert p is pos
    assert np.allclose(np.hypot(v[:, 0], v[:, 1]), 3 / 3.6) and np.all(v[:, 2] == 0)
    assert np.all(Static(virtual_velocity=False).init_velocity(pos, np.random.default_rng(0)) == 0)
    assert Static().params.virtual_velocity  # v1.1 default (TR 38.901 §7.5 step 1f)


def test_t2_t3_linear():
    pos = np.array([[0.0, 0.0, 1.5]])
    m = Linear(speed_kmh=3.0, direction_dist="fixed", direction_deg=0.0, boundary="none")
    p, _ = _run(m, pos, 1000, 1e-3)
    assert abs(p[0, 0] - 0.83333333333) < 1e-9 and abs(p[0, 1]) < 1e-12
    m = Linear(speed_kmh=30.0, direction_dist="fixed", direction_deg=90.0, boundary="none")
    p, _ = _run(m, pos, 500, 1e-3)
    assert abs(p[0, 1] - 4.1666666667) < 1e-8 and abs(p[0, 0]) < 1e-9


@pytest.mark.parametrize("cls", MODELS, ids=lambda c: c.name)
def test_t4_horizontal_only(cls):
    rng = np.random.default_rng(0)
    pos = _square_pos(200, rng)
    pos[:, 2] = rng.uniform(1.5, 22.5, 200)
    p, v = _run(cls(), pos, 300, 0.1, layout=_layout(pos, rectangle_polygon(0, 100, 0, 100)))
    assert np.all(v[:, 2] == 0) and np.array_equal(p[:, 2], pos[:, 2])


def test_t5_uniform_directions():
    pos = np.zeros((100_000, 3))
    v = Linear().init_velocity(pos, np.random.default_rng(0))
    phi = np.arctan2(v[:, 1], v[:, 0])
    assert abs(np.mean(np.exp(1j * phi))) < 0.01
    h, _ = np.histogram(phi, bins=36, range=(-np.pi, np.pi))
    assert chisquare(h).pvalue > 0.001


def test_t6_random_walk_diffusion():
    pos = np.zeros((10_000, 3))
    m = RandomWalk(speed_kmh=3.6, epoch_time_s=1.0, boundary="none")
    p, _ = _run(m, pos, 100, 1.0, layout=_layout(pos))
    msd = np.mean(np.sum(p[:, :2] ** 2, axis=1))
    assert abs(msd - 100.0) < 3.0
    assert np.all(m.n_legs == 100)


def test_t7_random_walk_exponential_epochs():
    pos = np.zeros((10_000, 3))
    m = RandomWalk(epoch_dist="exponential", epoch_time_s=1.0, boundary="none")
    _run(m, pos, 2000, 0.01)
    mean_leg = 20.0 / m.n_legs.mean()
    assert abs(mean_leg - 1.0) < 0.02


def test_t8_random_direction_uniform():
    rng = np.random.default_rng(0)
    pos = _square_pos(10_000, rng)
    m = RandomDirection(speed_kmh=7.2)
    p, _ = _run(m, pos, 1500, 1.0, layout=_layout(pos, rectangle_polygon(0, 100, 0, 100)))
    assert np.all((p[:, :2] >= 0) & (p[:, :2] <= 100))
    h, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=10, range=[[0, 100], [0, 100]])
    assert chisquare(h.ravel()).pvalue > 0.001


def test_t9_wrap_hexagonal():
    lay = Hex38901(ue_per_cell=200, min_d2d_m=0.0).place(np.random.default_rng(3))
    m = RandomWalk(speed_kmh=360.0, epoch_time_s=5.0)  # boundary auto -> wrap
    p, _ = _run(m, lay.ue_pos_m, 400, 1.0, layout=lay)
    assert np.all(in_hex_cluster(p[:, :2], 2, 500.0))
    _, site = nearest_site_distance(p[:, :2], lay.site_pos_m)
    assert np.all(np.abs(np.bincount(site, minlength=19) / p.shape[0] - 1 / 19) < 0.01)


@pytest.mark.parametrize("cls", [Linear, RandomWalk], ids=lambda c: c.name)
def test_t10_reflect(cls):
    rng = np.random.default_rng(4)
    pos = _square_pos(2000, rng)
    m = cls(speed_kmh=100.0, boundary="reflect", speed_dist="uniform", speed_min_kmh=10, speed_max_kmh=100)
    lay = _layout(pos, rectangle_polygon(0, 100, 0, 100))
    m.bind(lay)
    r = np.random.default_rng(5)
    v = m.init_velocity(pos, r)
    p = pos
    for _ in range(500):
        s0 = np.hypot(v[:, 0], v[:, 1])
        p, v = m.update(p, v, 0.1, r)
        assert np.all((p[:, :2] >= 0) & (p[:, :2] <= 100))
        if cls is Linear:
            assert np.allclose(np.hypot(v[:, 0], v[:, 1]), s0)


def test_reflect_on_hexagonal_polygon_and_redrop():
    lay = Hex38901(n_rings=1, ue_per_cell=30, min_d2d_m=0.0, wrap_around=False).place(np.random.default_rng(6))
    for rule in ("reflect", "redrop"):
        m = Linear(speed_kmh=200.0, boundary=rule)
        p, _ = _run(m, lay.ue_pos_m, 300, 1.0, layout=lay)
        assert np.mean(in_hex_cluster(p[:, :2], 1, 500.0)) > 0.999


def test_min_d2d_constraint():
    lay = Hex38901(n_rings=1, ue_per_cell=30).place(np.random.default_rng(7))
    m = RandomWalk(speed_kmh=100.0, min_d2d_m=35.0, epoch_time_s=2.0)
    p, _ = _run(m, lay.ue_pos_m, 500, 0.5, layout=lay)
    assert nearest_site_distance(p[:, :2], lay.site_pos_m, lay.wrap_offsets_m)[0].min() >= 35.0 - 1e-6


def test_per_class_speed():
    pos = np.zeros((4, 3))
    indoor = np.array([True, False, True, False])
    m = Linear(speed_dist="per_class", speed_indoor_kmh=3.0, speed_outdoor_kmh=30.0)
    m.bind(_layout(pos, indoor=indoor))
    v = m.init_velocity(pos, np.random.default_rng(0))
    assert np.allclose(np.hypot(v[:, 0], v[:, 1]), np.where(indoor, 3, 30) / 3.6)


def test_t12_moved_since_ls():
    pos = np.zeros((3, 3))
    m = Linear(speed_kmh=3.0, boundary="none")
    m.bind(_layout(pos))
    rng = np.random.default_rng(0)
    v = m.init_velocity(pos, rng)
    p = pos
    first = None
    for k in range(1, 1300):
        p, v = m.update(p, v, 1e-3, rng)
        if first is None and np.all(m.moved_since_ls >= 1.0 - 1e-9):
            first = k
    assert first == 1200
    m.mark_large_scale_updated(np.array([True, False, False]))
    assert m.moved_since_ls[0] == 0 and m.moved_since_ls[1] > 1.0


@pytest.mark.parametrize("cls", [Linear, RandomWalk, RandomDirection], ids=lambda c: c.name)
def test_t13_reproducible(cls):
    pos = _square_pos(100, np.random.default_rng(0))
    lay = _layout(pos, rectangle_polygon(0, 100, 0, 100))
    a, _ = _run(cls(speed_kmh=50), pos, 200, 0.1, seed=3, layout=lay)
    b, _ = _run(cls(speed_kmh=50), pos, 200, 0.1, seed=3, layout=lay)
    c, _ = _run(cls(speed_kmh=50), pos, 200, 0.1, seed=4, layout=lay)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_t14_doppler():
    assert abs(doppler_hz(3 / 3.6, 3.5e9) - 9.722) < 1e-3
    assert abs(doppler_hz(30 / 3.6, 3.5e9) - 97.22) < 1e-2
    assert abs(doppler_hz(120 / 3.6, 0.7e9) - 77.78) < 1e-2
