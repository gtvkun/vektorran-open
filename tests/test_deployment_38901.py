"""Tests of docs/specs/deployment.md §6 (T1–T15) for the TR 38.901 layouts."""

import numpy as np
import pytest
from scipy.stats import chisquare

from vektorran.core.state import link_geometry
from vektorran.deployment.explicit import Explicit
from vektorran.deployment.geometry import (
    effective_cell_positions,
    fold_by_nearest_site,
    hex_site_positions,
    hex_wrap_offsets,
    in_hex_cluster,
    n_hex_sites,
    points_in_polygon,
)
from vektorran.deployment.ppp import Ppp
from vektorran.deployment.tr38901 import (
    Hex38901,
    Imt2020DenseUrban,
    Imt2020Rural,
    InhOffice,
    Rma,
    Uma,
    Umi,
)
from vektorran.testing import assert_contracts

ALL = [Hex38901, Uma, Umi, Rma, Imt2020DenseUrban, Imt2020Rural, InhOffice, Ppp, Explicit]
D = 500.0


@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.name)
def test_contracts(cls):
    res = assert_contracts("deployment", cls)
    assert all(r.passed for r in res), "\n".join(str(r) for r in res if not r.passed)


def test_t1_hex_counts_and_azimuths():
    lay = Hex38901().place(np.random.default_rng(0))
    assert lay.site_pos_m.shape[0] == 19 and lay.n_cells == 57 and n_hex_sites(1) == 7
    assert np.allclose(lay.site_pos_m[0, :2], 0.0)
    assert np.allclose(lay.cell_azimuth_deg[:3], [30, 150, 270])
    assert np.array_equal(lay.cell_site, np.repeat(np.arange(19), 3))
    assert np.allclose(lay.cell_pos_m[:, 2], 25.0)


def test_t2_t3_site_distances_and_order():
    s = hex_site_positions(2, D)
    d = np.hypot(*(s[:, None] - s[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert abs(d.min() - D) < 1e-9
    assert np.sum(np.abs(d[0] - D) < 1e-9) == 6
    r = np.hypot(s[:, 0], s[:, 1])
    assert abs(r.max() - 2 * D) < 1e-9
    assert np.any(np.abs(r - np.sqrt(3) * D) < 1e-6)
    # canonical order: ring 1 counter-clockwise from 0°
    ang = np.degrees(np.arctan2(s[1:7, 1], s[1:7, 0])) % 360
    assert np.allclose(ang, [0, 60, 120, 180, 240, 300])
    assert np.allclose(r[1:7], D) and np.all(r[7:] > D + 1)


def test_t4_wrap_offsets():
    w = hex_wrap_offsets(2, D)
    assert w.shape == (7, 2) and np.allclose(w[0], 0)
    assert np.allclose(np.hypot(w[1:, 0], w[1:, 1]), np.sqrt(19) * D)
    assert abs(np.sqrt(19) * D - 2179.45) < 0.01
    assert abs(np.degrees(np.arctan2(w[1, 1], w[1, 0])) - 23.413) < 1e-3
    assert np.allclose(w.sum(axis=0), 0.0, atol=1e-9)
    w7 = hex_wrap_offsets(1, D)
    assert np.allclose(w7[1], [2.5 * D, np.sqrt(3) / 2 * D]) and np.allclose(np.hypot(*w7[1]), np.sqrt(7) * D)


def test_t5_tiling():
    rng = np.random.default_rng(1)
    r = 3 * D * np.sqrt(rng.random(10_000))
    a = rng.uniform(0, 2 * np.pi, 10_000)
    pts = np.column_stack([r * np.cos(a), r * np.sin(a)])
    sites, w = hex_site_positions(2, D), hex_wrap_offsets(2, D)
    # nearest site image (eq. D-4) brings every point into the 19-hexagon union
    folded = fold_by_nearest_site(pts, sites, w)
    assert np.all(in_hex_cluster(folded, 2, D))
    assert np.all(in_hex_cluster(pts[in_hex_cluster(pts, 2, D)], 2, D))
    diff = pts - folded  # always one of the offsets
    assert np.all(np.min(np.hypot(*(diff[:, None] - w[None]).transpose(2, 0, 1)), axis=1) < 1e-6)


def test_t6_wrap_invariance():
    lay = Hex38901(ue_per_cell=1).place(np.random.default_rng(2))
    w = lay.wrap_offsets_m
    ue = lay.ue_pos_m
    d0 = link_geometry(lay.cell_pos_m, lay.cell_azimuth_deg, ue, w)[0]
    for k in range(1, 7):  # a UE moved by a wrap offset (and folded back) sees the same distances
        shifted = ue.copy()
        shifted[:, :2] = fold_by_nearest_site(ue[:, :2] + w[k], lay.site_pos_m, w)
        assert np.allclose(shifted, ue, atol=1e-6)
        d1 = link_geometry(lay.cell_pos_m, lay.cell_azimuth_deg, shifted, w)[0]
        assert np.allclose(d0, d1, atol=1e-6)
    # with a second shell of images the minimum distances do not change (7 images suffice)
    w2 = (w[:, None, :] + w[None, :, :]).reshape(-1, 2)
    d2 = link_geometry(lay.cell_pos_m, lay.cell_azimuth_deg, ue, w2)[0]
    assert np.allclose(d0, d2, atol=1e-9)
    pos, k = effective_cell_positions(lay.cell_pos_m, ue, w)
    assert pos.shape == (57, 57, 3) and k.shape == (57, 57)
    assert np.allclose(np.hypot(*(ue[None, :, :2] - pos[..., :2]).transpose(2, 0, 1)), d0)


def test_t7_sector_area():
    rng = np.random.default_rng(3)
    big_r = D / np.sqrt(3)
    pts = rng.uniform(-big_r, big_r, (2_000_000, 2))
    pts = pts[in_hex_cluster(pts, 0, D)][:1_000_000]
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    for az in (30, 150, 270):
        frac = np.mean(np.abs((ang - az + 180) % 360 - 180) <= 60)
        assert abs(frac - 1 / 3) < 0.002


@pytest.mark.parametrize(("cls", "dmin"), [(Uma, 35.0), (Umi, 10.0)])
def test_t8_min_d2d(cls, dmin):
    lay = cls(ue_per_cell=50).place(np.random.default_rng(4))
    own = np.hypot(*(lay.ue_pos_m[:, :2] - lay.cell_pos_m[lay.ue_cell_hint, :2]).T)
    assert own.min() >= dmin
    lay2 = cls(ue_per_cell=50, ue_drop="uniform_area").place(np.random.default_rng(4))
    d = link_geometry(lay2.cell_pos_m, lay2.cell_azimuth_deg, lay2.ue_pos_m, lay2.wrap_offsets_m)[0]
    assert d.min() >= dmin


@pytest.fixture(scope="module")
def big_uma():
    return Uma(ue_per_cell=500).place(np.random.default_rng(5))


def test_t9_indoor_ratio(big_uma):
    assert big_uma.n_ues == 28_500
    assert abs(big_uma.ue_indoor.mean() - 0.80) < 0.008
    assert not np.any(big_uma.ue_in_car)


def test_t10_heights(big_uma):
    h = big_uma.ue_pos_m[:, 2]
    assert set(np.round(h, 9)) <= set(1.5 + 3.0 * np.arange(8))
    assert np.all(h[~big_uma.ue_indoor] == 1.5)
    hi = h[big_uma.ue_indoor]
    assert abs(np.mean(hi == 1.5) - 0.17690) < 0.01
    assert abs(np.mean(hi == 22.5) - 0.025) < 0.005
    assert abs(hi.mean() - 9.0) < 0.15
    assert np.array_equal(big_uma.ue_floor[big_uma.ue_indoor], ((hi - 1.5) / 3 + 1).astype(int))


def test_t11_d2d_in(big_uma):
    d = big_uma.ue_d2d_in_m[big_uma.ue_indoor]
    assert abs(d.mean() - 25 / 3) < 0.15
    assert abs(np.mean(d <= 12.5) - 0.75) < 0.01
    assert np.all(big_uma.ue_d2d_in_m[~big_uma.ue_indoor] == 0)
    assert abs(big_uma.ue_o2i_high_loss[big_uma.ue_indoor].mean() - 0.5) < 0.02
    assert not np.any(big_uma.ue_o2i_high_loss[~big_uma.ue_indoor])


def test_tr36873_d2d_in_single_uniform():
    lay = Uma(ue_per_cell=200, o2i_model="tr36873").place(np.random.default_rng(6))
    d = lay.ue_d2d_in_m[lay.ue_indoor]
    assert abs(d.mean() - 12.5) < 0.2 and d.max() <= 25


def test_rma_preset():
    lay = Rma(ue_per_cell=200).place(np.random.default_rng(7))
    assert np.allclose(np.hypot(*lay.site_pos_m[1, :2]), 1732.0)
    assert np.allclose(lay.cell_pos_m[:, 2], 35.0) and np.allclose(lay.ue_pos_m[:, 2], 1.5)
    assert abs(lay.ue_indoor.mean() - 0.5) < 0.02 and abs(lay.ue_in_car.mean() - 0.5) < 0.02
    assert not np.any(lay.ue_indoor & lay.ue_in_car)
    assert not np.any(lay.ue_o2i_high_loss) and lay.ue_d2d_in_m.max() <= 10.0


def test_dense_urban_in_car():
    lay = Imt2020DenseUrban(ue_per_cell=200).place(np.random.default_rng(8))
    assert abs(lay.ue_in_car.mean() - 0.2) < 0.015 and abs(lay.ue_indoor.mean() - 0.8) < 0.015
    # M.2412-0 Tab. 5b: 20 % high-loss / 80 % low-loss O2I among indoor UEs
    assert abs(lay.ue_o2i_high_loss[lay.ue_indoor].mean() - 0.2) < 0.02
    assert not np.any(lay.ue_o2i_high_loss[~lay.ue_indoor])


def test_t12_inh():
    lay = InhOffice().place(np.random.default_rng(9))
    xs, ys = np.meshgrid([-50, -30, -10, 10, 30, 50], [-10, 10])
    assert np.allclose(lay.site_pos_m[:, :2], np.column_stack([xs.ravel(), ys.ravel()]))
    assert lay.n_cells == 36 and lay.n_ues == 360
    assert np.allclose(lay.cell_pos_m[:, 2], 3.0)
    u = lay.ue_pos_m
    assert np.all((np.abs(u[:, 0]) <= 60) & (np.abs(u[:, 1]) <= 25)) and np.allclose(u[:, 2], 1.0)
    assert not lay.ue_indoor.any() and len(lay.wrap_offsets_m) == 1
    lay1 = InhOffice(ue_drop="per_cell", ue_per_cell=20).place(np.random.default_rng(9))
    rel = lay1.ue_pos_m[:, :2] - lay1.cell_pos_m[lay1.ue_cell_hint, :2]
    ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    assert np.all(np.abs((ang - lay1.cell_azimuth_deg[lay1.ue_cell_hint] + 180) % 360 - 180) <= 60 + 1e-9)
    assert np.all(np.abs(rel[:, 0]) <= 10 + 1e-9)


def test_t13_ppp():
    m = Ppp(site_density_per_km2=5.0, ue_per_cell=0)
    lam_a = 5.0 * 4.0
    s = np.array([m.place(np.random.default_rng(k)).site_pos_m.shape[0] for k in range(2000)])
    assert abs(s.mean() - lam_a) < 3 * np.sqrt(lam_a / 2000)
    assert abs(s.var() / s.mean() - 1.0) < 0.1
    lay = Ppp(wrap_around=True).place(np.random.default_rng(1))
    assert lay.wrap_offsets_m.shape == (9, 2) and np.allclose(lay.wrap_offsets_m[0], 0)
    assert np.all(np.abs(lay.ue_pos_m[:, :2]) <= 1000)
    assert np.array_equal(lay.cell_site, np.repeat(np.arange(lay.site_pos_m.shape[0]), 3))


@pytest.mark.parametrize("cls", [Hex38901, InhOffice, Ppp], ids=lambda c: c.name)
def test_t14_reproducible(cls):
    a, b, c = (cls().place(np.random.default_rng(s)) for s in (11, 11, 12))
    for f in ("ue_pos_m", "ue_indoor", "ue_in_car", "ue_d2d_in_m", "ue_o2i_high_loss", "cell_pos_m"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert not np.array_equal(a.ue_pos_m, c.ue_pos_m)


def test_t15_uniform_in_rhombus():
    lay = Hex38901(n_rings=0, ue_per_cell=5000, min_d2d_m=0.0).place(np.random.default_rng(13))
    big_r = D / np.sqrt(3)
    for c in range(3):
        az = lay.cell_azimuth_deg[c]
        p1 = big_r * np.array([np.cos(np.radians(az - 60)), np.sin(np.radians(az - 60))])
        p3 = big_r * np.array([np.cos(np.radians(az + 60)), np.sin(np.radians(az + 60))])
        xy = lay.ue_pos_m[lay.ue_cell_hint == c, :2]
        uv = np.linalg.solve(np.column_stack([p1, p3]), xy.T).T
        assert np.all((uv >= -1e-9) & (uv <= 1 + 1e-9))
        h, _, _ = np.histogram2d(uv[:, 0], uv[:, 1], bins=10, range=[[0, 1], [0, 1]])
        assert chisquare(h.ravel()).pvalue > 0.001


def test_uniform_area_and_polygon():
    lay = Hex38901(ue_drop="uniform_area", ue_per_cell=100, min_d2d_m=0.0).place(np.random.default_rng(14))
    assert lay.ue_cell_hint is None and lay.n_ues == 5700
    assert np.all(in_hex_cluster(lay.ue_pos_m[:, :2], 2, D))
    near = np.argmin(np.hypot(*(lay.ue_pos_m[:, None, :2] - lay.site_pos_m[None, :, :2]).transpose(2, 0, 1)), axis=1)
    assert np.all(np.abs(np.bincount(near, minlength=19) / lay.n_ues - 1 / 19) < 0.01)
    poly = lay.area_polygon_m
    assert poly.shape == (30, 2)
    pts = np.random.default_rng(0).uniform(-1300, 1300, (20000, 2))
    inside = in_hex_cluster(pts, 2, D)
    border = np.abs(np.hypot(pts[:, 0], pts[:, 1])) > 0  # all points
    agree = points_in_polygon(pts, poly) == inside
    assert agree[border].mean() > 0.999


def test_explicit_and_downtilt():
    lay = Explicit().place(np.random.default_rng(0))
    assert np.array_equal(lay.cell_site, [0, 0, 0]) and lay.site_pos_m.shape == (1, 3)
    lay = Hex38901(n_rings=1, mech_downtilt_deg=6.0, ue_per_cell=1).place(np.random.default_rng(0))
    assert np.allclose(lay.cell_orientation_deg()[:, 1], 6.0)
    with pytest.raises(ValueError):
        Hex38901(indoor_ratio=0.8, in_car_ratio=0.3)
