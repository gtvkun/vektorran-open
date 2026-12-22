"""LOS-state consistency (docs/specs/pathloss_los.md §2.1, TR 38.901 §7.5 / §7.6.3.3)."""

import numpy as np
import pytest

from vektorran.channel.los.consistent import LOS_DCOR_M, los_quantile
from vektorran.channel.los.tr38901 import LosTr38901, LosUma, LosUmi, p_los_umi
from vektorran.core.interfaces import Layout
from vektorran.testing.fixtures import make_info


def _layout(n_ues, rng, side=1000.0):
    pos = np.column_stack([rng.uniform(0, side, n_ues), rng.uniform(0, side, n_ues), np.full(n_ues, 1.5)])
    return Layout(
        cell_pos_m=np.array([[0.0, 0.0, 10.0]] * 3 + [[side, side, 10.0]] * 3),
        cell_azimuth_deg=np.tile([0.0, 120.0, 240.0], 2),
        cell_site=np.repeat([0, 1], 3),
        ue_pos_m=pos,
        ue_indoor=np.zeros(n_ues, bool),
    )


def _model(cls, n_ues, rng, **kw):
    m = cls(**kw)
    lay = _layout(n_ues, rng)
    m.bind(lay)
    m.reset(make_info(n_cells=6, n_ues=n_ues))
    return m, lay


def _d2d(lay, pos=None):
    pos = lay.ue_pos_m if pos is None else pos
    return np.hypot(*(lay.cell_pos_m[:, None, :2] - pos[None, :, :2]).transpose(2, 0, 1))


@pytest.mark.parametrize("draw", ["hash", "spatial"])
def test_los_state_fixed_across_partial_refreshes(draw):
    rng = np.random.default_rng(0)
    m, lay = _model(LosUmi, 200, rng, draw=draw)
    prob = m.p_los(_d2d(lay), np.full(6, 10.0), np.full(200, 1.5), np.zeros(200, bool))
    site = lay.cell_site
    full = m.sample(prob, np.random.default_rng(1), site)  # reset: all columns
    for k in range(5):  # later refreshes of random subsets of UEs (same positions)
        idx = np.sort(np.random.default_rng(10 + k).choice(200, 37, replace=False))
        part = m.sample(prob[:, idx], np.random.default_rng(99 + k), site, ue_idx=idx, ue_pos_m=lay.ue_pos_m[idx])
        assert np.array_equal(part, full[:, idx])
    # co-sited sectors share the state
    assert np.array_equal(full[0], full[1]) and np.array_equal(full[3], full[5])


def test_rng_draw_is_not_consistent():
    rng = np.random.default_rng(0)
    m, lay = _model(LosUmi, 300, rng, draw="rng")
    prob = np.full((6, 300), 0.5)
    a = m.sample(prob, np.random.default_rng(1), lay.cell_site)
    b = m.sample(prob, np.random.default_rng(2), lay.cell_site, ue_idx=np.arange(300))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("draw", ["hash", "spatial"])
def test_los_fraction_matches_probability(draw):
    """Hash: i.i.d. per UE. Spatial: average over many independent drops (fields per site)."""
    p = float(p_los_umi(np.array(50.0)))
    fr = []
    n_drops = 1 if draw == "hash" else 40
    for s in range(n_drops):
        m, lay = _model(LosUmi, 20000 if draw == "hash" else 500, np.random.default_rng(s), draw=draw)
        n = lay.ue_pos_m.shape[0]
        fr.append(m.sample(np.full((6, n), p), np.random.default_rng(100 + s), lay.cell_site).mean())
    assert abs(np.mean(fr) - p) < (0.01 if draw == "hash" else 0.03)


def test_spatial_los_is_spatially_correlated():
    """Nearby UEs (< d_cor) agree much more often than distant ones (TR 38.901 §7.6.3.3)."""
    rng = np.random.default_rng(3)
    n = 400
    m, lay = _model(LosUmi, 2 * n, rng, draw="spatial")
    base = np.column_stack([rng.uniform(100, 900, n), rng.uniform(100, 900, n), np.full(n, 1.5)])
    near = base + np.array([5.0, 0.0, 0.0])
    pos = np.vstack([base, near])
    los = m.sample(
        np.full((6, 2 * n), 0.5), np.random.default_rng(1), lay.cell_site, ue_idx=np.arange(2 * n), ue_pos_m=pos
    )
    agree_near = np.mean(los[0, :n] == los[0, n:])
    agree_far = np.mean(los[0, :n] == los[0, np.roll(np.arange(n), 1) + n])
    assert agree_near > 0.85 and abs(agree_far - 0.5) < 0.1
    assert m.los_dcor_m() == LOS_DCOR_M["umi"] == 50.0


def test_spatial_los_moves_consistently():
    """A UE moving 1 m changes its LOS state rarely; the hash draw keeps it unless Pr_LOS crosses."""
    rng = np.random.default_rng(4)
    n = 2000
    m, lay = _model(LosUma, n, rng, draw="spatial")
    pos = lay.ue_pos_m
    p = m.p_los(_d2d(lay), np.full(6, 25.0), np.full(n, 1.5), np.zeros(n, bool))
    a = m.sample(p, np.random.default_rng(0), lay.cell_site, ue_idx=np.arange(n), ue_pos_m=pos)
    moved = pos + np.array([1.0, 0.0, 0.0])
    p2 = m.p_los(_d2d(lay, moved), np.full(6, 25.0), np.full(n, 1.5), np.zeros(n, bool))
    b = m.sample(p2, np.random.default_rng(0), lay.cell_site, ue_idx=np.arange(n), ue_pos_m=moved)
    assert np.mean(a != b) < 0.05


def test_soft_los_consistent_with_hard_state():
    rng = np.random.default_rng(5)
    m, lay = _model(LosTr38901, 300, rng, scenario="umi", draw="hash")
    prob = rng.uniform(0, 1, (6, 300))
    hard = m.sample(prob, np.random.default_rng(0), lay.cell_site)
    soft = m.soft_los(prob, np.random.default_rng(0), lay.cell_site)
    assert np.all((soft >= 0) & (soft <= 1))
    assert np.array_equal(soft >= 0.5, hard)
    assert np.all(los_quantile(np.array([0.0, 0.5, 1.0])) == np.array([-np.inf, 0.0, np.inf]))
    with pytest.raises(ValueError):
        _model(LosUmi, 10, rng, draw="rng")[0].soft_los(np.full((6, 10), 0.5), rng)


def test_partial_refresh_without_ue_idx_falls_back_with_warning():
    rng = np.random.default_rng(6)
    m, lay = _model(LosUmi, 50, rng, draw="hash")
    type(m)._warned = False
    with pytest.warns(UserWarning, match="ue_idx"):
        out = m.sample(np.full((6, 10), 0.5), np.random.default_rng(0), lay.cell_site)
    assert out.shape == (6, 10)
