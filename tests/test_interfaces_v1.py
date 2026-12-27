"""Behaviour introduced by interfaces v1 (see docs/INTERFACES.md)."""

import numpy as np

from vektorran import Simulator
from vektorran.core import registry
from vektorran.core.interfaces import INTERFACE_VERSION
from vektorran.core.state import link_geometry
from vektorran.mac.base import MetricScheduler
from vektorran.testing.fixtures import make_context, make_info, make_retx

FAST = {"simulation.n_slots": 20}


def _sched(name="proportional_fair", **params):
    info = make_info(n_cells=3, n_ues=12, n_rb=8)
    s = registry.create("scheduler", name, params)
    s.reset(info)
    return info, s


def test_provenance_has_interface_version():
    sim = Simulator("minimal", overrides=FAST)
    assert INTERFACE_VERSION == "1.11"
    assert sim.provenance()["interface_version"] == INTERFACE_VERSION


def test_retransmissions_are_served_first():
    info, s = _sched()
    ctx = make_context(info, seed=3, buffer_bits=np.full(info.n_ues, 1e6))
    ctx.retx = make_retx(ctx, [0, 4], n_rb=2)
    a = s.allocate(ctx)
    assert a.is_retx[[0, 4]].all() and (a.n_rb()[[0, 4]] >= 2).all()
    assert not a.is_retx[[1, 2, 3]].any()


def test_buffer_aware_trim_releases_rbs():
    info, aware = _sched()
    _, blind = _sched(buffer_aware=False)
    buf = np.full(info.n_ues, 50.0)
    ctx = make_context(info, seed=4, buffer_bits=buf, sinr_db_range=(10.0, 20.0))
    assert aware.allocate(ctx).n_rb().max() <= 1
    assert blind.allocate(ctx).n_rb().max() > 1


def _second_slot_sinr(mode: str) -> np.ndarray:
    sim = Simulator("minimal", overrides={**FAST, "phy.csi_interference": mode})
    ctx = sim.begin_slot()
    owner = np.full((sim.info.n_cells, sim.info.n_rb), -1, dtype=np.int32)
    for c in range(sim.info.n_cells):
        ues = np.flatnonzero(ctx.serving_cell == c)
        if ues.size:
            owner[c, 0] = ues[0]  # only RB 0 carries data in slot 0
    sim.end_slot(MetricScheduler.finalize(ctx, owner))
    return np.asarray(sim.begin_slot().sinr_est_db)


def test_csi_uses_previous_slot_load_or_full_load():
    prev, full = _second_slot_sinr("previous_slot"), _second_slot_sinr("full_load")
    # RB 1 was idle everywhere in slot 0: interference-free under previous_slot
    assert np.all(prev[:, 1] >= full[:, 1] - 1e-9) and np.mean(prev[:, 1] - full[:, 1]) > 3.0
    np.testing.assert_allclose(prev[:, 0], full[:, 0])  # RB 0 loaded everywhere


def test_large_scale_update_every_n_metres(monkeypatch):
    sim = Simulator("minimal", overrides={**FAST, "simulation.ls_update_distance_m": 1.0})
    calls = []
    orig = sim.update_large_scale
    monkeypatch.setattr(sim, "update_large_scale", lambda idx: (calls.append(sim.slot), orig(idx))[1])

    def move(pos, vel, dt, rng):
        p = pos.copy()
        p[:, 0] += 0.6  # 0.6 m per slot
        return p, vel

    monkeypatch.setattr(sim.mobility, "update", move)
    for _ in range(5):
        sim.step()
    assert calls == [2, 4]  # 1.2 m at slot 2, then reset; 1.2 m again at slot 4


def test_wrap_around_picks_closest_image():
    cell = np.array([[0.0, 0.0, 25.0]])
    ue = np.array([[900.0, 0.0, 1.5]])
    offsets = np.array([[0.0, 0.0], [1000.0, 0.0], [-1000.0, 0.0]])
    d_plain = link_geometry(cell, np.zeros(1), ue)[0]
    d_wrap = link_geometry(cell, np.zeros(1), ue, offsets)[0]
    assert np.isclose(d_plain[0, 0], 900.0) and np.isclose(d_wrap[0, 0], 100.0)


def test_delivered_bits_conservation():
    sim = Simulator("minimal", overrides=FAST)
    served = sum(sim.step().ue["served_bits"] for _ in range(10))
    st = sim.traffic.stats()
    np.testing.assert_allclose(st["delivered_bits"], served)
    assert np.all(st["in_flight_bits"] >= -1e-6)
