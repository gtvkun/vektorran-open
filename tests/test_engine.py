import numpy as np
import pytest

from vektorran import Simulator, load_scenario
from vektorran.core.events import EventQueue
from vektorran.core.interfaces import Allocation, FadingOutput

FAST = {"simulation.n_slots": 30}


def _sim(**kw):
    return Simulator("minimal", overrides={**FAST, **kw})


def test_dimensions():
    sim = _sim()
    assert sim.info.n_cells == 21 and sim.info.n_ues == 105 and sim.info.n_rb == 52
    assert sim.links.rx_rb_mw.shape == (21, 105)
    assert np.all((sim.ues.serving_cell >= 0) & (sim.ues.serving_cell < 21))


def test_step_report_contents():
    sim = _sim()
    r = sim.step()
    assert r.slot == 0 and sim.slot == 1
    for k in (
        "serving_cell",
        "n_rb",
        "scheduled",
        "mcs",
        "tbs_bits",
        "ack",
        "bler",
        "served_bits",
        "buffer_bits",
        "sinr_eff_db",
        "wideband_sinr_db",
    ):
        assert r.ue[k].shape == (105,), k
    assert r.cell["rb_used"].shape == (21,)
    assert np.all(r.cell["rb_used"] == 52)  # full buffer: every RB used
    assert np.isnan(r.ue["sinr_eff_db"][~r.ue["scheduled"]]).all()
    assert r.ue["served_bits"].sum() == pytest.approx(r.cell["served_bits"].sum())
    assert r["n_rb"] is r.ue["n_rb"]


def test_run_reproducible_and_seed_dependent():
    a = _sim().run(30).summary
    b = _sim().run(30).summary
    assert a == b
    c = Simulator("minimal", seed=99, overrides=FAST).run(30).summary
    assert c != a


def test_reset_restarts_identically():
    sim = _sim()
    first = [sim.step().ue["served_bits"].copy() for _ in range(10)]
    sim.reset()
    again = [sim.step().ue["served_bits"].copy() for _ in range(10)]
    assert all(np.array_equal(x, y) for x, y in zip(first, again, strict=True))
    assert sim.slot == 10


def test_common_random_numbers_across_schedulers():
    a = _sim(**{"mac.scheduler": "round_robin"})
    b = _sim(**{"mac.scheduler": "proportional_fair"})
    assert np.array_equal(a.ues.pos_m, b.ues.pos_m)
    assert np.array_equal(a.links.rx_rb_mw, b.links.rx_rb_mw)


def test_begin_end_slot_with_external_allocation():
    sim = _sim()
    ctx = sim.begin_slot()
    with pytest.raises(RuntimeError):
        sim.begin_slot()
    alloc = Allocation.empty(sim.info.n_cells, sim.info.n_ues, sim.info.n_rb)
    # give every RB of each cell to its first UE, via the scheduler helper
    from vektorran.mac.base import MetricScheduler

    first = np.full(sim.info.n_cells, -1)
    for u in range(sim.info.n_ues - 1, -1, -1):
        first[ctx.serving_cell[u]] = u
    owner = np.repeat(first[:, None], sim.info.n_rb, axis=1).astype(np.int32)
    alloc = MetricScheduler.finalize(ctx, owner)
    rep = sim.end_slot(alloc)
    assert set(np.flatnonzero(rep.ue["scheduled"])) == set(first[first >= 0])
    with pytest.raises(RuntimeError):
        sim.end_slot(alloc)


def test_invalid_allocation_rejected():
    sim = _sim()
    ctx = sim.begin_slot()
    alloc = Allocation.empty(sim.info.n_cells, sim.info.n_ues, sim.info.n_rb)
    wrong_ue = int(np.flatnonzero(ctx.serving_cell != 0)[0])
    alloc.rb_owner[0, 0] = wrong_ue
    with pytest.raises(ValueError, match="does not serve"):
        sim.end_slot(alloc)
    bad = Allocation.empty(sim.info.n_cells, sim.info.n_ues, sim.info.n_rb + 1)
    with pytest.raises(ValueError, match="shape"):
        sim.end_slot(bad)


def test_observers_and_events():
    sim = _sim()
    seen, fired = [], []

    class Obs:
        def __init__(self):
            self.resets = 0

        def on_reset(self, s):
            self.resets += 1

        def on_slot(self, r):
            seen.append(r.slot)

    obs = Obs()
    sim.add_observer(obs)
    sim.add_observer(lambda r: seen.append(-r.slot))
    sim.events.schedule(2, lambda s, p: fired.append((s.slot, p)), payload="x")
    sim.run(3)
    assert seen == [0, 0, 1, -1, 2, -2]
    assert fired == [(2, "x")]
    sim.reset()
    assert obs.resets == 1


def test_event_queue_order():
    q = EventQueue()
    q.schedule(3, print, tag="c")
    q.schedule(1, print, priority=1, tag="b")
    q.schedule(1, print, priority=0, tag="a")
    assert [e.tag for e in q.pop_due(2)] == ["a", "b"]
    assert q.peek_slot() == 3 and len(q) == 1


def test_noise_and_power_sanity():
    sim = _sim()
    # free space at >= 35 m and 46 dBm: received power per RB well above noise
    assert sim.noise_rb_mw > 0
    assert np.median(sim.wideband_sinr_db) > -10


def test_fading_full_path_matches_flat_path(monkeypatch):
    """A fading model returning explicit [C,U,B] ones must give the same result as flat."""
    sim_a = _sim()
    ra = [sim_a.step().ue["served_bits"].copy() for _ in range(3)]
    sim_b = _sim()
    shape = (sim_b.info.n_cells, sim_b.info.n_ues, sim_b.info.n_rb)
    monkeypatch.setattr(sim_b.fading, "channel", lambda *a, **k: FadingOutput(gain=np.ones(shape)))
    rb = [sim_b.step().ue["served_bits"].copy() for _ in range(3)]
    assert all(np.allclose(x, y) for x, y in zip(ra, rb, strict=True))


def test_config_object_accepted():
    cfg = load_scenario("minimal")
    sim = Simulator(cfg)
    assert sim.config is cfg


def test_context_buffer_is_a_snapshot():
    """``ctx.buffer_bits`` is the start-of-slot buffer, not the traffic model's live array.

    PT-BR: ``ctx.buffer_bits`` é o buffer do início do slot, não o array vivo do modelo de tráfego.
    """
    sim = _sim(**{"traffic.name": "ftp3"})
    for _ in range(5):
        sim.step()
    ctx = sim.begin_slot()
    before = ctx.buffer_bits.copy()
    live = np.asarray(sim.traffic.buffer_bits())
    assert not np.shares_memory(ctx.buffer_bits, live)
    rep = sim.end_slot(sim.scheduler.allocate(ctx))
    np.testing.assert_array_equal(ctx.buffer_bits, before)
    assert not np.shares_memory(rep.ue["buffer_bits"], np.asarray(sim.traffic.buffer_bits()))
