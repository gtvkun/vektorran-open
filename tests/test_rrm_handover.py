"""Tests of docs/specs/rrm.md: association (§4), L3 filter (§5), A3/TTT (§6), execution (§7),
RLF/MRO (§8) and HO statistics (§9)."""

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.core.interfaces import HoEvents, Layout, SlotReport
from vektorran.rrm.association import MaxRsrp
from vektorran.rrm.handover import A3Handover, ms_to_slots
from vektorran.rrm.l3 import L3Filter, effective_coefficient, l3_coefficient
from vektorran.rrm.metrics import HandoverMetric
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info


def _ho(n_cells=2, n_ues=1, numerology=0, **kw):
    kw.setdefault("rlf_enabled", False)
    kw.setdefault("l1_offset", "zero")
    h = A3Handover(**kw)
    h.reset(make_info(n_cells=n_cells, n_ues=n_ues, numerology=numerology))
    return h


def _drive(h, rsrp_of_slot, n_slots, sinr_of_slot=None, start_serving=None):
    """Run ``n_slots`` slots; returns the list of (slot, HoEvents)."""
    r0 = np.asarray(rsrp_of_slot(0), dtype=float)
    serving = np.argmax(r0, axis=0).astype(np.int32) if start_serving is None else np.asarray(start_serving)
    h.start(serving, r0)
    out = []
    for t in range(n_slots):
        sinr = np.full(r0.shape[1], 10.0) if sinr_of_slot is None else np.asarray(sinr_of_slot(t), dtype=float)
        ev = h.step(t, np.asarray(rsrp_of_slot(t), dtype=float), sinr)
        if len(ev.kind):
            out.append((t, ev))
    return out


def _kinds(events, kind):
    return [(t, ev.ue[i], ev.source[i], ev.target[i]) for t, ev in events for i, k in enumerate(ev.kind) if k == kind]


# ============================================================================ contracts
@pytest.mark.parametrize(("kind", "name"), [("handover", "a3"), ("association", "max_rsrp"), ("metric", "handover")])
def test_contracts(kind, name):
    res = assert_contracts(kind, name)
    assert all(r.passed for r in res), "\n".join(str(r) for r in res if not r.passed)


# ============================================================================ association (§4)
def test_a1_cre_bias():
    rsrp = np.array([[-80.0], [-82.0]])
    rng = np.random.default_rng(0)
    assert MaxRsrp().associate(rsrp, None, np.zeros(2), rng)[0] == 0
    assert MaxRsrp().associate(rsrp, None, np.array([0.0, 3.0]), rng)[0] == 1
    assert MaxRsrp(cell_bias_db=[0.0, 3.0]).associate(rsrp, None, np.zeros(2), rng)[0] == 1


def test_cre_bias_for_small_cells_from_layout():
    lay = Layout(
        cell_pos_m=np.array([[0.0, 0, 25], [100.0, 0, 10]]),
        cell_azimuth_deg=np.zeros(2),
        cell_site=np.array([0, 1]),
        ue_pos_m=np.zeros((1, 3)),
        ue_indoor=np.zeros(1, bool),
        cell_tx_power_dbm=np.array([46.0, 30.0]),
    )
    a = MaxRsrp(cre_bias_db=6.0)
    a.bind(lay)
    rsrp = np.array([[-80.0], [-85.0]])
    assert a.associate(rsrp, None, np.zeros(2), np.random.default_rng(0))[0] == 1
    assert MaxRsrp().associate(rsrp, None, np.zeros(2), np.random.default_rng(0))[0] == 0


def test_ties_are_random_and_reproducible():
    rsrp = np.full((3, 3000), -90.0)
    s = MaxRsrp().associate(rsrp, None, np.zeros(3), np.random.default_rng(1))
    counts = np.bincount(s, minlength=3) / s.size
    assert np.all(np.abs(counts - 1 / 3) < 0.03)
    assert np.array_equal(s, MaxRsrp().associate(rsrp, None, np.zeros(3), np.random.default_rng(1)))


def test_admission_cap():
    rsrp = np.vstack([np.full(10, -80.0), np.full(10, -90.0)])
    s = MaxRsrp(max_ues_per_cell=6).associate(rsrp, None, np.zeros(2), np.random.default_rng(0))
    assert np.bincount(s, minlength=2).tolist() == [6, 4]


def test_max_sinr_rule():
    rsrp = np.array([[-80.0], [-82.0]])
    sinr = np.array([[0.0], [5.0]])
    assert MaxRsrp(rule="max_sinr").associate(rsrp, sinr, np.zeros(2), np.random.default_rng(0))[0] == 1


# ============================================================================ L3 filter (§5)
def test_r1_r2_r3_filter_coefficients():
    assert l3_coefficient(4) == 0.5
    f = L3Filter(1, 1, l3_coefficient(4))
    assert f.update([0], np.array([[-90.0]]))[0, 0] == -90.0
    assert f.update([0], np.array([[-80.0]]))[0, 0] == -85.0
    f0 = L3Filter(1, 1, l3_coefficient(0))
    for m in (-90.0, -70.0, -100.0):
        assert f0.update([0], np.array([[m]]))[0, 0] == m
    assert effective_coefficient(4, 200.0, 200.0) == pytest.approx(0.5)


def test_l3_step_response_time_constant_preserved():
    """Step −90 → −80 dBm: F_n = −80 − 10(1 − a_eff)^n; 5 samples of 40 ms ≡ 1 sample of 200 ms."""
    a40 = effective_coefficient(4, 40.0, 200.0)
    f = L3Filter(1, 1, a40)
    f.update([0], np.array([[-90.0]]))
    vals = [f.update([0], np.array([[-80.0]]))[0, 0] for _ in range(20)]
    expect = -80.0 - 10.0 * (1.0 - a40) ** np.arange(1, 21)
    np.testing.assert_allclose(vals, expect, atol=1e-12)
    assert np.all(np.diff(vals) > 0) and vals[-1] < -80.0
    assert vals[4] == pytest.approx(-85.0)  # 200 ms after the step: same as one fc4 step at X = 200 ms


def test_l3_filter_delays_handover_trigger():
    """A3 on filtered values triggers later than on raw values (step of the neighbour RSRP)."""

    def rsrp(t):
        return np.array([[-90.0], [-90.0 if t < 200 else -80.0]])

    raw = _kinds(
        _drive(
            _ho(filter_k=0, ttt_ms=0, l1_period_ms=10, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0),
            rsrp,
            2000,
        ),
        "ho",
    )
    filt = _kinds(
        _drive(
            _ho(filter_k=8, ttt_ms=0, l1_period_ms=10, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0),
            rsrp,
            2000,
        ),
        "ho",
    )
    assert raw[0][0] == 200
    assert filt[0][0] > raw[0][0] + 10


# ============================================================================ A3 (§6)
def _a3_once(mn, mp=-90.0):
    h = _ho(ttt_ms=0, l1_period_ms=1, filter_k=0, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0)
    ev = _drive(h, lambda t: np.array([[mp], [mn]]), 1, start_serving=[0])
    return bool(_kinds(ev, "ho"))


def test_h1_a3_entry_condition():
    # Off = 3, Hys = 1: Mn − 1 > Mp + 3
    assert not _a3_once(-88.0)
    assert not _a3_once(-86.0)  # −87 > −87 is false
    assert _a3_once(-85.0)


def test_h2_ttt_timing():
    kw = dict(ttt_ms=160, l1_period_ms=40, filter_k=0, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0)
    good, bad = np.array([[-90.0], [-80.0]]), np.array([[-90.0], [-95.0]])
    ev = _drive(_ho(**kw), lambda t: good, 400, start_serving=[0])
    assert _kinds(ev, "ho")[0][0] == 160
    ev = _drive(_ho(**kw), lambda t: bad if 120 <= t < 160 else good, 400, start_serving=[0])
    assert _kinds(ev, "ho")[0][0] == 320


def test_h3_leave_condition_resets_timer():
    kw = dict(ttt_ms=160, l1_period_ms=40, filter_k=0, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0)
    good = np.array([[-90.0], [-80.0]])
    between = np.array([[-90.0], [-87.0]])  # neither entry (−88 > −87 no) nor leave (−86 < −87 no)
    leave = np.array([[-90.0], [-95.0]])
    ev = _drive(_ho(ttt_reset="leave", **kw), lambda t: between if t == 80 else good, 400, start_serving=[0])
    assert _kinds(ev, "ho")[0][0] == 160  # timer survives an evaluation that is neither entry nor leave
    ev = _drive(_ho(ttt_reset="leave", **kw), lambda t: leave if t == 80 else good, 400, start_serving=[0])
    assert _kinds(ev, "ho")[0][0] == 120 + 160  # restarted at the next entry (t = 120)


def test_cio_shifts_the_trigger():
    def once(cio):
        h = _ho(ttt_ms=0, l1_period_ms=1, filter_k=0, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0)
        h.start(np.array([0]), np.array([[-90.0], [-88.0]]))
        h.set_cio(np.array(cio))
        return "ho" in h.step(0, np.array([[-90.0], [-88.0]]), np.zeros(1)).kind

    assert not once([0.0, 0.0])
    assert once([0.0, 3.0])  # Mn + Ocn − Hys = −86 > −87


def test_h4_execution_timeline():
    h = _ho(
        numerology=1, ttt_ms=0, l1_period_ms=10, filter_k=0, report_delay_ms=10, prep_delay_ms=30, interruption_ms=30
    )
    bad, good = np.array([[-90.0], [-100.0]]), np.array([[-90.0], [-80.0]])
    h.start(np.array([0]), bad)
    interrupted, serving = [], []
    for t in range(300):
        ev = h.step(t, good if t >= 100 else bad, np.zeros(1))
        interrupted.append(bool(h.interrupted[0]))
        serving.append(int(h.serving[0]))
        if "ho" in ev.kind:
            i = ev.kind.index("ho")
            assert ev.t_trigger[i] == 100 and ev.t_exec[i] == 240
    interrupted = np.array(interrupted)
    assert np.flatnonzero(interrupted).tolist() == list(range(180, 240))
    assert serving[239] == 0 and serving[240] == 1


def test_no_handover_with_static_ues_in_engine():
    ov = {
        "simulation.n_slots": 300,
        "carrier.bandwidth_mhz": 5,
        "rrm.handover": {"name": "a3", "params": {"ttt_ms": 40}},
        "metrics": ["throughput", "handover"],
    }
    sim = Simulator("minimal", overrides=ov)
    s = sim.run(300).summary
    assert s["ho_count"] == 0 and s["rlf_count"] == 0 and s["pingpong_count"] == 0
    assert np.all(sim.eligible_base)


def _ho_count(speed_kmh, seed=3):
    ov = {
        "simulation.n_slots": 3000,
        "carrier.bandwidth_mhz": 5,
        "deployment.params.ue_per_cell": 8,
        "mobility": {"name": "linear", "params": {"speed_kmh": speed_kmh}},
        "rrm.handover": {"name": "a3", "params": {"ttt_ms": 40, "l1_period_ms": 10, "rlf_enabled": False}},
        "metrics": ["handover"],
    }
    sim = Simulator("minimal", seed=seed, overrides=ov)
    return sim.run(3000).summary


def test_handover_rate_grows_with_speed():
    slow, fast = _ho_count(30.0), _ho_count(120.0)
    assert fast["ho_count"] >= 10
    assert fast["ho_rate_per_ue_per_s"] > 2.0 * slow["ho_rate_per_ue_per_s"]
    assert fast["interrupted_fraction"] > 0.0


# ============================================================================ ping-pong / determinism
def test_h5_pingpong_counted():
    kw = dict(ttt_ms=0, l1_period_ms=1, filter_k=0, report_delay_ms=0, prep_delay_ms=0, interruption_ms=0)
    a_best, b_best = np.array([[-80.0], [-90.0]]), np.array([[-90.0], [-80.0]])

    def rsrp(t):
        return b_best if 1000 <= t < 1500 else a_best

    ev = _drive(_ho(**kw), rsrp, 2000, start_serving=[0])
    ho, pp = _kinds(ev, "ho"), _kinds(ev, "pingpong")
    assert [(t, s, g) for t, _, s, g in ho] == [(1000, 0, 1), (1500, 1, 0)]
    assert [(t, s, g) for t, _, s, g in pp] == [(1500, 1, 0)]
    # back after more than t_pp = 1 s: not a ping-pong
    ev = _drive(_ho(**kw), lambda t: b_best if 1000 <= t < 2100 else a_best, 2500, start_serving=[0])
    assert len(_kinds(ev, "ho")) == 2 and not _kinds(ev, "pingpong")


def test_h6_deterministic_with_measurement_error():
    rng = np.random.default_rng(0)
    base = rng.uniform(-91, -89, (4, 20))

    def run():
        h = _ho(
            n_cells=4,
            n_ues=20,
            ttt_ms=40,
            l1_period_ms=10,
            meas_error_std_db=3.0,
            l1_offset="staggered",
            a3_offset_db=0.0,
            hysteresis_db=0.0,
            filter_k=0,
        )
        ev = _drive(h, lambda t: base, 1000)
        return [(t, e.ue.tolist(), e.kind) for t, e in ev]

    a, b = run(), run()
    assert a == b and len(a) > 0


# ============================================================================ RLF (§8)
def test_rlf_triggered_by_deep_fade():
    rsrp = np.array([[-80.0], [-95.0]])
    kw = dict(rlf_enabled=True, reestablish_ms=100)

    def sinr_fade(t):
        return np.array([-20.0 if 1000 <= t < 3000 else 10.0])

    ev = _drive(_ho(**kw), lambda t: rsrp, 4000, sinr_of_slot=sinr_fade)
    rlf = _kinds(ev, "rlf")
    assert len(rlf) == 1
    t_rlf = rlf[0][0]
    # out-of-sync once the 200 ms mean drops below −8 dB (~150 ms), then T310 = 1 s
    assert 1000 + 1000 < t_rlf < 1000 + 1400
    re = _kinds(ev, "reestablish")
    assert re and re[0][0] == t_rlf + 100 and re[0][3] == 0
    assert not _kinds(ev, "too_late")  # re-established in the same cell
    # interruption covered the re-establishment
    it = [(t, ev.t_trigger[i], ev.t_exec[i]) for t, ev in ev for i, k in enumerate(ev.kind) if k == "interruption"]
    assert it[0][1:] == (t_rlf, t_rlf + 100)
    # no RLF without fade, and a short fade is recovered by N311 in-sync before T310 expires
    assert not _kinds(_drive(_ho(**kw), lambda t: rsrp, 4000), "rlf")
    short = _drive(
        _ho(**kw), lambda t: rsrp, 4000, sinr_of_slot=lambda t: np.array([-20.0 if 1000 <= t < 1400 else 10.0])
    )
    assert not _kinds(short, "rlf")


def test_too_late_and_too_early():
    kw = dict(
        rlf_enabled=True,
        ttt_ms=0,
        l1_period_ms=1,
        filter_k=0,
        report_delay_ms=0,
        prep_delay_ms=0,
        interruption_ms=0,
        reestablish_ms=10,
        t310_ms=100,
    )
    # too late: serving cell 0 fades, the UE re-establishes on cell 1 (A3 never fired: CIO blocks it)
    a_best, b_best = np.array([[-80.0], [-90.0]]), np.array([[-90.0], [-80.0]])
    h = _ho(**kw, cio_db=[0.0, -30.0])
    ev = _drive(h, lambda t: a_best if t < 100 else b_best, 1000, sinr_of_slot=lambda t: [10.0 if t < 100 else -20.0])
    assert _kinds(ev, "too_late") and _kinds(ev, "too_late")[0][3] == 1
    # too early: HO A→B at t = 320 (TTT 320 ms), the link to B fades at once, RLF (~150 + 100 ms) and
    # re-establishment in A before the A3 back to A (TTT from t = 400) can fire
    h = _ho(**{**kw, "ttt_ms": 320})
    ev = _drive(
        h,
        lambda t: b_best if t < 400 else a_best,
        1000,
        sinr_of_slot=lambda t: [-20.0 if t >= 320 else 10.0],
        start_serving=[0],
    )
    assert _kinds(ev, "ho")[0][0] == 320
    te = _kinds(ev, "too_early")
    assert te and te[0][2] == 1 and te[0][3] == 0


def test_ho_failure_when_target_is_bad():
    kw = dict(
        rlf_enabled=True,
        ttt_ms=0,
        l1_period_ms=1,
        filter_k=0,
        report_delay_ms=0,
        prep_delay_ms=0,
        interruption_ms=10,
        reestablish_ms=10,
    )
    h = _ho(**kw)
    # A3 fires towards cell 1, whose full-load SINR is < Qout (noise ≈ −123 dBm per RE)
    rsrp = np.array([[-140.0], [-135.0]])
    ev = _drive(h, lambda t: rsrp, 100, start_serving=[0])
    assert _kinds(ev, "ho_failure") and not _kinds(ev, "ho")
    assert _kinds(ev, "reestablish")


# ============================================================================ metric (§9)
def _report(slot, ev):
    return SlotReport(slot=slot, t_s=slot * 1e-3, ue={}, cell={}, allocation=None, extra={"ho_events": ev})


def test_handover_metric():
    m = HandoverMetric(n_ue_groups=2)
    m.reset(make_info(n_cells=2, n_ues=2))
    ev = HoEvents(
        np.array([0, 0, 0, 1]),
        np.array([0, 0, 0, 1]),
        np.array([1, 1, 1, 0]),
        np.array([90, 90, 70, 0]),
        np.array([100, 100, 100, 0]),
        ["ho", "pingpong", "interruption", "rlf"],
    )
    m.on_slot(_report(0, ev))
    m.on_slot(
        _report(1, HoEvents(np.array([0]), np.array([1]), np.array([0]), np.array([500]), np.array([600]), ["ho"]))
    )
    for s in range(2, 1000):
        m.on_slot(_report(s, HoEvents.empty()))
    out = m.summary()
    assert out["ho_count"] == 2 and out["pingpong_count"] == 1 and out["rlf_count"] == 1
    assert out["pingpong_ratio"] == 0.5
    assert out["ho_rate_per_ue_per_s"] == pytest.approx(2 / (2 * 1.0))
    assert out["mean_time_of_stay_s"] == pytest.approx(0.5)
    assert out["interrupted_fraction"] == pytest.approx(30 / 2000)
    assert out["ho_rate_per_ue_per_s_g0"] == pytest.approx(2.0) and out["ho_rate_per_ue_per_s_g1"] == 0.0


def test_ms_to_slots():
    assert ms_to_slots(30, 0.5e-3) == 60 and ms_to_slots(0.4, 1e-3) == 1 and ms_to_slots(0, 1e-3) == 0


def test_invalid_ie_values():
    with pytest.raises(ValueError):
        A3Handover(ttt_ms=150)
    with pytest.raises(ValueError):
        A3Handover(hysteresis_db=0.3)
    with pytest.raises(ValueError):
        A3Handover(filter_k=10)


def test_catalog_scenario_loads_and_runs():
    ov = {
        "deployment.params.ue_per_cell": 1,
        "deployment.params.n_rings": 1,
        "channel.fading": "flat",
        "results.record": False,
    }
    sim = Simulator("3gpp_uma_mobility", overrides=ov)
    assert sim.handover is not None and sim.config.mobility.name == "linear"
    speeds = np.hypot(*sim.ues.vel_mps[:, :2].T) * 3.6
    np.testing.assert_allclose(speeds[:3], [30.0, 60.0, 120.0])
    s = sim.run(20).summary
    assert "ho_rate_per_ue_per_s_g2" in s


def test_default_execution_delays_tr36839():
    """Defaults: report 10 ms, preparation 40 ms, interruption 40 ms (TR 36.839 Tab. 5.2.4.1)."""
    p = A3Handover.Params()
    assert (p.report_delay_ms, p.prep_delay_ms, p.interruption_ms) == (10.0, 40.0, 40.0)
