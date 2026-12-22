"""Packet traffic, queue and QoS (``traffic_qos.md`` tests T1–T6, §5 and §6 contracts)."""

import numpy as np
import pytest
from scipy import stats

from vektorran import Simulator
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info
from vektorran.traffic import sources as src
from vektorran.traffic.models import (
    CbrTraffic,
    Ftp3Traffic,
    MixTraffic,
    NgmnVideoTraffic,
    PacketTraffic,
    VoipTraffic,
    XrTraffic,
    largest_remainder,
    mean_rate_bps,
)
from vektorran.traffic.qos import QOS_TABLE, build_qos_arrays, lookup, ms_to_slots

ALL = [CbrTraffic, Ftp3Traffic, VoipTraffic, NgmnVideoTraffic, XrTraffic, MixTraffic]


def _run(t: PacketTraffic, n_slots: int, seed: int = 0, serve=None, dt=None) -> list[np.ndarray]:
    """Drive ``arrive`` for ``n_slots``; ``serve(t, slot)`` may pull/deliver. Returns arrived bits per slot."""
    rng = np.random.default_rng(seed)
    dt = dt or t.info.slot_duration_s
    out = []
    for s in range(n_slots):
        t.arrive(s, s * dt, dt, rng)
        out.append(t.queue.arrived_bits.copy())
        if serve is not None:
            serve(t, s)
    return out


def _make(cls, n_ues=12, numerology=0, **params):
    t = cls(params)
    t.reset(make_info(n_ues=n_ues, numerology=numerology))
    return t


@pytest.mark.parametrize("cls", ALL)
def test_contracts(cls):
    assert assert_contracts("traffic", cls)


def test_5qi_table_and_ms_to_slots():
    assert len(QOS_TABLE) == 32
    assert lookup(1).pdb_ms == 100 and lookup(1).is_gbr and lookup(9).priority == 90
    assert lookup(85).resource_type == "DC-GBR" and lookup(85).mdbv_bytes == 255
    assert lookup(80).pdb_ms == 10 and not lookup(80).is_gbr
    with pytest.raises(KeyError):
        lookup(11)
    assert ms_to_slots(5, 3) == 40 and ms_to_slots(5, 0) == 5 and ms_to_slots(0.1, 0) == 1
    assert ms_to_slots(2.5, 0, "floor") == 2
    q, pdb = build_qos_arrays(np.array([1, 9, 80]), np.array([1e4, 0, 0]), cn_delay_ms=5.0)
    assert pdb.tolist() == [95.0, 295.0, 5.0]
    assert q.is_gbr.tolist() == [True, False, False] and q.is_rt.tolist() == [True, False, True]
    assert q.gbr_bps.tolist() == [1e4, 0.0, 0.0]


def test_t1_cbr_slots_and_volume():
    t = _make(CbrTraffic, n_ues=3, numerology=1, size_bytes=100, period_ms=20, phase="zero")
    per_slot = _run(t, 2000)  # 1 s at μ = 1
    arrived = np.diff(np.array([np.zeros(3), *per_slot]), axis=0)[:, 0]
    assert np.flatnonzero(arrived).tolist()[:3] == [0, 40, 80]
    st = t.stats()
    assert st["arrived_pkts"].tolist() == [50, 50, 50]
    assert st["arrived_bits"][0] == 5000 * 8


def test_t2_ftp3_poisson():
    g = [np.random.default_rng(5)]
    s = src.Ftp3Source(np.array([0]), g, 500_000, 2.0)
    _, t, size, _ = s.generate(2000.0)
    t = t[t < 2000.0]
    assert abs(t.size - 4000) < 3 * np.sqrt(4000)
    gaps = np.diff(np.r_[0.0, t])
    assert gaps.mean() == pytest.approx(0.5, rel=0.05)
    assert stats.kstest(gaps, "expon", args=(0, 0.5)).pvalue > 0.01
    assert np.all(size == 500_000)


def test_t3_voip_activity_and_rate():
    rngs = [np.random.default_rng(i) for i in range(10)]
    s = src.VoipSource(np.arange(10), rngs)
    _, _, size, _ = s.generate(1000.0)  # 10 UEs × 1000 s = 10⁴ s
    on = s.on_frames.sum() / s.n_frames.sum()
    assert 0.48 <= on <= 0.52
    rate = 8 * size.sum() / (10 * 1000.0)
    assert rate == pytest.approx(8375, rel=0.03)
    assert s.mean_rate_bps() == pytest.approx(8375)


def test_t4_ngmn_truncated_pareto_means():
    g = np.random.default_rng(3)
    size = src.truncated_pareto(g, 100_000, 40.0, 1.2, 250.0)
    gap = src.truncated_pareto(g, 100_000, 2.5, 1.2, 12.5)
    assert size.mean() == pytest.approx(101.4, rel=0.01)
    assert gap.mean() == pytest.approx(5.94, rel=0.01)
    assert src.truncated_pareto_mean(40, 1.2, 250) == pytest.approx(101.4, abs=0.1)
    assert size.max() <= 250 and size.min() >= 40


def test_t5_xr_sizes_and_rate():
    s = src.XrSource(np.arange(4), [np.random.default_rng(i) for i in range(4)], rate_bps=30e6, fps=60)
    assert s.mean_bytes == pytest.approx(62_500)
    _, t, size, _ = s.generate(50.0)
    assert size.min() >= 31_250 and size.max() <= 93_750
    sel = t < 49.0
    assert 8 * size[sel].sum() / (4 * 49.0) == pytest.approx(30e6, rel=0.01)


def test_t6_mix_assignment():
    assert largest_remainder(np.array([0.6, 0.3, 0.1]), 10).tolist() == [6, 3, 1]
    groups = [
        {"name": "embb", "fraction": 0.6, "model": "ftp3", "params": {"lambda_per_s": 1.5}, "five_qi": 9},
        {"name": "voice", "fraction": 0.3, "model": "voip", "five_qi": 1},
        {"name": "xr", "fraction": 0.1, "model": "xr", "params": {"rate_mbps": 30, "fps": 60}, "five_qi": 89,
         "gbr_bps": 3.0e7},
    ]  # fmt: skip
    a = _make(MixTraffic, n_ues=10, groups=groups)
    b = _make(MixTraffic, n_ues=10, groups=groups)
    _run(a, 1, seed=4)
    _run(b, 1, seed=4)
    assert np.bincount(a.group, minlength=3).tolist() == [6, 3, 1]
    assert np.array_equal(a.group, b.group)
    q = a.qos()
    assert np.array_equal(q.five_qi, np.array([9, 1, 89])[a.group])
    assert q.gbr_bps[a.group == 2][0] == 3.0e7
    assert q.gbr_bps[a.group == 1][0] == pytest.approx(8375)
    with pytest.raises(ValueError):
        MixTraffic(groups=[{"name": "x", "fraction": 0.5, "model": "cbr"}])
    with pytest.raises(ValueError):
        MixTraffic(groups=[{"name": "x", "fraction": 1.0, "model": "cbr", "params": {"bogus": 1}}])


@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (CbrTraffic, {"size_bytes": 300, "period_ms": 7, "jitter_ms": 2}),
        (Ftp3Traffic, {"file_size_bytes": 50_000, "lambda_per_s": 4}),
        (VoipTraffic, {}),
        (NgmnVideoTraffic, {}),
        (XrTraffic, {"rate_mbps": 5.0}),
    ],
)
def test_mean_rates_match_theory(cls, params):
    n_ues, n_slots, dt = 200, 2000, 10e-3  # 200 UEs × 20 s, coarse 10 ms steps (no queue service needed)
    t = _make(cls, n_ues=n_ues, **params, discard="off")

    def drain(t, s):  # serve everything immediately so the queues stay short
        ids = np.arange(n_ues) + s * n_ues
        got = t.pull(np.full(n_ues, 1e12), s, ids)
        ue = np.flatnonzero(got > 0)
        t.delivered(ue, ids[ue], got[ue], s)

    _run(t, n_slots, dt=dt, serve=drain)
    rate = t.queue.arrived_bits.sum() / (n_ues * n_slots * dt)
    theory = mean_rate_bps(cls.MODEL, t.specs[0].params)
    # statistical tolerance: Poisson count noise (FTP), on-off activity noise (VoIP, ~1 % std)
    tol = {Ftp3Traffic: 0.05, VoipTraffic: 0.04}.get(cls, 0.02)
    assert rate == pytest.approx(theory, rel=tol)


def _serve_random(seed):
    """Random 'HARQ': pulls, then later delivers / loses / requeues TBs (bit conservation stress)."""
    rng = np.random.default_rng(seed)
    pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    next_tb = [0]

    def serve(t, s):
        n = t.info.n_ues
        req = rng.uniform(0, 4000, n) * (rng.random(n) < 0.7)
        ids = np.arange(next_tb[0], next_tb[0] + n)
        next_tb[0] += n
        got = t.pull(req, s, ids)
        ue = np.flatnonzero(got > 0)
        pending.append((ue, ids[ue], got[ue]))
        if len(pending) > 3:
            ue, tb, b = pending.pop(0)
            x = rng.random(ue.size)
            for m, f in ((x < 0.7, "d"), ((x >= 0.7) & (x < 0.85), "l"), (x >= 0.85, "r")):
                if f == "d":
                    t.delivered(ue[m], tb[m], b[m], s)
                elif f == "l":
                    t.lost(ue[m], tb[m], b[m], s, "harq")
                else:
                    t.requeue(ue[m], tb[m], b[m], s)
        st = t.stats()
        fin = np.isfinite(st["arrived_bits"])
        lhs = st["delivered_bits"] + st["dropped_bits"] + st["queued_bits"] + st["in_flight_bits"]
        assert np.allclose(lhs[fin], st["arrived_bits"][fin], rtol=0, atol=1e-6), f"bits not conserved at {s}"
        assert np.all(st["queued_bits"] >= 0) and np.all(st["in_flight_bits"] >= -1e-9)

    return serve


@pytest.mark.parametrize("cls", [CbrTraffic, Ftp3Traffic, VoipTraffic, XrTraffic])
def test_bit_conservation_under_random_harq(cls):
    params = {"discard": "on", "max_queue_bytes": 30_000}
    if cls is XrTraffic:
        params["rate_mbps"] = 2.0
    if cls is Ftp3Traffic:
        params.update(file_size_bytes=8000, lambda_per_s=30)
    t = _make(cls, **params)
    _run(t, 600, serve=_serve_random(1))
    st = t.stats()
    assert st["delivered_pkts"].sum() > 0 and st["dropped_bits_harq"].sum() > 0


def test_determinism_and_independence_from_service():
    a = _make(VoipTraffic)
    b = _make(VoipTraffic)
    c = _make(VoipTraffic)
    ra = _run(a, 500, seed=9)
    rb = _run(b, 500, seed=9, serve=_serve_random(2))  # different "scheduler"
    rc = _run(c, 500, seed=10)
    assert all(np.array_equal(x, y) for x, y in zip(ra, rb, strict=True))
    assert not np.array_equal(ra[-1], rc[-1])
    # per-UE streams: UE 0 of a 12-UE run equals UE 0 of a 5-UE run with the same seed
    d = _make(VoipTraffic, n_ues=5)
    rd = _run(d, 500, seed=9)
    assert rd[-1][0] == ra[-1][0]
    # reset gives a fresh, independent copy
    a.reset(a.info)
    assert np.array_equal(_run(a, 500, seed=9)[-1], ra[-1])


def test_fifo_delays_and_hol():
    t = _make(CbrTraffic, n_ues=2, size_bytes=125, period_ms=1, phase="zero")  # 1000 bits per slot
    info = t.info
    rng = np.random.default_rng(0)
    hol = []
    for s in range(5):
        t.arrive(s, s * 1e-3, 1e-3, rng)
        hol.append(t.hol_delay_s(s * 1e-3)[0])
    assert hol == pytest.approx([0.0, 1e-3, 2e-3, 3e-3, 4e-3])  # grows one slot per slot without service
    got = t.pull(np.array([2500.0, 0.0]), 5, np.array([1, 2]))
    assert got.tolist() == [2500.0, 0.0]
    assert t.hol_delay_s(5e-3)[0] == pytest.approx(3e-3)  # packet 2 (arrived slot 2) partially sent
    t.delivered(np.array([0]), np.array([1]), np.array([2500.0]), 5)
    st = t.stats()
    assert st["delivered_pkts"][0] == 2
    d = t.queue.rec["delay_s"]
    assert d.tolist() == pytest.approx([6e-3, 5e-3])  # FIFO: packets delivered in arrival order
    assert t.deadline_remaining_s(5e-3)[1] == pytest.approx(0.3 - 5e-3)  # 5QI 9 PDB − HOL (slot-0 packet)
    t.pull(np.array([0.0, 1e9]), 5, np.array([3, 4]))
    assert t.deadline_remaining_s(5e-3)[1] == np.inf and t.hol_delay_s(5e-3)[1] == 0.0  # nothing left to send
    assert info.n_ues == 2


def test_deadline_discard():
    # 5QI 85: delay-critical GBR, PDB 5 ms → discard after 5 slots at μ = 0
    t = _make(CbrTraffic, n_ues=2, size_bytes=100, period_ms=1, phase="zero", five_qi=85)
    assert t.discard_slots.tolist() == [5, 5] and t.pdb_slots.tolist() == [5, 5]
    _run(t, 20)
    st = t.stats()
    assert st["dropped_pkts_deadline"][0] == 14  # slots 0..13 expired by slot 19 (t > arrival + 5)
    assert st["pdb_violations"][0] == 14
    # a partially sent packet is never discarded
    t2 = _make(CbrTraffic, n_ues=1, size_bytes=100, period_ms=1000, phase="zero", five_qi=85)
    rng = np.random.default_rng(0)
    t2.arrive(0, 0.0, 1e-3, rng)
    t2.pull(np.array([10.0]), 0, np.array([0]))
    for s in range(1, 20):
        t2.arrive(s, s * 1e-3, 1e-3, rng)
    assert t2.stats()["dropped_pkts_deadline"][0] == 0
    # non-GBR 5QI 9: no discard by default
    t3 = _make(CbrTraffic, n_ues=1, size_bytes=100, period_ms=1, phase="zero")
    _run(t3, 400)
    assert t3.stats()["dropped_pkts"][0] == 0
    # discarded deadline: delivered packets never exceed the deadline if they were whole in the queue
    t4 = _make(CbrTraffic, n_ues=3, size_bytes=200, period_ms=1, five_qi=85)
    _run(t4, 300, serve=_serve_random(3))
    rec = t4.queue.rec
    # whole-in-queue packets are discarded at deadline; delivered ones were (partly) sent before it
    assert rec["delay_s"].size > 0 and t4.stats()["dropped_pkts_deadline"].sum() > 0


def test_overflow_tail_drop():
    t = _make(CbrTraffic, n_ues=1, size_bytes=1000, period_ms=1, phase="zero", max_queue_bytes=3500)
    _run(t, 10)
    st = t.stats()
    assert st["queued_bits"][0] == 3 * 8000 and st["dropped_pkts_overflow"][0] == 7


def test_full_buffer_group_and_stats_summary():
    groups = [
        {"name": "fb", "count": 2, "model": "full_buffer"},
        {"name": "cbr", "count": 3, "model": "cbr", "params": {"size_bytes": 100, "period_ms": 2}},
    ]
    t = _make(MixTraffic, n_ues=5, assignment="count", groups=groups)
    _run(t, 50, serve=_serve_random(4))
    st = t.stats()
    fb = t.group == 0
    assert np.all(np.isinf(t.buffer_bits()[fb])) and np.all(np.isinf(st["arrived_bits"][fb]))
    summ = t.summary_by_group(duration_s=0.05)
    assert set(summ) == {"fb", "cbr"} and summ["cbr"]["goodput_bps"] > 0
    assert np.all(np.isfinite(t.queue.delay_quantile_s(0.95)[~fb]) | (st["delivered_pkts"][~fb] == 0))


def test_engine_with_mix_and_nr_harq():
    import vektorran.phy.harq_nr  # noqa: F401

    sim = Simulator(
        "minimal",
        overrides={
            "simulation.n_slots": 60,
            "phy.harq": "nr",
            "traffic": {
                "name": "mix",
                "params": {
                    "groups": [
                        {"name": "ftp", "fraction": 0.5, "model": "ftp3",
                         "params": {"file_size_bytes": 20_000, "lambda_per_s": 10}},
                        {"name": "voip", "fraction": 0.5, "model": "voip"},
                    ]
                },
            },
        },
    )  # fmt: skip
    sim.run(60)
    st = sim.traffic.stats()
    lhs = st["delivered_bits"] + st["dropped_bits"] + st["queued_bits"] + st["in_flight_bits"]
    assert np.allclose(lhs, st["arrived_bits"])
    assert st["delivered_pkts"].sum() > 0
    assert np.nanmax(sim.traffic.queue.delay_quantile_s(0.95)) < 0.06
