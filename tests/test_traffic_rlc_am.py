"""RLC AM (ARQ) wrapper ``traffic/rlc_am`` and the ARQ support of the packet queue
(TS 38.322 §5.3; ``traffic_qos.md`` §2.2)."""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.core.engine import Simulator
from vektorran.core.registry import create
from vektorran.testing.contracts import assert_contracts
from vektorran.testing.fixtures import make_info
from vektorran.traffic.queue import PacketQueue
from vektorran.traffic.rlc_am import RlcAmTraffic


def _conserved(q: PacketQueue) -> None:
    st = q.stats()
    lhs = st["delivered_bits"] + st["dropped_bits"] + q.buffer_bits() + st["in_flight_bits"]
    np.testing.assert_allclose(st["arrived_bits"], lhs, atol=1e-6)
    np.testing.assert_allclose(st["queued_bits"], q.buffer_bits())


def _one_packet(bits: float = 1000.0) -> PacketQueue:
    q = PacketQueue(2, 1e-3)
    q.push(np.array([0]), np.array([0.0]), np.array([bits]), np.array([-1]))
    q.tick(0)
    return q


def test_contracts() -> None:
    assert assert_contracts("traffic", RlcAmTraffic)


def test_arq_hold_delay_and_priority() -> None:
    q = _one_packet()
    assert q.pull(np.array([400.0, 0.0]), 0, np.array([0, 1]))[0] == 400
    held, gone = q.arq_hold(np.array([0]), np.array([0]), slot=0, ready_slot=5, max_retx=2)
    assert held[0] == 400 and gone[0] == 0
    q.tick(1)
    assert q.buffer_bits()[0] == 600  # held data not yet ready: in flight
    assert q.stats()["in_flight_bits"][0] == 400
    _conserved(q)
    q.pull(np.array([600.0, 0.0]), 1, np.array([2, 3]))  # new data goes first meanwhile
    q.tick(5)
    assert q.buffer_bits()[0] == 400 and q.hol_delay_s(5)[0] == pytest.approx(5e-3)
    got = q.pull(np.array([300.0, 0.0]), 5, np.array([10, 11]))  # retransmission is split
    assert got[0] == 300 and q.buffer_bits()[0] == 100
    _conserved(q)
    q.pull(np.array([1000.0, 0.0]), 6, np.array([12, 13]))
    q.delivered(np.array([0, 0, 0]), np.array([2, 10, 12]), np.array([600.0, 300.0, 100.0]), 7)
    st = q.stats()
    assert st["delivered_pkts"][0] == 1 and st["dropped_pkts"][0] == 0
    assert st["rlc_retx_bits"][0] == 400 and st["rlc_retx_segments"][0] == 1
    assert st["delay_mean_s"][0] == pytest.approx(8e-3)  # delivered at slot 7 (ARQ delay included)
    _conserved(q)


def test_arq_max_retx_loses_packet() -> None:
    q = _one_packet()
    tb = 0
    for s in range(3):  # max_retx = 1: first failure held, second failure -> lost
        q.tick(s * 10)
        got = q.pull(np.array([1000.0, 0.0]), s * 10, np.array([tb, tb + 1]))
        if got[0] == 0:
            break
        q.arq_hold(np.array([0]), np.array([tb]), slot=s * 10, ready_slot=s * 10 + 1, max_retx=1)
        tb += 2
    st = q.stats()
    assert st["dropped_pkts_rlc"][0] == 1 and st["dropped_bits_rlc"][0] == 1000
    assert st["delivered_pkts"][0] == 0 and st["rlc_retx_segments"][0] == 1
    _conserved(q)


def test_wrapper_delegates_and_counts() -> None:
    info = make_info(n_ues=4)
    t = create("traffic", "rlc_am", {"inner": {"name": "cbr", "params": {"size_bytes": 100, "period_ms": 1.0}}})
    t.reset(info)
    assert t._delay_slots == int(np.ceil(35e-3 / info.slot_duration_s - 1e-9))
    rng = np.random.default_rng(0)
    T = info.slot_duration_s
    t.arrive(0, 0.0, T, rng)
    for s in range(1, 5):
        t.arrive(s, s * T, T, rng)
    assert t.group.shape == (4,)  # inner attributes are reachable
    out = t.pull(np.full(4, 400.0), 4, np.arange(4))
    t.lost(np.arange(4), np.arange(4), out, 4, "harq")
    st = t.stats()
    assert np.all(st["rlc_held_bits"] == out) and st["dropped_bits"].sum() == 0
    with pytest.raises(ValueError):
        create("traffic", "rlc_am", {"inner": {"name": "rlc_am"}})


def _ftp_plr(traffic: dict, n_slots: int) -> tuple[float, float]:
    sim = Simulator(
        "drl_small",
        overrides={"results.record": False, "traffic": traffic, "phy.harq": {"name": "nr", "params": {"max_tx": 1}}},
    )
    for _ in range(n_slots):
        sim.step()
    st = sim.traffic.stats()
    done = st["delivered_pkts"].sum() + st["dropped_pkts"].sum()
    return float(st["dropped_pkts"].sum() / max(done, 1)), float(st.get("rlc_retx_bits", np.zeros(1)).sum())


def test_drl_small_ftp_no_loss_with_rlc_am() -> None:
    """Without HARQ retransmissions (max_tx = 1) a plain FTP queue loses every file hit by a TB
    error; with RLC AM the data is retransmitted and the packet loss ratio is ~0."""
    ftp = {"name": "ftp3", "params": {"file_size_bytes": 100000, "lambda_per_s": 5.0}}
    plr_plain, _ = _ftp_plr(ftp, 300)
    plr_rlc, retx = _ftp_plr({"name": "rlc_am", "params": {"inner": ftp}}, 300)
    assert plr_plain > 0.2
    assert plr_rlc == 0.0 and retx > 0


def test_groups_only_named_mix_groups_use_am() -> None:
    info = make_info(n_ues=6)
    groups = [
        {"name": "voip", "model": "cbr", "count": 3, "params": {"size_bytes": 100, "period_ms": 1.0}},
        {"name": "ftp", "model": "cbr", "count": 3, "params": {"size_bytes": 100, "period_ms": 1.0}},
    ]
    t = create(
        "traffic",
        "rlc_am",
        {"groups": ["ftp"], "inner": {"name": "mix", "params": {"assignment": "count", "groups": groups}}},
    )
    t.reset(info)
    rng = np.random.default_rng(0)
    for s in range(3):
        t.arrive(s, s * info.slot_duration_s, info.slot_duration_s, rng)
    am = t._am_mask()
    assert am is not None and am.sum() == 3
    ue = np.arange(6)
    got = t.pull(np.full(6, 400.0), 3, ue)
    assert np.all(got == 400)
    t.lost(ue, ue, got, 3, "harq")
    st = t.stats()
    np.testing.assert_allclose(st["rlc_retx_bits"], np.where(am, 400.0, 0.0))
    np.testing.assert_allclose(st["dropped_bits"], np.where(am, 0.0, 800.0))  # UM: the whole 100-byte packet
    bad = create("traffic", "rlc_am", {"groups": ["nope"], "inner": {"name": "mix", "params": {"groups": groups[:1]}}})
    bad.reset(make_info(n_ues=2))
    with pytest.raises(ValueError, match="unknown traffic groups"):
        bad.lost(np.array([0]), np.array([0]), np.array([1.0]), 0, "harq")
