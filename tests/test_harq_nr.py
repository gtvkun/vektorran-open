"""HARQ with processes (``csi_harq_la.md`` §4.5 tests H1–H7) and soft-combining models."""

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.phy.harq_mi import bitwise_mi, bitwise_mi_inverse_db, qm_of_mcs
from vektorran.phy.harq_nr import NrHarq
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_info
from vektorran.traffic.queue import PacketQueue


def _harq(n_ues=4, n_rb=8, **params):
    h = NrHarq(params)
    h.reset(make_info(n_ues=n_ues, n_rb=n_rb))
    return h


def _rbs(k, n_rb=8, n=2):
    r = np.zeros((k, n_rb), dtype=bool)
    r[:, :n] = True
    return r


def _tx(h, slot, ue, tb, is_new, proc=None, mcs=0, tbs=800, payload=800.0):
    ue = np.atleast_1d(ue)
    k = ue.size
    proc = np.full(k, -1) if proc is None else np.atleast_1d(proc)
    return h.register_tx(
        slot,
        ue,
        proc,
        np.atleast_1d(tb),
        np.full(k, tbs),
        np.full(k, payload),
        np.full(k, mcs),
        _rbs(k),
        np.ones(k),
        np.full(k, is_new),
    )


def test_contracts():
    assert assert_contracts("harq", NrHarq)


def test_h1_timing_and_rv_sequence():
    h = _harq(k1_slots=2, gnb_proc_slots=1, n_processes=1)
    p = _tx(h, 0, 0, 7, True)
    assert p[0] == 0
    rvs = []
    slot = 0
    for n in range(4):
        busy = []
        for s in range(slot, slot + 3):
            busy.append(not h.free_process(s)[0])
            assert h.pending_retx(s).size == 0
            ev = h.feedback(s, np.array([0]) if s == slot else np.zeros(0, int), p if s == slot else p[:0], [False])
            if s == slot + 2:  # NACK reaches the gNB at t + K1
                assert ev.fb_ue.tolist() == [0] and not ev.fb_ack[0]
                assert bool(ev.fb_first_tx[0]) == (n == 0)
        assert all(busy), "process must stay busy until t + K1 + gnb_proc"
        slot += 3
        if n == 3:
            break
        r = h.pending_retx(slot)
        assert r.size == 1 and r.tb_id[0] == 7 and r.n_tx[0] == n + 1
        rvs.append(int(r.rv[0]))
        _tx(h, slot, 0, 7, False, proc=r.proc)
    assert rvs == [2, 3, 1]


def test_h2_drop_after_max_tx_and_process_freed():
    h = _harq(k1_slots=0, gnb_proc_slots=0, max_tx=4, n_processes=1)
    p = _tx(h, 0, 1, 11, True)
    events = []
    for s in range(4):
        if s > 0:
            r = h.pending_retx(s)
            assert r.size == 1
            p = _tx(h, s, 1, 11, False, proc=r.proc)
        events.append(h.feedback(s, np.array([1]), p, [False]))
    ev = events[-1]
    assert ev.failed_tb.tolist() == [11] and ev.failed_bits.tolist() == [800.0]
    assert all(e.failed_ue.size == 0 for e in events[:-1])
    assert h.pending_retx(4).size == 0 and h.free_process(4)[1]


def test_h3_all_processes_busy():
    h = _harq(n_processes=2, k1_slots=4)
    _tx(h, 0, 2, 1, True)
    h.feedback(0, np.array([2]), np.array([0]), [True])
    _tx(h, 1, 2, 2, True)
    h.feedback(1, np.array([2]), np.array([1]), [True])
    assert not h.free_process(2)[2] and h.free_process(2)[0]
    with pytest.raises(RuntimeError):
        _tx(h, 2, 2, 3, True)
    # ACK of tb 1 arrives at slot 4, process reusable at 4 + gnb_proc = 5
    h.feedback(4, np.zeros(0, int), np.zeros(0, int), [])
    assert not h.free_process(4)[2] and h.free_process(5)[2]


def _two_tx_combined(combining, mcs=0, sinr_db=0.0):
    h = _harq(combining=combining, k1_slots=0, gnb_proc_slots=0)
    p = _tx(h, 0, 0, 5, True, mcs=mcs)
    first = h.combine(np.array([0]), p, np.array([sinr_db]))
    h.feedback(0, np.array([0]), p, [False])
    r = h.pending_retx(1)
    p = _tx(h, 1, 0, 5, False, proc=r.proc, mcs=mcs)
    second = h.combine(np.array([0]), p, np.array([sinr_db]))
    # idempotent: calling combine again for the same transmission does not double count
    again = h.combine(np.array([0]), p, np.array([sinr_db]))
    assert again[0] == pytest.approx(second[0])
    return first[0], second[0]


def test_h4_chase_sums_sinr():
    first, second = _two_tx_combined("chase")
    assert first == pytest.approx(0.0)
    assert second == pytest.approx(10 * np.log10(2.0), abs=1e-9)


def test_h5_ir_mutual_information_accumulation():
    assert bitwise_mi(np.array([0.0]), 2)[0] == pytest.approx(0.4859, abs=5e-4)
    _, second = _two_tx_combined("ir", mcs=0)  # MCS 0 → QPSK
    assert second == pytest.approx(7.79, abs=0.05)
    _, chase = _two_tx_combined("chase", mcs=0)
    assert second > chase
    _, none = _two_tx_combined("none")
    assert none == 0.0


def test_ir_gaussian_input_without_mcs():
    _, second = _two_tx_combined("ir", mcs=-1, sinr_db=0.0)
    # 2 × log2(1+1) = 2 bits per RE → γ_eq = 2² − 1 = 3
    assert second == pytest.approx(10 * np.log10(3.0))


def test_mi_tables_monotone_and_invertible():
    x = np.linspace(-15, 25, 41)
    for qm in (2, 4, 6, 8):
        i = bitwise_mi(x, qm)
        ok = i < 1 - 1e-6  # float64 saturation at high SINR
        assert np.all(np.diff(i) >= 0) and np.all(np.diff(i[ok]) > 0) and np.all((i > 0) & (i <= 1))
        back = bitwise_mi_inverse_db(i, qm)
        assert np.allclose(back[ok], x[ok], atol=0.02)
    assert qm_of_mcs(np.array([0, 9, 10, 16, 17, 28, 29, 31, -1])).tolist() == [2, 2, 4, 4, 6, 6, 2, 6, 0]
    assert qm_of_mcs(np.array([4, 5, 19, 20, 27]), "qam256").tolist() == [2, 4, 6, 8, 8]


def test_h6_requeue_returns_bits_to_queue_head():
    slot_s = 1e-3
    q = PacketQueue(1, slot_s)
    q.push(np.array([0, 0]), np.array([0.0, 0.002]), np.array([800.0, 800.0]), np.array([-1, -1]))
    h = _harq(n_ues=1, k1_slots=0, gnb_proc_slots=0, max_tx=2, on_max_tx_failure="requeue")
    got = q.pull(np.array([1000.0]), 3, np.array([42]))
    assert got[0] == 1000.0 and q.buffer_bits()[0] == 600.0
    p = _tx(h, 3, 0, 42, True, tbs=1000, payload=1000.0)
    h.feedback(3, np.array([0]), p, [False])
    p = _tx(h, 4, 0, 42, False, proc=h.pending_retx(4).proc, tbs=1000, payload=0.0)
    ev = h.feedback(4, np.array([0]), p, [False])
    assert ev.requeue_tb.tolist() == [42] and ev.requeue_bits.tolist() == [1000.0]
    q.requeue(ev.requeue_ue, ev.requeue_tb, ev.requeue_bits, 4)
    assert q.buffer_bits()[0] == 1600.0
    assert q.hol_delay_s(5)[0] == pytest.approx(5 * slot_s)  # original arrival slot 0 at the head
    st = q.stats()
    assert st["in_flight_bits"][0] == 0 and st["arrived_bits"][0] == 1600.0


def _monte_carlo(combining, bler_fn, sinr_fn, n=100_000, max_tx=4, seed=1):
    """Residual failure ratio of n TBs (one UE each) with BLER from ``bler_fn(k, sinr_comb_db)``."""
    h = NrHarq(combining=combining, k1_slots=0, gnb_proc_slots=0, max_tx=max_tx, n_processes=1)
    h.reset(make_info(n_ues=n, n_rb=4))
    rng = np.random.default_rng(seed)
    ue = np.arange(n)
    rbs = np.ones((n, 4), dtype=bool)
    procs = h.register_tx(0, ue, -np.ones(n, int), ue, np.full(n, 1000), np.full(n, 1000.0), np.zeros(n), rbs,
                          np.ones(n), np.ones(n, bool))  # fmt: skip
    failed = delivered = 0
    k = 0
    active = ue
    while active.size:
        e = h.combine(active, procs, sinr_fn(rng, active.size))
        ack = rng.random(active.size) >= bler_fn(k, e)
        ev = h.feedback(k, active, procs, ack)
        failed += ev.failed_ue.size
        delivered += ev.acked_ue.size
        k += 1
        r = h.pending_retx(k)
        active, procs = r.ue, r.proc
        if active.size:
            h.register_tx(k, active, procs, r.tb_id, r.tbs_bits, np.zeros(active.size), r.mcs, r.rbs, r.layers,
                          np.zeros(active.size, bool))  # fmt: skip
    assert failed + delivered == n
    return failed / n


def test_h7_residual_equals_product_of_blers():
    blers = np.array([0.5, 0.4, 0.3, 0.2])
    res = _monte_carlo("none", lambda k, e: np.full(e.shape, blers[k]), lambda rng, m: np.zeros(m))
    p = float(np.prod(blers))
    assert abs(res - p) < 4 * np.sqrt(p * (1 - p) / 100_000)


def test_ir_residual_bler_below_chase():
    # QPSK, high code rate: logistic BLER around 4 dB; per-tx SINR ~ N(−2, 3) dB
    def bler(k, e):
        return 1.0 / (1.0 + np.exp(2.0 * (e - 4.0)))

    def sinr(rng, m):
        return rng.normal(-2.0, 3.0, m)

    ir = _monte_carlo("ir", bler, sinr, n=20_000)
    chase = _monte_carlo("chase", bler, sinr, n=20_000)
    none = _monte_carlo("none", bler, sinr, n=20_000)
    assert ir < chase < none


def test_zero_bit_tb_is_not_a_nack():
    h = _harq()
    p = _tx(h, 0, 0, 3, True, tbs=0, payload=0.0)
    assert p[0] == -1
    ev = h.feedback(2, np.array([0]), p, [False])
    assert ev.fb_ue.size == 0 and h.free_process(3)[0]


def test_engine_runs_with_nr_harq_and_packet_traffic():
    import vektorran.traffic.models  # noqa: F401  (registers the packet traffic models)

    sim = Simulator(
        "minimal",
        overrides={
            "simulation.n_slots": 40,
            "phy.harq": {"name": "nr", "params": {"k1_slots": 1}},
            "traffic": {"name": "cbr", "params": {"size_bytes": 300, "period_ms": 5}},
        },
    )
    for _ in range(40):
        sim.step()
        st = sim.traffic.stats()
        lhs = st["delivered_bits"] + st["dropped_bits"] + st["queued_bits"] + st["in_flight_bits"]
        assert np.allclose(lhs, st["arrived_bits"])
    assert st["delivered_bits"].sum() > 0


# ----------------------------------------------------------------------------- TDD-aware timing
def _tdd(pattern="DDDSU", special="dl"):
    from vektorran.core import registry

    d = registry.create("duplex", "tdd", {"pattern": pattern, "special": special})
    d.reset(make_info())
    return d


def _timing(h, slot, n_slots=30):
    """(slot of the HARQ events, first slot with the retransmission offered) of a NACKed TB sent in ``slot``.

    PT-BR: (slot dos eventos de HARQ, primeiro slot com a retransmissão oferecida) de um TB com NACK enviado em
    ``slot``.
    """
    p = _tx(h, slot, 0, 1, True)
    fb = None
    for s in range(slot, slot + n_slots):
        ev = h.feedback(s, np.array([0]) if s == slot else np.zeros(0, int), p if s == slot else p[:0], [False])
        if ev.fb_ue.size and fb is None:
            fb = s
        if h.pending_retx(s).size:
            return fb, s
    raise AssertionError("no retransmission offered")


# DDDSU (S counted as DL), K1 = 2, gNB processing 1 slot: ACK on the PUCCH of the first U slot ≥ t + K1
# PT: DDDSU (S contado como DL), K1 = 2, processamento do gNB 1 slot: ACK no PUCCH do primeiro slot U ≥ t + K1
DL_TABLE = {0: (4, 5), 1: (4, 5), 2: (4, 5), 3: (9, 10), 5: (9, 10), 8: (14, 15)}


@pytest.mark.parametrize(("tx", "expected"), sorted(DL_TABLE.items()))
def test_tdd_dl_k1_points_to_next_ul_slot(tx, expected):
    h = _harq(k1_slots=2, gnb_proc_slots=1, n_processes=1)
    h.set_duplex(_tdd(), link="dl")
    assert _timing(h, tx) == expected


# PUSCH in U slot t: events in t; UL grant DCI in the first DL slot ≥ t + 1, retx PUSCH in the first U slot ≥ DCI + K2
# PT: PUSCH no slot U t: eventos em t; DCI do grant de UL no primeiro slot DL ≥ t + 1, PUSCH de retx no primeiro
# slot U ≥ DCI + K2
UL_TABLE = {1: (4, 9), 2: (4, 9), 4: (4, 9), 5: (4, 14)}


@pytest.mark.parametrize(("k2", "expected"), sorted(UL_TABLE.items()))
def test_tdd_ul_retx_uses_k2_to_next_ul_slot(k2, expected):
    h = _harq(gnb_proc_slots=1, k2_slots=k2, n_processes=1)
    h.set_duplex(_tdd(), link="ul")
    assert _timing(h, 4) == expected


def test_ul_default_k2_and_fdd_timing():
    """FDD PUSCH: events in t, retx at t + gnb_proc + K2 with K2 = j(μ) (TS 38.214 Tab. 6.1.2.1.1-4).
    FDD PDSCH: plain t + K1, identical to no duplex.

    PT-BR: PUSCH em FDD: eventos em t, retx em t + gnb_proc + K2 com K2 = j(μ) (TS 38.214 Tab. 6.1.2.1.1-4).
    PDSCH em FDD: t + K1 simples, idêntico a sem duplex.
    """
    from vektorran.core import registry

    fdd = registry.create("duplex", "fdd", {})
    for mu, k2 in ((0, 1), (1, 1), (2, 2), (3, 3)):
        h = NrHarq({"gnb_proc_slots": 1})
        h.reset(make_info(n_ues=4, n_rb=8, numerology=mu))
        h.set_duplex(fdd, link="ul")
        assert h.k2 == k2
        assert _timing(h, 3) == (3, 3 + 1 + k2)
    plain = _harq(k1_slots=3, gnb_proc_slots=1, n_processes=1)
    dl = _harq(k1_slots=3, gnb_proc_slots=1, n_processes=1)
    dl.set_duplex(fdd, link="dl")
    assert _timing(plain, 2) == _timing(dl, 2) == (5, 6)


def test_acked_tx_slot_is_the_transmission_slot_in_tdd():
    h = _harq(k1_slots=2, gnb_proc_slots=1, n_processes=2)
    h.set_duplex(_tdd(), link="dl")
    p = _tx(h, 3, 0, 5, True)
    h.feedback(3, np.array([0]), p, [True])
    for s in range(4, 9):
        assert h.feedback(s, np.zeros(0, int), p[:0], []).acked_ue.size == 0
    ev = h.feedback(9, np.zeros(0, int), p[:0], [])
    assert ev.acked_ue.tolist() == [0] and ev.acked_tx_slot.tolist() == [3]


def test_reset_restores_fdd_timing():
    h = _harq(k1_slots=2, gnb_proc_slots=1, n_processes=1)
    h.set_duplex(_tdd(), link="dl")
    h.reset(make_info(n_ues=4, n_rb=8))
    assert _timing(h, 3) == (5, 6)
