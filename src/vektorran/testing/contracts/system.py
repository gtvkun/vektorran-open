"""Contracts of the system kinds: traffic, association / handover, metric, uplink (v1.4), RL (v1.3)
and CSI predictor.

PT-BR: Contratos dos kinds de sistema: tráfego, associação / handover, métrica, enlace de subida (UL, v1.4), RL (v1.3) e
preditor de CSI.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core.interfaces import (
    Allocation,
    HoEvents,
    QosArrays,
)
from vektorran.testing.contracts.base import ContractEnv, _close, contract, scheduler_fixture
from vektorran.testing.fixtures import (
    fake_report,
    make_context,
)


# ============================================================================ traffic / tráfego
@contract("traffic")
def traffic_queue_invariants(env: ContractEnv) -> None:
    t, rng, info = env.make(), env.rng(0), env.info
    T = info.slot_duration_s
    req_rng = env.rng(1)
    tb = 0
    for s in range(200):
        t.arrive(s, s * T, T, rng)
        buf = np.asarray(t.buffer_bits(), dtype=float).copy()
        assert buf.shape == (info.n_ues,) and np.all(buf >= 0)
        hol = np.asarray(t.hol_delay_s(s * T))
        assert hol.shape == (info.n_ues,) and np.all(hol >= 0)
        assert np.asarray(t.deadline_remaining_s(s * T)).shape == (info.n_ues,)
        assert isinstance(t.qos(), QosArrays)
        req = req_rng.uniform(0, 2e4, info.n_ues)
        ids = np.arange(tb, tb + info.n_ues)
        tb += info.n_ues
        out = np.asarray(t.pull(req, s, ids), dtype=float)
        assert np.all(out >= 0) and np.all(out <= req + 1e-9) and np.all(out <= buf + 1e-9)
        ue = np.flatnonzero(out > 0)
        ok = ue[ue % 3 != 0]
        ko = ue[ue % 3 == 0]
        t.delivered(ok, ids[ok], out[ok], s)
        t.requeue(ko, ids[ko], out[ko], s)
    st = t.stats()
    for k in ("arrived_bits", "delivered_bits", "dropped_bits", "in_flight_bits"):
        assert k in st and np.asarray(st[k]).shape == (info.n_ues,), k
    arr = np.asarray(st["arrived_bits"], dtype=float)
    fin = np.isfinite(arr)
    lhs = (
        np.asarray(st["delivered_bits"])
        + np.asarray(st["dropped_bits"])
        + np.asarray(t.buffer_bits())
        + np.asarray(st["in_flight_bits"])
    )[fin]
    assert np.allclose(arr[fin], lhs, rtol=1e-9, atol=1e-6), "bits not conserved"
    assert np.allclose(np.asarray(st["in_flight_bits"]), 0.0, atol=1e-6), "nothing should remain in flight"


# ======================================================================= association / handover / associação / handover
@contract("association")
def association_valid(env: ContractEnv) -> None:
    info = env.info
    rx = env.rng(0).uniform(-120, -60, (info.n_cells, info.n_ues))
    s = np.asarray(env.make().associate(rx, None, np.zeros(info.n_cells), env.rng(1)))
    assert s.shape == (info.n_ues,) and np.issubdtype(s.dtype, np.integer)
    assert np.all((s >= 0) & (s < info.n_cells))


@contract("association", "recommended")
def association_picks_dominant_cell(env: ContractEnv) -> None:
    info = env.info
    rx = np.full((info.n_cells, info.n_ues), -120.0)
    target = np.arange(info.n_ues) % info.n_cells
    rx[target, np.arange(info.n_ues)] = -60.0
    got = np.asarray(env.make().associate(rx, None, np.zeros(info.n_cells), env.rng(0)))
    assert np.array_equal(got, target)


@contract("handover")
def handover_state(env: ContractEnv) -> None:
    info = env.info
    rng = env.rng(0)
    rsrp = rng.uniform(-120, -60, (info.n_cells, info.n_ues))
    h = env.make()
    h.start(np.argmax(rsrp, axis=0).astype(np.int32), rsrp)
    for s in range(50):
        rsrp = rsrp + rng.normal(0, 1, rsrp.shape)
        ev = h.step(s, rsrp, np.zeros(info.n_ues))
        assert isinstance(ev, HoEvents)
        serv = np.asarray(h.serving)
        assert serv.shape == (info.n_ues,) and np.all((serv >= 0) & (serv < info.n_cells))
        assert np.asarray(h.interrupted).shape == (info.n_ues,)


# ============================================================================ metric / métrica
@contract("metric")
def metric_summary(env: ContractEnv) -> None:
    m = env.make()
    sched = scheduler_fixture("round_robin")
    sched.reset(env.info)
    for slot in range(5):
        ctx = make_context(env.info, seed=slot, slot=slot)
        m.on_slot(fake_report(ctx, sched.allocate(ctx)))
    s = m.summary()
    assert isinstance(s, dict) and s, "summary must be a non-empty dict"
    for k, v in s.items():
        assert isinstance(k, str) and isinstance(v, float), f"{k}: {type(v)}"


# ============================================================================ uplink (v1.4)
@contract("ul_power_control")
def ul_power_capped_monotone(env: ContractEnv) -> None:
    """P ≤ P_CMAX, non-decreasing in M_RB and in PL; NaN without PUSCH; PH = P_CMAX − requested.

    PT-BR: P ≤ P_CMAX, não decrescente em M_RB e em PL; NaN sem PUSCH; PH = P_CMAX − pedido.
    """
    pc = env.make()
    n_u = env.info.n_ues
    pl = np.linspace(70.0, 160.0, n_u)
    p1 = np.asarray(pc.tx_power_dbm(pl, np.ones(n_u)))
    p_cmax = float(np.nanmax(np.asarray(pc.tx_power_dbm(np.full(n_u, 400.0), np.full(n_u, 1000)))))
    assert p1.shape == (n_u,) and np.all(np.isfinite(p1))
    assert np.all(np.diff(p1) >= -1e-9), "tx power must not decrease with the pathloss"
    for n in (2, 10, 50):
        pn = np.asarray(pc.tx_power_dbm(pl, np.full(n_u, n)))
        assert np.all(pn >= p1 - 1e-9) and np.all(pn <= p_cmax + 1e-9), "power not monotone in M_RB / above P_CMAX"
        ph = np.asarray(pc.headroom_db(pl, np.full(n_u, n)))
        req = np.asarray(pc.psd_dbm(pl)) + 10.0 * np.log10(n)
        assert np.allclose(ph, p_cmax - req), "type-1 PH must be P_CMAX minus the requested power"
    p0 = np.asarray(pc.tx_power_dbm(pl, np.zeros(n_u)))
    assert np.all(np.isnan(p0)), "no PUSCH (M_RB = 0) -> NaN power"
    pc.tpc(np.arange(n_u), np.full(n_u, -50.0))
    assert np.all(np.isfinite(np.asarray(pc.psd_dbm(pl)))), "TPC must keep the PSD finite"


@contract("duplex")
def duplex_flags_consistent(env: ContractEnv) -> None:
    """Slot types D/U/S/F with matching activity flags; the pattern is periodic and deterministic.

    PT-BR: Tipos de slot D/U/S/F com flags de atividade coerentes; o padrão é periódico e determinístico.
    """
    d = env.make()
    d2 = env.make()
    for slot in range(64):
        t = d.slot_type(slot)
        assert t in ("D", "U", "S", "F"), f"unknown slot type {t!r}"
        dl, ul = bool(d.dl_active(slot)), bool(d.ul_active(slot))
        assert (t, dl, ul) == (d2.slot_type(slot), bool(d2.dl_active(slot)), bool(d2.ul_active(slot)))
        if t == "D":
            assert dl and not ul
        elif t == "U":
            assert ul and not dl
        elif t == "F":
            assert dl and ul
        else:
            assert not (dl and ul), "a special slot belongs to at most one link"


@contract("bsr")
def bsr_known_buffer(env: ContractEnv) -> None:
    """Known buffer [U] ≥ 0, eventually non-zero for UEs with data, decremented by grants.

    PT-BR: Buffer conhecido [U] ≥ 0, em algum momento não nulo para UEs com dados, decrementado pelos grants.
    """
    b = env.make()
    n_u = env.info.n_ues
    rng = env.rng(1)
    buf = rng.integers(0, 50_000, n_u).astype(float)
    buf[0] = 0.0
    seen = np.zeros(n_u, dtype=bool)
    for slot in range(400):
        b.update(slot, buf)
        k = np.array(b.known_bits(slot), dtype=float)
        assert k.shape == (n_u,) and np.all(k >= 0), "known buffer must be [U] and non-negative"
        seen |= k > 0
    assert seen[buf > 0].all(), "UEs with data must become known within 400 slots"
    before = np.array(b.known_bits(400), dtype=float)
    ue = np.flatnonzero(np.isfinite(before) & (before > 8))[:3]
    if ue.size:
        b.granted(ue, np.full(ue.size, 8.0))
        after = np.array(b.known_bits(400), dtype=float)
        assert np.all(after[ue] <= before[ue] - 8.0 + 1e-9), "a grant must decrement the known buffer"


# ============================================================================ RL (v1.3)
def _rl_ctx(env: ContractEnv) -> Any:
    return make_context(env.info, seed=3)


@contract("observation")
def observation_in_space(env: ContractEnv) -> None:
    o = env.make()
    space = o.space(env.info)
    for s in range(3):
        x = o.observe(make_context(env.info, seed=s, slot=s), None)
        assert space.contains(x), "observation outside its space"


@contract("action")
def action_materializes(env: ContractEnv) -> None:
    from vektorran.rl.materialize import Decision, Materializer

    a = env.make()
    ctx = _rl_ctx(env)
    space = a.space(env.info)
    assert space.contains(a.neutral()), "neutral action outside space"
    m = a.mask(ctx)
    if m is not None:
        assert np.asarray(m).dtype == bool
    mat = Materializer()
    mat.reset(env.info)
    space.seed(0)
    for act in (a.neutral(), space.sample(), space.sample()):
        d = a.to_scheduler(act, ctx)
        assert isinstance(d, Decision)
        alloc = mat.allocate_decisions(ctx, [d])
        assert isinstance(alloc, Allocation)
        owner = alloc.rb_owner
        ok = owner < 0
        ok |= np.asarray(ctx.serving_cell)[np.maximum(owner, 0)] == np.arange(env.info.n_cells)[:, None]
        assert ok.all(), "RB given to a UE of another cell"


@contract("reward")
def reward_is_finite(env: ContractEnv) -> None:
    r = env.make()
    sched = scheduler_fixture("proportional_fair")
    sched.reset(env.info)
    prev = None
    for slot in range(3):
        ctx = make_context(env.info, seed=slot, slot=slot)
        rep = fake_report(ctx, sched.allocate(ctx))
        v = r.reward(rep, prev, ctx)
        assert isinstance(v, float) and np.isfinite(v), f"reward {v!r} is not a finite float"
        prev = rep


# ============================================================================ csi_predictor / preditor de CSI
def _ar1_reports(n_ues: int, n: int, n_f: int, seed: int, period: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic report sequences [n,U,F] (AR(1) around a per-UE level, dB-like) and slots [n].

    PT-BR: Sequências sintéticas de relatórios [n,U,F] (AR(1) em torno de um nível por UE, tipo dB) e slots [n].
    """
    rng = np.random.default_rng(seed)
    level = rng.uniform(0, 20, (n_ues, n_f))
    z = np.zeros((n_ues, n_f))
    out = np.empty((n, n_ues, n_f))
    for k in range(n):
        z = 0.8 * z + rng.normal(0, 1.5, z.shape)
        out[k] = level + z
    return out, np.arange(n) * period


@contract("csi_predictor")
def csi_predictor_shapes_deterministic(env: ContractEnv) -> None:
    info = env.info
    xs, ts = _ar1_reports(info.n_ues, 30, 3, seed=4)
    ue = np.arange(info.n_ues)
    outs = []
    for _ in range(2):
        p = env.make()
        seq = []
        for k in range(xs.shape[0]):
            half = ue[(ue + k) % 2 == 0] if k < 3 else ue  # partial deliveries / PT: entregas parciais
            p.update(half, np.full(half.size, ts[k]), xs[k][half])
            y = np.asarray(p.predict(ue, np.full(ue.size, ts[k] + 7)))
            assert y.shape == (info.n_ues, 3), f"predict shape {y.shape}"
            seen = np.asarray(p.predict(half, ts[k] + 7))
            assert np.all(np.isfinite(seen)), "non-finite forecast"
            seq.append(y)
        outs.append(seq)
    assert all(_close(a, b) for a, b in zip(*outs, strict=True)), "not deterministic"


@contract("csi_predictor")
def csi_predictor_forget_and_scalar_target(env: ContractEnv) -> None:
    info = env.info
    xs, ts = _ar1_reports(info.n_ues, 12, 1, seed=5)
    p = env.make()
    ue = np.arange(info.n_ues)
    for k in range(xs.shape[0]):
        p.update(ue, np.full(ue.size, ts[k]), xs[k])
    a = np.asarray(p.predict(ue, int(ts[-1]) + 3))  # scalar target / PT: alvo escalar
    assert a.shape == (info.n_ues, 1)
    p.forget(ue[:2])
    p.update(ue[:2], np.full(2, ts[-1] + 5), np.full((2, 1), 7.0))
    b = np.asarray(p.predict(ue[:2], np.full(2, ts[-1] + 5)))
    assert b.shape == (2, 1) and np.all(np.isfinite(b))


@contract("csi_predictor", "recommended")
def csi_predictor_constant_and_fresh(env: ContractEnv) -> None:
    """A constant sequence is predicted as that constant; at horizon 0 the forecast is close
    to the last report.

    PT-BR: Uma sequência constante é prevista como essa constante; no horizonte 0 a previsão fica próxima do último
    relatório.
    """
    info = env.info
    p = env.make()
    ue = np.arange(info.n_ues)
    for k in range(20):
        p.update(ue, np.full(ue.size, 5 * k), np.full((ue.size, 2), 9.0))
    y = np.asarray(p.predict(ue, np.full(ue.size, 5 * 19 + 6)))
    assert np.allclose(y, 9.0, atol=0.5), f"constant 9 predicted as {y.ravel()[:4]}"
    xs, ts = _ar1_reports(info.n_ues, 20, 2, seed=6)
    q = env.make()
    for k in range(xs.shape[0]):
        q.update(ue, np.full(ue.size, ts[k]), xs[k])
    y0 = np.asarray(q.predict(ue, np.full(ue.size, ts[-1])))
    assert np.sqrt(np.mean((y0 - xs[-1]) ** 2)) < 1.5, "horizon-0 forecast far from the last report"
