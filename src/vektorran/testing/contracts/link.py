"""Contracts of the link and MAC kinds: link abstraction, link adaptation, HARQ and scheduler.

PT-BR: Contratos dos kinds de enlace e de MAC: abstração de enlace, adaptação de enlace, HARQ e escalonador.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core.interfaces import (
    Allocation,
    HarqEvents,
    LaDecision,
    RbEstimate,
    RetxList,
)
from vektorran.testing.contracts.base import ContractEnv, _close, contract, scheduler_fixture
from vektorran.testing.fixtures import (
    fake_report,
    make_context,
    make_csi,
    make_retx,
)


# ============================================================================ link abstraction / abstração de enlace
def _alloc_from_ctx(env: ContractEnv, seed: int = 0) -> tuple[Any, Allocation, np.ndarray]:
    ctx = make_context(env.info, seed=seed, p_empty=0.0)
    sched = scheduler_fixture("round_robin", {"buffer_aware": False})
    sched.reset(env.info)
    alloc = sched.allocate(ctx)
    return ctx, alloc, alloc.ue_rb_mask(ctx.serving_cell)


@contract("link_abstraction")
def effective_sinr_bounds(env: ContractEnv) -> None:
    link = env.make()
    rng = env.rng(1)
    n_u, n_b = env.info.n_ues, env.info.n_rb
    sinr = 10 ** (rng.uniform(-10, 30, (n_u, n_b, 1)) / 10)
    mask = rng.random((n_u, n_b, 1)) < 0.5
    mask[0] = False
    eff = np.asarray(link.effective_sinr(sinr, mask, np.full(n_u, 5)))
    assert eff.shape == (n_u,)
    assert np.isnan(eff[0]), "UE without RBs must get nan"
    has = mask.reshape(n_u, -1).any(axis=1)
    lo = 10 * np.log10(np.where(mask, sinr, np.inf).reshape(n_u, -1).min(axis=1)[has])
    hi = 10 * np.log10(np.where(mask, sinr, 0).reshape(n_u, -1).max(axis=1)[has])
    assert np.all(eff[has] >= lo - 1e-9) and np.all(eff[has] <= hi + 1e-9)


@contract("link_abstraction")
def bler_range_monotonic_and_decode(env: ContractEnv) -> None:
    link = env.make()
    _, alloc, mask = _alloc_from_ctx(env)
    k = np.flatnonzero(alloc.layers > 0)
    n_re = mask[k].sum(axis=1) * env.info.n_re_per_rb
    assert alloc.tbs_bits is not None and alloc.modcod is not None
    prev = None
    for s_db in np.linspace(-10, 40, 11):
        b = np.asarray(
            link.bler(np.full(k.size, s_db), alloc.modcod[k], n_re, tbs_bits=alloc.tbs_bits[k], layers=alloc.layers[k])
        )
        assert b.shape == (k.size,) and np.all((b >= 0) & (b <= 1))
        if prev is not None:
            assert np.all(b <= prev + 1e-12), "BLER must not increase with SINR"
        prev = b
    p = np.linspace(0, 1, 50)
    a1, a2 = link.decode(p, env.rng(3)), link.decode(p, env.rng(3))
    assert np.asarray(a1).dtype == bool and _close(a1, a2)
    assert np.all(np.asarray(link.decode(np.zeros(20), env.rng(4))))
    assert not np.any(np.asarray(link.decode(np.ones(20), env.rng(4))))


# ============================================================================ link adaptation / adaptação de enlace
@contract("link_adaptation")
def la_outputs(env: ContractEnv) -> None:
    la = env.make()
    info = env.info
    n_u, n_b = info.n_ues, info.n_rb
    rng = env.rng(0)
    mask = rng.random((n_u, n_b)) < 0.5
    mask[0] = False
    layers = mask.any(axis=1).astype(np.int8)
    prev = None
    for s_db in np.linspace(-10, 40, 11):
        csi = make_csi(info, np.full((n_u, n_b), 10 ** (s_db / 10)))
        est = la.rb_estimates(csi, np.ones(n_u, dtype=np.int8))
        assert isinstance(est, RbEstimate)
        for f in est:
            assert np.shape(f) == (n_u, n_b)
        assert np.all(np.asarray(est.bits) >= 0)
        dec = la.decide(csi, mask, layers)
        assert isinstance(dec, LaDecision)
        mcs, tbs = np.asarray(dec.mcs), np.asarray(dec.tbs_bits)
        assert mcs.shape == (n_u,) and tbs.shape == (n_u,) and np.asarray(dec.modcod).shape == (n_u,)
        assert np.issubdtype(mcs.dtype, np.integer) and np.issubdtype(tbs.dtype, np.integer)
        assert np.all(tbs >= 0) and tbs[0] == 0 and mcs[0] == -1, "UE without RBs: mcs=-1, tbs=0"
        if prev is not None:
            assert np.all(tbs >= prev), "TBS must not decrease with SINR"
        prev = tbs
        assert np.asarray(la.sinr_estimate_db(csi, mask)).shape == (n_u,)
    assert np.asarray(la.offset_db).shape == (n_u,)
    la.update(np.arange(3), np.array([True, False, True]), np.ones(3, dtype=bool))


# ============================================================================ harq
@contract("harq")
def harq_process_flow(env: ContractEnv) -> None:
    info = env.info
    h = env.make()
    lost = delivered = registered = 0.0
    for s in range(30):
        free = np.asarray(h.free_process(s))
        assert free.shape == (info.n_ues,) and free.dtype == bool
        retx = h.pending_retx(s)
        assert isinstance(retx, RetxList) and retx.rbs.shape[1] == info.n_rb
        ue = np.flatnonzero(free)[:4]
        rk = retx.ue[: max(0, 4 - ue.size)]
        all_ue = np.concatenate([ue, rk]).astype(np.int64)
        if np.unique(all_ue).size != all_ue.size:
            all_ue, rk = ue, rk[:0]
        is_new = np.r_[np.ones(ue.size, bool), np.zeros(rk.size, bool)]
        k = all_ue.size
        rbs = np.zeros((k, info.n_rb), dtype=bool)
        rbs[:, :2] = True
        tb = np.r_[np.arange(ue.size) + 100 * s, retx.tb_id[: rk.size]]
        tbs = np.r_[np.full(ue.size, 800), retx.tbs_bits[: rk.size]]
        proc = np.r_[np.full(ue.size, -1), retx.proc[: rk.size]]
        procs = np.asarray(
            h.register_tx(s, all_ue, proc, tb, tbs, tbs.astype(float), np.zeros(k), rbs, np.ones(k), is_new)
        )
        assert procs.shape == (k,)
        registered += float(tbs[is_new].sum())
        e = np.asarray(h.combine(all_ue, procs, np.zeros(k)))
        assert e.shape == (k,) and np.all(e >= -1e-9), "combining must not reduce SINR"
        ev = h.feedback(s, all_ue, procs, np.arange(k) % 2 == 0)
        assert isinstance(ev, HarqEvents)
        assert np.all(np.asarray(ev.acked_bits) >= 0)
        delivered += float(np.sum(ev.acked_bits))
        lost += float(np.sum(ev.failed_bits)) + float(np.sum(ev.requeue_bits))
    assert delivered + lost <= registered + 1e-6, "HARQ delivered/lost more bits than registered"


# ============================================================================ scheduler / escalonador
def _sched_run(env: ContractEnv, seed: int, n_slots: int = 4, **ctx_kw: Any) -> list[Allocation]:
    s = env.make()
    out = []
    for slot in range(n_slots):
        ctx = make_context(env.info, seed=seed + slot, slot=slot, **ctx_kw)
        a = s.allocate(ctx)
        s.observe(fake_report(ctx, a))
        out.append(a)
    return out


@contract("scheduler")
def scheduler_shapes(env: ContractEnv) -> None:
    info = env.info
    for a in _sched_run(env, 0):
        assert isinstance(a, Allocation)
        assert a.rb_owner.shape == (info.n_cells, info.n_rb)
        assert np.issubdtype(a.rb_owner.dtype, np.integer)
        for f in ("mcs", "layers", "tbs_bits", "is_retx", "modcod", "harq_proc", "tb_id"):
            assert np.shape(getattr(a, f)) == (info.n_ues,), f"{f} must be [U]"
        assert a.rb_owner.min() >= -1 and a.rb_owner.max() < info.n_ues


@contract("scheduler")
def scheduler_owner_served_by_cell(env: ContractEnv) -> None:
    for slot in range(4):
        ctx = make_context(env.info, seed=slot, slot=slot)
        a = env.make().allocate(ctx)
        c, b = np.nonzero(a.rb_owner >= 0)
        assert np.all(ctx.serving_cell[a.rb_owner[c, b]] == c), "RB given to a UE of another cell"


@contract("scheduler")
def scheduler_only_eligible_ues(env: ContractEnv) -> None:
    for slot in range(4):
        rng = env.rng(slot)
        busy = rng.random(env.info.n_ues) < 0.3
        ctx = make_context(env.info, seed=10 + slot, slot=slot, p_empty=0.5, harq_free=~busy)
        ctx.eligible_base[rng.random(env.info.n_ues) < 0.2] = False
        a = env.make().allocate(ctx)
        owners = np.unique(a.rb_owner[a.rb_owner >= 0])
        assert np.all(ctx.eligible()[owners]), "UE without data / free HARQ process / base eligibility got RBs"
        sched = a.n_rb() > 0
        assert np.all(a.tbs_bits[~sched] == 0) and np.all(a.layers[~sched] == 0)
        assert np.all(a.layers[sched] > 0) and np.all(a.tbs_bits[sched] > 0)


@contract("scheduler")
def scheduler_idle_without_data(env: ContractEnv) -> None:
    ctx = make_context(env.info, seed=3, buffer_bits=np.zeros(env.info.n_ues))
    a = env.make().allocate(ctx)
    assert np.all(a.rb_owner == -1)


@contract("scheduler")
def scheduler_retx_served_first(env: ContractEnv) -> None:
    info = env.info
    base = make_context(info, seed=7, p_empty=0.0)
    retx = make_retx(base, [0, 1], n_rb=2)
    ctx = make_context(info, seed=7, p_empty=0.0, retx=retx, harq_free=np.ones(info.n_ues, bool))
    a = env.make().allocate(ctx)
    for k, u in enumerate(retx.ue):
        assert a.is_retx[u] and a.n_rb()[u] == retx.n_rb[k], "pending retransmission not placed"
        assert a.tbs_bits[u] == retx.tbs_bits[k] and a.tb_id[u] == retx.tb_id[k]


@contract("scheduler", "recommended")
def scheduler_buffer_aware(env: ContractEnv) -> None:
    info = env.info
    buf = np.full(info.n_ues, 50.0)  # tiny buffers: one RB is plenty / PT: buffers minúsculos: um RB basta
    ctx = make_context(info, seed=4, buffer_bits=buf, sinr_db_range=(10.0, 20.0))
    sched = env.make()
    if getattr(getattr(sched, "params", None), "buffer_aware", True) is False:
        return  # explicitly configured as buffer-unaware
        # PT: configurado explicitamente como sem consciência de buffer
    a = sched.allocate(ctx)
    n = a.n_rb()
    assert np.all(n <= 1), f"buffer of 50 bits got {n.max()} RBs"


@contract("scheduler")
def scheduler_deterministic(env: ContractEnv) -> None:
    a, b = _sched_run(env, 21, 6), _sched_run(env, 21, 6)
    for x, y in zip(a, b, strict=True):
        assert _close(x.rb_owner, y.rb_owner) and _close(x.tbs_bits, y.tbs_bits)


@contract("scheduler", "recommended")
def scheduler_work_conserving(env: ContractEnv) -> None:
    ctx = make_context(env.info, seed=5, p_empty=0.0)
    a = env.make().allocate(ctx)
    assert np.all((a.rb_owner >= 0).any(axis=1)), "a cell with backlogged UEs stayed idle"
