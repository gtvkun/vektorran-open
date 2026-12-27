"""Allocation contract v1.5 (COR-01 / COR-02 / COR-06): modcod derivation, TBS/MCS/layers/retx checks,
``strict`` / ``clamp`` / ``off`` policies and the sparse-link cache key.

PT-BR: Contrato de Allocation v1.5 (COR-01 / COR-02 / COR-06): derivação do modcod, verificações de
TBS/MCS/camadas/retx, políticas ``strict`` / ``clamp`` / ``off`` e a chave do cache de enlaces esparsos.
"""

import dataclasses

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.core.engine import RxPower, validate_allocation
from vektorran.core.interfaces import INTERFACE_VERSION, Allocation, AllocationError, FadingOutput
from vektorran.phy.tables import MCS_TO_MODCOD


@pytest.fixture(scope="module")
def sim():
    """drl_small (OLLA, MCS table 1, NR HARQ, SISO): reset per test.

    PT-BR: drl_small (OLLA, tabela MCS 1, HARQ NR, SISO): reset a cada teste.
    """
    return Simulator("drl_small", seed=3)


def _fresh(sim, seed=3, mode="strict"):
    sim.reset(seed)
    sim.allocation_check = mode
    return sim


def _without_modcod(a: Allocation) -> Allocation:
    """Same allocation, ``modcod`` omitted (as a hand-made / DRL allocation would be).

    PT-BR: A mesma alocação, sem ``modcod`` (como seria uma alocação feita à mão / por DRL).
    """
    return Allocation(
        rb_owner=a.rb_owner.copy(),
        mcs=a.mcs.copy(),
        layers=a.layers.copy(),
        tbs_bits=a.tbs_bits.copy(),
        is_retx=a.is_retx.copy(),
        harq_proc=np.asarray(a.harq_proc).copy(),
        tb_id=np.asarray(a.tb_id).copy(),
    )


def _scheduled_alloc(sim):
    """begin_slot + the configured scheduler's allocation (at least one new TB).

    PT-BR: begin_slot + a alocação do escalonador configurado (pelo menos um TB novo).
    """
    for _ in range(50):
        ctx = sim.begin_slot()
        a = sim.scheduler.allocate(ctx)
        mask = a.ue_rb_mask(sim.ues.serving_cell)
        new = mask.any(axis=1) & ~a.is_retx & (a.mcs >= 0)
        if new.any():
            return ctx, a, int(np.flatnonzero(new)[0])
        sim.end_slot(a)
    raise AssertionError("no new TB scheduled in 50 slots")


def test_interface_version_bumped():
    assert INTERFACE_VERSION == "1.10"


def test_allocation_error_is_value_error():
    assert issubclass(AllocationError, ValueError)


def test_missing_modcod_is_unknown_not_mcs():
    a = Allocation(
        rb_owner=np.zeros((1, 2), dtype=np.int32),
        mcs=np.array([0, 9], dtype=np.int16),
        layers=np.ones(2, dtype=np.int8),
        tbs_bits=np.zeros(2, dtype=np.int64),
        is_retx=np.zeros(2, dtype=bool),
    )
    assert np.all(a.modcod == -1)
    # the old fallback (modcod = mcs) is wrong for every MCS table
    # PT: a alternativa antiga (modcod = mcs) é errado para toda tabela MCS
    for t in (1, 2, 3):
        assert not np.array_equal(MCS_TO_MODCOD[t][:2], [0, 9])


def test_review_reproduction_missing_modcod_is_bit_exact(sim):
    """Review COR-01: drl_small, seed 3, the scheduler's allocation with and without ``modcod`` must give
    the same BLER (it was 0.106 vs 0.035 before the fix).

    PT-BR: Revisão COR-01: drl_small, semente 3, a alocação do escalonador com e sem ``modcod`` deve dar a mesma
    BLER (era 0,106 vs 0,035 antes da correção).
    """
    n = 60
    ref_bler, ref_ack, ref_mc = [], [], []
    _fresh(sim)
    for _ in range(n):
        r = sim.step()
        ref_bler.append(r.ue["bler"].copy())
        ref_ack.append(r.ue["ack"].copy())
        ref_mc.append(np.asarray(r.allocation.modcod).copy())
    _fresh(sim)
    for i in range(n):
        ctx = sim.begin_slot()
        r = sim.end_slot(_without_modcod(sim.scheduler.allocate(ctx)))
        np.testing.assert_array_equal(r.ue["bler"], ref_bler[i])
        np.testing.assert_array_equal(r.ue["ack"], ref_ack[i])
        sched = r.ue["scheduled"]
        np.testing.assert_array_equal(np.asarray(r.allocation.modcod)[sched], ref_mc[i][sched])
    assert np.mean(np.concatenate(ref_bler)[np.concatenate(ref_bler) > 0]) > 0  # something was simulated


def test_derived_modcod_does_not_mutate_caller(sim):
    _fresh(sim)
    _, a, u = _scheduled_alloc(sim)
    b = _without_modcod(a)
    r = sim.end_slot(b)
    assert np.all(b.modcod == -1)
    assert r.allocation is not b
    assert r.allocation.modcod[u] == MCS_TO_MODCOD[1][a.mcs[u]]


def test_explicit_modcod_equal_to_mcs_is_rejected(sim):
    """The v1.4 bug made explicit: ``modcod = mcs`` is the curve of another modulation/rate.

    PT-BR: O bug da v1.4 explícito: ``modcod = mcs`` é a curva de outra modulação/taxa.
    """
    _fresh(sim)
    _, a, _ = _scheduled_alloc(sim)
    b = dataclasses.replace(a, modcod=a.mcs.astype(np.int32))
    with pytest.raises(AllocationError, match="modcod"):
        sim.end_slot(b)


def test_modcod_mismatch_clamped(sim):
    _fresh(sim, mode="clamp")
    _, a, u = _scheduled_alloc(sim)
    b = dataclasses.replace(a, modcod=a.mcs.astype(np.int32))
    r = sim.end_slot(b)
    assert r.allocation.modcod[u] == MCS_TO_MODCOD[1][a.mcs[u]]
    assert r.extra["allocation_fixes"]["modcod"] >= 1


def test_inflated_tbs_rejected_in_strict(sim):
    _fresh(sim)
    _, a, u = _scheduled_alloc(sim)
    tbs = a.tbs_bits.copy()
    tbs[u] = tbs[u] * 10 + 1000
    with pytest.raises(AllocationError, match=r"38\.214"):
        sim.end_slot(dataclasses.replace(a, tbs_bits=tbs))


def test_inflated_tbs_with_mcs0_is_clamped(sim):
    """An agent declaring a huge TBS at MCS 0 gets the TS 38.214 TBS of MCS 0 (clamp) — the caller's
    allocation is untouched.

    PT-BR: Um agente que declara um TBS enorme com MCS 0 recebe o TBS da TS 38.214 do MCS 0 (clamp) — a alocação
    do chamador fica intacta.
    """
    _fresh(sim, mode="clamp")
    ctx, a, u = _scheduled_alloc(sim)
    mcs = a.mcs.copy()
    mcs[u] = 0
    tbs = a.tbs_bits.copy()
    tbs[u] = 10**7
    b = Allocation(
        rb_owner=a.rb_owner,
        mcs=mcs,
        layers=a.layers,
        tbs_bits=tbs,
        is_retx=a.is_retx,
        harq_proc=a.harq_proc,
        tb_id=a.tb_id,
    )
    mask = b.ue_rb_mask(sim.ues.serving_cell)
    ref = np.asarray(sim.la.tbs(mcs, mask, b.layers, ctx.csi))[u]
    r = sim.end_slot(b)
    assert 0 < r.ue["tbs_bits"][u] == ref < 10**7
    assert r.allocation.modcod[u] == MCS_TO_MODCOD[1][0]
    assert r.extra["allocation_fixes"]["tbs_bits"] == 1
    assert b.tbs_bits[u] == 10**7


def test_smaller_tbs_is_allowed(sim):
    _fresh(sim)
    _, a, u = _scheduled_alloc(sim)
    tbs = a.tbs_bits.copy()
    tbs[u] = max(tbs[u] // 2, 1)
    r = sim.end_slot(dataclasses.replace(a, tbs_bits=tbs))
    assert r.ue["tbs_bits"][u] == tbs[u]
    assert "allocation_fixes" not in r.extra


@pytest.mark.parametrize("mode", ["strict", "clamp"])
def test_mcs_outside_table_always_raises(sim, mode):
    _fresh(sim, mode=mode)
    _, a, u = _scheduled_alloc(sim)
    for bad in (29, 40):  # reserved row of table 1 / beyond the table
        # PT: linha reservada da tabela 1 / além da tabela
        mcs = a.mcs.copy()
        mcs[u] = bad
        with pytest.raises(AllocationError, match="MCS table"):
            validate_allocation(
                _without_modcod(dataclasses.replace(a, mcs=mcs)),
                sim.info,
                sim.ues.serving_cell,
                sim.la,
                sim._ctx.csi,
                sim._ctx.retx,
                mode,
            )
    sim.end_slot(a)


def test_mcs_below_minus_one_raises(sim):
    _fresh(sim)
    _, a, u = _scheduled_alloc(sim)
    mcs = a.mcs.copy()
    mcs[u] = -2
    with pytest.raises(AllocationError, match="mcs < -1"):
        sim.end_slot(dataclasses.replace(a, mcs=mcs))


def test_layers_above_rank_limit_raise(sim):
    _fresh(sim, mode="clamp")
    _, a, u = _scheduled_alloc(sim)
    layers = a.layers.copy()
    layers[u] = sim.info.max_layers + 1
    with pytest.raises(AllocationError, match="layers"):
        sim.end_slot(dataclasses.replace(a, layers=layers))


def test_scheduled_with_zero_layers_raise(sim):
    _fresh(sim)
    _, a, u = _scheduled_alloc(sim)
    layers = a.layers.copy()
    layers[u] = 0
    with pytest.raises(AllocationError, match="layers"):
        sim.end_slot(dataclasses.replace(a, layers=layers))


def test_unscheduled_tbs(sim):
    _fresh(sim)
    _, a, _ = _scheduled_alloc(sim)
    idle = np.flatnonzero(~a.ue_rb_mask(sim.ues.serving_cell).any(axis=1))[0]
    tbs = a.tbs_bits.copy()
    tbs[idle] = 5000
    b = dataclasses.replace(a, tbs_bits=tbs)
    with pytest.raises(AllocationError, match="unscheduled"):
        sim.end_slot(b)
    sim.allocation_check = "clamp"
    r = sim.end_slot(b)
    assert r.ue["tbs_bits"][idle] == 0 and r.extra["allocation_fixes"]["tbs_unscheduled"] == 1


def test_retx_without_pending_entry_raises(sim):
    _fresh(sim, mode="clamp")
    ctx, a, u = _scheduled_alloc(sim)
    assert ctx.retx.size == 0 or u not in set(np.asarray(ctx.retx.ue).tolist())
    is_retx = a.is_retx.copy()
    is_retx[u] = True
    with pytest.raises(AllocationError, match="retransmission"):
        sim.end_slot(dataclasses.replace(a, is_retx=is_retx))


def test_wrong_shapes_raise(sim):
    _fresh(sim)
    _, a, _ = _scheduled_alloc(sim)
    with pytest.raises(AllocationError, match="layers"):
        sim.end_slot(dataclasses.replace(a, layers=a.layers[:-1]))
    with pytest.raises(ValueError, match="rb_owner"):
        sim.end_slot(dataclasses.replace(a, rb_owner=a.rb_owner[:, :-1]))


def test_off_mode_keeps_v14_trust(sim):
    _fresh(sim, mode="off")
    _, a, u = _scheduled_alloc(sim)
    tbs = a.tbs_bits.copy()
    tbs[u] = tbs[u] * 3 + 100
    r = sim.end_slot(dataclasses.replace(a, tbs_bits=tbs))
    assert r.ue["tbs_bits"][u] == tbs[u]


def test_off_mode_still_derives_modcod(sim):
    _fresh(sim, mode="off")
    _, a, u = _scheduled_alloc(sim)
    r = sim.end_slot(_without_modcod(a))
    assert r.allocation.modcod[u] == MCS_TO_MODCOD[1][a.mcs[u]]


def test_invalid_policy(sim):
    _fresh(sim, mode="paranoid")
    with pytest.raises(ValueError, match="allocation_check"):
        sim.step()
    sim.allocation_check = "strict"


def test_scheduler_runs_are_unchanged_under_strict(sim):
    """Built-in schedulers satisfy the contract (strict raises otherwise), with retransmissions.

    PT-BR: Os escalonadores embutidos satisfazem o contrato (strict levantaria), com retransmissões.
    """
    _fresh(sim)
    n_retx = 0
    for _ in range(120):
        r = sim.step()
        n_retx += int(np.sum(r.ue["is_retx"] & r.ue["scheduled"]))
        assert "allocation_fixes" not in r.extra
    assert n_retx > 0


def test_shannon_la_minimal_unchanged():
    """``minimal`` (Shannon LA, mcs = -1, modcod -1 resolved by the abstraction) runs under strict.

    PT-BR: ``minimal`` (LA Shannon, mcs = -1, modcod -1 resolvido pela abstração) é executado sob strict.
    """
    s = Simulator("minimal", overrides={"simulation.n_slots": 5})
    for _ in range(5):
        r = s.step()
        assert np.all(np.asarray(r.allocation.modcod)[r.ue["scheduled"]] == -1)


# ---------------------------------------------------------------- COR-06 sparse-link cache key
class _Info:
    n_cells, n_ues, n_rb = 2, 3, 4


def _fo(cells, ues, version=None):
    return FadingOutput(gain=np.ones((len(cells), 4)), cells=cells, ues=ues, background=0.5, selection_version=version)


def test_sparse_cache_keyed_on_identity_with_reference():
    rx = np.ones((2, 3))
    cache: dict = {"version_now": 0}
    cells, ues = np.array([0, 1]), np.array([0, 1])
    RxPower(rx, _fo(cells, ues), _Info(), cache)
    s0 = cache["S"]
    assert cache["cells_ref"] is cells  # the reference keeps the id from being recycled
    # PT: a referência impede a reciclagem do id
    RxPower(rx, _fo(cells, ues), _Info(), cache)
    assert cache["S"] is s0  # same selection object: cache hit / PT: mesmo objeto de seleção: acerto de cache
    RxPower(rx, _fo(np.array([0, 1]), np.array([2, 1])), _Info(), cache)
    assert cache["S"] is not s0 and cache["S"][2, 0] == 1  # new array: recomputed / PT: array novo: recalculado


def test_sparse_cache_keyed_on_selection_version():
    rx = np.ones((2, 3))
    cache: dict = {"version_now": 0}
    cells, ues = np.array([0, 1]), np.array([0, 1])
    RxPower(rx, _fo(cells, ues, version=1), _Info(), cache)
    s0 = cache["S"]
    ues[0] = 2  # re-selection in place, announced by the version
    # PT: reseleção no lugar, anunciada pela versão
    RxPower(rx, _fo(cells, ues, version=2), _Info(), cache)
    assert cache["S"] is not s0 and cache["S"][2, 0] == 1
    s1 = cache["S"]
    RxPower(rx, _fo(cells.copy(), ues.copy(), version=2), _Info(), cache)
    assert cache["S"] is s1  # same version: hit even with a new array / PT: mesma versão: acerto mesmo com array novo


def test_tbs_without_mcs_is_not_bounded():
    """Shannon LA (mcs = -1): the TBS is the rate decision itself (an RL ``la_offset`` may bias it); it is
    not bounded by ``la.tbs`` with the nominal offset.

    PT-BR: LA Shannon (mcs = -1): o TBS é a própria decisão de taxa (um ``la_offset`` de RL pode enviesá-lo); ele
    não é limitado por ``la.tbs`` com o offset nominal.
    """
    s = Simulator("minimal", overrides={"simulation.n_slots": 3})
    ctx = s.begin_slot()
    a = s.scheduler.allocate(ctx)
    u = int(np.flatnonzero(a.ue_rb_mask(s.ues.serving_cell).any(axis=1))[0])
    tbs = a.tbs_bits.copy()
    tbs[u] += 100
    r = s.end_slot(dataclasses.replace(a, tbs_bits=tbs))
    assert r.ue["tbs_bits"][u] == tbs[u]
