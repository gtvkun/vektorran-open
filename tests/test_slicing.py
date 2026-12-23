"""RAN slicing (docs/specs/slicing.md): config, allocators, the sliced scheduler, KPIs and RL blocks.

PT-BR: Fatiamento da RAN (docs/specs/slicing.md): config, alocadores, o escalonador fatiado, KPIs e blocos de RL.
"""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.core import registry
from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.slicing.allocators import _water_fill
from vektorran.slicing.model import SliceBudget, SliceState, SliceTable, quota_from_shares
from vektorran.slicing.scheduler import SlicedScheduler
from vektorran.testing import assert_contracts
from vektorran.testing.fixtures import make_context, make_info

N_SLOTS = 40
# minimal (21 cells, 5 UEs per cell, 10 MHz at 15 kHz = 52 PRB, full buffer), fewer slots
# PT: minimal (21 células, 5 UEs por célula, 10 MHz a 15 kHz = 52 PRB, buffer cheio), menos slots
BASE = {"simulation.n_slots": N_SLOTS, "results.record": True}


def _run(overrides: dict, n: int = N_SLOTS, scenario: str = "minimal") -> tuple[Simulator, list]:
    sim = Simulator(scenario, overrides={**BASE, **overrides})
    reports = []
    sim.add_observer(reports.append)
    sim.run(n)
    return sim, reports


def _slices(*slices: dict, allocator: object = "static", **kw: object) -> dict:
    return {"slicing": {"slices": list(slices), "allocator": allocator, **kw}}


def _ues_of_cells(sim: Simulator, k: int) -> list[int]:
    """The first ``k`` UEs (by index) of every cell. PT-BR: Os primeiros ``k`` UEs (por índice) de toda célula."""
    serv = sim.ues.serving_cell
    out: list[int] = []
    for c in range(sim.info.n_cells):
        out += [int(u) for u in np.flatnonzero(serv == c)[:k]]
    return sorted(out)


# ============================================ config / PT: configuração
@pytest.mark.parametrize(
    "bad, msg",
    [
        ({"slices": [{"name": "a", "min_ratio": 0.7}, {"name": "b", "min_ratio": 0.5}]}, "min_ratio"),
        ({"slices": [{"name": "a", "min_ratio": 0.1, "dedicated_ratio": 0.2}]}, "dedicated_ratio <= min_ratio"),
        ({"slices": [{"name": "a"}, {"name": "a"}]}, "unique"),
        ({"slices": [{"name": "a"}], "default_slice": "z"}, "default_slice"),
        ({"slices": [{"name": "a"}], "allocator": "nope"}, "nope"),
        ({"slices": [{"name": "a", "scheduler": "nope"}]}, "nope"),
        ({"slices": []}, "at least 1"),
    ],
)
def test_config_rejects_invalid_slicing(bad, msg):
    with pytest.raises(ValueError, match=msg):
        load_scenario("minimal", {"slicing": bad})


def test_config_rejects_ul_and_double_slicing():
    with pytest.raises(ValueError, match="downlink"):
        load_scenario("minimal", {"link": "ul", "slicing": {"slices": [{"name": "a"}]}})
    with pytest.raises(ValueError, match="either"):
        load_scenario("minimal", {"mac.scheduler": "sliced", "slicing": {"slices": [{"name": "a"}]}})


def test_config_resolved_and_sst():
    cfg = load_scenario("minimal")
    assert "slicing" not in cfg.resolved()  # no new key without slicing / PT: nenhuma chave nova sem fatiamento
    cfg = load_scenario(
        "minimal", _slices({"name": "u", "type": "URLLC", "sd": "00A1B2"}, {"name": "m", "type": "mMTC"})
    )
    d = cfg.resolved()["slicing"]
    assert [s["sst"] for s in d["slices"]] == [2, 3]  # TS 23.501 Table 5.15.2.2-1 / PT: Tabela 5.15.2.2-1
    again = load_scenario(cfg.resolved())
    assert again.slicing == cfg.slicing
    t = SliceTable.from_configs(cfg.slicing.slices)
    assert t.snssai(0) == "2-00A1B2" and t.snssai(1) == "3"


# ============================================ model / allocators / PT: modelo / alocadores
def test_quota_from_shares_rounding():
    rng = np.random.default_rng(0)
    for _ in range(50):
        sh = rng.dirichlet(np.ones(4), size=3) * rng.uniform(0.2, 1.3)
        q = quota_from_shares(sh, 51)
        tot = np.minimum(sh.sum(axis=1), 1.0)
        assert np.all(q.sum(axis=1) == np.floor(tot * 51 + 1e-9))
        norm = sh / np.maximum(sh.sum(axis=1, keepdims=True), 1.0)
        assert np.all(np.abs(q - norm * 51) < 1.0 + 1e-9)
    assert np.array_equal(quota_from_shares(np.array([[0.5, 0.5]]), 24), [[12, 12]])
    assert np.array_equal(quota_from_shares(np.array([[np.nan, -1.0]]), 24), [[0, 0]])


def test_water_fill():
    q = _water_fill(np.array([2, 0, 0]), np.array([10, 3, 100]), np.array([1.0, 1.0, 2.0]), 20)
    assert q.sum() == 20 and q[1] == 3 and q[0] <= 10 and q[2] >= q[0]
    assert np.array_equal(_water_fill(np.array([1, 1]), np.array([1, 2]), np.ones(2), 10), [1, 2])


def test_budget_check():
    ok = SliceBudget(quota=np.array([[3, 2]]), cap=np.array([[5, 2]]), dedicated=np.array([[1, 0]]))
    ok.check(5, (1, 2))
    for q, c, d in (([[3, 3]], [[5, 5]], [[0, 0]]), ([[2, 2]], [[1, 2]], [[0, 0]]), ([[2, 2]], [[2, 2]], [[3, 0]])):
        with pytest.raises(ValueError):
            SliceBudget(quota=np.array(q), cap=np.array(c), dedicated=np.array(d)).check(5)


def _state(table: SliceTable, n_rb: int = 20, **kw: np.ndarray) -> SliceState:
    shape = (1, table.n)
    base = {
        "n_ues": np.full(shape, 3),
        "n_active": np.full(shape, 3),
        "demand_bits": np.full(shape, np.inf),
        "bits_per_prb": np.full(shape, 100.0),
        "hol_max_s": np.zeros(shape),
        "share_ewma": np.full(shape, 0.5),
        "served_ewma_bps": np.zeros(shape),
    }
    base.update(kw)
    return SliceState(slot=0, n_rb=n_rb, slot_duration_s=1e-3, table=table, **base)


def test_rrm_policy_budget_follows_ratios():
    t = SliceTable.from_configs(
        [
            {"name": "a", "min_ratio": 0.5, "max_ratio": 0.8, "dedicated_ratio": 0.25},
            {"name": "b", "min_ratio": 0.3, "max_ratio": 0.6},
        ]
    )
    b = registry.create("slice_allocator", "rrm_policy").budgets(0, _state(t), np.random.default_rng(0))
    assert b.quota.tolist() == [[10, 6]] and b.cap.tolist() == [[16, 12]] and b.dedicated.tolist() == [[5, 0]]


def test_sla_dynamic_priority_under_overload_and_gbr():
    t = SliceTable.from_configs(
        [
            {"name": "embb", "thpt_per_ue_bps": 5e5, "min_ratio": 0.1},
            {
                "name": "urllc",
                "type": "URLLC",
                "priority": 1,
                "thpt_per_ue_bps": 1e6,
                "dedicated_ratio": 0.1,
                "min_ratio": 0.1,
            },
        ]
    )
    a = registry.create("slice_allocator", "sla_dynamic")
    a.reset(make_info())
    # GBR in PRBs: embb 3 UE · 5e5 · 1e-3 / 100 = 15, urllc 3 · 1e6 · 1e-3 / 100 = 30 → overload of 20 PRB
    # PT: GBR em PRBs: embb 15, urllc 30 → sobrecarga de 20 PRB
    b = a.budgets(0, _state(t), np.random.default_rng(0))
    assert b.quota.tolist() == [[0, 20]]  # higher priority first / PT: maior prioridade primeiro
    # light GBR: both get their target, the rest is shared by weight / EWMA share
    # PT: GBR leve: as duas recebem a meta, o resto é dividido por peso / fração EWMA
    st = _state(t, n_ues=np.array([[1, 1]]), n_active=np.array([[1, 1]]), share_ewma=np.array([[0.8, 0.2]]))
    b = a.budgets(0, st, np.random.default_rng(0))
    assert b.quota.sum() == 20 and b.quota[0, 0] >= 5 and b.quota[0, 1] >= 10 and b.quota[0, 1] > b.quota[0, 0]
    # idle slices keep only their dedicated PRBs / PT: fatias ociosas mantêm só os PRBs dedicados
    st = _state(t, n_active=np.zeros((1, 2), dtype=int), demand_bits=np.zeros((1, 2)))
    assert a.budgets(0, st, np.random.default_rng(0)).quota.tolist() == [[0, 2]]


def test_sla_dynamic_urgency_boost():
    t = SliceTable.from_configs(
        [{"name": "a"}, {"name": "u", "type": "URLLC", "thpt_per_ue_bps": 2e5, "max_delay_ms": 10.0}]
    )
    a = registry.create("slice_allocator", "sla_dynamic", {"urgency_boost": 2.0, "urgency_threshold": 0.5})
    a.reset(make_info())
    calm = a.budgets(0, _state(t, hol_max_s=np.array([[0.0, 0.001]])), np.random.default_rng(0)).quota[0, 1]
    late = a.budgets(0, _state(t, hol_max_s=np.array([[0.0, 0.009]])), np.random.default_rng(0)).quota[0, 1]
    assert late > calm


@pytest.mark.parametrize("name", ["static", "rrm_policy", "sla_dynamic", "external"])
def test_slice_allocator_contracts(name):
    assert_contracts("slice_allocator", name)


@pytest.mark.parametrize(
    "kind, name",
    [
        ("scheduler", "sliced"),
        ("metric", "slicing"),
        ("action", "slice_shares"),
        ("observation", "slice_features"),
        ("reward", "slice_sla"),
    ],
)
def test_component_contracts(kind, name):
    if kind in ("action", "observation"):
        pytest.importorskip("gymnasium")
    assert_contracts(kind, name)


# ============================================ scheduler (unit) / PT: escalonador (unitário)
def test_slice_mapping_precedence():
    info = make_info(n_cells=1, n_ues=6)
    s = SlicedScheduler(
        slices=[
            {"name": "d"},
            {"name": "q", "five_qi": [85]},
            {"name": "g", "groups": ["video", 0]},
            {"name": "x", "ues": [5]},
        ],
        default_slice="d",
        group_names=["voip", "video"],
    )
    s.reset(info)
    ctx = make_context(info)
    ctx.qos.five_qi[:] = [9, 85, 85, 9, 9, 85]
    ctx.qos.group = np.array([2, 2, 1, 0, 2, 1], dtype=np.int32)
    assert s.slice_of(ctx).tolist() == [0, 1, 2, 2, 0, 3]
    bad = SlicedScheduler(slices=[{"name": "a", "groups": ["zzz"]}])
    bad.reset(info)
    with pytest.raises(ValueError, match="unknown traffic group"):
        bad.slice_of(ctx)


def test_inner_scheduler_must_be_metric():
    with pytest.raises(ValueError, match="metric scheduler"):
        SlicedScheduler(slices=[{"name": "a", "scheduler": {"name": "mu_sus"}}])


def test_regions_retx_and_cells_restriction():
    info = make_info(n_cells=3, n_ues=12, n_rb=8)
    sched = SlicedScheduler(
        slices=[{"name": "a", "ues": [0, 3, 6, 9], "share": 0.25}, {"name": "b", "share": 0.75}],
    )
    sched.reset(info)
    ctx = make_context(info, seed=1, p_empty=0.0)
    alloc = sched.allocate(ctx)
    sl = sched.slice_of(ctx)
    # slice a owns PRBs 0-1 of every cell, slice b PRBs 2-7 (hard partition)
    # PT: a fatia a possui os PRBs 0-1 de toda célula, a fatia b os PRBs 2-7 (partição rígida)
    own = alloc.rb_owner
    assert np.all(sl[own[:, :2][own[:, :2] >= 0]] == 0) and np.all(sl[own[:, 2:][own[:, 2:] >= 0]] == 1)
    part = sched.allocate(ctx, cells=[1])
    assert np.all(part.rb_owner[[0, 2]] == -1) and np.array_equal(part.rb_owner[1], alloc.rb_owner[1])


# ============================================ engine / PT: motor
@pytest.mark.parametrize("inner", ["proportional_fair", "round_robin"])
def test_single_slice_is_bit_exact(inner):
    """One slice with every PRB reproduces the plain scheduler exactly (same allocations, same results).

    PT-BR: Uma fatia com todos os PRBs reproduz exatamente o escalonador simples (mesmas alocações e resultados).
    """
    plain, rp = _run({"mac.scheduler": inner})
    sliced, rs = _run({"mac.scheduler": inner, **_slices({"name": "all", "share": 1.0})})
    assert isinstance(sliced.scheduler, SlicedScheduler)
    for a, b in zip(rp, rs, strict=True):
        assert np.array_equal(a.allocation.rb_owner, b.allocation.rb_owner)
        assert np.array_equal(a.ue["served_bits"], b.ue["served_bits"])
    assert plain.summary() == {k: v for k, v in sliced.summary().items() if not k.startswith("slic")}


def test_static_shares_respected_exactly():
    probe = Simulator("minimal", overrides=BASE)
    a_ues = _ues_of_cells(probe, 2)
    sim, reps = _run(_slices({"name": "a", "ues": a_ues, "share": 0.3}, {"name": "b", "share": 0.7}))
    n_rb = sim.info.n_rb
    q = quota_from_shares(np.array([[0.3, 0.7]]), n_rb)[0]
    for r in reps:
        st = r.extra["slicing"]
        assert np.array_equal(st.quota, np.broadcast_to(q, st.quota.shape))
        # full buffer: every quota PRB of a slice with UEs in the cell is used, none of the others
        # PT: buffer cheio: todo PRB da cota de uma fatia com UEs na célula é usado, nenhum dos outros
        assert st.active.any()
        assert np.array_equal(st.prb, np.where(st.active, st.quota, 0))
        assert np.all(st.guarantee[st.active] == 1.0)


def test_unused_prbs_redistributed_and_dedicated_kept():
    # slice b has no UE: rrm_policy lends its prioritized PRBs to a, keeps the dedicated ones idle
    # PT: a fatia b não tem UE: rrm_policy empresta os seus PRBs priorizados à a e deixa os dedicados ociosos
    sim, reps = _run(
        _slices(
            {"name": "a", "min_ratio": 0.4},
            {"name": "b", "ues": [], "min_ratio": 0.5, "dedicated_ratio": 0.2},
            allocator="rrm_policy",
        )
    )
    n_rb = sim.info.n_rb
    ded = int(np.floor(0.2 * n_rb))
    for r in reps:
        st = r.extra["slicing"]
        assert np.all(st.prb[:, 1] == 0)
        assert np.all(st.prb[:, 0] == n_rb - ded)
        assert np.all(np.asarray(r.cell["rb_used"]) == n_rb - ded)


def test_max_ratio_cap_respected():
    sim, reps = _run(
        _slices(
            {"name": "a", "min_ratio": 0.2, "max_ratio": 0.6},
            {"name": "b", "ues": [], "max_ratio": 1.0},
            allocator="rrm_policy",
        )
    )
    cap = int(np.floor(0.6 * sim.info.n_rb))
    assert all(np.all(r.extra["slicing"].prb[:, 0] == cap) for r in reps)


def test_isolation_against_the_load_of_another_slice():
    """With a 50 % minimum ratio, tenant a keeps half the PRBs however many UEs tenant b adds; without slicing
    its PRB share falls with the number of competitors (proportional fair).

    PT-BR: Com razão mínima de 50 %, o tenant a mantém metade dos PRBs por mais UEs que o tenant b acrescente; sem
    fatiamento a sua fração de PRBs cai com o número de concorrentes (proportional fair).
    """
    shares = {}
    for k_ues in (2, 8):
        ov = {"deployment.params.ue_per_cell": k_ues + 1}
        probe = Simulator("minimal", overrides={**BASE, **ov})
        a_ues = _ues_of_cells(probe, 1)
        sl = _slices(
            {"name": "a", "ues": a_ues, "min_ratio": 0.5}, {"name": "b", "min_ratio": 0.5}, allocator="rrm_policy"
        )
        sim, reps = _run({**ov, **sl}, n=60)
        quota = int(np.floor(0.5 * sim.info.n_rb))
        for r in reps:
            st = r.extra["slicing"]
            assert np.all(st.prb[st.active[:, 0], 0] >= quota)  # its guarantee, whatever b does / PT: a garantia
        plain, reps = _run(ov, n=60)
        is_a = np.isin(np.arange(plain.info.n_ues), a_ues)
        prb_a = np.mean([np.asarray(r.ue["n_rb"])[is_a].sum() for r in reps[20:]])
        shares[k_ues] = prb_a / (plain.info.n_cells * plain.info.n_rb)
    assert shares[8] < 0.75 * shares[2]  # without slicing, a loses PRBs to b / PT: sem fatiamento, a perde PRBs


def test_engine_kpis_and_metric():
    sim, reps = _run(
        {
            "metrics": ["throughput", "slicing"],
            **_slices(
                {"name": "a", "ues": [0, 1, 2], "thpt_per_ue_bps": 1e12, "max_delay_ms": 1.0},
                {"name": "b", "weight": 2.0},
                allocator="sla_dynamic",
            ),
        }
    )
    st = reps[-1].extra["slicing"]
    assert st.names == ["a", "b"] and st.prb.shape == (sim.info.n_cells, 2)
    assert np.all(st.violated[:, 0] == st.active[:, 0])  # 1 Tbit/s target never met / PT: meta nunca cumprida
    s = sim.summary()
    assert s["slicing_slots"] == N_SLOTS
    assert s["slice_a_sla_violation_rate"] == pytest.approx(1.0)
    assert 0.0 <= s["slice_b_prb_util"] <= 1.0 and s["slice_b_isolation"] <= 1.0
    tot = s["slice_a_tput_mbps"] + s["slice_b_tput_mbps"]
    assert tot == pytest.approx(s["sum_tput_mbps"], rel=1e-9)


def test_catalog_scenario_runs():
    sim = Simulator("slicing_embb_urllc", overrides={"simulation.n_slots": 30, "deployment.params.n_rings": 0})
    sim.run(30)
    s = sim.summary()
    assert s["slicing_slots"] == 30 and "slice_urllc_hol_delay_ms" in s
    sched = sim.scheduler
    assert isinstance(sched, SlicedScheduler) and sched.allocator is sim.components["slicing.allocator"]
    sl = sched.slice_of(sim.begin_slot())
    assert np.array_equal(sl == 1, np.asarray(sim.traffic.group) == 1)  # groups by name / PT: grupos por nome


# ============================================ RL / PT: RL
def _core(**kw):
    pytest.importorskip("gymnasium")
    from vektorran.rl.core import SchedulingCore

    return SchedulingCore(
        "drl_slicing",
        warmup_slots=10,
        episode_slots=20,
        overrides={"deployment.params.n_rings": 0},
        **kw,
    )


def test_rl_slice_shares_command_the_agent_cell():

    core = _core(decision_period=1)
    obs, _ = core.reset(seed=2)
    space = core.observation_space()
    assert space.contains(obs[0]) and obs[0].shape == (2, 8)
    act = np.array([0.5, -0.5], dtype=np.float32)
    obs, rew, _, info = core.step([act])
    sched = core.sim.scheduler
    sh = core.action.shares(act)
    q = quota_from_shares(sh[None, :], core.sim.info.n_rb)[0]
    assert np.array_equal(sched.budget.quota[0], q)
    # the other cells keep the initial (equal) shares / PT: as outras células mantêm as frações iniciais (iguais)
    eq = quota_from_shares(np.array([[0.5, 0.5]]), core.sim.info.n_rb)[0]
    assert all(np.array_equal(sched.budget.quota[c], eq) for c in range(1, core.sim.info.n_cells))
    assert 0.0 <= info["reward_terms"]["slice_sla"] <= 1.0 and np.isfinite(rew).all()
    assert space.contains(obs[0])


def test_rl_slice_shares_from_allocation_and_neutral():
    core = _core()
    core.reset(seed=0)
    a = core.action
    assert np.allclose(a.shares(a.neutral()), 0.5)
    ctx = core.ctx
    alloc = core.sim.scheduler.allocate(ctx)
    v = core.views[0]
    eq = a.from_allocation(alloc, ctx, v)
    assert eq.shape == (2,) and np.all(np.abs(eq) <= 1.0)


def test_rl_slicing_needs_external_allocator():
    pytest.importorskip("gymnasium")
    from vektorran.rl.core import SchedulingCore

    with pytest.raises(ValueError, match="external"):
        SchedulingCore(
            "drl_slicing",
            warmup_slots=1,
            overrides={"deployment.params.n_rings": 0, "slicing.allocator": "static"},
        )
    with pytest.raises(ValueError, match="slicing"):
        SchedulingCore("drl_small", action="slice_shares", warmup_slots=1, overrides={"deployment.params.n_rings": 0})
