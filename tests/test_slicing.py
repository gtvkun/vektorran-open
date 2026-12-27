"""RAN slicing (docs/specs/slicing.md): config, allocators, the sliced scheduler, KPIs and RL blocks.

PT-BR: Fatiamento da RAN (docs/specs/slicing.md): config, alocadores, o escalonador fatiado, KPIs e blocos de RL.
"""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.core import registry
from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.slicing.allocators import SliceAllocatorBase, _water_fill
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
    """The first ``k`` UEs (by index) of every cell.

    PT-BR: Os primeiros ``k`` UEs (por índice) de toda célula.
    """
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
    for bad in ([[np.nan, 0.5]], [[-1.0, 0.5]], [[np.inf, 0.0]]):
        with pytest.raises(ValueError, match="finite"):
            quota_from_shares(np.array(bad), 24)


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
    # every slice keeps its min_ratio PRBs (2), the rest goes to the higher priority first
    # PT: toda fatia mantém os seus PRBs de min_ratio (2), o resto vai primeiro para a maior prioridade
    assert b.quota.tolist() == [[2, 18]]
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
    with pytest.raises(ValueError, match="unknown traffic group"):
        bad.reset(info)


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
    q = quota_from_shares(sh[None, :], core.sim.info.n_rb)
    # projected onto the RRM-policy bounds of the slices (min 0.3 each) / PT: projetada nos limites (mín 0,3 cada)
    q = SliceAllocatorBase.feasible(sched.last_state, np.broadcast_to(q, sched.budget.quota.shape))[0]
    assert np.array_equal(sched.budget.quota[0], q) and sched.budget.quota[0].tolist() == [17, 7]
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


# ============================================ critic fixes / PT: correções da revisão
@pytest.mark.parametrize(
    "bad, msg",
    [
        ({"slices": [{"name": "a", "ues": [0, 1]}, {"name": "b", "ues": [1, 2]}]}, "UE 1 is listed"),
        ({"slices": [{"name": "a", "ues": [-1]}]}, ">= 0"),
        ({"slices": [{"name": "a", "share": 0.8, "max_ratio": 0.5}, {"name": "b"}]}, "outside"),
        ({"slices": [{"name": "a", "share": 0.1, "min_ratio": 0.5}, {"name": "b"}]}, "outside"),
        ({"slices": [{"name": "a", "type": "URLLC", "sst": 1}]}, "does not match"),
        ({"slices": [{"name": "a", "type": "custom"}]}, "explicit sst"),
        ({"slices": [{"name": "a", "sd": "00000A"}, {"name": "b", "sd": "00000a"}]}, "duplicate S-NSSAI"),
        ({"slices": [{"name": "a b"}]}, "pattern"),
        ({"slices": [{"name": "a", "scheduler": "mu_sus"}]}, "cannot schedule inside a slice"),
        ({"slices": [{"name": "a", "scheduler": "sliced"}]}, "cannot schedule inside a slice"),
        (
            {"slices": [{"name": "a"}, {"name": "b"}], "allocator": {"name": "external", "params": {"initial": [1]}}},
            "initial needs 2",
        ),
        (
            {
                "slices": [{"name": "a"}, {"name": "b"}],
                "allocator": {"name": "external", "params": {"initial": [-1, 2]}},
            },
            ">= 0",
        ),
    ],
)
def test_config_rejects_more(bad, msg):
    with pytest.raises(ValueError, match=msg):
        load_scenario("minimal", {"slicing": bad})


def test_config_scheduler_of_slices_and_snssai():
    with pytest.raises(ValueError, match="cannot schedule inside a slice"):
        load_scenario("minimal", {"mac.scheduler": "mu_sus", "slicing": {"slices": [{"name": "a"}]}})
    cfg = load_scenario(
        "minimal", {"slicing": {"slices": [{"name": "a"}, {"name": "b"}, {"name": "u", "type": "URLLC"}]}}
    )
    t = SliceTable.from_configs(cfg.slicing.slices)
    # two eMBB slices get distinct SDs; the URLLC one keeps SST 2 alone / PT: duas eMBB recebem SDs distintos
    assert [t.snssai(s) for s in range(3)] == ["1-000001", "1-000002", "2"]
    assert load_scenario("minimal", {"slicing": {"slices": [{"name": "m", "type": "MIoT"}]}}).slicing.slices[0].sst == 3
    with pytest.warns(UserWarning, match="only the downlink"):
        load_scenario("minimal", {"link": "both", "slicing": {"slices": [{"name": "a"}]}})


def test_reset_checks_ue_range_and_groups():
    with pytest.raises(ValueError, match="out of range"):
        Simulator("minimal", overrides={"slicing": {"slices": [{"name": "a", "ues": [10**6]}, {"name": "b"}]}})
    with pytest.raises(ValueError, match="unknown traffic group"):
        Simulator("minimal", overrides={"slicing": {"slices": [{"name": "a", "groups": ["zzz"]}, {"name": "b"}]}})


def test_explicit_empty_slice_and_unmatched_mapping_warning():
    _sim, reps = _run(_slices({"name": "urllc", "ues": []}, {"name": "embb"}), n=3)
    assert np.all(reps[-1].extra["slicing"].ue_slice == 1)  # ues: [] is an empty slice / PT: fatia vazia
    with pytest.warns(UserWarning, match="matches no UE"):
        _run(_slices({"name": "embb"}, {"name": "urllc", "five_qi": [200]}), n=2)


def test_static_and_external_respect_rrm_bounds():
    sl = ({"name": "a", "min_ratio": 0.5, "dedicated_ratio": 0.3}, {"name": "b", "max_ratio": 0.2})
    for alloc in ({"name": "external", "params": {"initial": [0.0, 1.0], "share_unused": True}}, "static"):
        sim, reps = _run(_slices(*sl, allocator=alloc), n=3)
        n = sim.info.n_rb
        st = reps[-1].extra["slicing"]
        assert np.all(st.quota[:, 0] >= int(0.5 * n)) and np.all(st.quota[:, 1] <= int(0.2 * n))
        assert np.all(st.cap[:, 1] <= int(0.2 * n)) and np.all(st.dedicated[:, 0] >= int(0.3 * n))
        assert np.all(st.prb[:, 1] <= int(0.2 * n))


def test_external_set_shares_validation():
    a = registry.create("slice_allocator", "external")
    a.reset(make_info(n_cells=2))
    for cell, sh in ((5, [0.5, 0.5]), (0, [np.nan, 0.5]), (0, [-0.1, 1.0]), (0, [[0.5, 0.5]])):
        with pytest.raises(ValueError):
            a.set_shares(cell, sh)


def _stale_retx(sim: Simulator, age: int) -> int:
    r = sim.harq.pending_retx(sim.slot)
    return int(np.sum(sim.slot - np.asarray(r.t_first_tx) > age))


@pytest.mark.parametrize("mode", ["adaptive", "non_adaptive"])
def test_retx_larger_than_the_slice_quota_is_served(mode):
    """A 6-PRB retransmission of a slice whose hard quota is now 2 PRBs is served this slot (B1 regression):
    adaptive — the slice borrows PRBs of the other slice; non-adaptive — on its original PRBs.

    PT-BR: Uma retransmissão de 6 PRBs de uma fatia cuja cota rígida agora é 2 PRBs é servida neste slot (regressão
    B1): adaptativa — a fatia toma PRBs emprestados da outra; não adaptativa — nos seus PRBs originais.
    """
    from vektorran.core.interfaces.phy import RetxList

    info = make_info(n_cells=1, n_ues=4, n_rb=10)
    rbs = np.zeros((1, 10), dtype=bool)
    rbs[0, :6] = True  # inside the region of slice a / PT: dentro da região da fatia a
    one = lambda v: np.array([v], dtype=np.int64)  # noqa: E731
    retx = RetxList(one(2), one(0), one(7), one(3000), one(5), one(0), one(1), one(6), rbs, one(1), one(1), one(-20))
    ctx = make_context(info, seed=3, p_empty=0.0, retx=retx)
    sched = SlicedScheduler(
        slices=[{"name": "a", "ues": [0, 1], "share": 0.8}, {"name": "b", "ues": [2, 3], "share": 0.2}],
        retx_mode=mode,
    )
    sched.reset(info)
    alloc = sched.allocate(ctx)
    assert alloc.is_retx[2] and int(np.sum(alloc.rb_owner[0] == 2)) == 6
    if mode == "non_adaptive":
        assert np.all(alloc.rb_owner[0, :6] == 2)
    # the KPI budget is the effective one / PT: o orçamento do KPI é o efetivo
    assert sched._rec["budget"].quota[0, 1] >= 6 or mode == "non_adaptive"


def test_retx_never_starve_after_share_change():
    """Integration: shrink a slice under load and back; no retransmission is left pending for long.

    PT-BR: Integração: encolhe uma fatia sob carga e volta; nenhuma retransmissão fica pendente por muito tempo.
    """
    ov = {
        "slicing": {
            "slices": [{"name": "a", "ues": list(range(0, 84, 2))}, {"name": "b"}],
            "allocator": {"name": "external", "params": {"share_unused": False, "initial": [0.9, 0.1]}},
        },
    }
    sim = Simulator("drl_small", overrides=ov)
    sc = sim.scheduler
    sim.run(30)
    sc.allocator.set_shares(None, [0.05, 0.95])
    sim.run(60)
    sc.allocator.set_shares(None, [0.9, 0.1])
    sim.run(100)
    assert _stale_retx(sim, 60) == 0


def test_zero_ue_slice_restriction_is_exact():
    """With every UE in one slice (no stand-in UE), the slice scheduler on its region equals the plain scheduler
    restricted to those PRBs (M4 regression).

    PT-BR: Com todo UE numa fatia (sem UE substituto), o escalonador da fatia na sua região é igual ao escalonador
    simples restrito a esses PRBs (regressão M4).
    """
    info = make_info(n_cells=1, n_ues=4, n_rb=8)
    for seed in range(40):
        buf = np.random.default_rng(seed).uniform(50, 3000, 4)
        ctx = make_context(info, seed=seed, p_empty=0.0, buffer_bits=buf)
        sched = SlicedScheduler(slices=[{"name": "a", "share": 0.5}, {"name": "b", "ues": [], "share": 0.5}])
        sched.reset(info)
        own = sched.allocate(ctx).rb_owner
        pf = registry.create("scheduler", "proportional_fair")
        pf.reset(info)
        pf.rb_allowed = np.r_[np.ones(4, bool), np.zeros(4, bool)][None, :]
        assert np.array_equal(own, pf.allocate(ctx).rb_owner)


def test_equal_priority_pool_split_by_weight():
    ev = list(range(0, 105, 2))
    _sim, reps = _run(
        _slices({"name": "a", "ues": ev, "weight": 3.0}, {"name": "b", "weight": 1.0}, allocator="rrm_policy"), n=5
    )
    st = reps[-1].extra["slicing"]
    both = st.active.all(axis=1)
    ratio = st.prb[both, 0].sum() / max(st.prb[both, 1].sum(), 1)
    assert 2.5 < ratio < 3.5


def test_allocator_stream_and_direct_sliced_scheduler():
    sim = Simulator("minimal", overrides={**BASE, **_slices({"name": "a"})})
    assert sim.scheduler._alloc_rng is sim.rng.get("slicing")
    direct = Simulator(
        "slicing_embb_urllc",
        overrides={
            "simulation.n_slots": 5,
            "deployment.params.n_rings": 0,
            "slicing": None,
            "mac.scheduler": {
                "name": "sliced",
                "params": {"slices": [{"name": "e"}, {"name": "u", "groups": ["urllc"]}]},
            },
        },
    )
    direct.run(5)
    assert direct.scheduler.params.group_names == ["embb", "urllc"]


def test_slice_sla_weights_validated():
    with pytest.raises(ValueError, match=">= 0"):
        registry.create("reward", "slice_sla", {"weights": [1.0, -1.0]})


def test_rl_rejects_non_slice_action_on_slicing():
    pytest.importorskip("gymnasium")
    from vektorran.rl.core import SchedulingCore

    with pytest.raises(ValueError, match="slice budgets"):
        SchedulingCore("drl_slicing", action="scores", warmup_slots=1, overrides={"deployment.params.n_rings": 0})


def test_rl_sliced_scheduler_runs_once_per_slot():
    """With agent and non-agent cells the slice schedulers' post_allocate runs once per slot.

    PT-BR: Com células agente e não agente o post_allocate dos escalonadores das fatias é executado uma vez por slot.
    """
    core = _core(decision_period=1)
    core.reset(seed=1)
    sched = core.sim.scheduler
    assert core.sim.info.n_cells > len(core.agent_cells)
    calls: list[int] = []
    inner = sched.schedulers[0]
    orig = inner.post_allocate
    inner.post_allocate = lambda ctx, alloc: (calls.append(int(ctx.slot)), orig(ctx, alloc))[1]
    for _ in range(4):
        core.step([core.action.neutral()])
    assert len(calls) == 4 and len(set(calls)) == 4


def test_period_slots_with_handover():
    ov = {
        "simulation.n_slots": 800,
        "deployment.params.ue_per_cell": 2,
        "mobility.params.speed_groups_kmh": [300.0, 400.0, 500.0],
        "slicing": {
            "slices": [{"name": "a", "ues": list(range(0, 114, 2)), "min_ratio": 0.4}, {"name": "b", "min_ratio": 0.4}],
            "allocator": "sla_dynamic",
            "period_slots": 7,
        },
    }
    sim = Simulator("3gpp_uma_mobility", overrides=ov)
    serv0 = sim.ues.serving_cell.copy()
    decided: list[int] = []
    reps: list = []
    sim.add_observer(lambda r: (reps.append(r.extra["slicing"]), decided.append(sim.scheduler._budget_slot)))
    sim.run(800)
    assert np.any(sim.ues.serving_cell != serv0)  # handovers happened / PT: houve handovers
    assert all(d % 7 == 0 for d in decided)
    assert all(np.all(st.prb <= st.cap) for st in reps)
    assert _stale_retx(sim, 100) == 0


def test_study_jobs_with_and_without_slicing():
    from vektorran.studies.runner import Variant, make_jobs

    jobs, _, _ = make_jobs("minimal", [Variant("pf", {"mac.scheduler": "proportional_fair"})], [1], 5)
    assert "slicing" not in jobs[0]["config"]
    jobs, _, _ = make_jobs(
        "minimal", [Variant("pf", {"mac.scheduler": "proportional_fair"})], [1], 5, _slices({"name": "a"})
    )
    assert jobs[0]["config"]["slicing"]["slices"][0]["name"] == "a"
    assert load_scenario(jobs[0]["config"]).slicing is not None


def test_slicing_with_carrier_aggregation_rejected():
    ca = {"secondary": [{"fc_ghz": 3.5, "bandwidth_mhz": 20.0}]}
    with pytest.raises(ValueError, match="carrier aggregation"):
        load_scenario("minimal", {"carriers": ca, "slicing": {"slices": [{"name": "a"}]}})
    with pytest.raises(ValueError, match="carrier aggregation"):
        load_scenario(
            "minimal", {"carriers": ca, "mac.scheduler": {"name": "sliced", "params": {"slices": [{"name": "a"}]}}}
        )
