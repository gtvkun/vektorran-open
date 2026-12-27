"""O-RAN-style interface (docs/specs/oran.md): E2 node, KPM reports, RC controls, near-RT RIC, xApps, Gym wrapper.

PT-BR: Interface no estilo O-RAN (docs/specs/oran.md): nó E2, relatórios KPM, controles RC, RIC near-RT, xApps,
wrapper do Gym.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import subprocess
import sys

import numpy as np
import pytest

from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.oran import (
    ControlError,
    HandoverOffsetControl,
    KpmCollector,
    KpmSubscription,
    NearRtRic,
    SchedulerParamsControl,
    SliceQuotaControl,
    SliceWeightControl,
    UeWeightControl,
    XApp,
    synthetic_node,
    synthetic_report,
)
from vektorran.testing import assert_contracts

# minimal (21 cells, 105 UEs, 52 PRB, 1 ms slots, full buffer) with two slices driven by the external allocator
# PT: minimal (21 células, 105 UEs, 52 PRB, slots de 1 ms, buffer cheio) com duas fatias e alocador externo
SLICED = {
    "results.record": False,
    "slicing": {
        "slices": [{"name": "a", "ues": list(range(0, 105, 2))}, {"name": "b"}],
        "allocator": {"name": "external", "params": {"share_unused": False}},
    },
}
# drl_slicing on one site (3 cells, 12 UEs, eMBB FTP3 + URLLC CBR): real delays
# PT: drl_slicing num único site (3 células, 12 UEs, eMBB FTP3 + URLLC CBR): atrasos reais
SMALL = {"deployment": {"params": {"n_rings": 0}}}


class Recorder(XApp):
    """Stores every report; optionally answers each one with fixed controls.

    PT-BR: Guarda todo relatório; opcionalmente responde a cada um com controles fixos.
    """

    def __init__(self, params=None, controls=None, **kw):
        super().__init__(params, **kw)
        self.fixed = list(controls or [])

    def start(self, node):
        self.reports = []
        return super().start(node)

    def on_report(self, report):
        self.reports.append(report)

    def control(self):
        return list(self.fixed)


def _sliced(**extra) -> Simulator:
    return Simulator("minimal", overrides={**SLICED, **extra})


# ====================================================================== default path / caminho padrão
def test_default_config_untouched_and_oran_not_imported():
    cfg = load_scenario("minimal")
    assert cfg.oran is None
    assert "oran" not in cfg.model_dump()
    sim = Simulator("minimal")
    assert sim.ric is None
    code = (
        "import sys; from vektorran.core.engine import Simulator; s = Simulator('minimal'); s.run(3); "
        "print('vektorran.oran' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def _per_slot(sim: Simulator, n: int) -> list[tuple]:
    """Per-slot arrays of ``n`` slots (served bits, scheduled flags, serving cells, PRBs per cell).

    PT-BR: Arrays por slot de ``n`` slots (bits servidos, UEs escalonados, células servidoras, PRBs por célula).
    """
    out = []
    for _ in range(n):
        r = sim.step()
        out.append(
            (
                r.ue["served_bits"].copy(),
                r.ue["scheduled"].copy(),
                r.ue["serving_cell"].copy(),
                np.asarray(r.cell["rb_used"]).copy(),
                None if "slicing" not in r.extra else np.asarray(r.extra["slicing"].prb).copy(),
            )
        )
    return out


def _assert_same_slots(a: list[tuple], b: list[tuple]) -> None:
    assert len(a) == len(b)
    for sa, sb in zip(a, b, strict=True):
        for x, y in zip(sa, sb, strict=True):
            if x is None or y is None:
                assert x is None and y is None
            else:
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("overrides", [{}, SLICED], ids=["minimal", "sliced"])
def test_disabled_section_and_passive_xapp_are_bit_exact(overrides):
    base = Simulator("minimal", overrides=overrides)
    ref = _per_slot(base, 30)
    off = Simulator("minimal", overrides={**overrides, "oran": {"enabled": False}})
    assert off.ric is None
    obs = Simulator("minimal", overrides=overrides)
    NearRtRic.attach(obs, [Recorder({"period_slots": 10})])
    _assert_same_slots(_per_slot(off, 30), ref)
    _assert_same_slots(_per_slot(obs, 30), ref)
    assert len(obs.ric.xapps[0].reports) == 3
    for s in (off, obs):
        assert s.summary() == base.summary()


# ====================================================================== KPM / KPM
def test_reports_match_engine_metrics():
    sim = _sliced()
    x = Recorder({"period_slots": 10, "granularity_slots": 5})
    NearRtRic.attach(sim, [x])
    reps = []
    sim.add_observer(reps.append)
    sim.run(20)
    assert [(r.slot_start, r.slot_end) for r in x.reports] == [(0, 9), (10, 19)]
    T, n_c = sim.info.slot_duration_s, sim.info.n_cells
    for k, rep in enumerate(x.reports):
        assert rep.n_bins == 2 and rep.cell["thp_bps"].shape == (2, n_c)
        assert rep.slice["prb_used"].shape == (2, n_c, 2) and rep.ue["thp_bps"].shape == (2, sim.info.n_ues)
        for g in range(2):
            win = reps[10 * k + 5 * g : 10 * k + 5 * (g + 1)]
            served = sum(np.bincount(r.ue["serving_cell"], r.ue["served_bits"], n_c) for r in win)
            np.testing.assert_allclose(rep.cell["thp_bps"][g] * 5 * T, served)
            np.testing.assert_allclose(rep.cell["prb_used"][g], np.mean([r.cell["rb_used"] for r in win], axis=0))
            np.testing.assert_allclose(rep.ue["thp_bps"][g] * 5 * T, sum(r.ue["served_bits"] for r in win))
            np.testing.assert_allclose(rep.slice["prb_used"][g], np.mean([r.extra["slicing"].prb for r in win], axis=0))
            np.testing.assert_allclose(rep.slice["prb_used"][g].sum(axis=1), rep.cell["prb_used"][g])
            tx = sum(r.ue["scheduled"].astype(float) for r in win)
            err = sum((r.ue["scheduled"] & ~r.ue["ack"]).astype(float) for r in win)
            with np.errstate(invalid="ignore", divide="ignore"):
                np.testing.assert_allclose(rep.ue["bler"][g], np.where(tx > 0, err / tx, np.nan))
            np.testing.assert_array_equal(rep.ue["serving_cell"][g], win[-1].ue["serving_cell"])
    m = x.reports[-1].mean("cell")
    np.testing.assert_allclose(m["thp_bps"], x.reports[-1].cell["thp_bps"].mean(axis=0))


def test_report_delay_matches_slot_context():
    sim = Simulator("drl_slicing", overrides=SMALL)
    x = Recorder({"period_slots": 20, "levels": ["ue", "slice"]})
    NearRtRic.attach(sim, [x])
    hol, act = [], []

    class Ctx:
        def on_slot(self, report):
            h = np.asarray(sim._ctx.hol_delay_s).copy()
            hol.append(h)
            act.append((report.ue["buffer_bits"] > 0) | report.ue["scheduled"] | (h > 0))

    sim.add_observer(Ctx())
    sim.run(40)
    rep = x.reports[1]
    h, a = np.array(hol[20:40]), np.array(act[20:40])
    exp = np.where(a.sum(0) > 0, (h * a).sum(0) / np.maximum(a.sum(0), 1), 0.0)
    np.testing.assert_allclose(rep.ue["hol_delay_s"][0], exp)
    assert rep.slice["hol_delay_max_s"][0].max() == pytest.approx((h * a).max())
    assert not rep.cell  # level not subscribed / PT: nível não assinado


def test_mean_pools_ratio_metrics():
    # Two granularity periods: an idle one and one with 2 active UE-slots of 4 ms HOL; 1/1 then 0/9 TB errors.
    # PT: Dois períodos de granularidade: um ocioso e um com 2 pares UE-slot ativos de HOL 4 ms; erros 1/1 e 0/9.
    node = synthetic_node(n_cells=1, n_ues=2, slices=("a",))
    col = KpmCollector(KpmSubscription(2, 1, ("slice",)), "t", 0, node)
    z = np.zeros((1, 1))
    for n_act, hol, tx, err in ((0, 0.0, 1, 1), (2, 0.008, 9, 0)):
        col.add(
            {
                "slice": {
                    "prb": z + 1,
                    "quota": z + 24,
                    "served": z,
                    "n_active": z + n_act,
                    "buffer": z,
                    "hol_sum": z + hol,
                    "hol_max": z + hol / 2,
                    "tx": z + tx,
                    "err": z + err,
                }
            }
        )
    rep = col.pop_report(1)
    np.testing.assert_allclose(rep.slice["hol_delay_s"][:, 0, 0], (0.0, 0.004))
    m = rep.mean("slice")
    assert m["hol_delay_s"][0, 0] == pytest.approx(0.004)  # not 0.002 / PT: não 0,002
    assert m["bler"][0, 0] == pytest.approx(0.1)  # 1/10, not mean(1, 0) / PT: 1/10, não média(1, 0)
    assert m["prb_used"][0, 0] == pytest.approx(1.0)


def test_subscription_validation():
    with pytest.raises(ValueError, match="divide"):
        KpmSubscription(10, 3)
    with pytest.raises(ValueError, match="levels"):
        KpmSubscription(10, levels=("cell", "core"))
    with pytest.raises(ValueError, match="unknown measurement"):
        KpmSubscription(10, metrics=("cell.nope",))
    s = KpmSubscription(10, 5, ("cell",), ("thp_bps",))
    assert s.n_bins == 2 and s.wants("cell", "thp_bps") and not s.wants("cell", "prb_used")


# ====================================================================== timing / temporização
@pytest.mark.parametrize("delay", [0, 3])
def test_control_delay_is_honoured(delay):
    sim = _sliced()
    x = Recorder({"period_slots": 10}, controls=[SliceQuotaControl((0.2, 0.8))])
    ric = NearRtRic.attach(sim, [x], control_delay_slots=delay)
    shares = []
    sim.add_observer(lambda r: shares.append(sim.scheduler.allocator.shares))
    sim.run(30)
    assert [(c.report_slot, c.apply_slot) for c in ric.applied] == [(9, 10 + delay), (19, 20 + delay)]
    first = 10 + delay
    assert np.allclose(shares[first - 1][0], (0.5, 0.5))  # initial equal shares / PT: frações iniciais iguais
    assert np.allclose(shares[first][0], (0.2, 0.8))
    assert (
        ric.pending == 1
    )  # the answer to the last report is still queued / PT: a resposta ao último relatório segue na fila


def test_near_rt_period_bounds():
    sim = Simulator("minimal")  # 1 ms slots / PT: slots de 1 ms
    for bad in ({"period_ms": 5.0}, {"period_ms": 2000.0}):
        with pytest.raises(ValueError, match="near-RT"):
            NearRtRic.attach(sim, [Recorder(bad)])
    for ok in ({"period_ms": 10.0}, {"period_ms": 1000.0}):
        assert NearRtRic.attach(sim, [Recorder(ok)]).xapps[0].period_slots == ok["period_ms"]
    assert NearRtRic.attach(sim, [Recorder({"period_slots": 2})], near_rt_bounds=False).xapps[0].period_slots == 2


# ====================================================================== controls / controles
def test_invalid_controls_rejected():
    node = synthetic_node(n_cells=3, n_ues=12)
    bad = [
        SliceQuotaControl((0.5,)),
        SliceQuotaControl((0.5, float("nan"))),
        SliceQuotaControl((-0.1, 1.1)),
        SliceQuotaControl((0.0, 0.0)),
        SliceQuotaControl((0.5, 0.5), cell=3),
        SliceWeightControl((1.0, 0.0)),
        SchedulerParamsControl({"gamma": 1.0}),
        SchedulerParamsControl({"beta": -1.0}),
        SchedulerParamsControl({"beta": "x"}),
        SchedulerParamsControl({"beta": 1.0}, slice="nope"),
        SchedulerParamsControl({}),
        UeWeightControl(np.ones(11)),
        UeWeightControl({12: 2.0}),
        UeWeightControl({0: 0.0}),
        UeWeightControl({0: 2e6}),
        UeWeightControl(np.full(12, 2e6)),
        UeWeightControl({0: [1.0, 2.0]}),
        HandoverOffsetControl({0: 30.0}),
        HandoverOffsetControl({0: [1.0]}),
        HandoverOffsetControl(np.zeros(2)),
        SchedulerParamsControl({"beta": 2.0, "eps_bps": 1e-6, "alpha": 1.0, "buffer_aware": False}, slice="a"),
    ]
    for c in bad:
        with pytest.raises(ControlError):
            c.check(node)
    ok = SchedulerParamsControl({"beta": np.float64(2.0)}, slice="urllc").check(node)
    assert ok.params == {"beta": 2.0} and isinstance(ok.params["beta"], float)
    with pytest.raises(TypeError):
        node.schedulers["x"] = node.schedulers["embb"]  # read-only / PT: somente leitura
    with pytest.raises(TypeError):
        node.schedulers["embb"].params["beta"] = 3.0
    assert copy.deepcopy(node) == node
    plain = Simulator("minimal").ric
    assert plain is None
    node2 = NearRtRic.attach(Simulator("minimal"), []).node.info
    assert not node2.sliced and node2.slice_names == ("default",)
    for c in (SliceQuotaControl((1.0,)), HandoverOffsetControl(np.zeros(21))):
        with pytest.raises(ControlError, match="not supported"):
            c.check(node2)


def test_ue_weight_and_runtime_params_are_opt_in():
    def info(sched, **params):
        sim = Simulator("minimal", overrides={"mac": {"scheduler": {"name": sched, "params": params}}})
        return NearRtRic.attach(sim, []).node.info

    for name in ("proportional_fair", "max_ci", "alpha_fair", "mlwdf", "fls"):
        assert info(name).supports("ue_weight"), name
    for name in ("round_robin", "score", "weighted"):
        i = info(name)
        assert not i.supports("ue_weight"), name
        with pytest.raises(ControlError, match="not supported"):
            UeWeightControl(np.ones(i.n_ues)).check(i)
    fls = info("fls")
    assert "max_frames" in fls.schedulers[""].params and "max_frames" not in fls.schedulers[""].runtime_params
    with pytest.raises(ControlError, match="only at reset"):
        SchedulerParamsControl({"max_frames": 8}).check(fls)
    assert SchedulerParamsControl({"beta": 2.0}).check(fls).params == {"beta": 2.0}


def test_apply_time_failure_is_dropped_and_logged(caplog):
    sim = _sliced()
    ric = NearRtRic.attach(sim, [])  # on_invalid="raise" / PT: on_invalid="raise"
    ric.submit([SliceWeightControl((1.0, 2.0))])

    def broken(control):
        raise ValueError("node changed")

    ric.node.apply = broken
    with caplog.at_level(logging.WARNING, logger="vektorran.oran.ric"):
        sim.step()
    assert not ric.applied and len(ric.rejected) == 1 and ric.rejected[0].reason == "node changed"
    assert "dropped" in caplog.text


def test_ric_invalid_policy_raise_and_drop():
    sim = _sliced()
    NearRtRic.attach(sim, [Recorder({"period_slots": 10}, controls=[SliceQuotaControl((1.0,))])])
    with pytest.raises(ControlError, match="slice_quota"):
        sim.run(10)
    sim = _sliced()
    ctl = [SliceQuotaControl((1.0,)), SliceQuotaControl((0.3, 0.7), cell=0)]
    ric = NearRtRic.attach(sim, [Recorder({"period_slots": 10}, controls=ctl)], on_invalid="drop")
    sim.run(21)
    assert len(ric.rejected) == 2 and "expected 2 shares" in ric.rejected[0].reason
    assert len(ric.applied) == 2
    np.testing.assert_allclose(sim.scheduler.allocator.shares[0], (0.3, 0.7))
    np.testing.assert_allclose(sim.scheduler.allocator.shares[1], (0.5, 0.5))


def test_scheduler_params_and_slice_weight_controls():
    sim = _sliced()
    ric = NearRtRic.attach(sim, [])
    ric.submit([SchedulerParamsControl({"beta": 2.0}, slice="b"), SliceWeightControl((1.0, 3.0))])
    sim.step()
    a, b = sim.scheduler.schedulers
    assert a.params.beta == 1.0 and b.params.beta == 2.0
    np.testing.assert_allclose(sim.scheduler.table.weight, (1.0, 3.0))
    assert ric.node.info.schedulers["b"].params["beta"] == 2.0


def test_ue_weight_control_changes_allocation():
    def served(weights):
        sim = Simulator("minimal")
        if weights is not None:
            NearRtRic.attach(sim, []).submit([UeWeightControl(weights)])
        tot = np.zeros(sim.info.n_ues)
        for _ in range(20):
            tot += sim.step().ue["served_bits"]
        return tot

    base, unit, boosted = served(None), served(np.ones(105)), served({0: 50.0})
    np.testing.assert_array_equal(base, unit)  # weight 1 is neutral / PT: peso 1 é neutro
    assert boosted[0] > 1.5 * base[0]


def test_handover_offset_control():
    sim = Simulator("minimal", overrides={"rrm": {"handover": "a3"}})
    ric = NearRtRic.attach(sim, [])
    assert ric.node.info.supports("handover_offset")
    ric.submit([HandoverOffsetControl({1: 3.0, 4: -2.5})], report_slot=sim.slot - 1)
    sim.step()
    cio = np.asarray(sim.handover.cio_db)
    assert cio[1] == 3.0 and cio[4] == -2.5 and np.count_nonzero(cio) == 2


# ====================================================================== YAML, built-ins, determinism
def test_yaml_section_and_builtin_xapps():
    cfg = load_scenario("oran_slicing")
    assert cfg.oran is not None and cfg.oran.control_delay_slots == 2
    assert cfg.oran.xapps[0].name == "slice_delay_balancer"
    assert "oran" in cfg.model_dump()
    with pytest.raises(ValueError, match=r"oran\.xapps"):
        load_scenario("minimal", {"oran": {"xapps": ["no_such_xapp"]}})
    with pytest.raises(ValueError, match="invalid params"):
        load_scenario("minimal", {"oran": {"xapps": [{"name": "pf_fairness_tuner", "params": {"step": -1}}]}})
    with pytest.raises(ValueError, match="beta_min"):
        load_scenario(
            "minimal", {"oran": {"xapps": [{"name": "pf_fairness_tuner", "params": {"beta_min": 3, "beta_max": 2}}]}}
        )
    with pytest.raises(ValueError, match="slice_delay_balancer needs"):
        Simulator("minimal", overrides={"oran": {"xapps": ["slice_delay_balancer"]}})
    sim = Simulator(
        "minimal", overrides={"oran": {"xapps": [{"name": "pf_fairness_tuner", "params": {"period_ms": 10}}]}}
    )
    sim.run(60)
    betas = [c.control.params["beta"] for c in sim.ric.applied]
    assert betas and set(betas) != {1.0}
    assert sim.scheduler.params.beta == betas[-1]


def test_builtin_xapps_pass_contracts():
    for name in ("slice_delay_balancer", "pf_fairness_tuner"):
        assert assert_contracts("xapp", name)


ACTIVE = {**SMALL, "oran": {"xapps": [{"name": "slice_delay_balancer", "params": {"period_ms": 10, "target": 0.3}}]}}


def test_seed_determinism():
    def run(seed):
        sim = Simulator("oran_slicing", seed=seed, overrides=ACTIVE)
        sim.run(200)
        return [(c.apply_slot, c.control) for c in sim.ric.applied], sim.summary()

    a, b = run(1), run(1)
    assert a == b and a[0]
    assert run(5)[1] != a[1]
    sim = Simulator("oran_slicing", seed=1, overrides=ACTIVE)
    sim.run(200)
    first = [(c.apply_slot, c.control) for c in sim.ric.applied]
    sim.reset(1)  # the RIC restarts with the simulator / PT: o RIC reinicia com o simulador
    sim.run(200)
    assert [(c.apply_slot, c.control) for c in sim.ric.applied] == first == a[0]


def test_synthetic_report_shapes():
    node = synthetic_node()
    rep = synthetic_report(node, KpmSubscription(20, 5), np.random.default_rng(0))
    assert rep.cell["prb_used"].shape == (4, 3) and rep.slice["thp_bps"].shape == (4, 3, 2)
    assert np.all(rep.cell["prb_util"] <= 1.0) and np.all(rep.mean("slice")["hol_delay_max_s"] >= 0)


# ====================================================================== Gymnasium wrapper
def test_xapp_env():
    pytest.importorskip("gymnasium")
    from vektorran.oran.env import XAppEnv

    def episode():
        env = XAppEnv("drl_slicing", period_ms=10, episode_reports=3, overrides=SMALL, seed=1)
        obs, info = env.reset()
        assert env.observation_space.contains(obs) and info["slot"] == 39  # 1 warm-up report / PT: 1 de aquecimento
        assert info["seed"] == XAppEnv.episode_seed(1, 0)
        out = [obs]
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(np.array([1.0, -1.0]))
            assert env.observation_space.contains(obs) and np.isfinite(r) and not term
            out.append(obs)
            done = trunc
        np.testing.assert_allclose(env.sim.scheduler.allocator.shares[0], info["shares"])
        assert len(env.ric.applied) == 3 and env.ric.applied[0].apply_slot == 40
        return np.array(out)

    np.testing.assert_array_equal(episode(), episode())


def test_xapp_env_episode_seeds_do_not_overlap():
    pytest.importorskip("gymnasium")
    from vektorran.oran.env import XAppEnv

    seeds = {XAppEnv.episode_seed(b, k) for b in range(20) for k in range(50)}
    assert len(seeds) == 20 * 50  # (base, episode) pairs never share a seed / PT: pares nunca repetem semente
    assert XAppEnv.episode_seed(0, 1) != XAppEnv.episode_seed(1, 0)
    assert XAppEnv.episode_seed(7, 3) == XAppEnv.episode_seed(7, 3)


# ====================================================================== per-gNB E2 nodes / nós E2 por gNB
SITE0 = (0, 1, 2)  # cells of gNB 0 in minimal (7 sites x 3 cells) / PT: células do gNB 0 no minimal
A3 = {"rrm": {"handover": {"name": "a3", "params": {"ttt_ms": 0, "l1_period_ms": 1}}}}


def test_node_scope_view_and_subscription_nodes():
    node = synthetic_node(n_cells=6, n_ues=12)  # 2 gNBs of 3 cells / PT: 2 gNBs de 3 células
    assert node.node_ids == (0,) and node.select(None) is node and node.full_scope
    assert node.select(0).cells == tuple(range(6))  # "ran": node 0 is the whole RAN / PT: o nó 0 é a RAN inteira
    per = dataclasses.replace(node, node_scope="per_gnb")
    assert per.node_ids == (0, 1) and per.node_cells(1) == (3, 4, 5)
    v = per.select(1)
    assert v.node == (1,) and v.cells == (3, 4, 5) and not v.full_scope
    assert not v.supports("slice_weight") and not v.supports("scheduler_params") and v.supports("slice_quota")
    both = per.select([1, 0])
    assert both.node == (0, 1) and both.full_scope and both.controls == per.controls
    with pytest.raises(ValueError, match="unknown E2 node"):
        per.select(7)
    for bad in ([], [-1], "0", [True]):
        with pytest.raises(ValueError):
            KpmSubscription(10, node=bad)
    assert KpmSubscription(10, node=[2, 0, 2]).node == (0, 2) and KpmSubscription(10, node=3).node == (3,)
    assert Recorder({"nodes": [1, 0]}).params.nodes == [0, 1] and Recorder({"nodes": 1}).params.nodes == 1
    for bad in ([], True, 1.0, "1", [1, "2"], [False]):
        with pytest.raises(ValueError):
            Recorder({"nodes": bad})


def test_default_node_scope_and_conflict_are_bit_exact():
    # explicit defaults, and per-gNB nodes with xApps subscribed to every node, change nothing
    # PT: padrões explícitos, e nós por gNB com xApps assinando todos os nós, não mudam nada
    two = [
        {"name": "pf_fairness_tuner", "params": {"period_ms": 10}},
        {"name": "pf_fairness_tuner", "params": {"period_ms": 20, "target_jain": 0.9}},
    ]

    def run(**oran):
        sim = Simulator("minimal", seed=3, overrides={"oran": {"xapps": two, **oran}})
        slots = _per_slot(sim, 100)
        return slots, [(c.apply_slot, c.xapp, c.control) for c in sim.ric.applied], sim.summary(), sim.ric

    ref = run()
    assert ref[1] and ref[3].conflicts  # both tuners set beta / PT: os dois ajustam beta
    assert all(c.resolution == "applied" and c.policy == "last_wins" for c in ref[3].conflicts)
    for kw in ({"node_scope": "ran", "conflict": "last_wins"}, {"node_scope": "per_gnb"}):
        got = run(**kw)
        _assert_same_slots(got[0], ref[0])
        assert got[1] == ref[1] and got[2] == ref[2]


def test_per_gnb_split_balancers_match_one_ran_balancer():
    # slice_delay_balancer decides per cell, so two xApps on complementary gNB sets act like one on the RAN
    # PT: o slice_delay_balancer decide por célula; dois xApps em conjuntos complementares de gNBs agem como um só
    bal = {"name": "slice_delay_balancer", "params": {"period_ms": 10, "target": 0.3}}
    one = Simulator("oran_slicing", seed=1, overrides={"oran": {"xapps": [bal]}})
    split = [
        {**bal, "params": {**bal["params"], "nodes": [0, 1, 2]}},
        {**bal, "params": {**bal["params"], "nodes": [3, 4, 5, 6]}},
    ]
    two = Simulator("oran_slicing", seed=1, overrides={"oran": {"node_scope": "per_gnb", "xapps": split}})
    _assert_same_slots(_per_slot(two, 120), _per_slot(one, 120))
    cells = [{c.control.cell for c in two.ric.applied if c.xapp.startswith(f"{i}:")} for i in (0, 1)]
    assert cells[0] and cells[1] and max(cells[0]) < 9 <= min(cells[1])
    assert not two.ric.rejected and not two.ric.conflicts
    assert two.ric.scopes == [(0, 1, 2), (3, 4, 5, 6)]


def test_per_gnb_reports_are_filtered_to_the_node():
    sim = _sliced()
    full, n0, n12 = (Recorder({"period_slots": 10, "nodes": n}) for n in (None, 0, [1, 2]))
    ric = NearRtRic.attach(sim, [full, n0, n12], node_scope="per_gnb")
    sim.run(20)
    assert ric.scopes == [None, (0,), (1, 2)]
    assert [r["cells"] for r in ric.nodes()][:2] == [[0, 1, 2], [3, 4, 5]]
    assert ric.nodes()[1]["xapps"] == [ric.names[0], ric.names[2]]
    for ref, a, b in zip(full.reports, n0.reports, n12.reports, strict=True):
        assert ref.node is None and ref.cells is None and ref.ue_mask is None
        assert a.node == (0,) and a.cells == SITE0 and b.node == (1, 2) and b.cells == (3, 4, 5, 6, 7, 8)
        for rep in (a, b):
            cells = list(rep.cells)
            other = [c for c in range(21) if c not in rep.cells]
            for lv in ("cell", "slice"):
                for k, v in rep.level(lv).items():
                    np.testing.assert_array_equal(v[:, cells], ref.level(lv)[k][:, cells])
                    assert np.isnan(v[:, other]).all()
                for w in rep.weights[lv].values():
                    assert not w[:, other].any()
            mask = np.isin(ref.ue["serving_cell"], cells)
            np.testing.assert_array_equal(rep.ue_mask, mask)
            for k, v in rep.ue.items():
                np.testing.assert_array_equal(v[mask], ref.ue[k][mask])
                assert np.isnan(v[~mask]).all()
            m = rep.mean("cell")["thp_bps"]
            np.testing.assert_allclose(m[cells], ref.mean("cell")["thp_bps"][cells])
        # the UEs of the two reports are disjoint / PT: os UEs dos dois relatórios são disjuntos
        assert not (a.ue_mask & b.ue_mask).any()


def test_per_gnb_ue_moves_with_handover():
    sim = Simulator("minimal", overrides={**A3, "results.record": False})
    full, n0 = Recorder({"period_slots": 10, "levels": ["ue"]}), Recorder({"period_slots": 10, "nodes": 0})
    ric = NearRtRic.attach(sim, [full, n0], node_scope="per_gnb")
    sim.run(10)
    before = n0.reports[-1].ue_mask[-1].copy()
    # pull UEs into gNB 0 with large cell offsets / PT: atrai UEs para o gNB 0 com offsets grandes
    ric.submit([HandoverOffsetControl(dict.fromkeys(SITE0, 24.0))])
    sim.run(100)
    after = n0.reports[-1].ue_mask[-1]
    joined = after & ~before
    assert joined.sum() > 0 and not (before & ~after).any()
    for ref, rep in zip(full.reports, n0.reports, strict=True):
        np.testing.assert_array_equal(rep.ue_mask, np.isin(ref.ue["serving_cell"], SITE0))
    np.testing.assert_array_equal(after, np.isin(sim.ues.serving_cell, SITE0))
    # a UE that joined is now a valid target of the node's xApp / PT: um UE que entrou passa a ser alvo válido
    u = int(np.flatnonzero(joined)[0])
    assert ric.submit([UeWeightControl({u: 2.0})], xapp=1)


def test_per_gnb_controls_outside_the_scope_are_rejected():
    sim = _sliced(**A3)
    x = Recorder({"period_slots": 10, "nodes": 0})
    ric = NearRtRic.attach(sim, [x], node_scope="per_gnb")
    serving = np.asarray(sim.ues.serving_cell)
    mine, theirs = int(np.flatnonzero(serving < 3)[0]), int(np.flatnonzero(serving >= 3)[0])
    bad = [
        SliceQuotaControl((0.5, 0.5), cell=5),
        SliceQuotaControl((0.5, 0.5)),  # cell=None = every cell of the RAN / PT: todas as células da RAN
        SliceWeightControl((1.0, 2.0)),
        HandoverOffsetControl({4: 1.0}),
        HandoverOffsetControl(np.zeros(21)),
        UeWeightControl({theirs: 2.0}),
        UeWeightControl(np.ones(105)),
    ]
    for c in bad:
        with pytest.raises(ControlError, match="scope"):
            ric.submit([c], xapp=0)
    good = [SliceQuotaControl((0.3, 0.7), cell=2), HandoverOffsetControl({1: 2.0}), UeWeightControl({mine: 2.0})]
    assert len(ric.submit(good, xapp=0)) == 3
    assert len(ric.submit(bad)) == len(bad)  # external code is not scoped / PT: código externo sem escopo
    drop = NearRtRic.attach(_sliced(**A3), [Recorder({"period_slots": 10, "nodes": 0})], node_scope="per_gnb")
    drop.on_invalid = "drop"
    assert drop.submit(bad, xapp=0) == []
    assert len(drop.rejected) == len(bad) and all("scope" in r.reason for r in drop.rejected)
    with pytest.raises(ValueError, match="unknown E2 node"):
        NearRtRic.attach(_sliced(), [Recorder({"nodes": 7})], node_scope="per_gnb")
    with pytest.raises(ValueError, match="unknown E2 node"):
        NearRtRic.attach(_sliced(), [Recorder({"nodes": 1})])  # "ran" has node 0 only / PT: "ran" só tem o nó 0
    with pytest.raises(ValueError, match="RAN-wide"):
        Simulator(
            "minimal",
            overrides={
                "oran": {"node_scope": "per_gnb", "xapps": [{"name": "pf_fairness_tuner", "params": {"nodes": 0}}]}
            },
        )


# ====================================================================== conflicts / conflitos
def _duel(policy, prio=(0, 0), cells=(0, 0), **kw):
    """Two xApps answering every report with a quota for ``cells[i]``; 3 report periods.

    PT-BR: Dois xApps que respondem a cada relatório com uma cota para ``cells[i]``; 3 períodos de relatório.
    """
    sim = _sliced()
    xs = [
        Recorder({"period_slots": 10, "priority": p}, controls=[SliceQuotaControl(sh, cell=c)])
        for p, c, sh in zip(prio, cells, ((0.2, 0.8), (0.7, 0.3)), strict=True)
    ]
    ric = NearRtRic.attach(sim, xs, conflict=policy, **kw)
    sim.run(31)
    return sim, ric


def test_conflict_policies():
    sim, ric = _duel("last_wins")
    assert len(ric.applied) == 6 and not ric.rejected and len(ric.conflicts) == 5
    assert np.allclose(sim.scheduler.allocator.shares[0], (0.7, 0.3))  # the later xApp wins / PT: o último vence
    c = ric.conflicts[0]
    assert (c.xapp, c.holders, c.targets, c.resolution) == (
        ric.names[1],
        (ric.names[0],),
        ("slice_quota/cell0",),
        "applied",
    )

    sim, ric = _duel("reject")
    assert [r.xapp for r in ric.applied] == [ric.names[0]] * 3 and len(ric.rejected) == 3
    assert len(ric.conflicts) == 3 and all(c.resolution == "rejected" for c in ric.conflicts)
    assert all(r.reason.startswith("conflict with") for r in ric.rejected)
    assert np.allclose(sim.scheduler.allocator.shares[0], (0.2, 0.8))  # the first holder keeps it / PT: o 1º mantém

    sim, ric = _duel("priority", prio=(0, 1))
    # round 1: xApp 1 outranks the holder; afterwards xApp 0 loses to the new holder
    # PT: rodada 1: o xApp 1 supera o detentor; depois o xApp 0 perde para o novo detentor
    assert [r.xapp for r in ric.applied] == [ric.names[0], ric.names[1], ric.names[1], ric.names[1]]
    assert [c.resolution for c in ric.conflicts] == ["applied", "rejected", "rejected"]
    assert np.allclose(sim.scheduler.allocator.shares[0], (0.7, 0.3))
    _, tie = _duel("priority", prio=(2, 2))
    assert [c.resolution for c in tie.conflicts] == ["rejected"] * 3  # ties are rejected / PT: empates rejeitados

    for policy in ("last_wins", "reject", "priority"):
        _, ric = _duel(policy, cells=(0, 1))  # different targets: no conflict / PT: alvos diferentes: sem conflito
        assert len(ric.applied) == 6 and not ric.conflicts and not ric.rejected
    log = ric.log(max_rows=2)
    assert log["counts"]["applied"] == 6 and len(log["applied"]) == 2 and log["truncated"]
    json.dumps(log)
    with pytest.raises(ValueError, match="conflict"):
        NearRtRic([], conflict="first_wins")


class OnceRecorder(Recorder):
    """Sends its fixed controls with the first report only.

    PT-BR: Envia os seus controles fixos apenas com o primeiro relatório.
    """

    def control(self):
        return list(self.fixed) if len(self.reports) == 1 else []


def test_claims_lapse_after_the_ttl():
    def run(**kw):
        sim = _sliced()
        a = OnceRecorder({"period_slots": 10}, controls=[SliceQuotaControl((0.2, 0.8), cell=0)])
        b = Recorder({"period_slots": 10}, controls=[SliceQuotaControl((0.7, 0.3), cell=0)])
        ric = NearRtRic.attach(sim, [a, b], conflict="reject", **kw)
        sim.run(31)
        return ric

    ric = run()  # TTL = period (10 slots): a's claim of slot 9 still holds at 19, lapses by 29
    # PT: TTL = período (10 slots): a reivindicação de a no slot 9 ainda vale em 19 e caduca até 29
    assert [r.report_slot for r in ric.rejected] == [9, 19]
    assert [(r.xapp, r.report_slot) for r in ric.applied] == [(ric.names[0], 9), (ric.names[1], 29)]
    ric = run(claim_ttl_slots=5)
    assert [r.report_slot for r in ric.rejected] == [9] and [r.report_slot for r in ric.applied] == [9, 19, 29]
    ric = run(claim_ttl_slots=1000)
    assert [r.report_slot for r in ric.rejected] == [9, 19, 29]
    with pytest.raises(ValueError, match="claim_ttl_slots"):
        NearRtRic([], claim_ttl_slots=0)


def test_conflict_log_is_capped_with_exact_counters():
    _, ric = _duel("last_wins", max_log=2)
    assert ric.n_conflicts == 5 and len(ric.conflicts) == 2
    log = ric.log()
    assert log["counts"]["conflicts"] == 5 and len(log["conflicts"]) == 2 and log["truncated"]
    sim = _sliced()
    xs = [Recorder({"period_slots": 10}, controls=[SliceQuotaControl(sh)]) for sh in ((0.2, 0.8), (0.7, 0.3))]
    ric = NearRtRic.attach(sim, xs)  # cell=None: one label per cell / PT: um rótulo por célula
    sim.run(10)
    c = ric.conflicts[0]
    assert len(c.targets) == 16 and c.n_targets == sim.layout.n_cells and c.to_dict()["n_targets"] == c.n_targets
    sim = _sliced()
    ric = NearRtRic.attach(sim, [xs[0]])  # a single xApp claims nothing / PT: um único xApp não reivindica nada
    sim.run(31)
    assert len(ric.applied) == 3 and not ric._claims and not ric.conflicts
    from vektorran.oran.ric import ControlRecord

    n = sim.info.n_ues
    rec = ControlRecord(0, 1, "x", UeWeightControl((1.0,) * n)).to_dict()
    assert rec["control"]["weights"] == {"head": [1.0] * 16, "len": n}  # vectors summarized / PT: resumidos


def _in_site0(sim):
    return [int(u) for u in np.flatnonzero(np.isin(np.asarray(sim.ues.serving_cell), SITE0))]


def _push_out_of_site0(sim):
    sim.handover.set_cio(np.where(np.isin(np.arange(sim.layout.n_cells), SITE0), 0.0, 24.0))


def test_per_ue_controls_are_rechecked_when_applied():
    sim = Simulator("minimal", overrides={**A3, "results.record": False})
    a = Recorder({"period_slots": 10, "nodes": 0})
    ric = NearRtRic.attach(sim, [a], node_scope="per_gnb", control_delay_slots=150, on_invalid="drop")
    sim.run(5)
    ues = _in_site0(sim)
    assert ric.submit([UeWeightControl({u: 50.0 for u in ues})], xapp=0)  # valid now / PT: válido agora
    _push_out_of_site0(sim)
    sim.run(200)
    assert any(u not in _in_site0(sim) for u in ues)
    assert not ric.applied and len(ric.rejected) == 1 and "outside the scope" in ric.rejected[0].reason
    assert ric.node.ue_weights is None


def test_ue_ownership_is_released_on_handover_out_of_the_scope():
    sim = Simulator("minimal", overrides={**A3, "results.record": False})
    a, b = Recorder({"period_slots": 10, "nodes": 0}), Recorder({"period_slots": 10, "nodes": [1, 2, 3, 4, 5, 6]})
    ric = NearRtRic.attach(
        sim, [a, b], node_scope="per_gnb", conflict="reject", claim_ttl_slots=10_000, on_invalid="drop"
    )
    sim.run(5)
    ues = _in_site0(sim)
    ric.submit([UeWeightControl({u: 50.0 for u in ues})], xapp=0)
    sim.run(2)
    assert np.allclose(ric.node.ue_weights[ues], 50.0)
    _push_out_of_site0(sim)
    sim.run(200)
    here = set(_in_site0(sim))
    left = [u for u in ues if u not in here]
    assert left and ric.n_released == len(left) == len(ric.released)
    assert {r["ue"] for r in ric.released} == set(left) and ric.log()["counts"]["released"] == len(left)
    w = ric.node.ue_weights
    assert np.allclose(w[left], 1.0) and np.allclose(w[[u for u in ues if u in here]], 50.0)
    u = left[0]
    assert ric.submit([UeWeightControl({u: 3.0})], xapp=1)  # b now owns it, no conflict / PT: sem conflito
    assert not ric.conflicts


def test_conflict_policy_from_yaml_with_priorities():
    tuners = [
        {"name": "pf_fairness_tuner", "params": {"period_ms": 10, "target_jain": 0.2, "priority": 1}},
        {"name": "pf_fairness_tuner", "params": {"period_ms": 10, "target_jain": 0.99}},
    ]
    # The tuners send only when beta changes: a long claim TTL keeps the first claim alive.
    # PT: Os ajustadores só enviam quando beta muda: um TTL longo mantém viva a primeira reivindicação.
    oran = {"conflict": "priority", "claim_ttl_slots": 10_000, "xapps": tuners}
    sim = Simulator("minimal", seed=2, overrides={"oran": oran})
    sim.run(60)
    ric = sim.ric
    assert ric.conflict == "priority" and ric.priorities == [1.0, 0.0]
    assert ric.conflicts and all(c.targets == ("scheduler_params/default/beta",) for c in ric.conflicts)
    assert {r.xapp for r in ric.applied} == {ric.names[0]}  # the low-priority tuner never acts / PT: nunca atua
    assert all(r.xapp == ric.names[1] for r in ric.rejected)
    with pytest.raises(ValueError, match="conflict"):
        load_scenario("minimal", {"oran": {"conflict": "first_wins"}})
    with pytest.raises(ValueError, match="node_scope"):
        load_scenario("minimal", {"oran": {"node_scope": "per_cell"}})


def test_per_gnb_and_conflicts_are_deterministic():
    bal = {"name": "slice_delay_balancer", "params": {"period_ms": 10, "target": 0.3}}
    xapps = [{**bal, "params": {**bal["params"], "nodes": [0, 1]}}, {**bal, "params": {**bal["params"], "nodes": 1}}]
    ov = {"oran": {"node_scope": "per_gnb", "conflict": "reject", "xapps": xapps}}

    def logs(sim):
        r = sim.ric
        return (
            [(c.apply_slot, c.xapp, c.control) for c in r.applied],
            [(c.xapp, c.reason) for c in r.rejected],
            [(c.xapp, c.targets, c.resolution) for c in r.conflicts],
        )

    a = Simulator("oran_slicing", seed=4, overrides=ov)
    a.run(150)
    b = Simulator("oran_slicing", seed=4, overrides=ov)
    b.run(150)
    assert logs(a) == logs(b) and a.summary() == b.summary()
    assert logs(a)[2]  # node 1 is shared, so the second balancer conflicts / PT: o nó 1 é compartilhado
    first = logs(a)
    a.reset(4)
    a.run(150)
    assert logs(a) == first
