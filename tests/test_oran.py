"""O-RAN-style interface (docs/specs/oran.md): E2 node, KPM reports, RC controls, near-RT RIC, xApps, Gym wrapper.

PT-BR: Interface no estilo O-RAN (docs/specs/oran.md): nó E2, relatórios KPM, controles RC, RIC near-RT, xApps,
wrapper do Gym.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.oran import (
    ControlError,
    HandoverOffsetControl,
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


def test_disabled_section_and_passive_xapp_are_bit_exact():
    base = Simulator("minimal")
    base.run(30)
    off = Simulator("minimal", overrides={"oran": {"enabled": False}})
    off.run(30)
    assert off.ric is None
    obs = Simulator("minimal")
    NearRtRic.attach(obs, [Recorder({"period_slots": 10})])
    obs.run(30)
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
        HandoverOffsetControl({0: 30.0}),
        HandoverOffsetControl(np.zeros(2)),
    ]
    for c in bad:
        with pytest.raises(ControlError):
            c.check(node)
    ok = SchedulerParamsControl({"beta": np.float64(2.0)}, slice="urllc").check(node)
    assert ok.params == {"beta": 2.0} and isinstance(ok.params["beta"], float)
    plain = Simulator("minimal").ric
    assert plain is None
    node2 = NearRtRic.attach(Simulator("minimal"), []).node.info
    assert not node2.sliced and node2.slice_names == ("default",)
    for c in (SliceQuotaControl((1.0,)), HandoverOffsetControl(np.zeros(21))):
        with pytest.raises(ControlError, match="not supported"):
            c.check(node2)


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
