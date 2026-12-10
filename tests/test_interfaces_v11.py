"""Behaviour introduced by interfaces v1.1 (see docs/INTERFACES.md, "v1.1")."""

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.core import registry
from vektorran.core.config import list_scenarios, load_scenario
from vektorran.core.engine import RxPower
from vektorran.core.interfaces import FadingOutput
from vektorran.phy.tables import MCS_TO_MODCOD
from vektorran.testing.fixtures import make_context, make_info

# small UMa-like scenario built on the Phase-1 components (fast)
SMALL = {
    "simulation.numerology": 1,
    "carrier.bandwidth_mhz": 10,
    "deployment": {"name": "uma", "params": {"n_rings": 1, "ue_per_cell": 2}},
    "channel.los": "tr38901",
    "channel.pathloss": "tr38901",
    "channel.shadowing": "spatial",
    "channel.fading": {"name": "tdl", "params": {"top_k_cells": 3}},
    "antenna": {"name": "tr38901_panel", "params": {"m": 10, "n": 1, "p": 1}},
    "phy.csi": "cqi",
    "phy.link_abstraction": "miesm",
    "phy.link_adaptation": "olla",
    "phy.harq": "nr",
    "results.record": False,
}


def _small(**extra):
    return Simulator("minimal", overrides={**SMALL, **extra})


# ----------------------------------------------------------------------------- registry
PHASE1 = [
    ("deployment", "uma"), ("deployment", "ppp"), ("deployment", "explicit"), ("mobility", "random_walk"),
    ("los", "tr38901"), ("pathloss", "tr38901"), ("antenna", "tr38901_panel"), ("shadowing", "spatial"),
    ("fading", "tdl"), ("fading", "block"), ("link_abstraction", "miesm"), ("csi", "cqi"),
    ("link_adaptation", "olla"), ("harq", "nr"), ("traffic", "mix"), ("scheduler", "max_ci"),
    ("scheduler", "mlwdf"), ("scheduler", "fls"), ("scheduler", "score"), ("scheduler", "optim_milp_slot"),
]  # fmt: skip


@pytest.mark.parametrize(("kind", "name"), PHASE1)
def test_phase1_components_are_builtin(kind, name):
    assert registry.get(kind, name).card.name == name


def test_rr_pf_are_tested():
    assert registry.get_card("scheduler", "round_robin").status == "tested"
    assert registry.get_card("scheduler", "proportional_fair").status == "tested"


def test_requires_extra_and_missing_extra_error(monkeypatch):
    card = registry.get_card("scheduler", "optim_milp_slot")
    assert card.requires_extra == "optim"
    monkeypatch.setattr(registry, "missing_extra", lambda extra: ["cvxpy"] if extra == "optim" else [])
    with pytest.raises(registry.MissingExtraError, match=r"\[optim\]"):
        registry.create("scheduler", "optim_milp_slot")
    assert isinstance(registry.MissingExtraError("x"), ImportError)


# ----------------------------------------------------------------------------- defaults
def test_v11_defaults():
    assert registry.create("mobility", "static").params.virtual_velocity
    for kind, name in (("link_abstraction", "miesm"), ("link_adaptation", "olla"), ("csi", "cqi")):
        assert registry.create(kind, name).params.bler_interp == "probit"


# ----------------------------------------------------------------------------- scenario
def test_scenario_inferred_and_overridable():
    assert load_scenario("minimal", {"deployment": "umi"}).propagation_scenario == "umi"
    assert load_scenario("minimal").propagation_scenario is None
    cfg = load_scenario("minimal", {"deployment": "uma", "channel.scenario": "rma"})
    assert cfg.propagation_scenario == "rma"
    with pytest.raises(ValueError, match=r"channel.scenario"):
        load_scenario("minimal", {"channel.scenario": "mars"})


def test_channel_components_follow_systeminfo_scenario():
    sim = _small(**{"channel.scenario": "umi"})
    assert sim.info.scenario == "umi"
    assert sim.pathloss.scenario == "umi" and sim.shadowing.scenario == "umi" and sim.fading.scenario == "umi"
    sim2 = _small(**{"channel.pathloss": {"name": "tr38901", "params": {"scenario": "rma"}}})
    assert sim2.info.scenario == "uma" and sim2.pathloss.scenario == "rma"


# ----------------------------------------------------------------------------- engine hooks
def test_link_state_carries_serving_and_positions():
    sim = _small()
    L = sim.links
    assert np.array_equal(L.serving_cell, sim.ues.serving_cell) and L.ue_pos_m is sim.ues.pos_m
    # TDL: the serving link of every UE is detailed
    fo = sim.fading.channel(L, 0.0, np.random.default_rng(0))
    detailed = set(zip(fo.cells.tolist(), fo.ues.tolist(), strict=True))
    assert all((int(c), u) in detailed for u, c in enumerate(sim.ues.serving_cell))


def test_init_velocity_after_reset_and_optional_keywords():
    sim = _small()
    assert np.allclose(np.hypot(*sim.ues.vel_mps[:, :2].T), 3 / 3.6)  # static, virtual velocity
    assert sim._pl_kw == {"ue_idx", "cell_site"} and sim._csi_rng and sim._harq_modcod and sim._traffic_tx_slot


def test_handover_resets_olla_offset():
    sim = _small()
    for _ in range(30):
        sim.step()
    sim.la.offset_db[:] = 3.0
    new = sim.ues.serving_cell.copy()
    new[0] = (new[0] + 1) % sim.info.n_cells
    v = sim.links.version
    sim._set_serving(new)
    assert sim.la.offset_db[0] == 0.0 and np.all(sim.la.offset_db[1:] == 3.0)
    assert sim.links.version > v and sim.links.serving_cell[0] == new[0]


def test_harq_receives_modcod_and_traffic_tx_slot():
    sim = _small(traffic={"name": "cbr", "params": {"size_bytes": 200, "period_ms": 1.0}})
    assert sim._traffic_tx_slot
    for _ in range(40):
        r = sim.step()
    h = sim.harq
    busy = (h.tb_id >= 0) & (h.mcs >= 0)
    assert busy.any()
    assert np.array_equal(h.modcod[busy], MCS_TO_MODCOD[1][h.mcs[busy]])  # modcod passed to register_tx
    q = sim.traffic.queue
    assert q.delivered_pkts.sum() > 0
    # delay measured at the transmission slot: at least one slot, below the K1 + processing lag
    mean_delay = q.delay_sum_s.sum() / q.delivered_pkts.sum()
    assert mean_delay >= sim.info.slot_duration_s
    assert "group" in r.ue and r.ue["group"].shape == (sim.info.n_ues,)


def test_report_group_from_mix():
    groups = [
        {"name": "a", "model": "full_buffer", "fraction": 0.5},
        {"name": "b", "model": "cbr", "fraction": 0.5, "params": {"size_bytes": 100, "period_ms": 2}},
    ]
    sim = _small(traffic={"name": "mix", "params": {"groups": groups}})
    r = sim.step()
    g = r.ue["group"]
    assert set(np.unique(g)) == {0, 1}
    q = sim.traffic.qos()
    assert q.pdb_slots is not None and np.all(q.pdb_slots >= 1) and np.array_equal(q.group, g)


def test_action_field_drives_score_scheduler():
    info = make_info(n_cells=3, n_ues=12, n_rb=8)
    s = registry.create("scheduler", "score", {"score_map": "raw"})
    s.reset(info)
    ctx = make_context(info, seed=2, buffer_bits=np.full(info.n_ues, 1e9))
    a = np.full(info.n_ues, -1.0)
    a[ctx.serving_cell == 0] = np.linspace(-0.5, 0.5, int((ctx.serving_cell == 0).sum()))
    ctx.action = a
    alloc = s.allocate(ctx)
    best = np.flatnonzero(ctx.serving_cell == 0)[-1]
    assert np.all(alloc.rb_owner[0] == best)
    # compat: same scores through ctx.extra
    ctx2 = make_context(info, seed=2, buffer_bits=np.full(info.n_ues, 1e9))
    ctx2.extra["scores"] = a
    assert np.array_equal(s.allocate(ctx2).rb_owner, alloc.rb_owner)


def test_step_action_neutral_equals_pf():
    a = Simulator("drl_small", overrides={"results.record": False})
    b = Simulator("drl_small", overrides={"results.record": False, "mac.scheduler": "proportional_fair"})
    n_u = a.info.n_ues
    for _ in range(5):
        ra, rb = a.step(action=np.zeros(n_u)), b.step()
        assert np.array_equal(ra.allocation.rb_owner, rb.allocation.rb_owner)


# ----------------------------------------------------------------------------- sparse fading
def test_sparse_rx_power_matches_dense():
    info = make_info(n_cells=6, n_ues=20, n_rb=5)
    rng = np.random.default_rng(0)
    rx = rng.uniform(1e-12, 1e-9, (6, 20))
    serv = np.argmax(rx, axis=0)
    cells = np.concatenate([serv, (serv + 1) % 6])
    ues = np.tile(np.arange(20), 2)
    g = rng.exponential(1.0, (40, 5)).astype(np.float32)
    sparse = FadingOutput(gain=g, cells=cells, ues=ues)
    dense = FadingOutput(gain=sparse.dense(6, 20, 5))
    act = rng.random((6, 5)) < 0.6
    ps = RxPower(rx, sparse, info, {"version_now": 0})
    pd = RxPower(rx, dense, info, {})
    for a in (None, act):
        np.testing.assert_allclose(ps.sinr(serv, a, 1e-13), pd.sinr(serv, a, 1e-13), rtol=1e-6)


def test_engine_sparse_and_dense_fading_agree():
    a = _small(**{"channel.fading": {"name": "tdl", "params": {"top_k_cells": 3, "output": "sparse"}}})
    b = _small(**{"channel.fading": {"name": "tdl", "params": {"top_k_cells": 3, "output": "dense"}}})
    for _ in range(5):
        ra, rb = a.step(), b.step()
    np.testing.assert_allclose(ra.ue["sinr_eff_db"], rb.ue["sinr_eff_db"], rtol=1e-5, equal_nan=True)


# ----------------------------------------------------------------------------- catalog
@pytest.mark.parametrize("name", ["3gpp_uma", "3gpp_umi", "3gpp_rma", "qos_mix", "drl_small"])
def test_catalog_scenarios_run(name):
    assert name in list_scenarios()
    sim = Simulator(name, overrides={"results.record": False})
    for _ in range(3):
        r = sim.step()
    assert np.all(np.isfinite(r.ue["wideband_sinr_db"]))
    assert sim.info.scenario in ("uma", "umi", "rma")
