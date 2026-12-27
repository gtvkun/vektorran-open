"""Carrier aggregation (``docs/specs/carrier_aggregation.md``): config, engine, shared buffer, policies, results.

PT-BR: Agregação de portadoras (``docs/specs/carrier_aggregation.md``): config, motor, buffer compartilhado,
políticas, resultados.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import yaml

from vektorran.ca.path import TB_FIELDS, aggregate_reports, concat_harq_events, ue_cc_counts
from vektorran.core import registry
from vektorran.core.config import CarrierAggregationConfig, ScenarioConfig, load_scenario
from vektorran.core.engine import Simulator
from vektorran.core.interfaces import Allocation, AllocationError, HarqEvents, SlotReport


def ca_cfg(secondary, base="minimal", **kw):
    """Scenario dict: ``base`` plus a ``carriers:`` section.

    PT-BR: Dict de cenário: ``base`` mais uma seção ``carriers:``.
    """
    extra = kw.pop("extra", {})
    return {"extends": base, "carriers": {"secondary": secondary, **kw}, **extra}


SC_26 = [{"fc_ghz": 2.6, "bandwidth_mhz": 10}]
#: SCell adjacent to the minimal PCell (3.5 GHz, 10 MHz) whose noise figure compensates the free-space pathloss
#: difference 20·log10(3.51/3.5): every SINR equals the PCell's (up to rounding).
# PT: SCell adjacente à PCell do minimal (3,5 GHz, 10 MHz) cuja figura de ruído compensa a diferença de perda de
# PT: percurso em espaço livre 20·log10(3,51/3,5): todo SINR é igual ao da PCell (a menos de arredondamento).
SC_ADJ = [{"fc_ghz": 3.51, "bandwidth_mhz": 10, "ue_noise_figure_db": 9.0 - 20.0 * float(np.log10(3.51 / 3.5))}]


# ============================================================================ config
def test_config_absent_by_default_and_roundtrip():
    assert load_scenario("minimal").carriers is None
    assert "carriers" not in load_scenario("minimal").resolved()
    cfg = load_scenario(ca_cfg([{"fc_ghz": 2.6, "bandwidth_mhz": 20, "scheduler": "rr"}]))
    cc = cfg.carriers.secondary[0]
    assert cc.n_rb == 106  # 20 MHz at 15 kHz, TS 38.101-1 Table 5.3.2-1
    assert cc.scheduler.name == "round_robin"  # alias resolved / PT: alias resolvido
    text = cfg.to_yaml()
    again = load_scenario(yaml.safe_load(text))
    assert again.resolved() == cfg.resolved() and again.to_yaml() == text


def test_config_rejects_other_numerology_bad_spec_and_empty():
    with pytest.raises(ValueError, match="numerolog"):
        load_scenario(ca_cfg([{"fc_ghz": 2.6, "numerology": 1}]))
    with pytest.raises(ValueError, match="scheduler"):
        load_scenario(ca_cfg([{"fc_ghz": 2.6, "scheduler": "no_such_scheduler"}]))
    with pytest.raises(ValueError):
        load_scenario(ca_cfg([]))


def test_catalog_scenario_loads():
    cfg = load_scenario("3gpp_uma_ca")
    assert cfg.carriers is not None and cfg.carriers.secondary[0].fc_ghz == 2.6
    assert cfg.carriers.secondary[0].n_rb == 51  # 20 MHz at 30 kHz


# ============================================================================ engine / motor
def test_single_carrier_has_no_ca_path():
    sim = Simulator("minimal", seed=1)
    assert sim.ca is None
    ctx = sim.begin_slot()
    assert ctx.ca is None
    sim.end_slot(sim.scheduler.allocate(ctx))


def test_equivalent_scell_doubles_throughput():
    """An adjacent SCell with the same SINRs as the PCell (same bandwidth, deterministic flat channel, noise
    figure compensating the pathloss difference, independent PF on its own EWMA) makes the same decisions: the
    aggregated throughput is twice the single-carrier one.

    PT-BR: Uma SCell adjacente com os mesmos SINRs da PCell (mesma banda, canal plano determinístico, figura de
    ruído compensando a diferença de perda de percurso, PF independente na sua própria EWMA) toma as mesmas
    decisões: a vazão agregada é o dobro da de portadora única.
    """
    b = Simulator("minimal", seed=1).run(60).summary
    d = Simulator(ca_cfg(SC_ADJ), seed=1).run(60).summary
    assert d["sum_tput_mbps"] == pytest.approx(2.0 * b["sum_tput_mbps"], rel=1e-9)
    assert d["mean_wideband_sinr_db"] == pytest.approx(b["mean_wideband_sinr_db"], abs=1e-9)


def test_no_capable_ue_equals_single_carrier():
    b = Simulator("minimal", seed=1).run(60).summary
    sim = Simulator(ca_cfg(SC_26, capable_fraction=0.0, extra={"metrics": ["throughput", "jain", "ca"]}), seed=1)
    z = sim.run(60).summary
    for k in ("sum_tput_mbps", "mean_ue_tput_mbps", "p5_ue_tput_mbps", "jain_index"):
        assert z[k] == b[k], k
    assert z["cc1_sum_tput_mbps"] == 0.0 and z["multi_cc_fraction"] == 0.0


def test_pathloss_at_cc_frequency():
    sim = Simulator(ca_cfg(SC_26), seed=1)
    cc = sim.ca.carriers[0]
    delta = cc.links.pathloss_db - sim.links.pathloss_db
    assert np.allclose(delta, 20.0 * np.log10(2.6 / 3.5))  # free space: 20 log10(f) / PT: espaço livre
    assert cc.links.los is sim.links.los and cc.links.shadowing_db is sim.links.shadowing_db
    assert cc.info.fc_hz == 2.6e9 and cc.info.n_rb == 52


def test_capability_counts_and_max_ccs():
    cfg = CarrierAggregationConfig(secondary=[{"fc_ghz": 2.6}, {"fc_ghz": 2.1}], max_ccs_per_ue=2)
    n = ue_cc_counts(10, 3, cfg, np.random.default_rng(0))
    assert np.all(n == 2)
    cfg = CarrierAggregationConfig(secondary=[{"fc_ghz": 2.6}], capable_fraction=0.3)
    n = ue_cc_counts(10, 2, cfg, np.random.default_rng(0))
    assert (n == 2).sum() == 3 and (n == 1).sum() == 7
    with pytest.warns(UserWarning, match="still simulated"):
        sim = Simulator(ca_cfg([*SC_26, {"fc_ghz": 2.1, "bandwidth_mhz": 5}], max_ccs_per_ue=2), seed=1)
    for _ in range(20):
        rep = sim.step()
        assert rep.extra["cc_reports"][2].ue["served_bits"].sum() == 0.0
        assert rep.cell["cc_rb_used"][:, 2].sum() == 0
    assert np.array_equal(sim.ca.configured.sum(axis=0), np.full(sim.info.n_ues, 2))


def test_cross_cc_pf_favours_single_carrier_ues():
    """With half of the UEs CA-capable, cross-CC PF (aggregated average) gives the single-carrier UEs more
    throughput than independent per-CC PF (Wang et al., IEEE TWC 2010).

    PT-BR: Com metade dos UEs capazes de CA, o PF entre CCs (média agregada) dá mais vazão aos UEs de portadora
    única que o PF independente por CC (Wang et al., IEEE TWC 2010).
    """
    out = {}
    for pol in ("independent", "cross_cc_pf"):
        sim = Simulator(ca_cfg(SC_ADJ, capable_fraction=0.5, policy=pol), seed=1)
        r = sim.run(200)
        t = r.dataset.ue_served_bits.sum("slot").values
        n = sim.ca.n_ccs_ue
        out[pol] = (t[n == 1].mean(), t[n == 2].mean())
    assert out["cross_cc_pf"][0] > 1.2 * out["independent"][0]
    assert out["cross_cc_pf"][1] < out["independent"][1]


def test_context_ca_info_and_policy():
    sim = Simulator(ca_cfg(SC_26, policy="cross_cc_pf"), seed=1)
    ctx = sim.begin_slot()
    assert ctx.ca is not None and ctx.ca.cc == 0 and ctx.ca.n_cc == 2
    assert ctx.avg_tput_bps is sim.ca.avg_agg_bps
    sctx = sim.ca.contexts()[0]
    assert sctx.ca.cc == 1 and sctx.info.fc_hz == 2.6e9 and sctx.avg_tput_bps is sim.ca.avg_agg_bps
    sim.end_slot(sim.scheduler.allocate(ctx))
    sim2 = Simulator(ca_cfg(SC_26), seed=1)
    ctx2 = sim2.begin_slot()
    assert (
        ctx2.avg_tput_bps is sim2.avg_tput_bps
        and sim2.ca.contexts()[0].avg_tput_bps is sim2.ca.carriers[0].avg_tput_bps
    )


def test_scell_allocation_to_unconfigured_ue_raises():
    sim = Simulator(ca_cfg(SC_26, capable_fraction=0.0), seed=1)
    ctx = sim.begin_slot()
    cc = sim.ca.carriers[0]
    bad = Allocation.empty(sim.info.n_cells, sim.info.n_ues, cc.info.n_rb)
    u = 0
    bad.rb_owner[sim.ues.serving_cell[u], :4] = u
    bad.mcs[u], bad.layers[u] = -1, 1
    sim.ca.set_allocation(1, bad)
    alloc0 = sim.scheduler.allocate(ctx)
    with pytest.raises(AllocationError, match="serving cell"):
        sim.end_slot(alloc0)
    # the rejected allocation left the slot open and nothing was simulated: the slot can be closed again
    # PT: a alocação rejeitada deixou o slot aberto e nada foi simulado: o slot pode ser fechado de novo
    assert sim.slot == 0 and sim._tb.next_tb == 0 and sim.traffic.stats()["delivered_bits"].sum() == 0
    assert sim.ca._override == {}  # consumed even on failure / PT: consumida mesmo na falha
    rep = sim.end_slot(alloc0)
    ref = Simulator("minimal", seed=1)
    c = ref.begin_slot()
    assert np.array_equal(rep.ue["served_bits"], ref.end_slot(ref.scheduler.allocate(c)).ue["served_bits"])
    with pytest.raises(ValueError):
        sim.ca.set_allocation(0, bad)


def test_external_scell_allocation_is_used():
    sim = Simulator(ca_cfg(SC_26), seed=1)
    ctx = sim.begin_slot()
    empty = Allocation.empty(sim.info.n_cells, sim.info.n_ues, sim.ca.carriers[0].info.n_rb)
    sim.ca.set_allocation(1, empty)
    rep = sim.end_slot(sim.scheduler.allocate(ctx))
    assert rep.cell["cc_rb_used"][:, 1].sum() == 0 and rep.cell["cc_rb_used"][:, 0].sum() > 0
    rep = sim.step()  # one shot / PT: uma vez só
    assert rep.cell["cc_rb_used"][:, 1].sum() > 0


# ============================================================================ shared buffer / buffer compartilhado
@pytest.fixture(scope="module")
def drl_ca_run():
    cfg = ca_cfg(
        [{"fc_ghz": 2.6, "bandwidth_mhz": 10}],
        base="drl_small",
        extra={"metrics": ["throughput", "bler", "carrier_aggregation"], "results": {"record": True}},
    )
    sim = Simulator(cfg, seed=2)
    reports = []
    sim.add_observer(reports.append)
    res = sim.run(150)
    return sim, res, reports


def test_shared_buffer_conservation_and_no_double_count(drl_ca_run):
    """Finite traffic (FTP3 over RLC AM), NR HARQ on both CCs: bits are conserved in the shared buffer, every
    TB id is unique across CCs and the delivered bits equal the bits ACKed on the CCs.

    PT-BR: Tráfego finito (FTP3 sobre RLC AM), HARQ NR nas duas CCs: os bits são conservados no buffer
    compartilhado, todo id de TB é único entre as CCs e os bits entregues são os confirmados nas CCs.
    """
    sim, res, reports = drl_ca_run
    st = sim.traffic.stats()
    lhs = st["delivered_bits"] + st["dropped_bits"] + sim.traffic.buffer_bits() + st["in_flight_bits"]
    assert np.allclose(st["arrived_bits"], lhs)
    served = np.sum([r.ue["served_bits"] for r in reports], axis=0)
    assert np.allclose(served, np.sum([r.ue["cc_served_bits"].sum(axis=1) for r in reports], axis=0))
    assert np.all(served <= st["arrived_bits"] + 1e-6)
    ids = [int(t) for r in reports for c in r.extra["cc_reports"] for t in c.extra["harq_events"].acked_tb]
    assert len(ids) == len(set(ids)), "a TB id was acknowledged twice"
    sm = res.summary
    assert sm["cc1_sum_tput_mbps"] > 0.0 and 0.0 < sm["multi_cc_fraction"] <= 1.0
    assert sm["ca_sum_tput_mbps"] == pytest.approx(sm["cc0_sum_tput_mbps"] + sm["cc1_sum_tput_mbps"])
    assert sm["ca_sum_tput_mbps"] == pytest.approx(sm["sum_tput_mbps"])  # throughput metric sees the aggregate
    for k in (0, 1):
        assert 0.0 < sm[f"cc{k}_rb_utilization"] <= 1.0 and 0.0 <= sm[f"cc{k}_initial_bler"] < 0.5


def test_scell_sees_residual_buffer():
    """The SCell scheduler sees the start-of-slot buffer minus the new-data bits granted on the PCell, and never
    grants new data to a UE whose residual buffer is empty.

    PT-BR: O escalonador da SCell vê o buffer do início do slot menos os bits de dados novos concedidos na PCell, e
    nunca concede dados novos a um UE cujo buffer residual está vazio.
    """
    sim = Simulator(ca_cfg([{"fc_ghz": 2.6, "bandwidth_mhz": 10}], base="drl_small"), seed=4)
    checked = 0
    for _ in range(80):
        ctx = sim.begin_slot()
        sctx = sim.ca.contexts()[0]
        buf0 = np.asarray(ctx.buffer_bits, dtype=float).copy()
        rep = sim.end_slot(sim.scheduler.allocate(ctx))
        c0, c1 = rep.extra["cc_reports"]
        new0 = np.asarray(c0.ue["scheduled"]) & ~np.asarray(c0.ue["is_retx"], dtype=bool)
        granted = np.where(new0, np.asarray(c0.ue["tbs_bits"], dtype=float), 0.0)
        assert np.array_equal(sctx.ca.granted_bits, granted)
        assert np.array_equal(sctx.buffer_bits, np.maximum(buf0 - granted, 0.0))
        new1 = np.asarray(c1.ue["scheduled"]) & ~np.asarray(c1.ue["is_retx"], dtype=bool)
        assert not np.any(new1 & (sctx.buffer_bits <= 0))
        checked += int((new0 & new1).sum())
    assert checked > 0, "no UE was served on both CCs in the same slot"


def test_results_dataset_has_cc_dimension(drl_ca_run):
    _, res, _ = drl_ca_run
    ds = res.dataset
    assert ds.ue_cc_served_bits.dims == ("slot", "ue", "cc") and ds.sizes["cc"] == 2
    assert ds.cell_cc_rb_used.dims == ("slot", "cell", "cc")
    assert np.allclose(ds.ue_cc_served_bits.sum("cc"), ds.ue_served_bits)
    assert list(ds.cc_fc_ghz.values) == [3.5, 2.6] and list(ds.cc_n_rb.values) == [24, 24]
    assert set(np.unique(ds.ue_n_cc.values)) == {2}


def test_provenance_lists_scell_components(drl_ca_run):
    sim, _, _ = drl_ca_run
    comps = sim.provenance()["components"]
    assert comps["carriers.secondary[0].harq"]["ref"] == "harq/nr"
    assert comps["carriers.secondary[0].scheduler"]["ref"] == "scheduler/score"
    assert sim.provenance()["config"]["carriers"]["secondary"][0]["fc_ghz"] == 2.6


# ============================================================================ aggregation / agregação
def _fake(n_u, sched, served, tbs, mcs, n_c=2, n_rb=4):
    ue = {
        "serving_cell": np.zeros(n_u, np.int32),
        "n_rb": np.where(sched, 2, 0).astype(np.int32),
        "scheduled": np.asarray(sched, bool),
        "mcs": np.asarray(mcs),
        "layers": np.ones(n_u, np.int32),
        "tbs_bits": np.asarray(tbs),
        "is_retx": np.zeros(n_u, bool),
        "ack": np.asarray(sched, bool),
        "bler": np.zeros(n_u),
        "served_bits": np.asarray(served, float),
        "buffer_bits": np.zeros(n_u),
        "sinr_eff_db": np.where(sched, 1.0 + np.asarray(mcs), np.nan),
        "wideband_sinr_db": np.zeros(n_u),
        "avg_tput_bps": np.zeros(n_u),
        "group": np.zeros(n_u, np.int32),
        "interrupted": np.zeros(n_u, bool),
    }
    cell = {"rb_used": np.full(n_c, 2, np.int32), "served_bits": np.full(n_c, float(np.sum(served)) / n_c)}
    return SlotReport(slot=0, t_s=0.0, ue=ue, cell=cell, allocation=Allocation.empty(n_c, n_u, n_rb))


def test_aggregate_reports_random():
    rng = np.random.default_rng(5)
    for _ in range(50):
        k, n_u = int(rng.integers(1, 4)), int(rng.integers(1, 7))
        reps = []
        for i in range(k):
            sched = rng.random(n_u) < 0.6
            tbs = np.where(sched, rng.integers(1, 1000, n_u), 0)
            served = np.where(sched & (rng.random(n_u) < 0.8), tbs, 0)
            reps.append(_fake(n_u, sched, served, tbs, np.full(n_u, 10 * i)))
        agg = aggregate_reports(reps, np.ones(n_u), np.full(n_u, 7.0))
        assert np.allclose(agg.ue["served_bits"], sum(r.ue["served_bits"] for r in reps))
        assert np.array_equal(agg.ue["n_rb"], sum(r.ue["n_rb"] for r in reps))
        assert np.array_equal(agg.ue["scheduled"], np.any([r.ue["scheduled"] for r in reps], axis=0))
        assert agg.ue["cc_served_bits"].shape == (n_u, k) and agg.cell["cc_rb_used"].shape == (2, k)
        assert np.array_equal(agg.cell["rb_used"], sum(r.cell["rb_used"] for r in reps))
        for u in range(n_u):
            on = [i for i in range(k) if reps[i].ue["scheduled"][u]]
            src = on[0] if on else 0
            for f in TB_FIELDS:
                a, b = agg.ue[f][u], reps[src].ue[f][u]
                assert (np.isnan(a) and np.isnan(b)) if isinstance(a, float) and np.isnan(a) else a == b, f
        assert agg.allocation is reps[0].allocation and agg.extra["cc_reports"] is reps
        assert np.all(agg.ue["buffer_bits"] == 7.0)


# ============================================================================ other modes / outros modos
def test_unsupported_combinations_raise():
    with pytest.raises(ValueError, match="downlink"):
        Simulator(ca_cfg(SC_26, extra={"link": "ul"}), seed=1)
    with pytest.raises(ValueError, match="SISO"):
        Simulator(ca_cfg(SC_26, extra={"phy": {"max_layers": 2}, "carrier": {"n_tx": 2, "n_rx": 2}}), seed=1)


def test_tdd_blanks_scells_in_uplink_slots():
    sim = Simulator(ca_cfg(SC_26, extra={"uplink": {"duplex": {"name": "tdd"}}}), seed=1)
    seen_ul = False
    for _ in range(20):
        slot = sim.slot
        rep = sim.step()
        if not sim.dl_active(slot):
            seen_ul = True
            assert rep.cell["cc_rb_used"].sum() == 0
    assert seen_ul


def test_mobility_and_serving_change_flush_scells():
    """Moving UEs refresh the SCell large scale; a serving-cell change (handover) flushes the SCell HARQ
    entity of the UE and resets its SCell state, as on the PCell (the SCells follow the PCell).

    PT-BR: UEs em movimento atualizam a grande escala das SCells; uma mudança de célula servidora (handover)
    esvazia a entidade HARQ da SCell do UE e zera o seu estado na SCell, como na PCell (as SCells seguem a PCell).
    """
    cfg = ca_cfg(
        SC_26,
        extra={
            "simulation": {"ls_update_distance_m": 0.2},
            "mobility": {"name": "linear", "params": {"speed_kmh": 120.0}},
            "phy": {"harq": {"name": "nr"}, "link_adaptation": "olla", "link_abstraction": "miesm"},
        },
    )
    sim = Simulator(cfg, seed=3)
    v0 = sim.links.version
    for _ in range(30):
        rep = sim.step()
        assert np.all(np.isfinite(rep.ue["served_bits"]))
    cc = sim.ca.carriers[0]
    assert sim.links.version > v0 and cc.links.version == sim.links.version
    assert np.allclose(cc.links.pathloss_db - sim.links.pathloss_db, 20.0 * np.log10(2.6 / 3.5))
    busy = np.flatnonzero((cc.harq.tb_id >= 0).any(axis=1))
    assert busy.size, "no SCell HARQ process in use"
    u = int(busy[0])
    serv = sim.ues.serving_cell.copy()
    serv[u] = (serv[u] + 1) % sim.info.n_cells
    sim._set_serving(serv)
    assert np.all(cc.harq.tb_id[u] < 0)
    rep = sim.step()
    assert np.all(np.isfinite(rep.ue["served_bits"]))


def test_rl_env_runs_on_ca_scenario():
    pytest.importorskip("gymnasium")
    from vektorran.rl.env import VektorRanEnv

    env = VektorRanEnv(
        ca_cfg([{"fc_ghz": 2.6, "bandwidth_mhz": 10}], base="drl_small"), episode_slots=10, warmup_slots=2
    )
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        assert env.observation_space.contains(obs)
        obs, r, _, trunc, _ = env.step(env.action_space.sample())
        assert np.isfinite(r)
    assert trunc


def test_catalog_ca_scenario_runs_a_few_slots():
    sim = Simulator("3gpp_uma_ca", seed=1, overrides={"simulation.n_slots": 3})
    res = sim.run()
    assert res.summary["n_cc"] == 2.0 and res.summary["ca_sum_tput_mbps"] >= 0.0


# ============================================================================ config checks / verificações de config
def _scn(secondary, **kw):
    """Validated minimal scenario (PCell 3.5 GHz, 10 MHz) with ``secondary``. PT-BR: Cenário minimal validado."""
    return ScenarioConfig.model_validate({"name": "t", "carriers": {"secondary": secondary, **kw},
                                          "carrier": {"fc_ghz": 3.5, "bandwidth_mhz": 10}})  # fmt: skip


def test_config_rejects_overlap_duplicates_rbs_and_power():
    with pytest.raises(ValueError, match="overlap"):
        _scn([{"fc_ghz": 3.505, "bandwidth_mhz": 10}])  # overlaps the PCell / PT: sobrepõe a PCell
    with pytest.raises(ValueError, match="overlap"):
        _scn([{"fc_ghz": 2.6, "bandwidth_mhz": 20}, {"fc_ghz": 2.61, "bandwidth_mhz": 10}])
    _scn([{"fc_ghz": 3.51, "bandwidth_mhz": 10}])  # adjacent channels are allowed / PT: adjacentes são permitidos
    with pytest.raises(ValueError, match="duplicate"):
        _scn([{"name": "a", "fc_ghz": 2.6}, {"name": "a", "fc_ghz": 2.1}])
    with pytest.raises(ValueError, match="duplicate"):
        _scn([{"fc_ghz": 2.6}, {"name": "scell1", "fc_ghz": 2.1}])
    with pytest.raises(ValueError, match="exceeds"):
        _scn([{"fc_ghz": 2.6, "bandwidth_mhz": 10, "n_rb": 53}])  # 52 at 15 kHz / PT: 52 em 15 kHz
    assert _scn([{"fc_ghz": 2.6, "bandwidth_mhz": 10, "n_rb": 40}]).carriers.secondary[0].n_rb == 40
    for p in (-31.0, 81.0):
        with pytest.raises(ValueError):
            _scn([{"fc_ghz": 2.6, "bs_tx_power_dbm": p}])
    with pytest.raises(ValueError, match="shared"):
        _scn([{"fc_ghz": 2.6, "bs_tx_power_dbm": 40.0}], power_split="shared")


def test_config_warns_on_nonstandard_bandwidth_and_unused_scells():
    with pytest.warns(UserWarning, match="Table 5.3.2-1"):
        c = _scn([{"fc_ghz": 2.6, "bandwidth_mhz": 12}])
    assert 1 <= c.carriers.secondary[0].n_rb <= 12_000 // (12 * 15)
    with pytest.raises(ValueError, match="exceeds"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _scn([{"fc_ghz": 2.6, "bandwidth_mhz": 12, "n_rb": 67}])  # ⌊12 MHz / 180 kHz⌋ = 66
    with pytest.warns(UserWarning, match="still simulated"):
        _scn([{"fc_ghz": 2.6}, {"fc_ghz": 2.1}], max_ccs_per_ue=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _scn([{"fc_ghz": 2.6}, {"fc_ghz": 2.1}], max_ccs_per_ue=3)


def test_capability_rounds_half_up():
    cfg = CarrierAggregationConfig(secondary=[{"fc_ghz": 2.6}], capable_fraction=0.5)
    n = ue_cc_counts(5, 2, cfg, np.random.default_rng(0))  # 2.5 → 3 (round() would give 2)
    assert (n == 2).sum() == 3


def test_power_split_shared():
    sc = [{"fc_ghz": 2.6, "bandwidth_mhz": 10}, {"fc_ghz": 2.1, "bandwidth_mhz": 20}]
    a = Simulator(ca_cfg(sc), seed=1)
    b = Simulator(ca_cfg(sc, power_split="shared"), seed=1)
    off = 10.0 * np.log10(40.0 / np.array([10.0, 10.0, 20.0]))  # ΣBW = 40 MHz
    assert np.allclose(b.cells.tx_power_dbm, a.cells.tx_power_dbm - off[0])
    for k, (ca_, cb) in enumerate(zip(a.ca.carriers, b.ca.carriers, strict=True), start=1):
        assert np.allclose(ca_.tx_power_dbm, a.cells.tx_power_dbm)  # per_cc: full power / PT: potência cheia
        assert np.allclose(cb.tx_power_dbm, a.cells.tx_power_dbm - off[k])
        assert np.allclose(cb.links.rx_rb_mw, ca_.links.rx_rb_mw * 10.0 ** (-off[k] / 10.0))
    assert np.allclose(b.links.rx_rb_mw, a.links.rx_rb_mw * 10.0 ** (-off[0] / 10.0))
    tot = 10.0 ** (b.cells.tx_power_dbm / 10.0) + sum(10.0 ** (c.tx_power_dbm / 10.0) for c in b.ca.carriers)
    assert np.allclose(tot, 10.0 ** (a.cells.tx_power_dbm / 10.0))  # one budget / PT: um orçamento


def test_pathloss_random_parts_shared_across_ccs():
    """The TR 38.901 random parts (UMa h_E, O2I) are keyed by the PCell's hash seed: the SCell pathloss at the
    PCell frequency reproduces the PCell's exactly.

    PT-BR: As partes aleatórias da TR 38.901 (h_E da UMa, O2I) são indexadas pela semente de hash da PCell: a
    perda de percurso da SCell na frequência da PCell reproduz exatamente a da PCell.
    """
    sim = Simulator("3gpp_uma_ca", seed=1, overrides={"deployment.params.ue_per_cell": 3})
    cc = sim.ca.carriers[0]
    assert not np.allclose(cc.links.pathloss_db, sim.links.pathloss_db)
    cc.fc_ghz = sim.info.fc_hz / 1e9
    sim.ca.update_large_scale(np.arange(sim.info.n_ues))
    assert np.array_equal(cc.links.pathloss_db, sim.links.pathloss_db)


def test_clear_allocation_and_wrong_shape():
    sim = Simulator(ca_cfg(SC_26), seed=1)
    ctx = sim.begin_slot()
    n_rb = sim.ca.carriers[0].info.n_rb
    sim.ca.set_allocation(1, Allocation.empty(sim.info.n_cells, sim.info.n_ues, n_rb))
    sim.ca.clear_allocation(1)
    assert sim.ca._override == {}
    sim.ca.set_allocation(1, Allocation.empty(sim.info.n_cells, sim.info.n_ues, n_rb + 1))
    alloc0 = sim.scheduler.allocate(ctx)
    with pytest.raises(AllocationError, match="shape"):
        sim.end_slot(alloc0)
    assert sim.slot == 0 and sim.ca._override == {}
    rep = sim.end_slot(alloc0)
    assert rep.cell["cc_rb_used"][:, 1].sum() > 0


# ============================================================================ BLER / HARQ events over CCs
def test_bler_metric_and_reward_count_every_cc():
    """A slot where the PCell ACKs and the SCell NACKs every TB: the BLER metric, the BLER reward and the
    aggregated HARQ events see the SCell TBs (the aggregated TB fields alone would show only the PCell).

    PT-BR: Um slot em que a PCell dá ACK e a SCell NACK em todo TB: a métrica de BLER, a recompensa de BLER e os
    eventos HARQ agregados veem os TBs da SCell (somente os campos de TB agregados mostrariam apenas a PCell).
    """
    n_u = 4
    sched = np.ones(n_u, bool)
    r0 = _fake(n_u, sched, np.full(n_u, 100.0), np.full(n_u, 100), np.full(n_u, 5))
    r1 = _fake(n_u, sched, np.zeros(n_u), np.full(n_u, 100), np.full(n_u, 7))
    r1.ue["ack"] = np.zeros(n_u, bool)
    i = np.arange(2, dtype=np.int64)
    ev0 = HarqEvents(i, i, np.ones(2), *(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)) * 2,
                     i, np.ones(2, bool), np.ones(2, bool), acked_tx_slot=np.zeros(2, np.int64))  # fmt: skip
    ev1 = HarqEvents.empty()
    ev1.failed_ue, ev1.failed_tb, ev1.failed_bits = np.array([3]), np.array([9]), np.array([100.0])
    r0.extra["harq_events"], r1.extra["harq_events"] = ev0, ev1
    agg = aggregate_reports([r0, r1], np.ones(n_u), np.zeros(n_u))
    assert np.all(agg.ue["ack"])  # lowest-index CC / PT: CC de menor índice
    info = Simulator("minimal", seed=1).info
    m = registry.create("metric", "bler", {})
    m.reset(info)
    m.on_slot(agg)
    assert m.summary()["bler"] == 0.5 and m.summary()["initial_bler"] == 0.5
    rew = registry.create("reward", "bler", {})
    assert rew.reward(agg, None, None) == -0.5
    ev = agg.extra["harq_events"]
    assert list(ev.acked_tb) == [0, 1] and list(ev.failed_tb) == [9] and ev.acked_tx_slot is None
    assert concat_harq_events([ev0, None]) is ev0 and concat_harq_events([]).acked_ue.size == 0
    m2 = registry.create("metric", "bler", {})
    m2.reset(info)
    m2.on_slot(r0)  # single carrier: unchanged / PT: portadora única: inalterado
    assert m2.summary()["bler"] == 0.0


def test_bler_metric_matches_cc_reports(drl_ca_run):
    _, res, reports = drl_ca_run
    n = nack = 0
    for r in reports:
        for c in r.extra["cc_reports"]:
            s = np.asarray(c.ue["scheduled"], bool) & (np.asarray(c.ue["tbs_bits"]) > 0)
            n += int(s.sum())
            nack += int((s & ~np.asarray(c.ue["ack"], bool)).sum())
        ev = r.extra["harq_events"]
        assert ev.acked_tb.size == sum(c.extra["harq_events"].acked_tb.size for c in r.extra["cc_reports"])
    assert n > 0 and res.summary["bler"] == pytest.approx(nack / n)


# ============================================================================ handover / results
def test_scell_harq_requeue_on_handover_conserves_bits():
    """``rrm.harq_on_ho: drop`` requeues the payload of the flushed SCell HARQ processes into the shared buffer;
    the bits stay conserved and are delivered later.

    PT-BR: ``rrm.harq_on_ho: drop`` reenfileira no buffer compartilhado a carga útil dos processos HARQ esvaziados da
    SCell; os bits continuam conservados e são entregues depois.
    """
    sim = Simulator(ca_cfg(SC_26, base="drl_small", extra={"rrm": {"harq_on_ho": "drop"}}), seed=2)
    cc = sim.ca.carriers[0]
    for _ in range(200):
        sim.step()
        busy = np.flatnonzero((cc.harq.tb_id >= 0).any(axis=1))
        if busy.size:
            break
    assert busy.size, "no SCell HARQ process in use"
    u = int(busy[0])
    buf = float(np.asarray(sim.traffic.buffer_bits())[u])
    serv = sim.ues.serving_cell.copy()
    serv[u] = (serv[u] + 1) % sim.info.n_cells
    sim._set_serving(serv)
    assert np.all(cc.harq.tb_id[u] < 0)
    assert float(np.asarray(sim.traffic.buffer_bits())[u]) > buf  # requeued / PT: reenfileirado
    for _ in range(60):
        sim.step()
        st = sim.traffic.stats()
        lhs = st["delivered_bits"] + st["dropped_bits"] + sim.traffic.buffer_bits() + st["in_flight_bits"]
        assert np.allclose(st["arrived_bits"], lhs)


def test_dataset_without_carriers_is_unchanged():
    """``carriers: null`` is the single-carrier path: same dataset (values and attrs), no ``cc`` dimension.

    PT-BR: ``carriers: null`` é o caminho de portadora única: mesmo conjunto de dados (valores e attrs), sem dimensão
    ``cc``.
    """
    rec = {"results": {"record": True}}
    a = Simulator({"extends": "minimal", **rec}, seed=1).run(20)
    b = Simulator({"extends": "minimal", "carriers": None, **rec}, seed=1).run(20)
    assert "cc" not in a.dataset.dims and not any(str(v).startswith(("ue_cc", "cell_cc")) for v in a.dataset)
    assert a.dataset.identical(b.dataset)
    pa, pb = json.loads(json.dumps(a.provenance, default=str)), json.loads(json.dumps(b.provenance, default=str))
    for p in (pa, pb):
        p.pop("created_utc", None)
        p.get("git", {}).pop("dirty", None)
    assert pa == pb and "carriers" not in pa["config"]


def test_save_netcdf_and_parquet_with_cc_dimension(drl_ca_run, tmp_path):
    xr = pytest.importorskip("xarray")
    _, res, _ = drl_ca_run
    out = res.save(tmp_path, formats=("netcdf",))
    with xr.open_dataset(out["netcdf"]) as ds:
        assert ds.ue_cc_served_bits.dims == ("slot", "ue", "cc")
        assert np.allclose(ds.ue_cc_served_bits.values, res.dataset.ue_cc_served_bits.values)
        assert list(ds.cc_fc_ghz.values) == [3.5, 2.6] and ds.ue_n_cc.dims == ("ue",)
    pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    out = res.save(tmp_path / "pq", formats=("parquet",))
    df = pd.read_parquet(out["parquet_ue_cc"])
    assert {"slot", "ue", "cc", "ue_cc_served_bits"} <= set(df.columns)
    assert len(df) == res.dataset.sizes["slot"] * res.dataset.sizes["ue"] * 2
    assert "parquet_cell_cc" in out and "parquet_ue" in out
