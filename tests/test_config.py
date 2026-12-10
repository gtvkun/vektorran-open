import pytest

from vektorran.core.config import (
    ScenarioConfig,
    deep_merge,
    list_scenarios,
    load_scenario,
    max_n_rb,
)


def test_defaults_are_valid_and_resolved():
    cfg = ScenarioConfig()
    assert cfg.simulation.numerology == 0 and cfg.simulation.scs_khz == 15
    assert cfg.slot_duration_s == pytest.approx(1e-3)
    assert cfg.carrier.n_rb == 106  # 20 MHz @ 15 kHz, TS 38.101-1 Table 5.3.2-1
    # defaults of the component params are filled in
    assert cfg.mac.scheduler.params["alpha"] == 1.0
    d = cfg.resolved()
    assert d["simulation"]["slot_duration_s"] == pytest.approx(1e-3)


@pytest.mark.parametrize(
    ("bw", "scs", "fc", "n"),
    [(10, 15, 3.5, 52), (100, 30, 3.5, 273), (20, 30, 3.5, 51), (100, 120, 28.0, 66), (400, 120, 28, 264)],
)
def test_n_rb_tables(bw, scs, fc, n):
    assert max_n_rb(bw, scs, fc) == n


def test_numerology_scs_consistency():
    cfg = ScenarioConfig.model_validate({"simulation": {"scs_khz": 30}})
    assert cfg.simulation.numerology == 1
    assert cfg.slot_duration_s == pytest.approx(0.5e-3)
    with pytest.raises(ValueError):
        ScenarioConfig.model_validate({"simulation": {"scs_khz": 45}})
    with pytest.raises(ValueError):
        ScenarioConfig.model_validate({"simulation": {"scs_khz": 30, "numerology": 0}})


def test_component_params_validated():
    with pytest.raises(ValueError, match="invalid params"):
        ScenarioConfig.model_validate({"mac": {"scheduler": {"name": "proportional_fair", "params": {"alpha": -1}}}})
    with pytest.raises(ValueError, match="invalid params"):
        ScenarioConfig.model_validate({"mac": {"scheduler": {"name": "proportional_fair", "params": {"bogus": 1}}}})
    with pytest.raises(ValueError, match="no scheduler named"):
        ScenarioConfig.model_validate({"mac": {"scheduler": "nope"}})
    with pytest.raises(ValueError):
        ScenarioConfig.model_validate({"unknown_section": {}})


def test_shorthand_component_spec():
    cfg = ScenarioConfig.model_validate({"mac": {"scheduler": "round_robin"}})
    assert cfg.mac.scheduler.name == "round_robin" and cfg.mac.scheduler.params["buffer_aware"] is True


def test_catalog_extends_and_lineage():
    assert {"minimal", "minimal_dense"} <= set(list_scenarios())
    base = load_scenario("minimal")
    dense = load_scenario("minimal_dense")
    assert dense.lineage == ["catalog:minimal", "catalog:minimal_dense"]
    assert dense.deployment.params["ue_per_cell"] == 10
    assert dense.deployment.params["isd_m"] == base.deployment.params["isd_m"]  # inherited
    assert dense.carrier.n_rb == 50 and base.carrier.n_rb == 52
    assert dense.extends == "minimal"


def test_deep_merge_rules():
    base = {"a": {"x": 1, "y": 2}, "comp": {"name": "pf", "params": {"tc": 5}}, "l": [1, 2]}
    out = deep_merge(base, {"a": {"y": 3}, "comp": {"name": "rr"}, "l": [9]})
    assert out["a"] == {"x": 1, "y": 3}
    assert out["comp"] == {"name": "rr"}  # name changed -> params not inherited
    assert out["l"] == [9]
    out2 = deep_merge(base, {"comp": {"params": {"tc": 7}}})
    assert out2["comp"] == {"name": "pf", "params": {"tc": 7}}


def test_file_extends_chain_and_cycle(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: minimal\nname: a\nsimulation: {seed: 5}\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\nname: b\nmac: {scheduler: round_robin}\n", encoding="utf-8")
    cfg = load_scenario(tmp_path / "b.yaml")
    assert cfg.name == "b" and cfg.simulation.seed == 5
    assert cfg.mac.scheduler.name == "round_robin"
    assert cfg.lineage[0] == "catalog:minimal" and cfg.lineage[-1].endswith("b.yaml")
    (tmp_path / "c.yaml").write_text("extends: d.yaml\n", encoding="utf-8")
    (tmp_path / "d.yaml").write_text("extends: c.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cyclic"):
        load_scenario(tmp_path / "c.yaml")


def test_overrides_and_dict_extends():
    cfg = load_scenario("minimal", {"mac.scheduler": "round_robin", "simulation.seed": 9})
    assert cfg.mac.scheduler.name == "round_robin" and cfg.simulation.seed == 9
    cfg2 = load_scenario({"extends": "minimal", "carrier": {"bandwidth_mhz": 20}})
    assert cfg2.carrier.n_rb == 106 and cfg2.lineage == ["catalog:minimal", "<dict>"]
    cfg3 = cfg2.with_overrides({"mac.scheduler.params.alpha": 0.5})
    assert cfg3.mac.scheduler.params["alpha"] == 0.5


def test_plugins_relative_to_yaml(tmp_path):
    (tmp_path / "plug.py").write_text(
        "from vektorran.core.registry import register\n"
        "from vektorran.mac.round_robin import RoundRobin\n"
        "@register('scheduler', 'plug_rr', summary='rr copy')\n"
        "class PlugRR(RoundRobin):\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "s.yaml").write_text(
        "extends: minimal\nplugins: [./plug.py]\nmac: {scheduler: plug_rr}\n", encoding="utf-8"
    )
    from vektorran.core import registry

    try:
        cfg = load_scenario(tmp_path / "s.yaml")
        assert cfg.mac.scheduler.name == "plug_rr"
    finally:
        registry.unregister("scheduler", "plug_rr")


def test_missing_scenario():
    with pytest.raises(FileNotFoundError):
        load_scenario("no_such_scenario")
