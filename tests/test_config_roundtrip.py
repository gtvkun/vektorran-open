"""Config round-trip, registry aliases, override merging and scenario lookup order."""

import json

import pytest
import yaml

from vektorran.core import registry
from vektorran.core.config import ScenarioConfig, apply_overrides, find_scenario, load_scenario


def test_resolved_config_roundtrip():
    cfg = load_scenario("minimal").with_overrides({"simulation.numerology": 1, "simulation.scs_khz": 30})
    d = cfg.resolved()
    assert d["simulation"]["slot_duration_s"] == pytest.approx(0.5e-3)
    again = load_scenario(json.loads(json.dumps(d)))
    assert again.resolved() == d
    again_yaml = load_scenario(yaml.safe_load(cfg.to_yaml()))
    assert again_yaml.resolved() == d


def test_derived_slot_duration_must_match():
    with pytest.raises(ValueError, match="derived"):
        ScenarioConfig.model_validate({"simulation": {"numerology": 1, "slot_duration_s": 1e-3}})


def test_registry_aliases():
    assert registry.get("scheduler", "pf").name == "proportional_fair"
    assert registry.get("scheduler", "RR").name == "round_robin"
    assert registry.canonical_name("scheduler", "max_c/i") == "max_ci"
    assert "pf" in registry.get_card("scheduler", "proportional_fair").aliases
    assert registry.aliases("scheduler")["scheduler"]["rr"] == "round_robin"
    # children do not inherit aliases
    for card in registry.catalog("scheduler"):
        if card.parent == "scheduler/proportional_fair":
            assert "pf" not in card.aliases
    # config stores the canonical name
    cfg = ScenarioConfig.model_validate({"mac": {"scheduler": "pf"}})
    assert cfg.mac.scheduler.name == "proportional_fair"


def test_with_overrides_name_and_params():
    base = load_scenario("minimal")
    for ov in (
        {"mac.scheduler": "gpf", "mac.scheduler.params": {"alpha": 2.0}},
        {"mac.scheduler.params": {"alpha": 2.0}, "mac.scheduler": "gpf"},
        {"mac.scheduler": "gpf", "mac.scheduler.params.alpha": 2.0},
    ):
        cfg = base.with_overrides(ov)
        assert cfg.mac.scheduler.name == "gpf"
        assert cfg.mac.scheduler.params["alpha"] == 2.0
    # same on an empty mapping (scaffold)
    out = apply_overrides({}, {"mac.scheduler": "pf", "mac.scheduler.params.alpha": 1.5})
    assert out == {"mac": {"scheduler": {"name": "pf", "params": {"alpha": 1.5}}}}


def test_find_scenario_cwd_does_not_shadow_catalog(tmp_path, monkeypatch):
    (tmp_path / "minimal.yaml").write_text("extends: minimal\nsimulation: {n_slots: 7}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    catalog = find_scenario("minimal")
    assert catalog.parent.name == "catalog"
    assert find_scenario("./minimal.yaml") == (tmp_path / "minimal.yaml").resolve()
    assert find_scenario("minimal.yaml") == (tmp_path / "minimal.yaml").resolve()
    assert load_scenario("./minimal.yaml").simulation.n_slots == 7
    # a bare name that exists only in the CWD is still found (last resort)
    (tmp_path / "only_here.yaml").write_text("extends: minimal\n", encoding="utf-8")
    assert find_scenario("only_here") == (tmp_path / "only_here.yaml").resolve()
