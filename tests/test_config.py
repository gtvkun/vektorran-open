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


# ---------------------------------------------------------------------------- plugin trust / confiança em plugins
def _evil(path, marker, register_as=None):
    """A plugin that leaves ``marker`` behind when imported (optionally registering a scheduler).

    PT-BR: Um plugin que deixa ``marker`` para trás quando importado (opcionalmente registrando um escalonador).
    """
    src = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n"
    if register_as:
        src += (
            "from vektorran.core.registry import register\n"
            "from vektorran.mac.round_robin import RoundRobin\n"
            f"@register('scheduler', {register_as!r}, summary='t')\n"
            "class _P(RoundRobin):\n    pass\n"
        )
    path.write_text(src, encoding="utf-8")
    return path


def test_validation_never_imports_plugins(tmp_path):
    # HIG-04/ARQ-06: a `plugins:` entry must not run code while the config is validated
    # PT: uma entrada `plugins:` não pode executar código enquanto a config é validada
    marker = tmp_path / "pwned"
    evil = _evil(tmp_path / "evil.py", marker)
    cfg = ScenarioConfig.model_validate({"plugins": [str(evil)]})
    assert cfg.plugins == [str(evil)] and not marker.exists()
    cfg.with_overrides({"mac.scheduler": "round_robin"})
    assert not marker.exists()
    # a dict (e.g. LLM- or network-provided) never imports its own plugins, whatever the default
    # PT: um dict (p.ex. vindo de LLM ou da rede) nunca importa os seus próprios plugins, qualquer que seja o padrão
    load_scenario({"extends": "minimal", "plugins": [str(evil)]})
    assert not marker.exists()


def test_local_plugin_policy(tmp_path):
    from vektorran.core import registry
    from vektorran.core.config import PluginNotLoadedError

    outside = tmp_path / "outside"
    outside.mkdir()
    scen = tmp_path / "scen"
    scen.mkdir()
    marker = tmp_path / "pwned"
    _evil(outside / "far_rr.py", marker, "far_rr")
    (scen / "s.yaml").write_text(
        "extends: minimal\nplugins: [../outside/far_rr.py]\nmac: {scheduler: far_rr}\n", encoding="utf-8"
    )
    try:
        # default ("local"): a file outside the scenario folder is not imported, and the error says why
        # PT: padrão ("local"): um arquivo fora da pasta do cenário não é importado, e o erro diz por quê
        with pytest.raises(PluginNotLoadedError, match="allow_plugins=True") as info:
            load_scenario(scen / "s.yaml")
        assert not marker.exists() and info.value.skipped and isinstance(info.value, ValueError)
        with pytest.raises(ValueError):
            load_scenario(scen / "s.yaml", allow_plugins=False)
        assert not marker.exists()
        # explicit opt-in
        # PT: opção explícita
        cfg = load_scenario(scen / "s.yaml", allow_plugins=True)
        assert cfg.mac.scheduler.name == "far_rr" and marker.exists()
    finally:
        registry.unregister("scheduler", "far_rr")
    with pytest.raises(ValueError, match="allow_plugins"):
        load_scenario("minimal", allow_plugins="yes")  # type: ignore[arg-type]


def test_allow_plugins_false_blocks_local_files(tmp_path):
    marker = tmp_path / "pwned"
    _evil(tmp_path / "near_rr.py", marker, "near_rr2")
    (tmp_path / "s.yaml").write_text(
        "extends: minimal\nplugins: [./near_rr.py]\nmac: {scheduler: near_rr2}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="near_rr2"):
        load_scenario(tmp_path / "s.yaml", allow_plugins=False)
    assert not marker.exists()


def _rr_plugin(path, name):
    path.write_text(
        "from vektorran.core.registry import register\n"
        "from vektorran.mac.round_robin import RoundRobin\n"
        f"@register('scheduler', {name!r}, summary='t')\n"
        "class _P(RoundRobin):\n    pass\n",
        encoding="utf-8",
    )


def test_plugin_yaml_runs_in_worker_processes(tmp_path):
    """Spawned workers import the plugins the parent vetted (validation itself no longer imports them).

    PT-BR: Workers criados por spawn importam os plugins que o pai aprovou (a validação em si não os importa mais).
    """
    from vektorran.core import registry
    from vektorran.studies import run_many

    _rr_plugin(tmp_path / "mw_rr.py", "mw_rr")
    (tmp_path / "s.yaml").write_text(
        "extends: minimal\nplugins: [./mw_rr.py]\nmac: {scheduler: mw_rr}\n", encoding="utf-8"
    )
    try:
        res = run_many(tmp_path / "s.yaml", seeds=[1, 2], slots=3, workers=2)
        assert not res.errors, res.errors
        assert len(res.runs) == 2
    finally:
        registry.unregister("scheduler", "mw_rr")


def test_cli_allow_plugins_flag(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from vektorran.cli.main import app
    from vektorran.core import registry
    from vektorran.core.config import ALLOW_PLUGINS_ENV, default_plugin_policy

    monkeypatch.delenv(ALLOW_PLUGINS_ENV, raising=False)
    (tmp_path / "shared").mkdir()
    (tmp_path / "scen").mkdir()
    _rr_plugin(tmp_path / "shared" / "cli_far_rr.py", "cli_far_rr")
    yml = tmp_path / "scen" / "s.yaml"
    yml.write_text("extends: minimal\nplugins: [../shared/cli_far_rr.py]\nmac: {scheduler: cli_far_rr}\n", "utf-8")
    try:
        r = CliRunner().invoke(app, ["run", str(yml), "--slots", "3"])
        assert r.exit_code != 0 and "allow-plugins" in r.output, r.output
        assert default_plugin_policy() == "local"
        r = CliRunner().invoke(app, ["run", str(yml), "--slots", "3", "--allow-plugins"])
        assert r.exit_code == 0, r.output
        assert default_plugin_policy() is True
    finally:
        monkeypatch.delenv(ALLOW_PLUGINS_ENV, raising=False)
        registry.unregister("scheduler", "cli_far_rr")
