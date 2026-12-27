import json
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from vektorran.cli.main import app
from vektorran.core import registry
from vektorran.testing import assert_contracts

runner = CliRunner()


def _ok(args):
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output + (str(res.exception) if res.exception else "")
    return res.output


def test_catalog_and_show():
    out = _ok(["catalog"])
    assert "proportional_fair" in out and "free_space" in out
    out = _ok(["catalog", "scheduler"])
    assert "round_robin" in out and "free_space" not in out
    data = json.loads(_ok(["catalog", "pathloss", "--json"]))
    assert data[0]["kind"] == "pathloss"
    out = _ok(["show", "scheduler", "proportional_fair"])
    assert "beta" in out and "buffer_aware" in out and "references" in out
    assert runner.invoke(app, ["show", "scheduler", "nope"]).exit_code == 2
    assert runner.invoke(app, ["catalog", "nokind"]).exit_code == 2
    assert "minimal_dense" in _ok(["scenarios"])


def test_run_and_save(tmp_path):
    out = _ok(["run", "minimal", "--slots", "20", "--out", str(tmp_path), "--set", "mac.scheduler=round_robin"])
    assert "mean_ue_tput_mbps" in out
    assert (tmp_path / "results.nc").exists() and (tmp_path / "provenance.json").exists()
    prov = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert prov["components"]["mac.scheduler"]["ref"] == "scheduler/round_robin"
    cfg = _ok(["run", "minimal_dense", "--show-config"])
    assert "lineage" in cfg and "catalog:minimal" in cfg


def test_test_command():
    out = _ok(["test", "scheduler", "proportional_fair"])
    assert "0 failed" in out and "status" in out
    assert runner.invoke(app, ["test", "scheduler", "nope"]).exit_code == 2


def test_compare(tmp_path):
    csv = tmp_path / "cmp.csv"
    out = _ok(
        [
            "compare",
            "--scenario",
            "minimal",
            "--schedulers",
            "round_robin,proportional_fair",
            "--slots",
            "20",
            "--seeds",
            "1",
            "--metrics",
            "mean_ue_tput_mbps,jain_index",
            "--out",
            str(csv),
        ]
    )
    assert "round_robin" in out and "proportional_fair" in out and "jain_index" in out
    assert csv.read_text(encoding="utf-8").startswith("variant,")
    res = runner.invoke(app, ["compare", "-s", "minimal", "--schedulers", "nope", "-n", "2"])
    assert res.exit_code == 2


@pytest.mark.parametrize(
    ("kind", "base"),
    [
        ("scheduler", "proportional_fair"),
        ("pathloss", "free_space"),
        ("traffic", "full_buffer"),
        ("metric", "throughput"),
    ],
)
def test_new_generates_component_that_passes_contracts(tmp_path, kind, base):
    name = f"gen_{kind}_x"
    out = _ok(["new", kind, "--from", base, "--name", name, "--dir", str(tmp_path)])
    assert "created module" in out
    folder = tmp_path / name
    assert (folder / f"{name}.py").exists() and (folder / f"test_{name}.py").exists()
    assert (folder / "example.yaml").exists()
    try:
        registry.import_path(folder / f"{name}.py")
        card = registry.get_card(kind, name)
        assert card.parent == f"{kind}/{base}"
        assert_contracts(kind, name)
        # the example scenario uses the new component and runs
        from vektorran import Simulator

        sim = Simulator(folder / "example.yaml")
        sim.step()
        # CLI test of the generated component
        assert "0 failed" in _ok(["test", kind, name, "--plugin", str(folder / f"{name}.py")])
    finally:
        registry.unregister(kind, name)
    # duplicate folder / invalid name are rejected
    assert (
        runner.invoke(app, ["new", kind, "--from", base, "--name", "Bad-Name", "--dir", str(tmp_path)]).exit_code == 2
    )


def test_generated_tests_pass_under_pytest(tmp_path):
    _ok(["new", "scheduler", "--from", "proportional_fair", "--name", "my_pf", "--dir", str(tmp_path)])
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path / "my_pf")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "2 passed" in proc.stdout


# ---------------------------------------------------------------------------- polish (v0.2 CLI)
def test_catalog_filters_and_suggestions():
    out = _ok(["catalog", "scheduler", "--status", "tested"])
    assert "proportional_fair" in out
    data = json.loads(_ok(["catalog", "scheduler", "--status", "tested", "--json"]))
    assert data and all(c["status"] == "tested" for c in data)
    data = json.loads(_ok(["catalog", "--query", "proportional", "--json"]))
    assert any(c["name"] == "proportional_fair" for c in data)
    res = runner.invoke(app, ["catalog", "sheduler"])
    assert res.exit_code == 2 and "Did you mean: scheduler" in res.output
    assert runner.invoke(app, ["catalog", "--status", "bogus"]).exit_code == 2


def test_show_alias_single_name_lineage(tmp_path):
    out = _ok(["show", "pf"])
    assert "scheduler/proportional_fair" in out and "lineage" in out and "minimal" in out
    data = json.loads(_ok(["show", "scheduler", "rr", "--json"]))
    assert data["name"] == "round_robin" and data["lineage"] == ["scheduler/round_robin"]
    assert "properties" in data["params_schema"]
    res = runner.invoke(app, ["show", "scheduler", "prop_fair"])
    assert res.exit_code == 2 and "proportional_fair" in res.output
    _ok(["new", "scheduler", "--from", "pf", "--name", "lin_pf", "--dir", str(tmp_path)])
    try:
        out = _ok(["show", "scheduler", "lin_pf", "--plugin", str(tmp_path / "lin_pf" / "lin_pf.py")])
        assert "scheduler/lin_pf <- scheduler/proportional_fair" in out
    finally:
        registry.unregister("scheduler", "lin_pf")


def test_scenarios_tree():
    out = _ok(["scenarios"])
    assert "3gpp_uma" in out and "3gpp_umi" in out and "minimal_dense" in out
    data = json.loads(_ok(["scenarios", "--json"]))
    assert data["3gpp_umi"]["extends"] == ["3gpp_uma"]


def test_new_scenario(tmp_path):
    out = _ok(
        [
            "new",
            "scenario",
            "--from",
            "minimal",
            "--name",
            "my_scn",
            "--dir",
            str(tmp_path),
            "--set",
            "mac.scheduler=rr",
        ]
    )
    path = tmp_path / "my_scn.yaml"
    assert "created scenario" in out and path.exists()
    from vektorran import load_scenario

    cfg = load_scenario(path)
    assert cfg.mac.scheduler.name == "round_robin" and cfg.lineage[0] == "catalog:minimal"
    res = runner.invoke(app, ["new", "scenario", "--from", "minimall", "--name", "x", "--dir", str(tmp_path)])
    assert res.exit_code == 2 and "Did you mean: minimal" in res.output
    assert (
        runner.invoke(
            app, ["new", "scenario", "--from", "minimal", "--name", "my_scn", "--dir", str(tmp_path)]
        ).exit_code
        == 2
    )
    res = runner.invoke(app, ["new", "schedulr", "--from", "pf", "--name", "zz", "--dir", str(tmp_path)])
    assert res.exit_code == 2 and "scheduler" in res.output


def test_run_multi_seed_parallel(tmp_path):
    out = _ok(["run", "minimal", "-n", "5", "--seeds", "2", "--workers", "2", "--out", str(tmp_path), "--quiet"])
    assert "mean_ue_tput_mbps" in out
    for s in (1, 2):
        assert (tmp_path / f"seed_{s}" / "results.nc").exists()
        prov = json.loads((tmp_path / f"seed_{s}" / "provenance.json").read_text(encoding="utf-8"))
        assert prov["origin"] == "cli" and prov["rng"]["master_seed"] == s
    summ = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summ["seeds"] == [1, 2] and summ["stats"]["minimal"]["mean_ue_tput_mbps"]["n"] == 2
    data = json.loads(_ok(["run", "minimal", "-n", "3", "--json"]))
    assert data["n_slots"] == 3.0
    res = runner.invoke(app, ["run", "minimal", "-n", "2", "--set", "mac.sheduler=rr"])
    assert res.exit_code == 2 and "Did you mean: scheduler" in res.output
    res = runner.invoke(app, ["run", "minimall", "-n", "2"])
    assert res.exit_code == 2 and "minimal" in res.output


def test_compare_seeds_ci_markdown(tmp_path):
    md = tmp_path / "cmp.md"
    out = _ok(
        [
            "compare",
            "-s",
            "minimal",
            "--schedulers",
            "pf,rr",
            "-n",
            "5",
            "--seeds",
            "3",
            "--metrics",
            "mean_ue_tput_mbps",
            "--markdown",
            "--out",
            str(md),
        ]
    )
    assert "| variant | mean_ue_tput_mbps |" in out and "±" in out
    assert "95% CI over 3 seed(s)" in md.read_text(encoding="utf-8")
    data = json.loads(
        _ok(
            [
                "compare",
                "-s",
                "minimal",
                "--variant",
                "a:mac.scheduler=pf",
                "--variant",
                "b:mac.scheduler=rr;mac.tc_slots=50",
                "-n",
                "3",
                "--seeds",
                "2",
                "--json",
            ]
        )
    )
    assert data["baseline"] == "a" and "diff" in data["stats"]["b"]["mean_ue_tput_mbps"]
    assert any("weak evidence" in w for w in data["warnings"])
    res = runner.invoke(
        app, ["compare", "-s", "minimal", "--schedulers", "pf", "-n", "2", "--seeds", "1", "--metrics", "mean_tput"]
    )
    assert res.exit_code == 2 and "Did you mean" in res.output


def test_sweep(tmp_path):
    csv_p = tmp_path / "sw.csv"
    out = _ok(
        [
            "sweep",
            "-s",
            "minimal",
            "--grid",
            "mac.scheduler=pf,rr",
            "--grid",
            "deployment.params.ue_per_cell=2,3",
            "-n",
            "3",
            "--metrics",
            "mean_ue_tput_mbps",
            "--out",
            str(csv_p),
            "--quiet",
        ]
    )
    assert "ue_per_cell=3" in out
    text = csv_p.read_text(encoding="utf-8")
    assert text.startswith("variant,") and "deployment.params.ue_per_cell" in text and text.count("\n") == 5
    res = runner.invoke(app, ["sweep", "-s", "minimal", "--grid", "deployment.params.n_ue_per_sector=5,10", "-n", "2"])
    assert res.exit_code == 2 and "Did you mean: ue_per_cell" in res.output
    res = runner.invoke(app, ["sweep", "-s", "minimal", "--grid", "mac.scheduler=pf,rr", "--max-runs", "1", "-n", "2"])
    assert res.exit_code == 2 and "max_runs" in res.output


def test_gui_and_mcp_commands(monkeypatch):
    calls = {}
    import types

    fake = types.ModuleType("vektorran.gui.app")
    fake.serve = lambda port, show, workspace, lang=None: calls.update(  # type: ignore[attr-defined]
        port=port, show=show, workspace=workspace, lang=lang
    )
    monkeypatch.setitem(sys.modules, "vektorran.gui.app", fake)
    monkeypatch.setattr(registry, "missing_extra", lambda extra: [])
    _ok(["gui", "--port", "5123", "--no-show"])
    assert calls == {"port": 5123, "show": False, "workspace": None, "lang": None}
    _ok(["gui", "--no-show", "--workspace", "ws"])
    assert str(calls["workspace"]) == "ws"
    _ok(["gui", "--no-show", "--lang", "pt-BR"])
    assert calls["lang"] == "pt"
    _ok(["gui", "--no-show", "--lang", "en"])
    assert calls["lang"] == "en"
    res = runner.invoke(app, ["gui", "--no-show", "--lang", "klingon"])
    assert res.exit_code == 2 and "--lang" in res.output
    monkeypatch.setattr(registry, "missing_extra", lambda extra: ["panel"] if extra == "gui" else ["mcp"])
    res = runner.invoke(app, ["gui"])
    assert res.exit_code == 1 and "vektorran[gui]" in res.output
    res = runner.invoke(app, ["mcp", "serve"])
    assert res.exit_code == 1 and "vektorran[mcp]" in res.output
    cfg = json.loads(_ok(["mcp", "config"]))
    assert cfg["mcpServers"]["vektorran"]["args"][:2] == ["mcp", "serve"]
