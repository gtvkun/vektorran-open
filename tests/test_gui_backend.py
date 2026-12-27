"""GUI backend (no Panel needed)."""

import subprocess
import sys
import time
from typing import Literal

import numpy as np
import pytest
from pydantic import Field

from vektorran.core import registry
from vektorran.core.component import ParamsModel
from vektorran.core.config import load_scenario
from vektorran.gui import backend as be


def test_core_and_backend_import_without_panel():
    code = (
        "import sys; sys.modules['panel'] = None; sys.modules['bokeh'] = None\n"
        "import vektorran, vektorran.gui, vektorran.gui.backend\n"
        "try:\n    import vektorran.gui.app\nexcept ImportError as e:\n    print('IMPORTERR', type(e).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "IMPORTERR MissingExtraError" in out.stdout


def test_list_components_filters():
    allc = be.list_components()
    assert len(allc) == len(registry.catalog())
    sched = be.list_components("scheduler")
    assert sched and all(c["kind"] == "scheduler" for c in sched)
    pf = be.list_components("scheduler", "proportional")
    assert "proportional_fair" in [c["name"] for c in pf]
    tested = be.list_components(status=["tested"])
    assert tested and all(c["status"] == "tested" for c in tested)
    c = next(c for c in sched if c["name"] == "round_robin")
    assert c["lineage"][-1] == "scheduler/round_robin"
    assert {"name", "type", "default", "unit", "range", "description"} <= set(c["params"][0]) if c["params"] else True
    assert be.list_components(query="zzz_no_such_thing") == []


def test_scenarios_and_tree():
    scns = be.list_scenarios()
    names = {s["name"] for s in scns}
    assert {"minimal", "minimal_dense", "3gpp_uma"} <= names
    tree = be.scenario_tree(scns)
    assert "minimal_dense" in tree["minimal"]
    assert "minimal" in tree[""]


def test_widget_specs_from_params():
    class P(ParamsModel):
        a: float = Field(1.0, gt=0, le=10, description="A", json_schema_extra={"unit": "dB"})
        n: int = Field(3, ge=1)
        flag: bool = True
        mode: str = Field("x", description="free text")
        choice: Literal["u", "v"] = "v"
        opt: float | None = None
        lst: list[float] = Field(default_factory=lambda: [1.0, 2.0])

    specs = {s.name: s for s in be.widget_specs(P)}
    a = specs["a"]
    assert (a.widget, a.unit, a.start, a.start_exclusive, a.end) == ("float", "dB", 0.0, True, 10.0)
    assert a.range_text == ">0 <=10"
    assert specs["n"].widget == "int" and specs["n"].start == 1
    assert specs["flag"].widget == "bool"
    assert specs["mode"].widget == "text"
    assert specs["choice"].widget == "select" and specs["choice"].options == ["u", "v"]
    assert specs["opt"].nullable and specs["opt"].widget == "float"
    assert specs["opt"].parse("") is None and specs["opt"].parse("2.5") == 2.5
    assert specs["lst"].widget == "yaml" and specs["lst"].default == [1.0, 2.0]
    assert specs["lst"].parse(specs["lst"].format([3, 4])) == [3, 4]
    with pytest.raises(ValueError):
        specs["lst"].parse("[1, 2")


def test_widget_specs_for_every_component_and_section():
    for c in registry.catalog():
        specs = be.component_widget_specs(c.kind, c.name)
        assert [s.name for s in specs] == list(c.params.model_fields)
    for sec, _ in be.SCALAR_SECTIONS:
        specs = be.section_widget_specs(sec)
        assert specs and all(s.widget in ("float", "int", "bool", "select", "text", "yaml") for s in specs)
    assert "mimo" not in [s.name for s in be.section_widget_specs("phy")]


def test_make_child_minimal_diff_and_roundtrip(tmp_path):
    st = be.editor_state("minimal")
    assert st["components"]["mac.scheduler"]["name"] == "proportional_fair"
    # unchanged values -> only extends + name
    same = be.make_child(
        "minimal",
        "same",
        components={p: {"name": c["name"], "params": c["params"]} for p, c in st["components"].items()},
        scalars=st["scalars"],
        metrics=st["metrics"],
    )
    assert same == {"extends": "minimal", "name": "same"}
    child = be.make_child(
        "minimal",
        "edited",
        "desc",
        components={
            "mac.scheduler": {"name": "round_robin", "params": {}},
            "deployment": {
                "name": "hex_simple",
                "params": {**st["components"]["deployment"]["params"], "ue_per_cell": 3},
            },
        },
        scalars={"simulation.numerology": 1, "simulation.n_slots": 50},
    )
    assert child["mac"] == {"scheduler": "round_robin"}
    assert child["deployment"] == {"params": {"ue_per_cell": 3}}
    assert child["simulation"] == {"numerology": 1, "n_slots": 50, "scs_khz": None}
    assert child["carrier"] == {"n_rb": None}
    cfg, errs = be.validate_child(child)
    assert errs == [] and cfg is not None
    assert cfg.simulation.scs_khz == 30 and cfg.mac.scheduler.name == "round_robin"

    path = be.save_scenario(child, tmp_path / "scenarios" / "edited.yaml")
    assert be.load_scenario_file(path)["extends"] == "minimal"
    loaded = load_scenario(path)
    assert loaded.resolved()["deployment"] == cfg.resolved()["deployment"]
    assert loaded.simulation.numerology == 1 and loaded.lineage[0] == "catalog:minimal"
    # the saved scenario is listed (workspace) and usable as a base again (extends chain)
    scns = be.list_scenarios(tmp_path)
    assert any(s["origin"] == "workspace" and s["name"] == "edited" for s in scns)
    grand = be.make_child(str(path), "grandchild", scalars={"carrier.bandwidth_mhz": 20.0})
    gpath = be.save_scenario(grand, tmp_path / "scenarios" / "grandchild.yaml")
    assert be.load_scenario_file(gpath)["extends"] == "edited.yaml"
    g = load_scenario(gpath)
    assert len(g.lineage) == 3 and g.mac.scheduler.name == "round_robin" and g.carrier.n_rb == 51


def test_validate_child_reports_errors():
    cfg, errs = be.validate_child({"extends": "minimal", "name": "bad", "mac": {"scheduler": "nope"}})
    assert cfg is None and errs and "nope" in errs[0]
    assert be.validate_params("deployment", "hex_simple", {"n_rings": -1})
    assert be.validate_params("deployment", "hex_simple", {"n_rings": 1}) == []


def test_create_and_test_component(tmp_path):
    files = be.create_component("scheduler", "proportional_fair", "gui_test_pf", tmp_path)
    assert set(files) == {"module", "test", "example"}
    assert "class GuiTestPf(ProportionalFair)" in files["module"]["content"]
    try:
        res = be.test_component(
            "scheduler", "gui_test_pf", files["module"]["path"], files["example"]["path"], smoke_slots=3
        )
        assert res["ok"], res
        assert res["passed"] > 0 and res["failed"] == 0 and res["smoke"]["ok"]
        card = registry.get_card("scheduler", "gui_test_pf")
        assert card.parent == "scheduler/proportional_fair"
        assert be.component_lineage("scheduler", "gui_test_pf")[-2:] == [
            "scheduler/proportional_fair",
            "scheduler/gui_test_pf",
        ]
        # a scenario using the file-loaded component gets its plugin automatically
        child = be.make_child("minimal", "with_plugin", components={"mac.scheduler": {"name": "gui_test_pf"}})
        assert child["plugins"] == [str(tmp_path.joinpath("gui_test_pf", "gui_test_pf.py").resolve())]
        saved = be.save_scenario(child, tmp_path / "scn" / "with_plugin.yaml")
        assert be.load_scenario_file(saved)["plugins"] == ["../gui_test_pf/gui_test_pf.py"]
        assert load_scenario(saved).mac.scheduler.name == "gui_test_pf"
        # broken edit -> error reported, not raised
        mod = tmp_path / "gui_test_pf" / "gui_test_pf.py"
        mod.write_text(mod.read_text(encoding="utf-8") + "\ndef broken(:\n", encoding="utf-8")
        bad = be.test_component("scheduler", "gui_test_pf", mod)
        assert not bad["ok"] and "SyntaxError" in bad["error"]
    finally:
        registry.unregister("scheduler", "gui_test_pf")


def test_run_job_and_results(tmp_path):
    job = be.RunJob("minimal", n_slots=15, overrides={"mac.scheduler": "round_robin"}).run_sync()
    assert job.state == "done", job.error
    snap = job.snapshot(window=5)
    assert snap["slot"] == 15 and snap["mean_cell_tput_mbps"].shape == (15,)
    assert snap["ue_tput_mbps"].shape == (job.sim.info.n_ues,)
    assert np.all(snap["bler"][np.isfinite(snap["bler"])] <= 1)
    lay = job.layout()
    assert len(lay["cell_x"]) == job.sim.info.n_cells and len(lay["serving_xs"]) == job.sim.info.n_ues
    written = job.save(tmp_path / "res" / "run1")
    assert "netcdf" in written
    items = be.list_saved_results(tmp_path / "res")
    assert items and items[0]["scheduler"] == "scheduler/round_robin"
    loaded = be.load_results(items[0]["path"])
    assert loaded["summary"]["n_slots"] == 15 and loaded["dataset"] is not None
    cur = be.results_curves(loaded)
    np.testing.assert_allclose(cur["ue_tput_mbps"], snap["ue_tput_mbps"], rtol=1e-9)
    assert cur["layout"]["serving"] is not None
    ov = be.provenance_overview(loaded["provenance"])
    assert ov["scenario"] == "minimal" and any(c["path"] == "mac.scheduler" for c in ov["components"])
    # a results.nc file alone also loads
    assert be.load_results(written["netcdf"])["summary"]["n_slots"] == 15


def test_run_job_cancel_and_error():
    job = be.RunJob("minimal", n_slots=100000, record=False).start()
    t0 = time.time()
    while job.slot < 2 and job.state in ("building", "running") and time.time() - t0 < 60:
        time.sleep(0.05)
    job.cancel()
    job.join(60)
    assert job.state == "cancelled" and 0 < job.slot < 100000
    assert job.results is not None
    bad = be.RunJob({"extends": "minimal", "mac": {"scheduler": "nope"}}, n_slots=2).run_sync()
    assert bad.state == "error" and "nope" in bad.error


def test_compare_crn_and_csv(tmp_path):
    res = be.compare_schedulers("minimal", ["round_robin", "proportional_fair", "nope"], n_slots=20, seed=3)
    assert [r["scheduler"] for r in res.rows] == ["round_robin", "proportional_fair"]
    assert "nope" in res.errors and res.seed == 3
    # common random numbers: same geometry (wideband SINR) for both schedulers
    assert res.rows[0]["mean_wideband_sinr_db"] == pytest.approx(res.rows[1]["mean_wideband_sinr_db"])
    # deterministic
    again = be.compare_schedulers("minimal", ["round_robin"], n_slots=20, seed=3)
    np.testing.assert_array_equal(again.ue_tput_mbps["round_robin"], res.ue_tput_mbps["round_robin"])
    text = be.compare_to_csv(res, tmp_path / "c.csv")
    lines = text.strip().splitlines()
    assert lines[0].startswith("scheduler,") and len(lines) == 3
    assert (tmp_path / "c.csv").read_text(encoding="utf-8") == text


def test_task_progress_and_cancel():
    def fn(progress, cancelled):
        for i in range(1000):
            if cancelled():
                raise be.Cancelled()
            progress(i / 1000, "x")
            time.sleep(0.001)
        return 42

    t = be.Task(fn).start()
    t.cancel()
    t.join(10)
    assert t.state == "cancelled"
    t2 = be.Task(lambda p, c: 7).start()
    t2.join(10)
    assert t2.state == "done" and t2.result == 7
    t3 = be.Task(lambda p, c: 1 / 0).start()
    t3.join(10)
    assert t3.state == "error" and "ZeroDivisionError" in t3.error


def test_ecdf():
    x, y = be.ecdf([3.0, np.nan, 1.0, 2.0])
    np.testing.assert_array_equal(x, [1, 2, 3])
    np.testing.assert_allclose(y, [1 / 3, 2 / 3, 1])


# ---------------------------------------------------------------------------- O-RAN (RIC of a run)
BAL = {"name": "slice_delay_balancer", "params": {"period_ms": 10, "target": 0.3}}


def test_oran_overrides_validate_everything():
    assert {"slice_delay_balancer", "pf_fairness_tuner"} <= set(be.xapp_names())
    ov = be.oran_overrides([BAL], "per_gnb", "priority", 2, "raise")["oran"]
    assert ov == {
        "enabled": True,
        "xapps": [BAL],
        "node_scope": "per_gnb",
        "conflict": "priority",
        "control_delay_slots": 2,
        "on_invalid": "raise",
    }
    load_scenario("oran_slicing", {"oran": ov})  # the overrides are a valid section / PT: seção válida
    with pytest.raises(ValueError) as info:
        be.oran_overrides(
            [{"name": "nope"}, {"name": "pf_fairness_tuner", "params": {"step": -1}}], "per_cell", "x", -1, "keep"
        )
    msg = str(info.value)
    for part in ("unknown xApp 'nope'", "xapps[1] pf_fairness_tuner: step", "node_scope", "conflict", "on_invalid"):
        assert part in msg
    assert "control_delay_slots" in msg


def test_oran_run_log_rows_and_nodes():
    split = [{**BAL, "params": {**BAL["params"], "nodes": [0, 1, 2]}}, {**BAL, "params": {**BAL["params"]}}]
    ov = be.oran_overrides(split, "per_gnb", "reject")
    job = be.RunJob("oran_slicing", n_slots=60, overrides=ov, record=False).run_sync()
    assert job.state == "done", job.error
    log = be.ric_log(job.sim)
    assert log["node_scope"] == "per_gnb" and log["conflict_policy"] == "reject"
    assert [x["scope"] for x in log["xapps"]] == [[0, 1, 2], None] and len(log["nodes"]) == 7
    c = log["counts"]
    assert c["applied"] > 0 and c["conflicts"] > 0 and c["rejected"] == c["conflicts"]
    rows = be.ric_rows(log)
    assert len(rows) == c["applied"] + c["rejected"] + c["conflicts"]
    assert {r["event"] for r in rows} == {"applied", "rejected", "conflict"} and set(rows[0]) == set(be.RIC_COLUMNS)
    assert [r["report_slot"] for r in rows] == sorted(r["report_slot"] for r in rows)
    conf = next(r for r in rows if r["event"] == "conflict")
    assert conf["detail"].startswith("rejected (reject) vs 0:slice_delay_balancer: slice_quota/cell")
    assert conf["control"].startswith("slice_quota shares=[") and "cell=" in conf["control"]
    from vektorran.gui.i18n import t

    pt = be.ric_rows(log, lambda key, **kw: t(key, "pt", **kw))
    assert {r["event"] for r in pt} == {"aplicado", "rejeitado", "conflito"}
    assert next(r for r in pt if r["event"] == "conflito")["detail"].startswith("rejeitado (rejeitar")
    assert next(r for r in pt if r["event"] == "rejeitado")["detail"].startswith("conflito com 0:")
    ric = job.sim.ric
    head_tail = ric.log(4, tail=True)["applied"]
    assert head_tail == [r.to_dict() for r in (ric.applied[:2] + ric.applied[-2:])]
    assert be.ric_log(be.RunJob("minimal", n_slots=2, record=False).run_sync().sim) is None
    assert be.ric_rows(None) == []
    summarized = {"kind": "ue_weight", "weights": {"head": list(range(16)), "len": 40}}
    assert be.control_text(summarized) == "ue_weight weights=[0, 1, 2, 3, 4, 5, … (40)]"
    assert be.control_text({"kind": "ue_weight", "weights": list(range(10))}) == (
        "ue_weight weights=[0, 1, 2, 3, 4, 5, … (10)]"
    )
    nodes = be.e2_nodes("minimal", "per_gnb")
    assert nodes["n_nodes"] == 7 and nodes["nodes"][6]["cells"] == [18, 19, 20]


# ---------------------------------------------------------------------------- i18n (EN / PT-BR)
def test_i18n_key_parity():
    from vektorran.gui import i18n

    assert set(i18n.EN) - set(i18n.PT) == set(), "EN keys missing in PT"
    assert set(i18n.PT) - set(i18n.EN) == set(), "PT keys missing in EN"


def test_i18n_placeholders_match():
    from vektorran.gui import i18n

    bad = {k: (i18n.placeholders(v), i18n.placeholders(i18n.PT[k])) for k, v in i18n.EN.items()}
    bad = {k: v for k, v in bad.items() if v[0] != v[1]}
    assert bad == {}


def test_i18n_default_english_aliases_and_fallback(monkeypatch):
    from vektorran.gui import i18n

    monkeypatch.delenv("VEKTOR_LANG", raising=False)
    assert i18n.default_lang() == "en"
    assert i18n.t("tab.catalog") == "Catalog"
    assert i18n.t("tab.catalog", "pt") == "Catálogo"
    for alias in ("pt", "pt-BR", "pt_BR", "PT_br", b"pt"):
        assert i18n.normalize_lang(alias) == "pt"
    assert i18n.normalize_lang("xx") is None and i18n.normalize_lang("") is None
    assert i18n.resolve_lang(None, "xx") == "en"
    assert i18n.resolve_lang("en", "pt") == "en" and i18n.resolve_lang(None, "pt") == "pt"
    monkeypatch.setenv("VEKTOR_LANG", "pt_BR")
    assert i18n.default_lang() == "pt" and i18n.t("tab.catalog") == "Catálogo"
    assert i18n.resolve_lang("en") == "en"
    # missing PT key -> EN text; unknown key -> the key itself
    monkeypatch.delitem(i18n.PT, "tab.run")
    assert i18n.t("tab.run", "pt") == "Run"
    assert i18n.t("no.such.key", "pt") == "no.such.key"
    assert i18n.t("cat.count", "pt", n=3) == "**3** componente(s)"


def test_backend_messages_follow_lang(monkeypatch, tmp_path):
    monkeypatch.delenv("VEKTOR_LANG", raising=False)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        be.load_results(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="não existe"):
        be.load_results(tmp_path / "nope", lang="pt")
    msgs = []
    be.compare_schedulers("minimal", ["round_robin"], n_slots=2, progress=lambda f, m: msgs.append(m), lang="pt")
    assert msgs[-1] == "concluído"
