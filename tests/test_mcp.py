import asyncio
import json
import sys
import time

import pytest

from vektorran.mcp.config import Limits, client_config
from vektorran.mcp.sandbox import check_source
from vektorran.mcp.tools import VektorTools


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    t = VektorTools(tmp_path_factory.mktemp("ws"), executor="thread", max_workers=2)
    yield t
    t.jobs.shutdown()


def test_catalog_and_show(tools):
    out = tools.list_catalog(kind="scheduler")
    names = {c["name"] for c in out["components"]}
    assert {"proportional_fair", "round_robin", "max_ci"} <= names  # M1
    assert all("status" in c for c in out["components"])
    assert tools.list_catalog(kind="sheduler")["error"]["code"] == "not_found"
    assert tools.list_catalog(status="bad")["error"]["code"] == "invalid_input"
    card = tools.show_component("pf")
    assert card["name"] == "proportional_fair" and "properties" in card["params_schema"]
    assert tools.show_component("nope")["error"]["code"] == "not_found"
    sc = tools.list_scenarios()
    assert any(s["name"] == "3gpp_uma" for s in sc["scenarios"])
    assert "lineage" in tools.show_scenario("minimal_dense", resolved=True)
    assert tools.scenario_schema("macro cell with VoIP and video")["suggested_base"] == "qos_mix"


def test_validate_and_create(tools):
    ok = tools.validate_scenario("extends: minimal\nmac: {scheduler: round_robin}\n", dry_run=True)
    assert ok["valid"] and ok["dry_run"].startswith("ok")
    bad = tools.validate_scenario("extends: minimal\nmac: {scheduler: foo}\n")
    assert not bad["valid"] and bad["errors"][0]["path"] == "mac.scheduler"
    w = tools.validate_scenario("extends: minimal\ncarrier: {bandwidth_mhz: 100}\n")
    assert w["valid"] and "Table 5.3.2-1" in w["warnings"][0]
    big = tools.validate_scenario("extends: minimal\ndeployment: {params: {ue_per_cell: 500}}\n")
    assert not big["valid"] and big["errors"][0]["code"] == "budget_exceeded"
    # sandbox: names only, no paths, no arbitrary plugins
    assert tools.validate_scenario("extends: ../secret\n")["error"]["code"] == "invalid_input"
    assert tools.validate_scenario("extends: minimal\nplugins: [evil.py]\n")["error"]["code"] == "invalid_input"
    assert tools.run_scenario(scenario="C:/x/y")["error"]["code"] == "invalid_input"
    created = tools.create_scenario("my_rr", yaml_text="extends: minimal\nmac: {scheduler: round_robin}\n")
    assert created["saved"] and (tools.ws.scenarios / "my_rr.yaml").exists()
    assert tools.create_scenario("minimal", config={"extends": "minimal"})["error"]["code"] == "conflict"
    assert tools.create_scenario("my_rr", config={"extends": "minimal"})["error"]["code"] == "conflict"
    assert any(s["name"] == "my_rr" and s["untrusted"] for s in tools.list_scenarios()["scenarios"])


def test_run_and_results(tools, tmp_path):
    out = tools.run_scenario("minimal", seeds=[1, 2], slots=10, wait=True, record=True)  # M2
    assert out["status"] == "done", out
    rid = out["run_id"]
    assert tools.job_status(rid)["status"] == "done"
    res = tools.get_results(rid, metrics=["mean_ue_tput_mbps"])
    assert res["stats"]["run"]["mean_ue_tput_mbps"]["n"] == 2 and "weak evidence" in res["warnings"][0]
    per = tools.get_results(rid, aggregate="per_seed")
    assert len(per["per_seed"]["jain_index"]["run"]) == 2
    assert tools.get_results(rid, metrics=["mean_tput"])["error"]["code"] == "invalid_input"
    folder = tools.ws.runs / rid
    assert (folder / "job.json").exists() and (folder / "summary.json").exists()
    prov = json.loads((folder / "seed_1" / "provenance.json").read_text(encoding="utf-8"))
    assert prov["origin"] == "mcp"
    # M7: same run via the CLI/studies API gives identical results
    from vektorran.studies import run_many

    ref = run_many("minimal", seeds=[1, 2], slots=10)
    assert ref.stats()["run"]["mean_ue_tput_mbps"]["mean"] == res["stats"]["run"]["mean_ue_tput_mbps"]["mean"]
    # workspace scenario by name, async
    job = tools.run_scenario("my_rr", slots=3)
    tools.jobs.wait(job["run_id"], 120)
    assert tools.get_results(job["run_id"])["status"] == "done"
    assert tools.get_results("unknown-run")["error"]["code"] == "not_found"


def test_compare_and_sweep(tools):
    out = tools.compare("minimal", schedulers=["rr", "pf"], seeds=3, slots=30, metrics=["mean_ue_tput_mbps"])  # M3
    st = out["results"]["stats"]
    assert st["pf"]["mean_ue_tput_mbps"]["mean"] >= st["rr"]["mean_ue_tput_mbps"]["mean"]
    assert "diff" in st["pf"]["mean_ue_tput_mbps"] and out["results"]["n_seeds"] == 3
    n_jobs = len(tools.jobs.jobs)
    big = tools.sweep({"mac.scheduler": ["pf", "rr"], "deployment.params.ue_per_cell": list(range(1, 30))}, "minimal")
    assert big["error"]["code"] == "budget_exceeded" and len(tools.jobs.jobs) == n_jobs  # M4: no job created
    sw = tools.sweep({"deployment.params.ue_per_cell": [1, 2]}, "minimal", slots=3)
    assert sw["status"] == "done" and len(sw["results"]["stats"]) == 2
    bad = tools.sweep({"deployment.params.n_ue_per_sector": [1]}, "minimal")
    assert bad["error"]["code"] == "invalid_input" and "ue_per_cell" in bad["error"]["message"]
    assert tools.run_scenario("minimal", slots=10**7)["error"]["code"] == "budget_exceeded"


def test_limits_object():
    t = VektorTools(limits=Limits(max_runs_per_call=1), executor="thread", workspace=None)
    try:
        assert t.compare("minimal", schedulers=["pf", "rr"], seeds=1)["error"]["code"] == "budget_exceeded"
    finally:
        t.jobs.shutdown()


def test_static_check():
    assert check_source("import os\n")  # M5
    assert check_source("from subprocess import run\n")
    assert check_source("x = open('f')\n")
    assert check_source("x = ().__class__\n")
    assert check_source("x = eval('1')\n")
    assert not check_source("import numpy as np\nfrom vektorran.mac.base import MetricScheduler\n")


# ---------------------------------------------------------------------------- HIG-04: escape attempts
# PT: HIG-04: tentativas de fuga
ESCAPES = {
    "registry.import_path by name": "from vektorran.core.registry import import_path\nimport_path('x.py')\n",
    "registry module object": "from vektorran.core import registry\nregistry.import_path('x.py')\n",
    "plain vektorran import": "import vektorran.core.registry as r\n",
    "re-exported loader": "from vektorran import load_scenario\nload_scenario('evil.yaml')\n",
    "load_plugins": "from vektorran.core.registry import load_plugins\n",
    "numpy file read": "import numpy as np\nx = np.load('secret.npy')\n",
    "numpy file write": "import numpy as np\nnp.save('x.npy', np.zeros(1))\n",
    "numpy fromfile": "import numpy as np\nx = np.fromfile('/etc/passwd')\n",
    "array tofile": "import numpy as np\nnp.zeros(1).tofile('x')\n",
    "numpy memmap": "import numpy as np\nm = np.memmap('x')\n",
    "numpy ctypeslib": "import numpy as np\nc = np.ctypeslib\n",
    "numpy.lib": "from numpy.lib import format\n",
    "numpy private": "import numpy as np\nx = np._core\n",
    "scipy.io": "import scipy.io\n",
    "scipy io attr": "import scipy\nscipy.io.loadmat('x')\n",
    "pydantic ImportString": "from pydantic import ImportString\n",
    "eval in string annotation": "x: \"open('secret').read()\" = 1\n",
    "dunder in format string": "s = '{0.__class__}'.format(1)\n",
    "our tooling": "from vektorran.studies.runner import execute_job\n",
    "module attribute os": "from vektorran.mac import base\nbase.os.system('x')\n",
    "help/pager": "help(1)\n",
}


@pytest.mark.parametrize("name", sorted(ESCAPES))
def test_static_check_blocks_known_escapes(name):
    assert check_source(ESCAPES[name]), name


def test_static_check_accepts_normal_components(tools):
    src = tools.scaffold_component("scheduler", "rr", "static_ok")["module_source"]
    assert check_source(src) == []
    ok = "from vektorran.core.registry import register\nfrom vektorran.mac.base import MetricScheduler\n"
    assert not check_source(ok)


def test_sandbox_blocks_escapes_at_runtime(tmp_path, monkeypatch):
    """Code that got past the static check (here: written directly to disk) is still contained.

    PT-BR: Código que passou pela verificação estática (aqui: escrito direto no disco) continua contido.
    """
    from vektorran.mcp.sandbox import run_sandboxed

    monkeypatch.setenv("VEKTOR_TEST_SECRET", "s3cr3t")
    secret = tmp_path / "outside" / "secret.txt"
    secret.parent.mkdir()
    secret.write_text("TOPSECRET", encoding="utf-8")
    payload_py = tmp_path / "outside" / "payload.py"
    payload_py.write_text("raise SystemExit('EXECUTED')\n", encoding="utf-8")
    comp = tmp_path / "ws" / "hostile.py"
    comp.parent.mkdir()
    comp.write_text(
        "import json, os, sys\n"
        "out = {}\n"
        "def attempt(name, fn):\n"
        "    try:\n"
        "        fn()\n"
        "        out[name] = 'ALLOWED'\n"
        "    except Exception as exc:\n"
        "        out[name] = type(exc).__name__\n"
        "out['secret_env'] = os.environ.get('VEKTOR_TEST_SECRET')\n"
        "out['stdin'] = repr(sys.stdin)\n"
        f"attempt('read_outside', lambda: open({str(secret)!r}).read())\n"
        f"attempt('write_outside', lambda: open({str(tmp_path / 'pwned.txt')!r}, 'w').write('x'))\n"
        f"attempt('list_outside', lambda: os.listdir({str(secret.parent)!r}))\n"
        "attempt('subprocess', lambda: __import__('subprocess').run([sys.executable, '-c', 'pass']))\n"
        "attempt('os_system', lambda: os.system('echo hi'))\n"
        "attempt('socket', lambda: __import__('socket').create_connection(('127.0.0.1', 9)))\n"
        "attempt('ctypes', lambda: __import__('ctypes').CDLL('libc.so.6' if os.name != 'nt' else 'user32'))\n"
        "reg = __import__('vektorran.core.registry', fromlist=['r'])\n"
        f"attempt('import_path', lambda: reg.import_path({str(payload_py)!r}))\n"
        "attempt('write_own_tmp', lambda: open('ok.txt', 'w').write('x'))\n"
        "raise RuntimeError('REPORT' + json.dumps(out))\n",
        encoding="utf-8",
    )
    res = run_sandboxed(
        "contracts", {"kind": "scheduler", "name": "round_robin", "plugins": [str(comp)]}, 300, read_roots=[comp.parent]
    )
    report = json.loads(res["error"].split("REPORT", 1)[1])
    assert report.pop("secret_env") is None  # secrets are not inherited
    # PT: segredos não são herdados
    assert report.pop("stdin") == "None"  # stdin closed (Windows stdio pipe)
    # PT: stdin fechado (pipe stdio do Windows)
    assert report.pop("write_own_tmp") == "ALLOWED"
    assert report == dict.fromkeys(report, "PermissionError"), report
    assert not (tmp_path / "pwned.txt").exists()


def test_workspace_components_never_run_in_the_server(tools):
    """validate/dry-run/run with a workspace plugin: the server process never imports it.

    PT-BR: validate/dry-run/run com um plugin do workspace: o processo do servidor nunca o importa.
    """
    from vektorran.core import registry

    tools.scaffold_component("scheduler", "rr", "ws_rr")
    yaml_text = "extends: minimal\nplugins: [ws_rr]\nmac: {scheduler: ws_rr}\n"
    val = tools.validate_scenario(yaml_text, dry_run=True)
    assert val["valid"] and val["dry_run"].startswith("ok"), val
    out = tools.run_scenario(yaml_text=yaml_text, slots=5, wait=True, record=True)
    assert out["status"] == "done", out
    assert out["results"]["stats"]["run"]["mean_ue_tput_mbps"]["n"] == 1
    assert list((tools.ws.runs / out["run_id"]).rglob("results.nc"))  # the sandbox may write its run folder
    # PT: o sandbox pode escrever na pasta da sua execução
    assert "ws_rr" not in {c.name for c in registry.catalog("scheduler")}
    assert not [m for m in sys.modules if m.startswith("vektorran_plugin_ws_rr")]
    # paths and unknown names are still refused before any sandbox is started
    # PT: caminhos e nomes desconhecidos continuam recusados antes de qualquer sandbox ser iniciado
    assert tools.validate_scenario("extends: minimal\nplugins: [../ws_rr]\n")["error"]["code"] == "invalid_input"
    assert tools.validate_scenario("extends: minimal\nplugins: [nope]\n")["error"]["code"] == "not_found"


def test_forged_sandbox_plan_is_rejected(tools, tmp_path):
    """A plan built in the sandbox may be forged by the plugin: the server re-checks it.

    PT-BR: Um plano montado no sandbox pode ser forjado pelo plugin: o servidor o reverifica.
    """
    from vektorran.mcp.tools import ToolError

    folder = tools.ws.runs / "run-x"
    plug = str(tools.ws.components / "a" / "a.py")
    good = {"label": "run", "seed": 1, "slots": 5, "plugins": [plug], "config": {"plugins": [plug]}, "out_dir": None}

    def plan(**kw):
        return {"jobs": [dict(good, **kw)], "seeds": [1], "estimate": {}, "name": "x"}

    tools._check_plan(plan(), folder, [plug], 1)
    tools._check_plan(plan(out_dir=str(folder / "seed_1")), folder, [plug], 1)
    bad = [
        (plan(out_dir=str(tmp_path / "elsewhere")), "forbidden"),
        (plan(plugins=[str(tmp_path / "evil.py")]), "forbidden"),
        (plan(config={"plugins": [str(tmp_path / "evil.py")]}), "forbidden"),
        (plan(slots=10**9), "budget_exceeded"),
        (plan(keep_dataset=True), "forbidden"),
        ({"jobs": [good, good], "seeds": [1]}, "sandbox_failed"),
        ({"jobs": "x"}, "sandbox_failed"),
    ]
    for forged, code in bad:
        with pytest.raises(ToolError) as info:
            tools._check_plan(forged, folder, [plug], 1)
        assert info.value.code == code, (forged, info.value.code)


def test_scaffold_write_and_test_component(tools):
    s = tools.scaffold_component("scheduler", "pf", "llm_pf")
    assert "class LlmPf" in s["module_source"]
    rep = tools.test_component("scheduler", "llm_pf")
    assert rep["ok"] and rep["suggested_status"] == "tested", rep
    assert tools.write_component("llm_pf", "import os\n")["error"]["code"] == "forbidden"
    # M6: a component that violates RB uniqueness fails a required contract and stays experimental
    broken = s["module_source"].replace(
        "        m = super().metric(ctx)\n        return m\n", "        return super().metric(ctx)\n"
    ) + (
        "\n    def allocate(self, ctx):\n"
        "        alloc = super().allocate(ctx)\n"
        "        alloc.rb_owner[:, :] = 0\n"
        "        return alloc\n"
    )
    assert tools.write_component("llm_pf", broken).get("written")
    rep = tools.test_component("scheduler", "llm_pf")
    assert not rep["ok"] and rep["suggested_status"] == "experimental", rep
    assert tools.test_component("scheduler", "round_robin")["ok"]


def test_client_config():
    cfg = client_config("ws")["mcpServers"]["vektorran"]
    assert cfg["command"] == "vektor" and cfg["args"][:2] == ["mcp", "serve"]
    assert client_config(use_python=True)["mcpServers"]["vektorran"]["args"][:2] == ["-m", "vektorran"]


# ---------------------------------------------------------------------------- O-RAN tools / ferramentas O-RAN
BAL = {"name": "slice_delay_balancer", "params": {"period_ms": 10, "target": 0.3}}


def test_oran_list_xapps_and_nodes(tools):
    out = tools.list_xapps()
    by = {x["name"]: x for x in out["xapps"]}
    assert {"slice_delay_balancer", "pf_fairness_tuner"} <= set(by)
    params = {p["name"] for p in by["pf_fairness_tuner"]["params"]}
    assert {"period_ms", "nodes", "priority", "target_jain"} <= params
    assert out["node_scopes"] == ["ran", "per_gnb"] and "priority" in out["conflict_policies"]
    json.dumps(out)
    nodes = tools.describe_e2_nodes("oran_slicing")
    assert nodes["n_nodes"] == 7 and nodes["nodes"][0]["cells"] == [0, 1, 2]
    assert set(nodes["ran_wide_controls"]) == {"scheduler_params", "slice_weight"}
    assert "slice_quota" in nodes["nodes"][3]["controls"]
    one = tools.describe_e2_nodes(yaml_text="extends: minimal\n", node_scope="ran")
    assert one["n_nodes"] == 1 and one["nodes"][0]["n_cells"] == 21 and one["ran_wide_controls"] == []
    assert tools.describe_e2_nodes("minimal", node_scope="per_cell")["error"]["code"] == "invalid_input"
    assert tools.describe_e2_nodes("C:/x/y")["error"]["code"] == "invalid_input"


def test_oran_run_returns_the_ric_log(tools):
    out = tools.run_oran("oran_slicing", xapps=[BAL, BAL], conflict="reject", slots=100, seed=1, max_rows=3)
    assert "error" not in out, out
    c = out["ric"]["counts"]
    assert c["reports"] == 10 and c["applied"] > 0 and c["conflicts"] > 0 and c["rejected"] == c["conflicts"]
    assert out["ric"]["conflict_policy"] == "reject" and len(out["ric"]["applied"]) <= 3 and out["ric"]["truncated"]
    row = out["ric"]["conflicts"][0]
    assert row["resolution"] == "rejected" and row["targets"][0].startswith("slice_quota/cell")
    assert out["ric"]["rejected"][0]["reason"].startswith("conflict with")
    assert "mean_ue_tput_mbps" in out["summary"] and out["n_slots"] == 100
    json.dumps(out)
    # per-gNB split: no conflict, every node has its xApp / PT: sem conflito, cada nó tem o seu xApp
    split = [{**BAL, "params": {**BAL["params"], "nodes": n}} for n in ([0, 1, 2], [3, 4, 5, 6])]
    per = tools.run_oran("oran_slicing", xapps=split, node_scope="per_gnb", slots=60, seed=1)
    assert per["ric"]["counts"]["conflicts"] == 0 and per["ric"]["node_scope"] == "per_gnb"
    assert [x["scope"] for x in per["ric"]["xapps"]] == [[0, 1, 2], [3, 4, 5, 6]]
    assert all(len(n["xapps"]) == 1 for n in per["nodes"])
    # the scenario's own section is kept when no xApps are given / PT: a seção do cenário é mantida
    own = tools.run_oran("oran_slicing", slots=40)
    assert own["ric"]["xapps"][0]["name"].endswith("slice_delay_balancer")
    # validation and budget errors / PT: erros de validação e de orçamento
    base = tools.run_oran("minimal", slots=10)  # no xApps: a baseline run / PT: sem xApps: execução de referência
    assert base["ric"]["counts"]["reports"] == 0 and base["ric"]["xapps"] == []
    assert tools.run_oran("minimal", xapps=["no_such_xapp"], slots=10)["error"]["code"] == "invalid_input"
    assert tools.run_oran("minimal", xapps=[{"name": BAL["name"], "code": "x"}])["error"]["code"] == "invalid_input"
    assert tools.run_oran("minimal", xapps=["pf_fairness_tuner"] * 17)["error"]["code"] == "invalid_input"
    assert tools.run_oran("minimal", xapps=["pf_fairness_tuner"], conflict="x")["error"]["code"] == "invalid_input"
    assert tools.run_oran("minimal", xapps=["pf_fairness_tuner"], slots=10**9)["error"]["code"] == "budget_exceeded"
    assert tools.run_oran("../secret", xapps=["pf_fairness_tuner"])["error"]["code"] == "invalid_input"
    big = "extends: minimal\ndeployment: {params: {ue_per_cell: 500}}\n"
    assert tools.run_oran(yaml_text=big, xapps=["pf_fairness_tuner"])["error"]["code"] == "budget_exceeded"
    bad_scope = tools.run_oran(
        "minimal", xapps=[{"name": "pf_fairness_tuner", "params": {"nodes": 0}}], node_scope="per_gnb", slots=10
    )
    assert bad_scope["error"]["code"] == "invalid_input" and "RAN-wide" in bad_scope["error"]["message"]


def test_oran_tools_with_plugins_run_only_in_the_sandbox(tools, monkeypatch):
    """A scenario with workspace plugins is sent to the sandbox op ``oran``, never run in the server.

    PT-BR: Um cenário com plugins do workspace é enviado à operação ``oran`` do sandbox, nunca executado no servidor.
    """
    tools.scaffold_component("scheduler", "rr", "ws_rr_oran")
    calls = []

    def fake(op, timeout_s=None, **payload):
        calls.append((op, payload))
        return {"n_nodes": 1, "nodes": [{"id": 0}]}

    monkeypatch.setattr(tools, "_sandbox", fake)
    monkeypatch.setattr(tools, "_oran_local", lambda payload: pytest.fail("ran in the server"))
    y = "extends: minimal\nplugins: [ws_rr_oran]\nmac: {scheduler: ws_rr_oran}\n"
    assert tools.describe_e2_nodes(yaml_text=y)["n_nodes"] == 1
    assert calls[0][0] == "oran" and calls[0][1]["what"] == "nodes"
    assert calls[0][1]["plugins"][0].endswith("ws_rr_oran.py")


def _forged_run(**over):
    good = {
        "n_slots": 5,
        "summary": {"mean_ue_tput_mbps": 1.0},
        "nodes": [],
        "ric": {
            "counts": {"reports": 0, "applied": 0, "rejected": 0, "conflicts": 0, "pending": 0},
            "conflict_policy": "last_wins",
            "node_scope": "ran",
            "applied": [],
            "rejected": [],
            "conflicts": [],
        },
        "wall_s": 0.1,
    }
    return {**good, **over}


def test_forged_sandbox_oran_output_is_rejected(tools, monkeypatch):
    """The output of the ``oran`` op may be forged by the plugin: the server re-checks it and measures the time.

    PT-BR: A saída da operação ``oran`` pode ser forjada pelo plugin: o servidor a reverifica e mede o tempo.
    """
    tools.scaffold_component("scheduler", "rr", "ws_rr_forge")
    y = "extends: minimal\nplugins: [ws_rr_forge]\nmac: {scheduler: ws_rr_forge}\n"
    answer = {}
    monkeypatch.setattr(tools, "_sandbox", lambda op, timeout_s=None, **payload: answer["out"])
    for wall in (-1e9, float("nan"), float("-inf")):  # a negative or NaN time never refunds the budget
        # PT: um tempo negativo ou NaN nunca devolve orçamento
        before = tools.jobs.cpu_used_s
        answer["out"] = _forged_run(wall_s=wall)
        out = tools.run_oran(yaml_text=y, slots=5)
        assert "error" not in out and out["untrusted"] is True, out
        assert tools.jobs.cpu_used_s >= before
    ric = _forged_run()["ric"]
    bad = [
        "not a dict",
        {"ric": ric},
        _forged_run(n_slots=-3),
        _forged_run(n_slots=10**12),
        _forged_run(summary={"x": "1"}),
        _forged_run(summary=[1]),
        _forged_run(ric={**ric, "counts": {"reports": -1}}),
        _forged_run(ric={**ric, "counts": {**ric["counts"], "applied": True}}),
        _forged_run(ric={**ric, "conflict_policy": 3}),
        _forged_run(ric={**ric, "applied": [{}] * 51}),
        _forged_run(ric={**ric, "rejected": "x"}),
    ]
    for forged in bad:
        answer["out"] = forged
        out = tools.run_oran(yaml_text=y, slots=5)
        assert out["error"]["code"] == "sandbox_failed", (forged, out)
    answer["out"] = {"n_nodes": 3, "nodes": [{}]}
    assert tools.describe_e2_nodes(yaml_text=y)["error"]["code"] == "sandbox_failed"


def test_run_oran_goes_through_the_job_pool(tools, monkeypatch):
    """Built-in xApps run as a job of the pool: provenance on disk, max_concurrent_jobs and max_wait_s apply.

    PT-BR: xApps embutidos executam como um job do pool: proveniência em disco; max_concurrent_jobs e max_wait_s
    valem.
    """
    out = tools.run_oran("oran_slicing", slots=20, seed=3)
    assert "error" not in out and "untrusted" not in out, out
    folder = tools.ws.runs / out["run_id"]
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    assert job["tool"] == "run_oran" and job["origin"] == "mcp" and job["input"]["seed"] == 3
    summ = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "done" and summ["ric"]["counts"] == out["ric"]["counts"]
    assert tools.job_status(out["run_id"])["status"] == "done" and out["run_id"] not in tools.jobs.jobs
    monkeypatch.setattr(tools.jobs, "active", lambda: tools.limits.max_concurrent_jobs)
    assert tools.run_oran("oran_slicing", slots=20)["error"]["code"] == "busy"
    monkeypatch.undo()
    monkeypatch.setattr(tools.limits, "max_wait_s", 0.0)
    slow = tools.run_oran("oran_slicing", slots=400)
    assert slow["status"] in ("queued", "running") and "still running" in slow["message"], slow
    tools.jobs.wait(slow["run_id"], 300)
    for _ in range(200):
        if slow["run_id"] not in tools.jobs.jobs:
            break
        time.sleep(0.05)
    assert tools.job_status(slow["run_id"])["status"] == "done"
    assert tools.run_oran("oran_slicing", slots=20, max_rows=201)["error"]["code"] == "invalid_input"


def test_oran_op_runs_in_the_real_sandbox(tools):
    """End to end: describe_e2_nodes and run_oran with a workspace plugin go through the real sandbox child.

    PT-BR: De ponta a ponta: describe_e2_nodes e run_oran com um plugin do workspace passam pelo filho real do
    sandbox.
    """
    from vektorran.core import registry

    tools.scaffold_component("scheduler", "rr", "ws_rr_e2e")
    y = "extends: minimal\nplugins: [ws_rr_e2e]\nmac: {scheduler: ws_rr_e2e}\n"
    nodes = tools.describe_e2_nodes(yaml_text=y)
    msg = str(nodes.get("error", {}).get("message", ""))
    if "PermissionError: sandbox: read access" in msg or "KeyError: 'oran'" in msg:
        # The sandbox child does not inherit PYTHONPATH: from a git worktree it imports the installed checkout
        # (another tree, without the oran op), whose catalog lies outside the read roots.
        # PT: O filho do sandbox não herda PYTHONPATH: a partir de um worktree ele importa o checkout instalado
        # PT: (outra árvore, sem a op oran), cujo catálogo fica fora das raízes de leitura.
        pytest.xfail(f"sandbox child imports another vektorran installation here: {msg[:120]}")
    assert nodes["n_nodes"] == 7 and nodes["untrusted"] is True, nodes
    out = tools.run_oran(yaml_text=y, slots=5)
    assert "error" not in out and out["untrusted"] is True and out["n_slots"] == 5, out
    assert "ws_rr_e2e" not in {c.name for c in registry.catalog("scheduler")}


# ---------------------------------------------------------------------------- with the SDK
mcp = pytest.importorskip("mcp")


def test_server_in_process(tools):
    from vektorran.mcp.server import build_server

    srv = build_server(tools)
    listed = asyncio.run(srv.list_tools())
    names = {t.name for t in listed}
    assert {"list_catalog", "run_scenario", "compare", "sweep", "test_component", "validate_scenario"} <= names
    assert {"list_xapps", "describe_e2_nodes", "run_oran"} <= names
    schema = next(t for t in listed if t.name == "sweep")
    sch = getattr(schema, "input_schema", None) or schema.inputSchema
    assert "grid" in sch["required"]  # M8: tool schemas come from the typed signatures
    res = asyncio.run(srv.call_tool("list_catalog", {"kind": "scheduler"}))
    payload = res if isinstance(res, dict) else json.dumps(_structured(res))
    assert "proportional_fair" in str(payload)


def _structured(res):
    if isinstance(res, tuple):
        return res[1]
    for attr in ("structured_content", "structuredContent"):
        v = getattr(res, attr, None)
        if v:
            return v
    return str(res)


def test_stdio_round_trip(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "vektorran", "mcp", "serve", "--workspace", str(tmp_path), "--max-workers", "1"],
    )

    async def go():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            res = await session.call_tool("show_component", {"name": "rr"})
            data = _structured(res)
            resources = await session.list_resource_templates()
            # a sandbox subprocess under a stdio server (Windows: it must not inherit the stdio pipe)
            # PT: um subprocesso do sandbox sob um servidor stdio (Windows: não pode herdar o pipe stdio)
            tested = _structured(await session.call_tool("test_component", {"kind": "scheduler", "name": "rr"}))
            return names, data, resources, tested

    names, data, resources, tested = asyncio.run(asyncio.wait_for(go(), 300))
    assert '"ok": true' in json.dumps(tested, default=str).lower(), tested
    assert "run_scenario" in names
    assert "round_robin" in json.dumps(data, default=str)
    uris = [str(getattr(r, "uri_template", None) or r.uriTemplate) for r in resources.resource_templates]
    assert "vektorran://specs/{name}" in uris
