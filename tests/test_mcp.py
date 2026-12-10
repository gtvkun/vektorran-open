import asyncio
import json
import sys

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


# ---------------------------------------------------------------------------- with the SDK
mcp = pytest.importorskip("mcp")


def test_server_in_process(tools):
    from vektorran.mcp.server import build_server

    srv = build_server(tools)
    listed = asyncio.run(srv.list_tools())
    names = {t.name for t in listed}
    assert {"list_catalog", "run_scenario", "compare", "sweep", "test_component", "validate_scenario"} <= names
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
            return names, data, resources

    names, data, resources = asyncio.run(asyncio.wait_for(go(), 120))
    assert "run_scenario" in names
    assert "round_robin" in json.dumps(data, default=str)
    uris = [str(getattr(r, "uri_template", None) or r.uriTemplate) for r in resources.resource_templates]
    assert "vektorran://specs/{name}" in uris
