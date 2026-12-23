# Tutorial 9 — LLM assistants and the MCP server

VektorRAN exposes its catalog, scenarios and study runner as tools of a
[Model Context Protocol](https://modelcontextprotocol.io) server. An LLM client (Claude Code,
Claude Desktop, an IDE assistant, an agent framework) can then browse components, write and
validate scenarios, run multi-seed studies and test new components. The server **never calls
an LLM itself**: the client writes the YAML or the code, the server validates and runs it
under limits. The tool reference is in [MCP server](../mcp.md).

## 1. Install and connect

```bash
pip install "vektorran[mcp]"
vektor mcp config --workspace ~/vektor-ws    # prints the client snippet below
```

```json
{
  "mcpServers": {
    "vektorran": {
      "command": "vektor",
      "args": ["mcp", "serve", "--workspace", "/home/me/vektor-ws"]
    }
  }
}
```

* **Claude Code**: save it as `.mcp.json` at the root of your project, or run
  `claude mcp add vektorran -- vektor mcp serve --workspace ~/vektor-ws`. Check with `/mcp`.
* **Claude Desktop**: add the `mcpServers` entry to `claude_desktop_config.json`
  (Settings → Developer → Edit config) and restart the app. If `vektor` is not on the app's
  `PATH`, use `"command": "/path/to/python", "args": ["-m", "vektorran", "mcp", "serve"]`.

`vektor mcp serve --transport http` serves streamable HTTP on `127.0.0.1:8765` for clients
that do not start processes.

## 2. An example session

> **You:** Compare PF and M-LWDF on `qos_mix` with 5 seeds. Is one better?

A good client does, in order:

1. `show_scenario(name="qos_mix")`: 57 cells, 285 UEs, VoIP / video / FTP3 mix, M-LWDF.
2. `get_limits()`: 10 runs of 1000 slots fit in the budget.
3. `compare(scenario="qos_mix", schedulers=["pf", "mlwdf"], seeds=5, slots=1000)`: the aliases
   are resolved by the registry (`pf` → `proportional_fair`); both variants run on seeds 1–5
   (common random numbers). On a laptop with 4 worker processes this took 160 s.
4. It answers from the returned `results` block (mean, 95 % Student-t CI, paired difference
   to the first variant):

| metric | PF | M-LWDF | paired diff (M-LWDF − PF) |
|---|---|---|---|
| mean cell throughput [Mbit/s] | 2.408 ± 0.755 | 2.408 ± 0.755 | +0.0004 ± 0.0009 |
| mean UE throughput [Mbit/s] | 0.482 ± 0.151 | 0.482 ± 0.151 | +0.0001 ± 0.0002 |

> **Assistant:** With 5 seeds the paired differences are all within their CIs: there is no
> evidence that either scheduler is better on these throughput metrics. The load of
> `qos_mix` is traffic-limited (most UEs empty their buffers), so the rules rarely disagree;
> delay metrics of the real-time groups or a higher load (`traffic.params...`) would separate
> them.

That last step matters: the tools return the number of seeds and the CIs, and the
`compare-schedulers` prompt asks the client to say explicitly when CIs overlap.

Other things to ask:

* *"Make a scenario like `3gpp_umi` with 20 UEs per sector at 28 GHz and validate it"*:
  `scenario_schema` → `validate_scenario(yaml, dry_run=true)` → `create_scenario("umi_28ghz", yaml)`;
  the scenario is then usable by name in `run_scenario` / `compare`.
* *"Propose a PF variant that boosts UEs with a large HOL delay, test it, compare it"*:
  `scaffold_component("scheduler", "proportional_fair", "pf_hol")` → edit →
  `write_component("pf_hol", source)` → `test_component("scheduler", "pf_hol")` (contract tests
  in a sandbox) → `compare(..., variants={"pf": {...}, "pf_hol": {"mac.scheduler": "pf_hol"}})`.
  Repeating this loop is an LLM-guided search over scheduler metrics.
* *"Sweep UEs per sector 5, 10, 20 for PF and RR"*: `sweep(grid={"mac.scheduler": ["pf", "rr"],
  "deployment.params.ue_per_cell": [5, 10, 20]}, seeds=3)`.

## 3. Safeguards

* **Workspace only.** Files are written only below the workspace; names must match
  `[a-z0-9_-]{1,64}`; scenarios are referenced by catalog/workspace name, never by path; a
  workspace scenario cannot shadow a catalog one.
* **Budget.** Slots per run, UEs and cells per scenario, seeds, runs per call, estimated cost
  and simulation seconds per session are limited (`get_limits`). Exceeding a limit returns
  `error.code = "budget_exceeded"` and creates no job.
* **Generated code.** Components written by the client pass an AST allowlist (no file, process
  or network access, no `exec`/`eval`) and run their contract tests in an isolated subprocess
  with a timeout. A passing component is *suggested* `tested`, never `validated`.
* **Honest results.** Every result carries the seeds and CIs and warns below 3 seeds; every run
  stores `origin: "mcp"` and the tool input in its provenance, so a study done through an LLM
  can be audited and re-run.
* Text from third-party plugins or the workspace is marked `"untrusted": true`.

## 4. The same study without an LLM

Every MCP tool maps to something you can do by hand, so an LLM-driven study can always be
reproduced from the CLI:

| MCP tool (see [MCP server](../mcp.md)) | CLI / Python equivalent |
|---|---|
| `list_catalog` / `show_component` | `vektor catalog`, `vektor show <kind> <name>` |
| `show_scenario` (resolved) | `vektor run <scenario> --show-config` |
| `run_scenario` | `vektor run <scenario> --seeds N --out DIR` |
| `compare` | `vektor compare --scenario qos_mix --schedulers pf,mlwdf --seeds 5` |
| `sweep` | `vektor sweep --scenario ... --grid path=v1,v2` |
| `scaffold_component` / `test_component` | `vektor new scheduler --from proportional_fair --name pf_hol`, `vektor test <kind> <name> --plugin file.py` |

## See also

`docs/specs/llm_mcp.md`: the design of the tools, the scenario-from-text flow, the
LLM-guided search loops and the safeguards.

[Tutorial 15](15-llm-design.md): the LLM writes the code itself — evolved scheduling metrics
(`vektor llm evolve-scheduler`) and DRL reward terms (`vektor llm design-reward`), run in the same
sandbox ([spec](../specs/llm_design.md)).
