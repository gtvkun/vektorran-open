# MCP server (LLM clients)

VektorRAN ships a [Model Context Protocol](https://modelcontextprotocol.io) server so that an
LLM client (Claude Desktop, Claude Code, IDE assistants, ...) can browse the catalog, write and
validate scenarios, run multi-seed studies and test new components. The server **never calls an
LLM itself**: the client writes the YAML/code, the server validates and runs it under limits.

```bash
pip install "vektorran[mcp]"
vektor mcp serve                      # stdio (default)
vektor mcp serve --transport http     # streamable HTTP on 127.0.0.1:8765
vektor mcp config --workspace ~/vektor-ws   # prints a client config snippet
```

Works with the official Python SDK 1.x (`FastMCP`) and 2.x (`MCPServer`).

## Connecting

**Claude Code** — put a `.mcp.json` at the root of your project (or run
`claude mcp add vektorran -- vektor mcp serve`):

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

**Claude Desktop** — add the same `mcpServers` entry to `claude_desktop_config.json`
(Settings → Developer → Edit config) and restart the app. If `vektor` is not on the `PATH` of
the app, use the interpreter explicitly:
`"command": "C:\\path\\to\\python.exe", "args": ["-m", "vektorran", "mcp", "serve"]`.

## Tools

| Tool | What it does |
|---|---|
| `list_catalog` | components `{name, kind, summary, status, version}` (filters kind/status/query) |
| `show_component` | full card + JSON Schema of the parameters (aliases `pf`, `rr` accepted) |
| `list_scenarios` / `show_scenario` | catalog + workspace scenarios, YAML and resolved config |
| `scenario_schema` | JSON Schema of a scenario and a suggested base for a description |
| `validate_scenario` | schema + semantic checks (N_RB table) + size budget (+ 10-slot dry run) |
| `create_scenario` | validates and saves `workspace/scenarios/<name>.yaml` |
| `run_scenario` | async job (`run_id`); `wait=true` blocks (bounded) |
| `job_status` / `cancel_job` / `get_results` | job control; results as mean ± 95% CI or per seed |
| `compare` | schedulers / variants on the same seeds (CRN), paired difference to the first |
| `sweep` | cartesian grid over dotted paths, refused above `max_runs_per_call` |
| `scaffold_component` / `write_component` / `test_component` | new component in the workspace, static check, contract tests in a sandboxed subprocess |
| `get_limits` | limits and compute used |

Resources: `vektorran://catalog`, `vektorran://scenario/{name}`, `vektorran://run/{run_id}/summary`,
`vektorran://docs/{interfaces|architecture|...}`, `vektorran://specs/{name}`.
Prompts: `compare-schedulers`, `explain-result`.

## Safeguards

* **Workspace only**: files are written only below the workspace (`--workspace`, default
  `~/.vektorran/workspace`, or `$VEKTORRAN_WORKSPACE`); names must match `[a-z0-9_-]{1,64}`;
  scenarios are referenced by catalog/workspace *name*, never by path; `plugins:` may only name
  workspace components.
* **Budget** (`Limits`): slots per run (10⁶), UEs (2000) and cells (200) per scenario, seeds (20),
  runs per call (50), estimated cost (cells·UEs·RBs·slots), simulation seconds per session (3600),
  concurrent jobs. Exceeding a limit returns `error.code = "budget_exceeded"` and creates no job.
* **Generated code**: AST allowlist (numpy, scipy, math, typing, dataclasses, pydantic,
  vektorran, ...), no `open/exec/eval/__import__/getattr`, no dunder attributes, ≤ 400 lines;
  contract tests run in `python -I` subprocesses with a timeout, sockets disabled and CPU/memory
  rlimits on POSIX. A passing component is *suggested* `tested`; never `validated`.
* **Honest results**: every comparison reports the number of seeds and the CI, with a
  "weak evidence" warning below 3 seeds. Every run stores `origin: "mcp"` in its provenance and
  the tool input in `runs/<run_id>/job.json`.
* Text from third-party plugins or the workspace is marked `"untrusted": true`.
