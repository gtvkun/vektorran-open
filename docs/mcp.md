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
| `list_xapps` | O-RAN-style xApps (kind `xapp`) with their parameters, and the values of `node_scope` / `conflict` / `on_invalid` |
| `describe_e2_nodes` | E2 nodes of a scenario for `node_scope` `ran` or `per_gnb`: cells and accepted controls of each node (no slot run) |
| `run_oran` | one seed with the near-RT RIC: `xapps`, `node_scope`, `conflict`, `control_delay_slots`, `on_invalid` (default `drop`), `max_rows` (≤ 200); returns summary metrics, E2 nodes and the RIC log (counts, applied / rejected / conflicting controls). Built-in components: one job of the pool (counts towards `max_concurrent_jobs`, `job.json` / `summary.json` in its run folder, awaited up to `max_wait_s`, then poll `job_status`). Workspace plugins: the sandbox, with the time measured by the server and the output re-checked and marked `untrusted`. Spec [oran §12](specs/oran.md#12-mcp-tools-and-gui) |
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
* **Generated code** — see the *Threat model* section below. Workspace components are never
  imported by the server process; a passing component is *suggested* `tested`, never `validated`.
* **Honest results**: every comparison reports the number of seeds and the CI, with a
  "weak evidence" warning below 3 seeds. Every run stores `origin: "mcp"` in its provenance and
  the tool input in `runs/<run_id>/job.json`.
* Text from third-party plugins or the workspace is marked `"untrusted": true`.

## Threat model

The MCP client is an LLM, and an LLM can be prompt-injected (by a web page, a document, a
scenario description...). The server therefore treats every tool argument and every workspace
file as hostile:

1. **Static check (defense in depth, not the boundary).** `write_component` and every use of a
   component run an AST check: imports only from numpy, scipy, math, typing, dataclasses,
   pydantic, collections, functools, itertools, enum and `from vektorran.<module> import <Name>`;
   no `open/exec/eval/__import__/getattr/help`, no dunder or private attributes, no file I/O
   attributes (`np.load`, `np.save`, `tofile`, `memmap`, `read_text`, ...), no module objects
   (`from vektorran.core import registry`), no code loaders (`import_path`, `load_plugins`,
   `ImportString`), no denied submodules (`numpy.lib`, `numpy.ctypeslib`, `scipy.io`,
   `vektorran.cli/mcp/studies/core.config/...`), and string constants are checked as code
   (pydantic evaluates string annotations). An allowlist of a dynamic language **cannot be
   complete**, so this layer only blocks the escape paths we know about.
2. **Subprocess sandbox (the boundary).** Workspace code is only ever imported in a separate
   `python -I` process — for `test_component`, for `validate_scenario`/`create_scenario` and the
   dry run, for planning a study and for every simulation run that uses a workspace plugin. The
   child gets a minimal environment (no API keys, tokens or home directory; `stdin` closed, so it
   never inherits the stdio pipe of the client — this used to hang on Windows), a temporary
   working directory, a timeout, CPU/memory limits (POSIX `rlimit`; on Windows a Job Object that
   also forbids child processes) and a PEP 578 audit hook that refuses process creation,
   networking, `ctypes` calls, registry access, and file reads/writes outside the Python
   installation, the workspace and its own folders. Runs that only use built-in components use the
   normal process pool.
3. **Data, not instructions.** Scenario files are referenced by name; `plugins:` may only name
   workspace components; `extends` of a workspace scenario that itself uses plugins is refused;
   texts from plugins and the workspace are marked `"untrusted": true`.

**LLM design loops.** `vektor llm evolve-scheduler` / `design-reward` ([spec](specs/llm_design.md)) generate
code without an MCP client; their candidates go through the same static check and the same subprocess
sandbox, and are never imported by the process that runs the loop.

**Residual risk.** The child runs as the same OS user as the server. An audit hook is not a
kernel sandbox: a bug in a C extension (numpy, scipy) could bypass it, and code inside the
sandbox can still read the Python installation and the workspace and burn its CPU/time budget.
If the client may be untrusted, run `vektor mcp serve` in a container or VM, or as an
unprivileged user with no access to your files, and keep the workspace free of secrets.

## Plugins in scenario files

The same rule — *validating a scenario never runs code* — holds outside the MCP server.
`ScenarioConfig.model_validate` never imports the `plugins:` entries; `load_scenario` imports
them *before* validation according to `allow_plugins`:

| `allow_plugins` | imports |
|---|---|
| `None` / `"local"` (default) | entries declared by a scenario **file** that are module names or `.py` files inside that file's folder (subfolders included) — the layout of `vektor new`, `vektor new drl-scheduler` and the tutorials |
| `True` | every entry (files you trust; CLI `--allow-plugins` or `VEKTORRAN_ALLOW_PLUGINS=1`) |
| `False` | nothing (untrusted input; the MCP server always uses this) |

Entries that come only from a dict, and files outside the scenario's folder (`../x.py`, absolute
paths elsewhere), are skipped; if validation then fails, `PluginNotLoadedError` says which plugins
were skipped and how to opt in. A scenario file next to `.py` files is code, like a script: do
not run scenario folders from strangers without reading them, or load them with
`allow_plugins=False`.
