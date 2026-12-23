# Spec: LLMs and the MCP server (`mcp/`, extra `[mcp]`)

> Goal: let LLMs (through the Model Context Protocol) **run studies** in VektorRAN, create
> scenarios from text, generate/evolve components (schedulers, rewards) under contract
> tests, and translate operator intents into configurations — with strong safeguards.
> Dependencies: `schedulers.md` (contracts), `rl.md` (rewards, benchmarks), registry/catalog
> (ARCHITECTURE.md §Catalog).

## 1. MCP server

### 1.1 Transport and execution
- Implemented with the official MCP Python SDK (`mcp` ≥ 1.x, class `mcp.server.fastmcp.FastMCP` — checked).
  Transports: `stdio` (default, local use by clients such as IDEs/assistants) and `streamable-http`
  (optional, bound to `127.0.0.1` by default).
- Command: `vektor mcp serve [--transport stdio|http] [--workspace DIR] [--max-workers N]`.
- Simulations run in **separate processes** (`concurrent.futures.ProcessPoolExecutor` for
  built-in components; one sandboxed subprocess per run when workspace components are used, §5),
  with a job queue, limits (§5) and results persisted in `workspace/runs/<run_id>/`
  (resolved config, `results.nc` xarray/NetCDF, `provenance.json`, logs).
- Every tool returns structured JSON (`structuredContent`) **and** a short text summary.
  Errors: object `{"error": {"code": "...", "message": "...", "details": {...}}}`.

### 1.2 Tools

| Tool | Input (summarized JSON Schema) | Output | Effects |
|---|---|---|---|
| `list_catalog` | `{kind?: str, status?: "validated"\|"tested"\|"experimental", query?: str}` | list of `{name, kind, summary, status, version}` | none |
| `show_component` | `{name: str, kind?: str}` | full `ComponentCard` (params with type/default/range/unit, references, examples), JSON Schema of the params | none |
| `show_scenario` | `{name: str, resolved?: bool}` | YAML (and resolved config with the `extends` chain) | none |
| `validate_scenario` | `{yaml: str}` | `{valid, errors[], resolved_config}` | none |
| `create_scenario_from_text` | `{description: str, base?: str, save_as?: str}` | see §2 | writes YAML to the workspace (not to the package catalog) |
| `run_scenario` | `{scenario: str\|yaml, overrides?: dict, seeds?: int[], slots?: int, metrics?: str[], wait?: bool}` | `{run_id, status, summary?}` | creates a job |
| `get_results` | `{run_id: str, metrics?: str[], aggregate?: "mean"\|"per_seed"\|"cdf", format?: "json"\|"csv"}` | metrics (small tables; large arrays → file path) | none |
| `compare` | `{runs: str[] \| {scenario, variants: {name: overrides}}, metrics: str[], paired?: bool}` | table per metric with mean, 95% CI (bootstrap paired by seed), ranking | may create jobs |
| `sweep` | `{scenario, grid: {param_path: values[]}, seeds, metrics, max_runs?: int}` | `{sweep_id, n_runs, table}` | creates jobs (limited) |
| `job_status` / `cancel_job` | `{run_id}` | state / confirmation | cancellation |
| `test_component` | `{path_or_code: str, kind: str}` | contract test report (§3) | runs in a sandbox |
| `plot` (optional) | `{run_id, metric, kind: "cdf"\|"timeseries"\|"bar"}` | PNG (MCP resource) | none |

MCP resources (`resources`): `vektorran://catalog`, `vektorran://scenario/<name>`,
`vektorran://run/<id>/summary`, `vektorran://specs/<file>` (these specs — they give context to the LLM).
MCP prompts (`prompts`): `compare-schedulers`, `design-reward`, `explain-result`.

### 1.3 Schemas
The input JSON Schemas are generated from the pydantic models (`model_json_schema()`) — single source.
`param_path` uses dot notation (`mac.scheduler.params.tc_slots`); validation against the scenario
schema before enqueueing. Test: for every tool, calls with invalid input return
`error.code="invalid_input"` without creating a job.

## 2. `create_scenario_from_text`

Flow (deterministic on the simulator side; the LLM is the **client**, not the server):
1. The server does **not** call an LLM by default. The tool receives `description` and returns a
   *guided template*: the full JSON Schema of the scenario, the suggested `base` scenario (by a simple
   lexical search in the catalog: keywords → scenario), and the mandatory fields. The LLM client
   fills it in and calls `validate_scenario`/`create_scenario_from_text` with `yaml`.
   Optional mode `server_llm=true` (server config, user API key through an environment
   variable) does the generation on the server with the same cycle.
2. Layered validation:
   a. **JSON Schema/pydantic** (types, ranges, enums, units);
   b. **semantic rules** (e.g. valid μ/bandwidth combination — `phy_tables.md` §4; mix fractions
      sum to 1; the 5QI exists; MCS table ↔ CQI table compatible; simulation time ≥ warm-up);
   c. **budget** (cost estimate: C·U·B·R·T·slots·seeds ≤ limit; §5);
   d. **dry run** of 10 slots with 1 seed (detects exceptions).
3. Response: `{valid, yaml, resolved_config, diff_from_base, warnings[], estimated_cost_s}`.
   Invalid ⇒ list of errors with `path` and message — the LLM fixes them and resubmits (max. `max_repair_rounds`=3
   in server mode).
Tests: T1 description "1 cell 20 MHz 30 kHz, 10 full-buffer UEs, PF" with correct YAML → valid;
T2 `mu: 0` with 100 MHz → error in `phy.bandwidth_mhz` (N/A in Tab. 5.3.2-1); T3 fractions 0.5+0.6 → error.

## 3. LLM generation of components with contract tests
Flow `vektor new <kind> --from <name>` (ARCHITECTURE) + LLM:
1. The LLM receives: the card of the base component, the Protocol of the kind, the relevant specs, the contract tests.
2. It generates code in `workspace/components/<name>/` (class + `ComponentCard` + example).
3. `test_component` runs, **in a sandbox** (§5): lint (`ruff`), optional type checking, restricted
   import, the contract tests of the kind (`testing/`), a performance test (time budget), and a
   reference comparison (runs the minimal benchmark of the kind against 2 baselines).
4. Status: failure → `experimental` with a report; passed → `tested` (never `validated` automatically —
   `validated` requires human review against a published reference).
5. Provenance: the card records `author: "llm:<model>"`, prompt/hash, date.

Restrictions on the generated code (checked by AST before importing): no `import` outside the allowlist
(`numpy`, `scipy`, `math`, `vektorran.*`, `typing`, `dataclasses`), no `open`, `exec`, `eval`,
`__import__`, `subprocess`, `os`, `socket`, access to dunder attributes; size ≤ 400 lines.

## 4. LLM-guided automated search

> **Status.** §4.1 and §4.2 are implemented as `vektor llm design-reward` and `vektor llm evolve-scheduler`;
> the implemented design is specified in [`llm_design.md`](llm_design.md) (tutorial 15). Differences from
> the plan below: the reward is a `CellRewardTerm` (`rl/extend.py`) rather than a free function, the
> fitness is the paired relative gain over PF on human-chosen KPIs, the program database is a single
> population (no islands yet), and the defaults are smaller (short, budgeted runs). §4.3 is not
> implemented.

### 4.1 Eureka-style reward design
Reference: Y. J. Ma et al., "Eureka: Human-level reward design via coding large language models",
arXiv:2310.12931, 2023 (ICLR 2024).
- Input: task description (e.g. "maximize throughput with VoIP p95 delay < 50 ms"), source code
  of the available observations/state (`rl.md` §5–6: reward terms and `SlotReport`).
- Loop (`vektor llm design-reward`): for iteration i = 1..N_iter (default 5):
  1. The LLM generates K candidates (default 8) of a reward function in Python (signature
     `reward(report: SlotReport, prev: SlotReport, params) -> float`, same restrictions as §3).
  2. Each candidate trains a short policy (e.g. PPO, `train_steps`=2·10⁵, 2 seeds) on the benchmark.
  3. Evaluation by the **fixed fitness metric defined by the human** (not by the generated reward!),
     e.g. mean throughput subject to VoIP satisfaction ≥ 95% (penalty if violated), on `eval_seeds`.
  4. "Reward reflection": per-term statistics of the reward (mean, correlation with fitness)
     returned to the LLM as text for the next generation.
- Output: best reward + full history (`workspace/eureka/<id>/`), reproducible given the log
  of the LLM responses.

### 4.2 FunSearch-style evolution of scheduling metrics
Reference: B. Romera-Paredes et al., "Mathematical discoveries from program search with large
language models", Nature 625, 468–475, 2024 (published online Dec. 2023).
- Evolved program: only the function `metric(features) -> scores[U,B]` of a `MetricScheduler`,
  with fixed features (`r`, `R̄`, `W`, `Q`, `τ`, `δ`, `is_gbr`, …, `rl.md` §4.2).
- Program database in "islands" (default 4 islands, migration every 20 generations); "best-shot" prompt:
  2 programs of the island sorted by score → the LLM proposes `metric_v3`.
- Deterministic evaluator: short benchmark(s) with fixed `eval_seeds`; score = scalar fitness
  defined by the user (e.g. mean PF utility + PDB violation penalty); timeout per
  evaluation; programs that fail the contract tests get −inf.
- Deduplication by hash of the normalized AST; all programs and scores are recorded.
- Output: top-k metrics as `experimental` components (with generated cards) + comparison against
  PF/M-LWDF/EXP/LOG on the benchmark(s) and on an **unseen validation** benchmark (avoids overfitting).

### 4.3 Intent-based (non-RT time scale)
- Tool `apply_intent` `{intent: str, scenario, constraints?}`: the LLM translates the intent
  ("prioritize XR in cell 3 at night while keeping eMBB 5th-percentile throughput ≥ 5 Mb/s") into a **set of
  allowed parameters** (allowlist: priority weights per 5QI, CIO/A3 offset, `tc_slots`, choice
  of a catalog scheduler, RB fractions per slice), never code.
- Time scale: ≥ seconds (non-RT, analogous to the O-RAN non-RT RIC / rApps loop, > 1 s; open:
  check the primary O-RAN.WG1 document, whose download requires accepting the O-RAN licence); applied as a config
  change at `t_apply` (engine events).
- Verification: "what-if" simulation with the proposed config vs. the current one (same seeds); applied only if
  the constraint KPIs of the intent are satisfied (deterministic verifier written from the structured
  `constraints`, not from the free text).
- Record: intent, translation, verification and decision in `provenance.json`.

## 5. Safeguards
1. **Code sandbox** (threat model: the client is an LLM that may be prompt-injected, so workspace
   code is hostile). Workspace components are **never imported by the server process**. Every
   operation that needs them — contract tests, validation and dry run of a scenario with
   `plugins:`, planning of a study and each run that uses them — happens in a `python -I`
   subprocess (`vektorran.mcp.sandbox.run_sandboxed`) with: a minimal environment (no secrets,
   no home directory), `stdin` closed (`DEVNULL`: a child must never inherit the stdio pipe of the
   MCP client — on Windows this hung the server), a temporary working directory, a timeout,
   `resource` limits (CPU s, memory, file size — POSIX) / a Job Object (memory, CPU time, no child
   processes, killed with the parent — Windows), and a PEP 578 audit hook that blocks process
   creation, sockets, `ctypes` calls, registry access and file access outside the Python
   installation, the workspace and the sandbox folders. The AST check (`check_source`) is
   **defense in depth, not the boundary**: an allowlist of a dynamic language cannot be complete,
   so it blocks the known escape paths (`registry.import_path`, module objects, `numpy.load`/`save`/
   `ctypeslib`, `scipy.io`, string annotations evaluated by pydantic, private/dunder attributes).
   Residual risk (same OS user; a C-extension bug can bypass an audit hook): for untrusted clients,
   run the server in a container/VM or as an unprivileged user (docs/mcp.md, *Threat model*).
2. **Compute budget** per call and per session: `max_runs_per_call` (default 50),
   `max_slots_per_run` (10⁶), `max_total_cpu_s_per_session` (3600), prior cost estimate;
   `sweep` above the limit → error with the estimate (the LLM must reduce it).
3. **Write scope**: only in `workspace/`; never changes the package catalog nor user files
   outside the workspace; sanitized names (`[a-z0-9_-]{1,64}`).
4. **No secrets/network**: the server makes no external requests (except the optional LLM in
   `server_llm` mode, with the key read from an environment variable, never returned).
5. **Traceability**: every run started via MCP is marked `origin: "mcp"`, client, tool, full
   input; generated components stay `experimental` until human review.
6. **Honest results**: `compare` always reports the CI and the number of seeds; with < 3 seeds,
   it adds a "weak evidence" warning. Tools do not "summarize" results with causal claims.
7. **Clean-room**: generation prompts include the project's clean-room rule; a (heuristic) check
   that the generated code does not contain names/identifiers characteristic of
   restrictively licensed simulators (block list maintained by the maintainers).
8. **Prompt injection**: texts of third-party cards/scenarios (plugins) are marked as data in the
   return value (`"untrusted": true`); the server never executes instructions contained in data.

## 6. Tests
- M1 `list_catalog(kind="scheduler")` includes `pf`, `rr`, `max_ci` with status.
- M2 `run_scenario` with `wait=true` on a minimal scenario (10 slots) returns `status="done"` and metrics.
- M3 `compare` of RR vs PF on `bench_fullbuffer_7` (3 seeds) → PF with mean throughput ≥ RR (sanity).
- M4 `sweep` with a grid that exceeds `max_runs_per_call` → error `budget_exceeded` without jobs created.
- M5 generated code with `import os` → rejected by the AST check.
- M6 generated component that violates RB uniqueness → `test_component` fails contract 1 and the status
  stays `experimental`.
- M7 determinism: the same `run_scenario` (same seeds) via MCP and via CLI → identical results.
- M8 test MCP client (SDK) lists the tools and their schemas (snapshot).
- M9 escape attempts (HIG-04): `registry.import_path`, module objects, `numpy.load/save/fromfile/ctypeslib`,
  `scipy.io`, eval in string annotations... are rejected by the AST check; a hostile module imported in the
  sandbox cannot read/write outside its folders, list them, start processes, open sockets, call `ctypes`, see
  the server's environment variables or read `stdin`; a scenario with a workspace plugin validates, dry-runs
  and runs without the plugin ever being imported in the server process.

## 7. References
- Model Context Protocol, specification, https://modelcontextprotocol.io (version 2025-06-18 or later — checked; the
  current version in 12/2026 is 2026-07-28, and the versions up to 2025-11-25 use the `initialize` handshake).
- Y. J. Ma, W. Liang, G. Wang, D.-A. Huang, O. Bastani, D. Jayaraman, Y. Zhu, L. Fan, A. Anandkumar,
  "Eureka: Human-level reward design via coding large language models", arXiv:2310.12931, 2023; ICLR 2024.
- B. Romera-Paredes, M. Barekatain, A. Novikov, M. Balog, M. P. Kumar, E. Dupont, F. J. R. Ruiz,
  J. S. Ellenberg, P. Wang, O. Fawzi, P. Kohli, A. Fawzi, "Mathematical discoveries from program search
  with large language models", Nature 625, 468–475, 2024.
- O-RAN Alliance, "O-RAN Architecture Description" (O-RAN.WG1) — non-RT / near-RT / RT loops (open: secondary
  sources cite O-RAN.WG1.O-RAN-Architecture-Description-v06.00, 03/2022, with RT < 10 ms, near-RT 10 ms–1 s,
  non-RT > 1 s; primary document not checked).
- 3GPP TS 28.312, "Management and orchestration; Intent driven management services for mobile networks" (checked:
  same title in ETSI TS 128 312 V18.6.0, 2025-01).
