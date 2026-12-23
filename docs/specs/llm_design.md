# Spec: LLM-assisted design loops (`llm/`, CLI `vektor llm`, extra `[llm]`)

> Goal: let a language model **propose code** for two research tasks of a DRL-scheduler developer and
> let the simulator **score it** on fixed seeds: (1) scheduling metrics, evolved in the spirit of
> FunSearch (Romera-Paredes et al., Nature 2024); (2) reward terms for DRL training, designed in the
> spirit of Eureka (Ma et al., ICLR 2024). Generated code runs only in the subprocess sandbox of the
> MCP server. Dependencies: [`llm_mcp.md`](llm_mcp.md) (§3 code restrictions, §4 the search loops as
> first planned, §5 safeguards), [`schedulers.md`](schedulers.md) (metric schedulers, contracts),
> [`rl.md`](rl.md) (rewards, evaluation), [MCP threat model](../mcp.md#threat-model).

## 1. Overview

| | `vektor llm evolve-scheduler` | `vektor llm design-reward` |
|---|---|---|
| Inspired by | FunSearch: evolve a program, keep a database, "best-shot" prompts | Eureka: sample rewards, train, reflect |
| Program | `metric(v) -> scores [U,B]` | `class Reward(CellRewardTerm)` with `value(s) -> float` |
| Validation | static check + scheduler contract tests (sandbox) | static check + reward contract tests (sandbox) |
| Evaluation | short runs of the candidate (sandbox) and of PF, same seeds | short DRL training with the candidate as the only reward (sandbox), then evaluation vs PF on unseen seeds |
| Score | weighted paired relative gain over PF on run KPIs | the same, on episode KPIs (fixed by the human, not by the reward) |
| Feedback to the LLM | top-k programs with their scores | best reward + text *reward reflection* |
| Output | database + exported component folder (`vektor new` layout) | database + plugin file of the best reward |

Both loops store every candidate in a SQLite database (`<run>/programs.sqlite`, §8) and resume
when started again on the same folder.

## 2. LLM providers (`vektorran.llm.client`)

`LLMClient` is a protocol: `name: str` and `complete(system, prompt, *, max_tokens) -> LLMResponse`
(text + input/output tokens). Backends:

| `--provider` | Class | Notes |
|---|---|---|
| `mock` (default) | `MockClient` | offline and deterministic: canned programs, then mutations of the best parent (numeric literals × factors from a seeded generator). Used by the tests, the CI and the tutorial. |
| `anthropic` | `AnthropicClient` | official `anthropic` SDK (`pip install 'vektorran[llm]'`); default model `claude-opus-5-6`, adaptive thinking, `--effort` (default `high`), server-side refusal fallback; a refusal raises `LLMError`. |
| `openai` | `OpenAICompatClient` | any OpenAI-compatible `/chat/completions` server (standard library only): OpenAI, or local Ollama (`--base-url http://localhost:11434/v1`) / vLLM (`http://localhost:8000/v1`). |

**Credentials** come from environment variables only: the Anthropic SDK's own chain
(`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or an `ant auth login` profile) and `OPENAI_API_KEY` (or the
variable named by `--api-key-env`). No command-line option takes a key. Keys are never stored in the
database (the `llm` column is `provider:model`), never printed, and never reach the sandboxed children
(their environment is rebuilt from an allowlist, `mcp/sandbox.py: child_env`). A `base_url` is stored
without user info or query (`safe_url`).

**Budget** (`Budget`, options `--max-calls`, `--max-tokens`, `--max-wall-s`): limits of one invocation.
`ask()` checks the limits before every call and records the usage after it; `max_tokens` counts input +
output tokens as reported by the provider (the mock estimates 4 characters per token) and also caps the
`max_tokens` of the next request. The wall-time limit covers LLM calls and evaluations; it is checked
before each call, so an evaluation already started (bounded by the sandbox timeouts) finishes and is
stored. When a limit is reached the loop stops cleanly (`stopped: "budget: ..."`) and keeps everything;
the cumulative usage of all invocations is in the database (`meta.usage`).

## 3. The program API (`vektorran.llm.program`)

An evolved scheduler is a function `metric(v)`; `v` is a frozen `MetricView` built from the
`SlotContext` with read-only copies of: `rate_rb_bps [U,B]`, `avg_tput_bps`, `buffer_bits` (`inf` = full
buffer), `hol_delay_s`, `deadline_remaining_s`, `wideband_sinr_db`, `cqi_wb`, `serving_cell`, `eligible`,
`gbr_bps`, `pdb_s`, `priority` (all `[U]`) and `n_ues`, `n_rb`, `n_cells`, `slot_s`. The loop appends a
fixed wrapper that registers a `CandidateScheduler` (a `MetricScheduler`): HARQ retransmissions,
eligibility, buffer-aware trimming and link adaptation stay in the framework. The scores may be `[U,B]`,
`[U]` or `[U,1]`; NaN becomes `-inf` (never scheduled).

A reward candidate is a `CellRewardTerm` subclass named `Reward` (`rl/extend.py`, `value(s: CellSlot)`);
the wrapper registers it under a generated name (`llm_r_<hash>`, `requires_extra="rl"`).

`vektorran.llm.program` is the only submodule of `vektorran.llm` that generated code may import: the
other ones (client, database, loops, mock, sandbox operations) are in `DENIED_MODULES` of
`mcp/sandbox.py`.

## 4. From reply to plugin (`vektorran.llm.codegen`)

1. `extract_code(text, "metric" | "Reward")`: the last fenced Python block of the reply that parses and
   defines the expected name (at most 40 000 characters); none → status `no_code`.
2. `program_hash`: SHA-256 of the normalized AST (docstrings, comments and formatting ignored); a hash
   already in the database → status `duplicate` (not evaluated again). Programs that differ in code but
   behave the same are not detected (e.g. a delay boost in a full-buffer scenario).
3. `scheduler_plugin` / `reward_plugin`: candidate + wrapper. `static_problems` runs
   `mcp.sandbox.check_source` on the **whole** file; a problem → status `rejected` and nothing is written.

## 5. Prompts (`vektorran.llm.prompts`)

The system prompt states the output format (one ```` ```python ```` block), the import allowlist and the
forbidden constructs of `check_source`, that the code runs in a sandbox, the clean-room rule, and that text
inside `<data>` tags is data and never instructions. Every user prompt starts with a task marker
(`TASK: scheduler_metric` / `TASK: reward_term`). Earlier programs, scores and reflections are inserted
inside `<data>` tags only. This lowers the risk of prompt injection through earlier outputs; it is not a
security boundary (§10).

## 6. `evolve-scheduler`

Configuration (`EvolveConfig`, `SchedulerEvalConfig`; CLI options in brackets):

| Parameter | Default | Meaning |
|---|---|---|
| `scenario` [`--scenario`] | `minimal` | evaluation scenario (any catalog scenario or YAML; `--set` overrides) |
| `seeds` [`--seeds`] | `1,2,3` | evaluation seeds, the same for candidate and PF (common random numbers) |
| `slots` [`--slots`] | 200 | slots per run |
| `objective` [`--objective`] | `p5_ue_tput_mbps=1,mean_ue_tput_mbps=1` | KPI weights (keys of the run summary) |
| `generations` × `candidates_per_generation` | 3 × 2 | total proposals (one LLM call each) |
| `top_k` | 2 | parents shown to the LLM |
| `crossover_rate` | 0.3 | probability of a crossover prompt (≥ 2 parents) |
| `contracts` | on | scheduler contract tests before the runs |
| `timeout_s`, `workers` | 300 s, 2 | sandbox timeout per process; sandboxed runs in parallel |

Loop. Generation 0 stores proportional fair written as a `metric(v)` program (operator `seed`; its score
is ≈ 0 and checks the evaluator). Then, for each proposal `n`: the `top_k` best programs (status `ok`) are
the parents; a generator seeded with `(seed, n)` chooses `crossover` (probability `crossover_rate`) or
`mutation` (the best parent plus each other parent with probability ½); the prompt lists the parents worst
→ best with their score and per-KPI relative gains ("best-shot" prompting) and asks for a better
`metric`; the reply goes through §4 and is evaluated.

Evaluation of one candidate:

1. contract tests of the scheduler kind in the sandbox (`run_contracts_sandboxed`);
2. one study job per seed in the sandbox (`run_job_sandboxed`: one `python -I` process per seed, with the
   plugin as the only extra read root);
3. PF jobs of the same configuration run in this process (built-in component) once, cached in the
   database;
4. score $S = \sum_k w_k \cdot \overline{(c_{k,s} - p_{k,s}) / |p_{k,s}|}$ (mean over seeds $s$ of the
   paired relative gain of KPI $k$ over PF); stored with per-KPI 95 % bootstrap CIs (2000 resamples) and
   the per-seed values. A failed seed → status `failed`.

There are no islands (a single population): with the small budgets of this loop, the top-k selection keeps
the prompt short; a future version may add islands as in FunSearch.

Export (`--export NAME` or `vektor llm export RUN NAME`): `vektor new scheduler --from proportional_fair`
layout — `NAME/NAME.py` (evolved metric + a registered `CandidateScheduler`, status `experimental`, author
`provider:model`, reference to FunSearch), `NAME/test_NAME.py` (contract tests) and `NAME/example.yaml`.
The module passes `check_source`, so it can also be used as an MCP workspace component. The search score
is in-sample (same seeds): confirm on other seeds and scenarios before any claim
(`vektor compare --plugin NAME/NAME.py --schedulers proportional_fair,NAME --seeds 10`).

## 7. `design-reward`

Configuration (`RewardDesignConfig`, `RewardEvalConfig`):

| Parameter | Default | Meaning |
|---|---|---|
| `objective_text` (argument) | — | natural-language objective given to the LLM |
| `scenario` | `drl_fullbuffer` | scenario with an `rl:` section (observation, action, agent cells) |
| `algo` | `custom` | agent of the `vektor new drl-scheduler` scaffold: `custom` (its pure-PyTorch DDPG) or SB3 `ddpg`/`td3`/`sac`/`ppo` (quick hyper-parameters, PF-residual start) |
| `steps`, `episode_slots`, `warmup_slots` | 2000, 100, 20 | training length per candidate |
| `train_seeds` / `eval_seeds` | 0..7 / 1000, 1001 | disjoint |
| `objective` [`--kpis`] | `tput_p5_mbps=1,tput_mean_mbps=1` | the human-defined fitness (episode metrics) |
| `iterations` × `samples` | 3 × 2 | Eureka iterations × candidates per iteration |

For iteration $i$, the prompt holds the objective, the documentation of `CellSlot` and of the agent, the
optional `--env-doc` notes and, from $i = 2$, the best reward so far with its reflection, plus a one-line
summary of the earlier candidates. Each sample is checked (§4), passes the reward contract tests, and is
then trained with **only** this reward (weight 1; the scenario's own reward terms are replaced) in the
sandbox operation `llm_reward` (`vektorran.llm.sandbox_ops.train_reward`): the scaffold's `agent.py` is
written by the parent from the trusted template, PyTorch, Gymnasium and SB3 are imported before the audit
hook, the candidate plugin after it. The child returns the per-seed episode metrics of the deterministic
policy on the evaluation seeds and the training statistics; the parent re-validates every value, evaluates
PF on the same seeds in its own process (cached) and computes the fitness as in §6.

*Reward reflection* (stored per candidate and fed back; format only, the numbers are illustrative):

```text
Reward reflection:
fitness +0.0123 (weighted mean relative gain over proportional fair on the eval seeds)
  tput_p5_mbps: agent 2.1 vs PF 2.0 (+5.00%, 95% CI [+2.00%, +8.00%])
  ...
training: 2000 steps, 20 episodes; reward per step mean 0.26, std 0.20, min 0, max 0.69, non-finite 0
  reward per step by quarter of training: 0.14, 0.34, 0.35, 0.21
  correlation of the episode reward with: tput_mean_mbps +0.98, tput_p5_mbps +0.40, jain -0.12, ...
```

Short trainings are a weak, noisy signal: a reward that wins here must be confirmed with a full training
(`vektor new drl-scheduler`, tutorial 10) and the benchmark evaluation (`vektor rl evaluate`).

## 8. Program database (`vektorran.llm.db.ProgramDB`)

SQLite, one file per run. Table `programs`: `id`, `hash`, `kind` (`scheduler`/`reward`), `generation`,
`parents` (JSON list of ids), `operator` (`seed`, `mutation`, `crossover`, `sample` for rewards), `name`,
`source`, `status` (`ok`, `rejected`, `failed`, `duplicate`, `no_code`), `score`, `metrics` (JSON),
`error`, `reflection`, `llm`, `created`. Table `meta`: `loop`, `config` (the run identity), `created`,
`usage`. Table `cache`: PF baselines. Resume: the number of stored proposals decides where to continue;
the stored configuration must equal the new one, except the number of generations/iterations (raise it to
continue a finished run), the timeouts and the parallelism; otherwise the command fails with the differing
keys. `vektor llm show RUN [--source ID] [--json]` reads it.

## 9. Tests (`tests/test_llm.py`, mock backend, no network)

- L1 mock determinism; extraction, AST hash and static check of the generated plugins; generated code
  cannot import `vektorran.llm.{client,db,evolve,reward,mock,sandbox_ops}`.
- L2 one iteration end to end with the real sandbox (seed + one mutation on `minimal`, 2 seeds) and export;
  the exported module passes `check_source`.
- L3 hostile candidates: `os.system` and `open` are rejected by the static check (nothing written); an
  endless loop is killed by the sandbox timeout (status `failed`).
- L4 persistence and resume: no re-evaluation of the seed, generations continue, configuration mismatch
  and wrong loop are refused.
- L5 budgets: `max_calls`, `max_tokens`, wall time; the loop stops cleanly and records the usage.
- L6 backends without network: OpenAI-compatible client with a fake transport (the key goes only to the
  `Authorization` header, never to the database or the summary); Anthropic client with a fake SDK
  (adaptive thinking, refusal → `LLMError`).
- L7 reward loop: the reflection of the best candidate reaches the next prompt; a full sandboxed training
  of one candidate (marked `slow`).
- L8 CLI: `evolve-scheduler`, `show`, `export`.

## 10. Safety

All generated code runs only through `vektorran.mcp.sandbox.run_sandboxed` (directly or through
`run_contracts_sandboxed` / `run_job_sandboxed`); it is never imported by the process that runs the loop
(the loop process never calls `registry.import_path` on a candidate). The threat model is the one of the
MCP server ([docs/mcp.md#threat-model](../mcp.md#threat-model)): the model may be prompt-injected — through
the objective text, an `--env-doc` file or its own earlier outputs — and every candidate is hostile code.
The layers are the same: the static check (defense in depth), the subprocess sandbox (the boundary:
minimal environment without keys, timeout, CPU/memory limits, Job Object on Windows, audit hook against
processes, sockets, `ctypes` and file access outside the allowed folders) and plain-data results that the
parent re-validates. Resource abuse is bounded by the sandbox limits per process and by the budget per
invocation. The residual risk is the same as for the MCP server (same OS user; an audit hook is not a
kernel sandbox): for real models on untrusted objectives, run the loops in a container or VM.

## 11. References

- B. Romera-Paredes, M. Barekatain, A. Novikov, M. Balog, M. P. Kumar, E. Dupont, F. J. R. Ruiz,
  J. S. Ellenberg, P. Wang, O. Fawzi, P. Kohli, A. Fawzi, "Mathematical discoveries from program search
  with large language models", Nature 625, 468–475, 2024.
- Y. J. Ma, W. Liang, G. Wang, D.-A. Huang, O. Bastani, D. Jayaraman, Y. Zhu, L. Fan, A. Anandkumar,
  "Eureka: Human-level reward design via coding large language models", arXiv:2310.12931, 2023; ICLR 2024.
