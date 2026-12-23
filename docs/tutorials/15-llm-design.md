# 15. LLM-assisted design: evolved schedulers and reward terms

In [tutorial 9](09-llm-mcp.md) an LLM *drives* VektorRAN through the MCP server. Here the LLM *writes the
code*, and the simulator scores it. Two loops are available:

* `vektor llm evolve-scheduler` evolves a scheduling metric `metric(v)`. It works in the spirit of
  FunSearch (Romera-Paredes et al., Nature 2024): the loop keeps a database of programs, shows the best
  ones to the LLM, and asks for a better one.
* `vektor llm design-reward` designs a DRL reward term. It works in the spirit of Eureka (Ma et al., ICLR
  2024): the LLM proposes rewards, each one trains a short DRL run, and a text summary of the training goes
  back to the LLM.

Every command on this page runs **offline** with the deterministic `mock` backend, so you can follow it
without an API key. §4 shows how to switch to a real model. The design is in the
[spec](../specs/llm_design.md). The numbers below come from one laptop with VektorRAN 0.1.0.dev0, and
they are exact for the mock backend.

!!! warning "Generated code is hostile code"
    The loops never import a candidate in your Python process. Each candidate gets the static check of the
    MCP server, then its contract tests, and then it runs only in the subprocess sandbox. The sandbox has a
    minimal environment without API keys, a timeout, CPU and memory limits, and an audit hook that blocks
    processes, sockets and file access. Read the [threat model](../mcp.md#threat-model) before you run a
    real model on an objective that someone else wrote.

## 1. Evolve a scheduling metric

```bash
vektor llm evolve-scheduler --export my_metric
```

With the defaults, each candidate runs 200 slots of `minimal` on seeds 1, 2 and 3. Proportional fair (PF)
runs on the same seeds. The score is the weighted paired relative gain over PF of
`p5_ue_tput_mbps` + `mean_ue_tput_mbps`. The loop runs 3 generations × 2 proposals, and it starts from PF
written as a program (generation 0):

```text
generation 0: evaluating the proportional-fair seed program
gen 0 (seed): #1 llm_7b1b02397f6f score +0.0000 (p5_ue_tput_mbps +0.00%, mean_ue_tput_mbps +0.00%)
gen 1 (mutation): #2 llm_333d77a47b02 score -0.0786 (p5_ue_tput_mbps -14.57%, mean_ue_tput_mbps +6.71%)
gen 1 (mutation): #3 llm_45b5f9d74948 score +0.1115 (p5_ue_tput_mbps +19.65%, mean_ue_tput_mbps -8.50%)
gen 2 (crossover): #4 llm_8c916aade1f1 score +0.0000 (p5_ue_tput_mbps +0.00%, mean_ue_tput_mbps +0.00%)
gen 2 (mutation): #5 llm_01ab702d855b score +0.0295 (p5_ue_tput_mbps +6.93%, mean_ue_tput_mbps -3.98%)
gen 3 (mutation): #6 llm_c101e3c78c25 score +0.1156 (p5_ue_tput_mbps +20.62%, mean_ue_tput_mbps -9.06%)
gen 3 (mutation): #7 llm_1a8901d341c7 score +0.0495 (p5_ue_tput_mbps +9.37%, mean_ue_tput_mbps -4.42%)
run folder: runs\llm_evolve
stopped: done
programs: ok 7
LLM usage (this run): 6 calls, 4439 tokens, 80 s
best: #6 llm_c101e3c78c25 score +0.1156
exported: my_metric\my_metric.py
```

How to read it:

* **The seed scores 0.** PF written as a `metric(v)` program gives exactly the PF runs. This is a check of
  the evaluator.
* **Each line is one LLM call.** The reply's code block is checked, tested and run. Programs #2 to #4 are
  the canned proposals of the mock: a generalized PF with the exponent β of the average throughput below 1
  (more rate-greedy) and above 1 (fairer), and a delay-aware PF. The other programs are mutations of the
  best parents.
* **#4 scores exactly 0.** That candidate boosts UEs by their head-of-line delay. In a full-buffer
  scenario that delay stays near zero, so the program behaves exactly like PF. The duplicate check
  compares code, not behaviour, so it cannot catch this case.
* **The objective is a trade-off.** The best programs raise the 5th percentile by ~20 % and lose ~9 % of
  the mean. The score weighs both KPIs equally, so they win. Change `--objective` (for example
  `p5_ue_tput_mbps=1,mean_ue_tput_mbps=3`) and the ranking changes.

`vektor llm show` lists the database, best first. `--source ID` prints one program:

```bash
vektor llm show runs/llm_evolve
vektor llm show runs/llm_evolve --source 6
```

```text
| id | gen | op        | name             | score    | parents | llm          |
| 6  | 3   | mutation  | llm_c101e3c78c25 | 0.1156   | 3,5     | mock:offline |
| 3  | 1   | mutation  | llm_45b5f9d74948 | 0.1115   | 1       | mock:offline |
...
| 2  | 1   | mutation  | llm_333d77a47b02 | -0.07862 | 1       | mock:offline |

def metric(v):
    """PF with a fairness push: stronger penalty on the average throughput (beta=1.5)."""
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 0.9057) ** 1.557
```

Program #6 descends from #3 (β = 1.5) and #5. The mock mutates only the numbers in the code, so the
docstring still says β = 1.5, but the evolved exponent is 1.557. A real model also changes the structure of
the program.

**Resume and extend.** Every candidate is stored in `runs/llm_evolve/programs.sqlite`, with its source,
parents, operator, score, metrics and model. Run the same command again and the run resumes. A larger
`--generations` continues a finished run. A run with another scenario, other seeds or another objective is
refused.

**The exported component.** `--export my_metric` writes `my_metric/` in the layout of `vektor new`: the
module, its contract tests and `example.yaml`. The search score is in-sample, because it uses the same
seeds as the search. Confirm the program on other seeds before you trust it:

```bash
pytest my_metric
cd my_metric
vektor compare --scenario example.yaml --schedulers proportional_fair,my_metric --seeds 10
```

## 2. What the LLM writes, and what it may not do

The program is a function of a read-only `MetricView` (`vektorran.llm.program`):

```python
import numpy as np

def metric(v):
    # v.rate_rb_bps [U,B], v.avg_tput_bps [U], v.buffer_bits [U], v.hol_delay_s [U], v.cqi_wb [U], ...
    return v.rate_rb_bps / (v.avg_tput_bps[:, None] + 1.0)      # proportional fair
```

The framework still handles HARQ retransmissions, eligibility, buffer-aware trimming and link adaptation.
The program only ranks UEs on each RB. A candidate with `import os`, `open(...)`, `getattr` or dunder
attributes is rejected before anything is written. A candidate that loops forever is killed at the sandbox
timeout (`--timeout`). `vektor llm show` lists both kinds as `rejected` and `failed`, with the reason.

## 3. Design a reward term

```bash
vektor llm design-reward "maximize the 5th-percentile user throughput without losing mean throughput" \
    --steps 600 --episode-slots 50 --iterations 2 --samples 2
```

Each candidate is a `CellRewardTerm` (`rl/extend.py`). It is the **only** training reward of a short
training of the scaffold's agent: by default `custom`, the pure-PyTorch DDPG of `vektor new
drl-scheduler`. The scenario is `drl_fullbuffer`, cell 0. Training and evaluation run inside the sandbox.
The fitness comes from you, not from the reward: the paired relative gain over PF of `tput_p5_mbps` +
`tput_mean_mbps` (`--kpis`), on the evaluation seeds 1000 and 1001:

```text
iter 1: #1 llm_r_bbdf6390378b fitness -0.2063
iter 1: #2 llm_r_220d2c062828 fitness -0.3697
iter 2: #3 llm_r_c94db36dec95 fitness -0.2063
iter 2: #4 llm_r_40342bc1b32b fitness -0.2063
run folder: runs\llm_reward
stopped: done
programs: ok 4
LLM usage (this run): 4 calls, 3486 tokens, 157 s
best: #1 llm_r_bbdf6390378b score -0.2063
```

`vektor llm show runs/llm_reward --source 3` prints a candidate and the *reward reflection* that the next
iteration's prompt receives:

```text
class Reward(CellRewardTerm):
    """Cell throughput as a fraction of the slot capacity."""

    def value(self, s):
        return float(np.sum(s.served_bits) / max(s.capacity_bits, 1.316))

Reward reflection:
fitness -0.2063 (weighted mean relative gain over proportional fair on the eval seeds)
  tput_p5_mbps: agent 1.466 vs PF 1.926 (-22.87%, 95% CI [-35.81%, -9.93%])
  tput_mean_mbps: agent 7.511 vs PF 7.135 (+2.24%, 95% CI [-18.52%, +23.00%])
training: 600 steps, 12 episodes; reward per step mean 0.3139, std 0.2066, min 0, max 0.7426, non-finite 0
  reward per step by quarter of training: 0.3651, 0.3248, 0.2086, 0.3573
  correlation of the episode reward with: tput_mean_mbps +0.82, tput_p5_mbps +0.72, cell_tput_mbps +1.00, ...
```

Read this as a researcher would:

* **All candidates lose to PF here.** 600 steps is far too short. The agent leaves its PF-residual start
  and has not learned yet. Use these settings to check the pipeline only. For a real search use the
  defaults (2000 steps) or more, and confirm every winner with a full training (tutorial 10).
* **The reflection says why.** A throughput reward correlates with the cell throughput (+1.00) and pushes
  the mean up (+2 %), but it costs 23 % at the 5th percentile. The next prompt receives exactly this text.
  A real model can then add a fairness or log-utility term.
* **#3 and #4 are mutations of #1 that change nothing.** In `max(s.capacity_bits, 1.316)`, the constant
  never wins, so the training is identical. The mock only perturbs constants. A real model proposes new
  terms.

The best reward is a plugin file (`runs/llm_reward/programs/llm_r_<hash>.py`). To use it in your own
project, copy its `Reward` class into the `reward.py` of a `vektor new drl-scheduler` project.

## 4. Use a real model

The same commands take `--provider`:

```bash
# Claude via the official SDK (extra [llm]); credentials from the environment only
pip install "vektorran[llm]"
ant auth login        # or set ANTHROPIC_API_KEY
vektor llm evolve-scheduler --provider anthropic --max-calls 20 --max-wall-s 3600 -o runs/evolve_claude

# a local model with an OpenAI-compatible server (Ollama, vLLM): no key, no data leaves the machine
vektor llm evolve-scheduler --provider openai --base-url http://localhost:11434/v1 --model qwen2.5-coder \
    -o runs/evolve_local

# OpenAI or another hosted endpoint: the key is read from OPENAI_API_KEY (or --api-key-env NAME)
vektor llm design-reward "keep VoIP delay low" --provider openai --model gpt-5 --max-tokens 200000
```

* The default Anthropic model is `claude-opus-5-6` (`--model` changes it), with adaptive thinking and
  `--effort high`. Claude Opus 5.6 requires 30-day data retention. Under zero data retention, use
  `--model claude-opus-5-5`.
* **Budgets.** Set them for every real run. `--max-calls` limits the LLM calls, `--max-tokens` the input +
  output tokens, and `--max-wall-s` the wall time (LLM calls and evaluations). When a limit is reached the
  run stops cleanly and keeps every program. Rerun to continue. `vektor llm show` prints the cumulative
  usage.
* **Keys** come only from environment variables. They are never written to the database, the logs or the
  sandboxed children. Only `provider:model` is recorded with each program.
* **Prompt injection.** The prompt marks earlier programs and reflections as data (`<data>` tags). The
  sandbox is still the boundary: treat a `--env-doc` file or an objective from someone else like any
  untrusted input.

## See also

* [Spec](../specs/llm_design.md): the providers, the program API, scoring, the database, tests and safety.
* [Tutorial 10](10-drl-from-scratch.md): the full DRL project in which a designed reward is trained for
  real.
* [Tutorial 3](03-new-scheduler.md): write a scheduler by hand. `vektor compare` works the same way for
  exported metrics.
