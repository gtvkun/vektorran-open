# DRL scheduler benchmark

> Two versions: **v1** (sections 1–3, discussion, cost, files: unchanged, reproduced by
> `run_all.py`) and **[v2](#benchmark-v2)**: a reference protocol (recalibrated reward,
> smaller action scale) with baseline results only. **Bring your own agent**: build it with
> [Build your DRL scheduler from scratch](tutorials/10-drl-from-scratch.md) and evaluate it
> with `vektor rl evaluate <model> --bench <name>`.

This page is the reference result for deep-reinforcement-learning (DRL) schedulers in
VektorRAN: four benchmark scenarios with a fixed evaluation protocol, four agents (DDPG, TD3,
SAC, PPO) and the six classic rules, compared on the same held-out seeds with paired 95 %
confidence intervals. Everything is reproduced by one script:

```bash
pip install "vektorran[rl]" matplotlib
python benchmarks/drl/run_all.py            # train + evaluate + report (CPU only, see "Cost")
python benchmarks/drl/run_all.py --quick    # smoke run used by the tests (minutes)
python benchmarks/drl/run_all.py --phase report   # rebuild tables and figures from results/
```

Short version of the result: **with the budget used here (25 000 training slots per run), no
DRL agent beats proportional fair (PF) on any of the four benchmarks.** The best checkpoints
are at most as good as PF, and later checkpoints are usually worse. The
[discussion](#discussion) explains why, and what to change.

## 1. Benchmark scenarios

The scenarios are in the catalog folder `catalog/bench/`. Run them by bare name, for example
`vektor run bench_fullbuffer_7` or `VektorRanEnv("bench_qos_mixed")`. Each one has an `rl:`
section with the environment defaults and an `rl.benchmark` block with the protocol, which
`vektorran.rl.bench.load_benchmark(name)` reads:

| | `bench_fullbuffer_7` | `bench_qos_mixed` | `bench_mobility` | `bench_multicell` |
|---|---|---|---|---|
| network | 7 sites × 3 sectors (21 cells, wrap-around), UMa, 3.5 GHz, 10 MHz / 24 PRB, TDL fading (2 strongest cells per UE), CQI every 10 slots with 4 slots of delay, OLLA, HARQ | same | same | same |
| UEs per sector | 6 | 8 | 6 | 6 |
| traffic | full buffer | 25 % VoIP, 50 % video (≈ 2 Mbit/s, GBR 1.5 Mbit/s, PDB 150 ms), 25 % FTP3 (100 kB, 5 files/s) | full buffer | full buffer |
| mobility | static (3 km/h virtual) | static | 30 / 60 / 120 km/h straight lines, A3 handover | static |
| agent | cell 0 (others PF) | cell 0 | cell 0 | cells 0, 1, 2 (PettingZoo, shared policy, mixed reward ρ = 0.5) |
| action | `scores`, `pf_mult`, κ = 2: metric PF·exp(2·a_u), a = 0 is PF bit for bit | same | same | same, per cell |
| observation | `ue_features` (14 columns) + relative features, flattened | all 23 columns, flattened | as full buffer | as full buffer, per cell |
| reward per slot | throughput + 0.6 · Jain(R̄) | throughput + delay_norm + 0.5 · gbr_deficit + drops | as full buffer | as full buffer (mixed scope) |
| episode | 100 warm-up + 300 slots | 200 warm-up + 300 slots | 100 + 300 | 100 + 300 |

Common protocol (version 1): training seeds 0–899 (in a run-specific random order),
validation seeds 900–904 (the first 3 are used for checkpoint selection and learning
curves), **evaluation seeds 1000–1019**. These sets are disjoint. The baselines are
`round_robin`, `proportional_fair`, `max_ci`, `mlwdf`, `exp_rule` and `log_rule`. The
primary metric is the episode return. `config_hash` (in `BenchSpec`) identifies the resolved
scenario.

Why this reward for full buffer? A reward of throughput alone is maximized by Max C/I, so a
DRL agent has nothing to learn. A potential-based PF utility makes the greedy optimum equal to
PF, so DRL can at best rediscover it. *Throughput + 0.6 · Jain* is a trade-off that no
classic rule targets by construction. The weight 0.6 gave PF and Max C/I equal returns on a
preliminary version of the scenario; in the final one PF is ahead (see the
[discussion](#discussion)). Use `info["reward_vec"]` and `ScalarizeReward` to study other
weights.

### Episode metrics

`VektorRanEnv.episode_metrics()` (UEs of the agent cells, after the warm-up):

* `return`;
* `cell_tput_mbps`, `tput_mean_mbps`, `tput_p5_mbps` (5th percentile of the UE throughputs);
* `jain`;
* `pf_utility` (mean log of the UE throughputs in Mbit/s);
* `bler`;
* `delay_p95_ms`, `delay_mean_ms` (delivered packets), `plr` (dropped / arrived packets) and
  `pdb_violation_ratio`, for packet traffic. These four are NaN for full buffer.

## 2. Agents and training

| agent | action | hyperparameters (`benchmarks/drl/common.py`) |
|---|---|---|
| DDPG | `scores` | MLP 256-256, batch 256, buffer 200k, γ = 0.9, τ = 0.005, Gaussian noise σ = 0.2, 2 gradient steps per slot |
| TD3 | `scores` | as DDPG + policy delay 2, target noise 0.2 |
| SAC | `scores` | MLP 256-256, batch 256, γ = 0.9, automatic entropy, 2 gradient steps per slot |
| PPO | `rule_choice` over the six rules (one rule per slot) | MLP 128-128, n_steps 1024, batch 256, 10 epochs, γ = 0.9, λ = 0.95, entropy 0.01 |

* **Normalization.** `VecNormalize` normalizes the observations and rewards (running
  statistics). The observation statistics are frozen with each checkpoint
  (`<algo>_best_obs_norm.npz`), and `vektorran.rl.sb3.load_policy` applies them at
  evaluation.
* **PF-residual initialization.** The last actor layer starts at zero, so the untrained
  deterministic policy outputs a = 0, which is exactly PF. Every learning curve therefore
  starts at the PF value. PPO starts with a preference for the PF rule.
* **Learning-rate search.** On `bench_fullbuffer_7`, each algorithm is trained with learning
  rates 3·10⁻⁴ and 10⁻³. The configuration with the best validation return is evaluated
  (`results/selected.json`). The other benchmarks use the defaults: 10⁻³ for DDPG and TD3,
  3·10⁻⁴ for SAC and PPO.
* **Checkpoint selection.** A checkpoint is selected by its validation return, measured every
  5000 steps. If no checkpoint beats the initial PF policy on the validation seeds, the
  "best" checkpoint *is* PF. That is an honest outcome of model selection, and the tables
  report it as such.
* **Multi-cell training.** `vektorran.rl.marl.ParallelVecEnv` turns the PettingZoo
  environment into a vectorized environment with one sub-environment per agent cell
  (parameter sharing). Evaluation runs the shared policy row by row on the centralized
  environment (`vektorran.rl.bench.shared_policy`).

Budget: 25 000 slots per single-cell run, 15 000 for multi-cell (45 000 agent transitions),
one CPU thread per process, all runs in parallel.

## 3. Results

Evaluation: 20 held-out seeds (1000–1019). All policies are evaluated on the same seeds, so
they see the same channels and traffic arrivals. Each cell of the tables is the mean over the
seeds. The last column is the paired difference of the return to PF, with a 95 % bootstrap
interval (10⁴ resamples); it is **bold** when the interval excludes 0. Each trained run
appears twice:

* `DDPG`, `TD3`, ... is the checkpoint selected on the validation seeds;
* `... (final)` is the last checkpoint.

Full tables with intervals for every metric: `benchmarks/drl/reference/*.md` and `*.csv`.
Run selection: `reference/selected.json`. Of the two learning rates, 3·10⁻⁴ was selected for
all four algorithms; for DDPG, TD3 and SAC this is because both rates tied at the PF value
(see below).

### bench_fullbuffer_7

| policy | return | cell tput [Mbit/s] | p5 UE tput [Mbit/s] | Jain | Δ return vs PF [95 % CI] |
|---|---|---|---|---|---|
| DDPG | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| DDPG (final) | 213.3 | 14.7 | 0.738 | 0.639 | **-19.9 [-26.4, -14.0]** |
| TD3 | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| TD3 (final) | 213.6 | 15.3 | 0.720 | 0.615 | **-19.6 [-26.6, -13.6]** |
| SAC | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| SAC (final) | 213.0 | 13.8 | 0.901 | 0.672 | **-20.2 [-25.1, -15.9]** |
| PPO-rule | 225.7 | 15.5 | 1.069 | 0.711 | **-7.521 [-11.8, -3.744]** |
| PPO-rule (final) | 227.0 | 17.5 | 0.980 | 0.638 | **-6.231 [-10.5, -2.650]** |
| RR | 202.0 | 12.0 | 0.776 | 0.688 | **-31.2 [-34.6, -27.7]** |
| PF | 233.2 | 15.9 | 1.095 | 0.725 | reference |
| Max C/I | 217.9 | 25.6 | 0.081 | 0.321 | **-15.3 [-26.0, -4.042]** |
| M-LWDF | 233.2 | 15.9 | 1.095 | 0.725 | +0.000 [+0.000, +0.000] |
| EXP rule | 204.0 | 13.2 | 0.900 | 0.686 | **-29.2 [-39.8, -20.3]** |
| LOG rule | 204.0 | 13.2 | 0.900 | 0.686 | **-29.2 [-39.8, -20.3]** |

### bench_qos_mixed

| policy | return | cell tput [Mbit/s] | delay p95 [ms] | PDB viol. | Δ return vs PF [95 % CI] |
|---|---|---|---|---|---|
| DDPG | 113.2 | 12.2 | 83.8 | 0.040 | +0.000 [+0.000, +0.000] |
| DDPG (final) | 99.3 | 11.7 | 76.8 | 0.046 | **-13.9 [-19.8, -8.441]** |
| TD3 | 113.2 | 12.2 | 83.8 | 0.040 | +0.000 [+0.000, +0.000] |
| TD3 (final) | 97.1 | 11.1 | 82.1 | 0.047 | **-16.1 [-25.3, -8.399]** |
| SAC | 112.3 | 12.2 | 86.9 | 0.041 | **-0.894 [-1.806, -0.077]** |
| SAC (final) | 94.6 | 11.1 | 86.9 | 0.047 | **-18.6 [-26.5, -11.2]** |
| PPO-rule | 113.1 | 12.3 | 78.1 | 0.040 | -0.032 [-0.390, +0.455] |
| PPO-rule (final) | 113.3 | 12.5 | 77.6 | 0.041 | +0.168 [-1.909, +2.321] |
| RR | 95.0 | 10.3 | 84.0 | 0.048 | **-18.2 [-24.4, -12.5]** |
| PF | 113.2 | 12.2 | 83.8 | 0.040 | reference |
| Max C/I | 98.3 | 13.5 | 59.8 | 0.068 | **-14.8 [-23.9, -6.864]** |
| M-LWDF | 112.0 | 11.1 | 76.4 | 0.027 | -1.163 [-3.936, +1.594] |
| EXP rule | 74.3 | 9.9 | 85.8 | 0.030 | **-38.8 [-51.3, -26.9]** |
| LOG rule | 80.9 | 10.5 | 85.8 | 0.033 | **-32.3 [-42.6, -22.4]** |

The EXP rule and LOG rule rows were re-run with the corrected constants a_u = a_coeff/τ_u and
EXP `a_coeff` = 6 (`docs/standards_check.md` items 63–64; the first v1 run used
a_coeff/(0.99 τ_u) and `a_coeff` = 5: EXP −36.3, LOG −32.4). The conclusion does not change.
In the three full-buffer benchmarks the rows did not change (without delays both rules reduce to
the same rate-over-average metric).

### bench_mobility

| policy | return | cell tput [Mbit/s] | p5 UE tput [Mbit/s] | Jain | Δ return vs PF [95 % CI] |
|---|---|---|---|---|---|
| SAC | 180.0 | 10.8 | 0.504 | 0.575 | +0.000 [+0.000, +0.000] |
| SAC (final) | 170.3 | 9.694 | 0.411 | 0.557 | **-9.650 [-14.4, -5.078]** |
| RR | 172.8 | 8.922 | 0.490 | 0.612 | **-7.142 [-10.3, -4.063]** |
| PF | 180.0 | 10.8 | 0.504 | 0.575 | reference |
| Max C/I | 181.4 | 19.7 | 0.084 | 0.280 | +1.386 [-10.2, +13.4] |
| M-LWDF | 180.0 | 10.8 | 0.504 | 0.575 | +0.000 [+0.000, +0.000] |
| EXP rule | 176.7 | 10.3 | 0.486 | 0.561 | -3.267 [-9.039, +1.933] |
| LOG rule | 176.7 | 10.3 | 0.486 | 0.561 | -3.267 [-9.039, +1.933] |

### bench_multicell

| policy | return | cell tput [Mbit/s] | p5 UE tput [Mbit/s] | Jain | Δ return vs PF [95 % CI] |
|---|---|---|---|---|---|
| SAC | 237.2 | 16.5 | 0.591 | 0.667 | -0.083 [-0.470, +0.278] |
| SAC (final) | 236.2 | 16.3 | 0.574 | 0.667 | **-1.066 [-1.626, -0.535]** |
| RR | 207.0 | 12.6 | 0.387 | 0.624 | **-30.3 [-32.5, -28.0]** |
| PF | 237.3 | 16.4 | 0.594 | 0.671 | reference |
| Max C/I | 225.4 | 26.4 | 0.001 | 0.273 | **-11.9 [-19.0, -4.805]** |
| M-LWDF | 237.3 | 16.4 | 0.594 | 0.671 | +0.000 [+0.000, +0.000] |
| EXP rule | 208.3 | 13.7 | 0.381 | 0.605 | **-29.0 [-34.5, -24.1]** |
| LOG rule | 208.3 | 13.7 | 0.381 | 0.605 | **-29.0 [-34.5, -24.1]** |

![Paired difference to PF](assets/benchmark_drl/fig_primary.png)

![Learning curves](assets/benchmark_drl/fig_learning_curves.png)

![Throughput / cell-edge trade-off](assets/benchmark_drl/fig_tradeoff.png)

![QoS metrics](assets/benchmark_drl/fig_qos.png)

## Discussion

**What the numbers say.**

* PF is the best or tied-best policy on all four benchmarks. No DRL agent beats it with a
  confidence interval that excludes 0.
* For DDPG, TD3 and SAC, no checkpoint beat the initial policy on the validation seeds. That
  initial policy is a = 0, which is PF. So the selected checkpoint is PF itself: the rows are
  identical to PF, with a difference of exactly 0. (SAC on `bench_qos_mixed` picked a
  checkpoint slightly above PF on validation; it is −0.9 on the evaluation seeds.)
* The last checkpoints are significantly worse than PF: −20 on the full-buffer return (about
  −9 %), −14 to −19 on QoS, −10 with mobility, and −1 with three cells.
* In the learning curves, all actor-critic agents first move *away* from PF (5000–10 000
  steps) and then climb back towards it. They do not cross it within 25 000 slots.
* PPO with `rule_choice` mostly keeps PF. It is the closest DRL agent: on QoS its final
  checkpoint is +0.2 [−1.9, +2.3] with a delay p95 6 ms lower, both not significant.
* On full buffer, switching rules every slot costs 6–8 points. The rule's internal state (the
  RR pointer, delay terms) does not mix well with frequent switching.

**Why.** Three reasons, in order of importance:

1. *Little headroom.* The Jain weight 0.6 was calibrated on a preliminary version of the
   scenario (8 UEs per cell, fast fading for 8 cells), where PF and Max C/I had the same
   return. In the final version, PF beats Max C/I by 15 points, which places PF close to the
   optimum of the trade-off.
   PF is also the myopic optimum of a log-utility objective, and both the throughput term
   (immediate) and the Jain term (a smooth function of the PF averages) reward what PF
   already does. With QoS traffic, PF is already as good as M-LWDF on this return. M-LWDF
   only reduces delay at the cost of throughput.
2. *Hard credit assignment for the per-UE `scores` action.* The action has 12–16 dimensions,
   the reward is one scalar per cell per slot, and the per-slot noise is high (fading, HARQ,
   CQI that is 4–14 slots old). The critic needs far more than 25 000 samples to estimate how
   one UE's score changes the return. Until it does, the actor follows a biased gradient
   away from the a = 0 (PF) point it started from, which is the initial dip of the curves.
3. *Budget.* 25 000 slots is 83 episodes of 300 slots. On this CPU (and with the machine
   shared), a 25 000-step run takes 45–80 min. Published DRL schedulers typically use 10⁵–10⁶
   steps, several training seeds and GPU training.

**What would change the picture** (open, not done here):

* Re-calibrate the trade-off weight on the final scenario (or sweep it), so that the
  optimum is clearly away from PF.
* Use a **smaller action scale** (κ = 0.5) or a trust region around PF, so that exploration
  cannot destroy the PF baseline.
* Use a **permutation-equivariant actor** (shared per-UE network on the per-UE features
  instead of an MLP over the flattened vector). This reduces the 12-dimensional credit
  assignment problem to one UE at a time.
* Use objectives where PF is clearly not optimal: deadlines with heterogeneous PDBs
  (`delay_violation` + Lagrangian constraints), multi-cell interference coordination
  (`neighbor_obs`), or long-term fairness constraints.
* Train for 10⁵–10⁶ steps with several training seeds, and report the spread across them.

**Honest reading for a paper.** This benchmark shows that the environment, the protocol and
the evaluation work end to end: the a = 0 policy reproduces PF exactly, the CIs are paired,
and model selection uses held-out seeds. It also shows that, at this budget, the standard
DDPG/TD3/SAC/PPO recipes do *not* outperform PF. Any DRL scheduler evaluated on these
scenarios should beat the PF row with a paired CI before claiming a gain.

Other facts visible in the tables:

* With full buffer, M-LWDF is exactly PF (there are no delays), and the EXP and LOG rules
  coincide.
* With mobility and aged CSI, Max C/I ties PF on the return (+1.4 [−10, +13]). Its throughput
  gain compensates its unfairness.
* In the multi-cell benchmark, SAC stays within ±1 of PF.

## Cost

On a 4-core / 8-thread laptop CPU with up to 14 processes in parallel (shared with other
jobs), one environment step of `bench_fullbuffer_7` takes 25–40 ms, a 25 000-step run takes
45–80 min, and evaluating one policy on the 20 seeds takes 3–8 min. A full `run_all.py` takes
about 3–4 h. Each process needs about 1 GB of RAM: with `--jobs 14` on a 16 GB machine,
Windows may fail with *"paging file is too small"*. Use `--jobs 6–8` there. The scripts can be
resumed: finished runs and evaluations are skipped (`--force` re-runs them).

## Files

* `src/vektorran/catalog/bench/*.yaml`: the scenarios.
* `vektorran.rl.bench`: `load_benchmark`, `BenchSpec.make_env` / `.evaluate`, `shared_policy`.
* `vektorran.rl.marl.ParallelVecEnv`: parameter-shared multi-agent training with SB3.
* `vektorran.rl.sb3`: `load_policy`, `NormalizedPolicy`.
* `benchmarks/drl/`:
    * `train.py`: one run;
    * `evaluate.py`: one policy on the evaluation seeds;
    * `run_all.py`: everything;
    * `report.py`: tables and figures;
    * `reference/`: the tables of this page (CSV / Markdown) and `selected.json`.
* `results/` (git-ignored): models, logs (`progress.csv`, TensorBoard `tb/`), learning curves
  (`val_curve.csv`) and per-seed evaluations.

## Benchmark v2

v2 is a **reference protocol with baseline results: bring your own agent.** VektorRAN does not
ship trained agents for it. You develop your scheduler with the toolkit (`vektor new
drl-scheduler`, see [Build your DRL scheduler from scratch](tutorials/10-drl-from-scratch.md)),
and you compare it with the baselines below on the same evaluation seeds:

```bash
vektor rl evaluate runs/ddpg_s0/best_model.zip --bench bench_fullbuffer_7_v2 --env-config env.yaml
```

The command writes `report.md`, `paired.csv` (difference to every baseline, 95 % paired
bootstrap CI), `summary.csv`, `per_seed.csv` and `paired.png`. The baselines are computed once
per benchmark configuration and cached. Your training reward may differ from the benchmark
reward; the evaluation always uses the benchmark reward. Report the paired difference to PF
with its CI and the number of training seeds.

v1 found no headroom for DRL above PF and listed what to change. v2 applies the changes to the
protocol. The v1 files, results and text above are unchanged and are still reproduced by
`run_all.py`.

```bash
python benchmarks/drl/sweep_weights.py --bench bench_fullbuffer_7_v2   # calibration of the weight
python benchmarks/drl/run_v2.py --phase baselines --jobs 3             # baselines (resumable)
python benchmarks/drl/run_v2.py --phase report                         # tables + figures
python benchmarks/drl/run_v2.py --phase demo                           # short training demo
```

The `demo` phase trains TD3 (per-UE shared actor) for 3000 steps and evaluates it on 5 seeds.
It shows the tooling end to end and is a smoke test. It is **not** a benchmark result.

### What changed from v1

| | v1 | v2 |
|---|---|---|
| scenarios | `bench_*` | `bench_*_v2` (same network, UEs, traffic, seeds) |
| CSI delay | 4 slots (2 ms), pinned | catalog default 4·2^μ slots = 4 ms (TS 38.214 §5.2.2.5) |
| handover (mobility) | 30 ms preparation / 30 ms interruption, pinned | component default 40 / 40 ms |
| full-buffer reward | throughput + 0.6·Jain (+ 1·pf_utility inherited, see below) | throughput + **1.0**·Jain, exactly |
| QoS reward | throughput + delay_norm + 0.5·gbr_deficit + drops (+ 0.6·Jain + 1·pf_utility inherited) | throughput + delay_norm + 0.5·gbr_deficit + drops, exactly |
| action | `scores`, κ = 2 | `scores`, **κ = 0.5** (metric PF·e^{0.5·a}, a ∈ [−1, 1]) |
| extra baselines | – | generalized PF r/R̄^β with β = 2 and β = 5 |
| agents | DDPG, TD3, SAC, PPO-rule, trained and reported | none: bring your own |

**Correction to v1.** The v1 scenarios extend `drl_small`, and the scenario loader merges the
`rl.reward` mappings. So the v1 rewards also contain the `drl_small` term `pf_utility: 1.0`,
and the v1 QoS reward also contains `jain: 0.6`. The v1 tables used these rewards for every
policy, so the comparisons stay paired and valid. The reward descriptions in section 1 are
incomplete, though. The v2 scenarios set the unwanted terms to 0 explicitly, and a test checks
the effective weights.

### Calibration of the fairness weight

`sweep_weights.py` runs round robin and the generalized PF family M = r / R̄^β (β = 0 is
Max C/I, β = 1 is PF) on 10 calibration seeds (800–809). These seeds are inside the training
range and disjoint from the validation and evaluation seeds. The script records Σ throughput
and Σ Jain per episode, so the return of every rule can be computed for any weight w without
re-running.

![Calibration sweep](assets/benchmark_drl/fig_v2_sweep.png)

The trade-off is almost linear in β:

* with w ≤ 0.3, Max C/I is the best rule;
* with w ≈ 0.6 (the v1 weight), all rules from β = 0 to 1.5 are within ±6 points, and none is
  significantly better than PF;
* with w ≥ 1, the best fixed rule is a fairer one than PF.

v2 uses **w = 1.0**. PF is then clearly not optimal: β = 3–5 score about 14 points above it on
the calibration seeds, and the paired CI excludes 0. PF still beats Max C/I by 43 and round
robin by 37. The return of the family is flat for β ≥ 2, so the weight does not point at one
obvious rule. A larger weight (1.5) gives more headroom (+47), but its optimum is "as fair as
possible". That optimum is close to round robin with a channel tie-break, which is a less
interesting target. The same weight is used, without separate calibration, for
`bench_mobility_v2` and `bench_multicell_v2`.

### Baseline results

20 evaluation seeds per benchmark. The tables give the mean of each metric, and the paired
difference of the episode return to PF with its 95 % bootstrap CI (**bold** when the CI
excludes 0). Tables: `benchmarks/drl/reference/v2/`.

![v2 baselines: paired difference to PF](assets/benchmark_drl/fig_v2_primary.png)

**bench_fullbuffer_7_v2** (return = Σ throughput + 1.0·Σ Jain)

| policy | Δ return vs PF [95 % CI] | return | cell tput [Mbit/s] | UE p5 [Mbit/s] | Jain |
|---|---|---|---|---|---|
| PF | reference | 309.3 | 15.6 | 1.035 | 0.711 |
| RR | **−32.2 [−37.1, −27.0]** | 277.2 | 11.6 | 0.721 | 0.678 |
| Max C/I | **−49.8 [−63.3, −34.8]** | 259.6 | 25.1 | 0.069 | 0.309 |
| M-LWDF | 0 (= PF) | 309.3 | 15.6 | 1.035 | 0.711 |
| EXP / LOG rule | **−32.6 [−45.8, −21.0]** | 276.8 | 13.1 | 0.824 | 0.669 |
| GPF β = 2 | **+15.4 [+8.5, +22.5]** | 324.7 | 11.4 | 1.265 | 0.887 |
| GPF β = 5 | **+19.3 [+8.8, +30.2]** | 328.6 | 8.56 | 1.306 | 0.965 |

**bench_qos_mixed_v2** (return = throughput + delay_norm + 0.5·gbr_deficit + drops)

| policy | Δ return vs PF [95 % CI] | return | cell tput [Mbit/s] | UE p5 [Mbit/s] | delay p95 [ms] | loss ratio |
|---|---|---|---|---|---|---|
| PF | reference | 16.6 | 12.0 | 0.050 | 85.6 | 0.038 |
| RR | **−17.2 [−22.7, −11.9]** | −0.5 | 10.0 | 0.046 | 80.2 | 0.048 |
| Max C/I | −1.0 [−7.2, +5.3] | 15.7 | 13.2 | 0.019 | 58.7 | 0.068 |
| M-LWDF | **−4.4 [−7.2, −1.7]** | 12.2 | 10.9 | 0.056 | 79.7 | 0.026 |
| EXP rule | **−28.4 [−39.0, −18.3]** | −11.8 | 9.57 | 0.033 | 87.6 | 0.025 |
| LOG rule | **−23.3 [−31.7, −15.3]** | −6.6 | 10.1 | 0.053 | 86.8 | 0.034 |

**bench_mobility_v2** (return = Σ throughput + 1.0·Σ Jain)

| policy | Δ return vs PF [95 % CI] | return | cell tput [Mbit/s] | UE p5 [Mbit/s] | Jain |
|---|---|---|---|---|---|
| PF | reference | 253.1 | 10.6 | 0.503 | 0.575 |
| RR | **−5.4 [−9.2, −1.9]** | 247.6 | 8.90 | 0.470 | 0.599 |
| Max C/I | **−26.6 [−43.1, −9.7]** | 226.5 | 19.7 | 0.080 | 0.273 |
| M-LWDF | 0 (= PF) | 253.1 | 10.6 | 0.503 | 0.575 |
| EXP / LOG rule | −4.4 [−11.3, +2.5] | 248.7 | 10.0 | 0.478 | 0.570 |
| GPF β = 2 | **+27.2 [+18.0, +36.3]** | 280.3 | 6.69 | 0.701 | 0.801 |
| GPF β = 5 | **+46.3 [+32.0, +60.1]** | 299.4 | 4.66 | 0.787 | 0.955 |

**bench_multicell_v2** (3 agent cells, return = Σ throughput + 1.0·Σ Jain, averaged over cells)

| policy | Δ return vs PF [95 % CI] | return | cell tput [Mbit/s] | UE p5 [Mbit/s] | Jain |
|---|---|---|---|---|---|
| PF | reference | 314.7 | 16.0 | 0.570 | 0.664 |
| RR | **−31.2 [−34.3, −28.0]** | 283.5 | 12.1 | 0.373 | 0.616 |
| Max C/I | **−45.6 [−55.2, −36.6]** | 269.1 | 25.8 | 0.001 | 0.263 |
| M-LWDF | 0 (= PF) | 314.7 | 16.0 | 0.570 | 0.664 |
| EXP / LOG rule | **−31.1 [−38.5, −24.4]** | 283.7 | 13.6 | 0.325 | 0.609 |
| GPF β = 2 | **+12.7 [+8.7, +16.5]** | 327.5 | 11.8 | 0.784 | 0.780 |
| GPF β = 5 | **+16.6 [+10.2, +22.3]** | 331.3 | 8.86 | 0.814 | 0.826 |

![v2 baselines: throughput / cell-edge trade-off](assets/benchmark_drl/fig_v2_tradeoff.png)

What this means for your agent:

* **There is headroom above PF.** A fixed, fairer PF rule (GPF β = 2–5) beats PF significantly
  on the three throughput/Jain benchmarks. An agent that does not beat **GPF β = 5** has not
  learned more than a better fixed exponent. That is the bar to clear.
* **QoS is different.** No baseline beats PF there. Max C/I ties it: its lower delay
  compensates its unfairness.
* With `scores` / `pf_mult` (κ = 0.5) the action a = 0 is PF exactly, so an agent whose actor
  starts at zero starts at the reference (`vektorran.rl.sb3.pf_residual_init`).
* The action range limits how far an agent can move from PF. GPF β = 5 corresponds to
  a_u = −4·ln R̄_u / κ (up to a constant), that is per-UE offsets of 8·Δln R̄ with κ = 0.5.
  These leave a ∈ [−1, 1] as soon as two UEs' average throughputs differ by more than about
  30 %. An agent therefore has to reach the GPF behaviour through the state (for example by
  acting on the UEs that matter in each slot), not by copying the rule.

### Files (v2)

* `src/vektorran/catalog/bench/*_v2.yaml`: the protocol (scenario, reward, seeds, metrics,
  baselines).
* `vektorran.rl.harness`: `evaluate_on_bench` (behind `vektor rl evaluate --bench`).
* `vektorran.rl.extend`, `vektorran.testing.rl`, `vektorran.rl.debug`: base classes, contract
  checks and debugging helpers for your own observation, reward and action.
* `vektorran.rl.policies`: per-UE shared (permutation-equivariant) actors `SetTD3Policy` and
  `SetSACPolicy` for SB3.
* `benchmarks/drl/run_v2.py`, `report_v2.py`, `sweep_weights.py`; `reference/v2/`: tables of
  this section and the calibration sweep.
