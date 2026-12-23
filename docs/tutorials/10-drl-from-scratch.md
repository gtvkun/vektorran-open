# Tutorial 10 — Build your DRL scheduler from scratch

This tutorial builds a DDPG scheduler step by step. You generate a project, write your own
observation, reward and action, check them with contract tests, train with checkpoints and a
live monitor, evaluate against every baseline of a benchmark protocol, and export the actor to
ONNX. VektorRAN provides the simulator, the environment, the base classes and the evaluation
protocol. The scheduler is yours.

```bash
pip install "vektorran[rl,onnx,gui]" matplotlib tensorboard
```

[Tutorial 8](08-rl.md) explains the building blocks (environment, action modes, evaluation)
used below.

## 1. Generate the project

```bash
vektor new drl-scheduler my_ddpg            # --bench bench_qos_mixed_v2 / bench_mobility_v2 ...
cd my_ddpg
```

| file | role |
|---|---|
| `env.yaml` | training environment: `extends: bench_fullbuffer_7_v2` and selects your components |
| `observation.py` | `MyDdpgObservation(PerUeObservation)`: features per UE |
| `reward.py` | `MyDdpgReward(CellRewardTerm)`: one reward term |
| `action.py` | `MyDdpgAction(PfModulationAction)`: agent output → scheduling metric |
| `agent.py` | SB3 DDPG/TD3/SAC/PPO with hyper-parameters; `TorchDDPG`, a pure-PyTorch template |
| `train.py` | training, validation against PF, checkpoints, logs, resume |
| `evaluate.py` | evaluation on the benchmark protocol (paired 95 % CIs vs every baseline) |
| `export_onnx.py` | ONNX export |
| `tests/test_contracts.py` | contract tests and environment sanity checks |
| `README.md`, `README.pt-BR.md` | the workflow |

The project works right away. Run its tests, then the 1–2 min smoke run:

```bash
pytest tests              # 7 tests: contracts, neutral action = PF, actions matter, no NaN
python train.py --quick   # 400 steps, short episodes: checks the whole pipeline
```

`env.yaml` is a normal VektorRAN scenario. The benchmark gives the network (21 cells, 6 UEs per
cell, full buffer), the episode (300 slots after 100 warm-up slots), the reward
(Σ throughput + 1.0·Σ Jain) and the seeds. The `plugins:` field imports your three files, and
the `rl:` section selects them by name:

```yaml
extends: bench_fullbuffer_7_v2
name: my_ddpg
plugins: [observation.py, reward.py, action.py]
rl:
  observation:
    name: my_ddpg_obs
    params:
      base_columns: [valid, cqi_wb, rate_wb, avg_tput, harq_free, rate_rel, tput_rel, pf_rel, cell_load]
  action:
    name: my_ddpg_action
    params: {kappa: 0.5}
  reward:
    my_ddpg_reward: 0.0     # the benchmark's terms are inherited; weight 0 = logged only
```

## 2. Look at the environment

Before writing code, look at what the agent sees and how the reward behaves:

```bash
vektor rl inspect env.yaml --episode-slots 50
```

```text
50 steps; observation shape (120,)

feature               min     mean      max      std   zeros
valid                   0    0.833        1    0.373    0.17
cqi_wb                  0    0.511        1    0.361    0.17
...
pf_rel                  0    0.683        1    0.327    0.17
cell_load               0    0.694    0.833    0.311    0.17
starvation              0   0.0599     0.68    0.101    0.38

reward term                 mean       std       min       max
w·throughput              0.4001    0.1767   0.03444    0.7426
w·jain                    0.7192   0.01054    0.6968    0.7386
reward                     1.119    0.1743    0.7384     1.463

no problems found

action sensitivity: 100 % of random actions change the allocation (72 % of RBs on average)

return per term (one episode, weighted):
policy                  return   pf_utility   throughput         jain my_ddpg_rewa
proportional_fair       57.209        0.000       19.903       37.305        0.000
random                  55.964        0.000       20.004       35.960        0.000
```

The inspector flags NaN/inf values, observations outside their space, constant or always-zero
features, reward terms that dominate or never move, and rewards far from order 1. It also
checks whether actions change the allocation. When they do not, the agent cannot learn
anything. With `--policy runs/ddpg_s0/best_model.zip` it inspects a trained agent, and
`--dump steps.csv` writes the per-step rows. The same functions are available in Python
(`vektorran.rl.debug`: `inspect_env`, `action_sensitivity`, `reward_decomposition`).

## 3. Write the observation

`PerUeObservation` produces a matrix `[U_max, F]` (flattened by default for MLP policies). The
first columns are built-in features chosen in `base_columns`. Your columns follow: name them in
`FEATURES` and compute them in `ue_features`. The base class pads to `U_max`, replaces NaN by 0,
clips to [0, 1] and zeroes the padding rows.

The generated example adds a starvation counter: slots since each UE was last served. Here we
add a second feature, the share of the slot capacity each UE received in the previous slot:

```python
class MyDdpgObservation(PerUeObservation):
    FEATURES = ("starvation", "last_share")

    def reset(self, info):
        super().reset(info)
        self.idle = np.zeros(info.n_ues)
        self.share = np.zeros(info.n_ues)
        self._last_slot = -1

    def ue_features(self, ctx, last_report, view):
        if last_report is not None and ctx.slot != self._last_slot:
            bits = np.asarray(last_report.ue["served_bits"], dtype=float)
            self.idle = np.where(bits > 0, 0.0, self.idle + 1.0)
            self.share = bits / max(bits[view.members].sum(), 1.0)
            self._last_slot = ctx.slot
        return np.stack([view.gather(np.minimum(self.idle / 50, 1)), view.gather(self.share)], axis=1)
```

Use only what the gNB knows when it decides: the `SlotContext` (`ctx.rate_rb_bps`,
`ctx.avg_tput_bps`, `ctx.csi`, `ctx.buffer_bits`, `ctx.hol_delay_s`, `ctx.qos`, ...) and the
reports of past slots. `view.members` are the global indices of the agent cell's UEs, and
`view.gather(x)` returns `x[ue]` for each of the `U_max` UE slots.

## 4. Write the reward term

`CellRewardTerm.value` receives a `CellSlot`: the cell's UEs, the bits served in the slot, the
EWMA throughput before and after the slot, the head-of-line delays, the slot capacity and its
duration. Return a finite float of order 1. Normalize with constants or `s.capacity_bits`,
never with statistics of the episode. The generated term is the fraction of UEs above a
throughput target:

```python
class MyDdpgReward(CellRewardTerm):
    class Params(CellRewardTerm.Params):
        target_mbps: float = Field(1.0, gt=0)

    def value(self, s):
        return float(np.mean(s.avg_tput_after_bps >= self.params.target_mbps * 1e6)) if s.n else 0.0
```

Give it a weight in `env.yaml` (`my_ddpg_reward: 0.3`) to train with it. Training reward and
evaluation reward are separate. The evaluation always scores the benchmark's reward, so a
shaping term can help learning without changing what is measured.

## 5. Write the action

`PfModulationAction` gives the agent a continuous action `a ∈ [−1, 1]^U_max`, one value per UE
slot. Your `modulate(a, pf, ctx, view)` turns it into the scheduling metric (`[n, B]`, larger
wins per RB). HARQ retransmissions, eligibility, buffer-aware trimming and link adaptation are
handled by the MAC pipeline. Keep **`a = 0` equal to PF**:

```python
class MyDdpgAction(PfModulationAction):
    class Params(PfModulationAction.Params):
        kappa: float = Field(0.5, gt=0)

    def modulate(self, a, pf, ctx, view):
        return pf * np.exp(self.params.kappa * a)[:, None]
```

The untrained actor starts at zero (`vektorran.rl.sb3.pf_residual_init`), so the agent starts
as a PF scheduler, and every improvement is measured from PF. `κ` limits how far it can move:
`a = ±1` multiplies a UE's PF priority by `e^{±κ}`.

The generated action also has a `mask(ctx, view)`: True for the UE slots whose value can change
the allocation (a real UE with data, a free HARQ process and no pending retransmission). It
never changes the allocation itself; the environment puts it in `info["action_mask"]`, and the
DDPG of `agent.py` (section 9) uses it so the critic does not learn from entries that do nothing.

After every edit, run `pytest tests`. The tests check that:

* the observation stays inside its space;
* the reward is finite and of order 1;
* in the real environment, the neutral action reproduces a PF simulation slot by slot;
* random actions change the allocation.

The same checks are available for any component: `vektorran.testing.rl.assert_rl_contracts`.

## 6. Train DDPG

```bash
python train.py --algo ddpg --steps 100000 --seed 0
```

Hyper-parameters are in `agent.py` (`HYPERPARAMS`): actor and critic 256-256, learning rate
3·10⁻⁴, γ = 0.9, batch 256, buffer 100 000, 1000 random steps first, Gaussian exploration noise
σ = 0.3. Every `--eval-every` steps (default 10 000), `train.py` evaluates the deterministic
policy and PF on the benchmark's validation seeds with the benchmark reward. It keeps
`best_model.zip`, and writes a checkpoint (model, replay buffer, step counter). On a laptop CPU
one step takes 15–100 ms, so 10⁵ steps take a few hours. If the run is interrupted, run the
same command again: it resumes from the checkpoint. A larger `--steps` continues a finished
run, and `--fresh` starts over.

Resets cost about 2 s each (the simulator is rebuilt and warmed up). The validation environment
keeps a snapshot of the state after the warm-up of each validation seed (`reset_cache`), so
every evaluation after the first restores them in tens of ms with exactly the same episode.
`--seed-pool N` does the same for training: it cycles only `N` training seeds (about 50 MB of
memory per seed, so `--seed-pool 32` needs about 1.5 GB). The agent then sees only `N`
channel realizations: use it for fast iterations, and confirm on the full seed range.

### Train with N parallel environments

The simulator is single-threaded NumPy, so one environment uses one CPU core. With
`--n-envs N`, `train.py` collects experience from `N` environments in subprocesses:

```bash
python train.py --algo ddpg --steps 100000 --n-envs 4
```

* Each environment cycles its own disjoint share of the training seeds, so two environments
  never simulate the same channel realization at the same time. The run is still a
  deterministic function of `--seed`.
* `--steps` still counts transitions of all environments. Off-policy algorithms (DDPG, TD3, SAC)
  take one gradient step per collected transition (`gradient_steps=-1`): the update-to-data
  ratio is the same as with one environment, so `--n-envs` speeds up the data collection, not
  the learning updates. With PPO, a rollout has `n_steps × N` transitions.
* `monitor.csv` gathers the episodes of all environments, so the **Training monitor** tab works
  as before. Resume with the same `--n-envs` (`train.py` refuses another value, because the
  replay buffer and the per-env episode counters depend on it; `--fresh` starts over). A resumed
  run restores the episode counter of each environment. `--algo custom` steps one environment
  (`--n-envs 1`).
* With `--seed-pool P`, the `P` seeds are split between the environments, and each environment
  keeps snapshots of its share.

`vektor rl train --n-envs 4` does the same for the CLI trainer. In your own script, use
`vektorran.rl.make_vec_env`. On Windows and macOS (`spawn` start method), create the vector env
under `if __name__ == "__main__":`:

```python
from stable_baselines3 import DDPG

from vektorran.rl import make_vec_env

if __name__ == "__main__":
    venv = make_vec_env("env.yaml", n_envs=4, seed=0, backend="sb3", monitor="runs/x/monitor.csv")
    model = DDPG("MlpPolicy", venv, gradient_steps=-1)   # SubprocVecEnv-compatible
    model.learn(100_000)
    venv.close()
    # gymnasium: make_vec_env(..., backend="gymnasium") -> AsyncVectorEnv
```

An exception in a worker is raised in your process as `VecEnvWorkerError`. The message gives the
environment index, the scenario, the episode seed and the worker traceback.
`make_env_fns(...)` returns the picklable factories for other libraries.

**How far does it scale?** Measure it on your machine:

```bash
vektor rl bench -s drl_small --n-envs 1,2,4,8
```

Measured on a laptop (Intel Core i5-1135G7, 4 cores / 8 threads, Windows 11, Python 3.12),
gymnasium `AsyncVectorEnv` with `spawn`, random actions, 15 s per row. The row with 1 env runs
in-process (no IPC). Repeated runs vary by about ±15 % (turbo clock, temperature). The last block uses
the opt-in speed options of [Speed for DRL training](../performance.md) (block fading and fewer detailed
links): about 1.6× per environment, and it scales better because each slot moves less data.

| scenario | n_envs | env steps/s | speedup | efficiency | vector step (ms) | startup (s) |
|---|---:|---:|---:|---:|---:|---:|
| `drl_small` (21 cells, 84 UEs) | 1 | 82 | 1.00x | 100 % | 12.1 | 3.3 |
|  | 2 | 155 | 1.88x | 94 % | 12.9 | 5.5 |
|  | 4 | 238 | 2.89x | 72 % | 16.8 | 6.5 |
|  | 8 | 334 | 4.05x | 51 % | 23.9 | 10.1 |
| `3gpp_uma` (57 cells, 570 UEs) | 1 | 32 | 1.00x | 100 % | 31.3 | 5.2 |
|  | 2 | 51 | 1.58x | 79 % | 39.6 | 8.1 |
|  | 4 | 66 | 2.06x | 52 % | 60.8 | 10.8 |
|  | 8 | 71 | 2.23x | 28 % | 112.4 | 18.4 |
| `3gpp_uma` + `update_period_slots: 4` + `top_k_cells: 4` | 1 | 53 | 1.00x | 100 % | 18.9 | 4.2 |
|  | 2 | 89 | 1.69x | 85 % | 22.4 | 6.2 |
|  | 4 | 135 | 2.55x | 64 % | 29.7 | 7.5 |
|  | 8 | 160 | 3.04x | 38 % | 49.9 | 12.1 |

What the table tells you:

* Small scenarios scale almost linearly up to the number of physical cores. Hyper-threads add
  much less (8 envs on 4 cores: 4.0x).
* Large scenarios are limited by memory bandwidth (large per-slot arrays), not by the cores.
  Beyond 2–4 envs they gain little, and every env costs memory. Use more envs only if
  `vektor rl bench` shows a gain.
* The SB3 backend (`SubprocVecEnv`) gave 72 / 122 / 226 / 267 steps/s on `drl_small` with
  1 / 2 / 4 / 8 envs: the same at 1 and 4 envs, 12 % and 16 % below gymnasium at 2 and 8. Its
  workers do not import PyTorch. Observations are a few kB, so the transport is not the
  bottleneck: with 8 envs on `drl_small`, gymnasium measured 259 steps/s with shared memory and
  294 without, a difference inside the run-to-run spread.
* `worker_threads=1` (default) asks each worker for one BLAS thread: on `3gpp_uma` with 4 envs
  this was 10 % faster (49.5 vs 44.8 steps/s) than the default BLAS threading. It is reliable
  with `spawn` (Windows, macOS). With Linux `fork` it needs `threadpoolctl` (part of the `[rl]`
  extra); otherwise set `OMP_NUM_THREADS=1` before starting Python.
* Startup: each worker imports VektorRAN and builds its simulator, and gymnasium builds one more
  environment to read the spaces. This costs seconds once per run.

Follow the training live:

```bash
vektor gui                    # tab "Training monitor", folder: my_ddpg/runs
tensorboard --logdir runs     # SB3 statistics
```

The **Training monitor** tab reads the run folders and refreshes itself every 5 s. It shows:

* the validation return of the policy next to PF, and their difference;
* the returns of the training episodes;
* the algorithm statistics (actor/critic losses);
* *Evaluate vs PF*: a paired comparison on validation seeds;
* *Inspect decisions*: replays a model on a chosen seed and draws the allocation heatmap
  (owner UE of each RB per slot) and the per-UE scores of a slot (agent action, PF metric, share
  of RBs).

Run several training seeds (`--seed 1`, `--seed 2`): a single DRL run is not a result.

## 7. Evaluate against the benchmark

```bash
python evaluate.py runs/ddpg_s0/best_model.zip
# same thing with the CLI:
vektor rl evaluate runs/ddpg_s0/best_model.zip --bench bench_fullbuffer_7_v2 --env-config env.yaml
```

The evaluation runs your policy and every baseline of the protocol on the 20 evaluation seeds,
plus the generalized PF rules GPF β = 2 and β = 5. Every policy sees the same channels and
arrivals, so differences are paired. The baseline results are cached, and only the first
evaluation pays for them. The report goes to `eval/ddpg_s0/`:

* `report.md`: mean [95 % CI] of every metric per policy, and the paired difference of your
  agent to each baseline (**bold** when the CI excludes 0);
* `paired.csv`, `summary.csv`, `per_seed.csv`;
* `paired.png`: the paired differences of the primary metric.

`vektor rl evaluate` also accepts an ONNX actor or a Python policy (`file.py:name`, an object
with `predict(obs)` or a function `obs -> action`), and `--seeds val`, `--seeds eval:5` or
`--extra gpf_b3`.

How to read it: on `bench_fullbuffer_7_v2`, GPF β = 5 is +19.3 [+8.8, +30.2] above PF (see the
[benchmark page](../benchmark_drl.md#benchmark-v2)). An agent that does not beat GPF β = 5 has
not learned more than a better fixed exponent. Report the paired difference to PF and to the
best baseline, with CIs, over several training seeds.

## 8. Export to ONNX

```bash
python export_onnx.py runs/ddpg_s0/best_model.zip   # -> best_model.onnx + .onnx.json
vektor rl evaluate runs/ddpg_s0/best_model.onnx --bench bench_fullbuffer_7_v2 --env-config env.yaml
```

The export is checked against PyTorch on random observations. The ONNX actor runs in the
`onnx` scheduler with ONNX Runtime only, inside any simulation. Your plugins must be imported
for the observation and the action:

```python
from vektorran import Simulator
from vektorran.core.registry import import_path

for f in ("observation.py", "action.py"):
    import_path(f)
sim = Simulator("bench_fullbuffer_7_v2", seed=1, overrides={
    "mac.scheduler": {"name": "onnx", "params": {"model_path": "runs/ddpg_s0/best_model.onnx", "cells": [0]}}})
res = sim.run(500)
print(sim.scheduler.inference_stats())   # per-slot inference time vs the TTI budget
```

## 9. Your own algorithm

`agent.py` also contains `TorchDDPG`, a complete DDPG in plain PyTorch (about 150 lines). It
drives the raw Gymnasium loop: `env.reset(seed)`, `env.step(action)`, the replay buffer,
critic and actor updates, and soft target updates. It has the same small interface as the SB3
agents (`learn`, `predict`, `save`, `load_agent`), so training, checkpoints, the monitor,
evaluation and export work unchanged:

```bash
python train.py --algo custom --quick
python evaluate.py runs/custom_s0_quick/best_model.pt --quick
```

Two things it does that a minimal DDPG does not:

* **Observation normalization** (`obs_norm=True` in `HYPERPARAMS["custom"]`): running mean and
  variance per element (`vektorran.rl.wrappers.RunningMeanStd`), updated during `learn`, with the
  padding UE slots left out of the statistics. They are saved in the `.pt` file and included in
  `export_module()`, so the ONNX model applies the same transform. For SB3 agents use
  `vektorran.rl.wrappers.RunningObsNorm` (its `save()` writes the `obs_norm.npz` that
  `load_policy` reads) or SB3's `VecNormalize`.
* **Action masking**: masked entries (`info["action_mask"]`, else padding from `info["ue_ids"]`)
  are replaced by the neutral action `a = 0` before the step, stored as such in the replay
  buffer (with the mask), and replaced again in the actor loss.

Copy it to start TD3 variants, distributional critics, graph or set networks, constrained
RL, and so on. `vektorran.rl.policies` has permutation-equivariant per-UE actors for SB3
(`SetTD3Policy`, `SetSACPolicy`).

## 10. Debugging checklist

| symptom | check |
|---|---|
| return identical to PF | `vektor rl inspect`: action sensitivity; is the actor still at zero (too few steps, learning rate)? |
| return drops below PF early and stays there | κ too large; exploration noise too large; reward scale (inspect: per-term means) |
| NaN in the losses | inspect: NaN/inf in the observation, unbounded reward |
| validation noisy | more validation seeds (`--n-val`), fewer evaluations |
| good on validation, bad on evaluation | checkpoint chosen on too few seeds; compare `best_model` and `final_model` |
| agent learns the shaping term only | its weight in `env.yaml`; `reward_decomposition` per term vs PF |

## See also

* [Tutorial 8](08-rl.md): environment, action modes, evaluation, offline datasets.
* [DRL scheduler benchmark](../benchmark_drl.md): protocol v2 and baseline results.
* API: `vektorran.rl.extend` (base classes), `vektorran.testing.rl` (contract checks),
  `vektorran.rl.debug`, `vektorran.rl.harness`, `vektorran.rl.monitor`.
