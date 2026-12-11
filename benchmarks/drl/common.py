"""Shared code of the DRL benchmark scripts (``docs/benchmark_drl.md``).

* :data:`ALGO_DEFAULTS` — hyperparameters of DDPG, TD3, SAC (continuous ``scores`` around PF)
  and PPO (``rule_choice`` over the six classic rules); :data:`HP_GRID` is the small
  learning-rate search done on ``bench_fullbuffer_7`` (``run_all.py``).
* :func:`train_run` — one training run: observation/reward normalization (``VecNormalize``),
  PF-residual initialization of the actor, periodic validation on the benchmark's validation
  seeds (learning curve ``val_curve.csv``, best checkpoint), SB3 CSV/TensorBoard logs.
* :func:`eval_policy` — per-seed metrics of a trained run or of a baseline scheduler on the
  evaluation seeds (common random numbers), written as JSON and merged by ``report.py``.

Everything runs on CPU in one thread per process; ``run_all.py`` starts processes in parallel
(``subprocess``, Windows-safe).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

ALGOS = ("ddpg", "td3", "sac", "ppo")

#: Hyperparameters (after the small search; see HP_GRID and docs/benchmark_drl.md).
ALGO_DEFAULTS: dict[str, dict[str, Any]] = {
    "ddpg": {
        "learning_rate": 1e-3,
        "buffer_size": 200_000,
        "learning_starts": 1_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.9,
        "train_freq": 1,
        "gradient_steps": 2,
        "noise": 0.2,
        "net_arch": [256, 256],
    },
    "td3": {
        "learning_rate": 1e-3,
        "buffer_size": 200_000,
        "learning_starts": 1_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.9,
        "train_freq": 1,
        "gradient_steps": 2,
        "noise": 0.2,
        "policy_delay": 2,
        "target_policy_noise": 0.2,
        "net_arch": [256, 256],
    },
    "sac": {
        "learning_rate": 3e-4,
        "buffer_size": 200_000,
        "learning_starts": 1_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.9,
        "train_freq": 1,
        "gradient_steps": 2,
        "ent_coef": "auto",
        "net_arch": [256, 256],
    },
    "ppo": {
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": 0.9,
        "gae_lambda": 0.95,
        "ent_coef": 0.01,
        "clip_range": 0.2,
        "net_arch": [128, 128],
    },
}

#: Small hyperparameter search (learning rate), run on ``bench_fullbuffer_7`` by ``run_all.py``.
HP_GRID: dict[str, list[dict[str, Any]]] = {
    "ddpg": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
    "td3": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
    "sac": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
    "ppo": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
}

#: Settings of ``--quick`` (CI smoke run: tiny episodes, few seeds).
QUICK = {"episode_slots": 30, "warmup_slots": 10, "n_val": 1, "n_eval": 2}


def env_kwargs_for(algo: str, spec: Any, quick: bool = False) -> dict[str, Any]:
    """Environment overrides of a run: PPO uses ``rule_choice`` over the benchmark baselines."""
    kw: dict[str, Any] = {}
    if algo == "ppo":
        kw["action"] = {"name": "rule_choice", "params": {"rules": list(spec.baselines)}}
    if quick:
        kw["episode_slots"] = QUICK["episode_slots"]
        kw["warmup_slots"] = QUICK["warmup_slots"]
    return kw


def _seed_cycle(seeds: list[int], rng_seed: int) -> Any:
    rng = np.random.default_rng(rng_seed)
    while True:
        yield from rng.permutation(np.asarray(seeds)).tolist()


def make_train_venv(spec: Any, algo: str, seed: int, env_kw: dict[str, Any]) -> Any:
    """Training ``VecEnv``: single-agent ``DummyVecEnv`` (Monitor) or, for multi-agent
    benchmarks, :class:`~vektorran.rl.marl.ParallelVecEnv` (shared policy); training seeds are
    the benchmark's ``train_seeds`` in a run-specific random order."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    seeds = _seed_cycle(spec.train_seeds, seed)
    if spec.multi_agent:
        from vektorran.rl.marl import ParallelVecEnv

        return ParallelVecEnv(spec.make_env(parallel=True, **env_kw), seeds=seeds)

    def fn() -> Any:
        env = Monitor(spec.make_env(parallel=False, **env_kw))
        reset = env.reset
        env.reset = lambda **kw: reset(**{**kw, "seed": next(seeds)})  # type: ignore[method-assign]
        return env

    return DummyVecEnv([fn])


def build_model(
    algo: str, venv: Any, hp: dict[str, Any], seed: int, tb_dir: str | None, rules: list[str] | None = None
) -> Any:
    """SB3 model with ``hp`` (see :data:`ALGO_DEFAULTS`) and the PF-residual initialization:
    the last actor layer is zeroed, so the initial deterministic action is ``a = 0`` (= PF for
    ``scores``); PPO starts with a preference for the PF rule."""
    import stable_baselines3 as sb3
    import torch as th

    hp = dict(hp)
    net = hp.pop("net_arch")
    noise = hp.pop("noise", None)
    cls = getattr(sb3, algo.upper())
    kw: dict[str, Any] = {"policy_kwargs": {"net_arch": list(net)}}
    if algo in ("ddpg", "td3"):
        from stable_baselines3.common.noise import NormalActionNoise

        n_act = int(np.prod(venv.action_space.shape))
        kw["action_noise"] = NormalActionNoise(np.zeros(n_act), float(noise) * np.ones(n_act))
    kw.update(hp)
    model = cls("MlpPolicy", venv, seed=seed, verbose=0, tensorboard_log=tb_dir, device="cpu", **kw)
    with th.no_grad():
        if algo in ("ddpg", "td3"):
            for actor in (model.actor, model.actor_target):
                last = [m for m in actor.mu if isinstance(m, th.nn.Linear)][-1]
                last.weight.zero_()
                last.bias.zero_()
        elif algo == "sac":
            model.actor.mu.weight.zero_()
            model.actor.mu.bias.zero_()
            model.actor.log_std.bias.fill_(-1.0)  # initial std ≈ 0.37 before tanh
        elif algo == "ppo":
            an = model.policy.action_net
            an.weight.mul_(0.01)
            an.bias.zero_()
            if rules and "proportional_fair" in rules:
                an.bias[rules.index("proportional_fair")] = 1.5
    return model


class Validator:
    """Deterministic evaluation on the validation seeds (learning curve + best checkpoint)."""

    def __init__(self, spec: Any, env_kw: dict[str, Any], seeds: list[int], out: Path, algo: str):
        self.spec = spec
        self.env = spec.make_env(parallel=False, **env_kw)
        self.seeds = seeds
        self.out = out
        self.algo = algo
        self.best = -np.inf
        self.rows: list[dict[str, Any]] = []
        self.t0 = time.perf_counter()

    def __call__(self, model: Any, vecnorm: Any, steps: int) -> dict[str, Any]:
        from vektorran.rl.bench import shared_policy
        from vektorran.rl.evaluation import run_episode
        from vektorran.rl.sb3 import NormalizedPolicy

        rms = vecnorm.obs_rms
        pol = NormalizedPolicy(model, rms.mean.copy(), rms.var.copy(), vecnorm.clip_obs, vecnorm.epsilon)
        act: Any = pol
        if self.spec.multi_agent:
            act = shared_policy(lambda o: pol.predict(o, deterministic=True)[0])
        mets = [run_episode(self.env, act, s) for s in self.seeds]
        row: dict[str, Any] = {"steps": int(steps), "wall_s": round(time.perf_counter() - self.t0, 1)}
        for k in self.spec.metrics:
            row[k] = float(np.nanmean([m[k] for m in mets]))
        self.rows.append(row)
        with open(self.out / "val_curve.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)
        score = row[self.spec.primary_metric]
        if score > self.best:
            self.best = score
            model.save(self.out / f"{self.algo}_best")
            np.savez(
                self.out / f"{self.algo}_best_obs_norm.npz",
                mean=rms.mean,
                var=rms.var,
                clip=vecnorm.clip_obs,
                eps=vecnorm.epsilon,
            )
        return row


def train_run(
    bench: str,
    algo: str,
    steps: int,
    out: Path,
    *,
    seed: int = 0,
    hp_override: dict[str, Any] | None = None,
    eval_every: int = 10_000,
    n_val: int = 3,
    quick: bool = False,
) -> dict[str, Any]:
    """Train one agent; writes ``<out>/<algo>_best.zip`` (+ ``_obs_norm.npz``), ``<algo>_final``,
    ``val_curve.csv``, ``progress.csv`` and TensorBoard events, and ``run.json``."""
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize

    from vektorran.rl.bench import load_benchmark
    from vektorran.rl.sb3 import save_obs_norm

    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = load_benchmark(bench)
    env_kw = env_kwargs_for(algo, spec, quick)
    hp = {**ALGO_DEFAULTS[algo], **(hp_override or {})}
    if quick:
        hp.update({"learning_starts": 50, "batch_size": 32} if algo != "ppo" else {"n_steps": 64, "batch_size": 32})
    venv = make_train_venv(spec, algo, seed, env_kw)
    vecnorm = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=float(hp["gamma"]), clip_obs=10.0)
    model = build_model(algo, vecnorm, hp, seed, str(out / "tb"), rules=list(spec.baselines))
    model.set_logger(configure(str(out), ["csv", "tensorboard"]))
    val_seeds = spec.val_seeds[: QUICK["n_val"] if quick else n_val]
    validator = Validator(spec, env_kw, val_seeds, out, algo)

    class ValCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.next = 0

        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n >= self.next:
                row = validator(self.model, vecnorm, n)
                print(f"[{bench}/{algo}] steps {n}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
                self.next = n + eval_every
            return True

    t0 = time.perf_counter()
    model.learn(total_timesteps=int(steps), callback=ValCallback(), progress_bar=False)
    secs = time.perf_counter() - t0
    validator(model, vecnorm, model.num_timesteps)
    model.save(out / f"{algo}_final")
    save_obs_norm(out / f"{algo}_final_obs_norm.npz", vecnorm)
    info = {
        "bench": bench,
        "algo": algo,
        "steps": int(model.num_timesteps),
        "seed": seed,
        "hp": hp,
        "env_kwargs": env_kw,
        "train_seconds": round(secs, 1),
        "steps_per_s": round(model.num_timesteps / max(secs, 1e-9), 2),
        "best_val": validator.best,
        "config_hash": spec.config_hash,
        "quick": quick,
    }
    (out / "run.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def eval_policy(
    bench: str,
    policy: str,
    out_json: Path,
    *,
    run_dir: Path | None = None,
    which: str = "best",
    quick: bool = False,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Per-seed metrics of ``policy`` on the evaluation seeds. ``policy`` is a baseline scheduler
    name, or an algorithm name with ``run_dir`` (trained run)."""
    import torch

    from vektorran.rl.bench import load_benchmark, shared_policy
    from vektorran.rl.evaluation import evaluate
    from vektorran.rl.sb3 import load_policy

    torch.set_num_threads(1)
    spec = load_benchmark(bench)
    if seeds is None:
        seeds = spec.eval_seeds[: QUICK["n_eval"]] if quick else spec.eval_seeds
    if run_dir is None:
        env = spec.make_env(parallel=False, **env_kwargs_for("baseline", spec, quick))
        res = evaluate(None, env, baselines=[policy], seeds=seeds)
        label = policy
    else:
        algo = policy.split("-")[0]
        env = spec.make_env(parallel=False, **env_kwargs_for(algo, spec, quick))
        pol = load_policy(Path(run_dir) / f"{algo}_{which}.zip", algo=algo)
        act: Any = pol
        if spec.multi_agent:
            act = shared_policy(lambda o: pol.predict(o, deterministic=True)[0])
        res = evaluate(act, env, baselines=[], seeds=seeds, name=policy)
        label = policy
    data = {
        "bench": bench,
        "policy": label,
        "seeds": res.seeds,
        "metrics": res.metrics[label],
        "inference_us": res.inference_us.get(label, []),
        "config_hash": spec.config_hash,
    }
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data), encoding="utf-8")
    return data
