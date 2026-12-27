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

PT-BR: Código compartilhado dos scripts do benchmark de DRL (``docs/benchmark_drl.md``).

* :data:`ALGO_DEFAULTS` — hiperparâmetros de DDPG, TD3, SAC (``scores`` contínuos em torno do PF) e PPO
  (``rule_choice`` entre as seis regras clássicas); :data:`HP_GRID` é a pequena busca de taxa de aprendizado feita
  em ``bench_fullbuffer_7`` (``run_all.py``).
* :func:`train_run` — uma execução de treinamento: normalização de observação/recompensa (``VecNormalize``),
  inicialização do ator como resíduo do PF, validação periódica nas sementes de validação do benchmark (curva de
  aprendizado ``val_curve.csv``, melhor checkpoint), logs CSV/TensorBoard do SB3.
* :func:`eval_policy` — métricas por semente de uma execução treinada ou de um escalonador de referência nas
  sementes de avaliação (números aleatórios comuns), escritas em JSON e combinadas por ``report.py``.

Tudo roda em CPU com uma thread por processo; ``run_all.py`` dispara processos em paralelo (``subprocess``,
seguro no Windows).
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
#: Benchmark v2 adds MaskablePPO (``sb3_contrib``) on the explicit per-RB action ``rb_discrete``.
#: PT-BR: O benchmark v2 acrescenta o MaskablePPO (``sb3_contrib``) com a ação explícita por RB ``rb_discrete``.
ALGOS_V2 = ("ddpg", "td3", "sac", "ppo", "maskppo")

#: Hyperparameters (after the small search; see HP_GRID and docs/benchmark_drl.md).
#: PT-BR: Hiperparâmetros (após a pequena busca; ver HP_GRID e docs/benchmark_drl.md).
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

#: Benchmark v2 (after the pilot of ``run_v2.py --phase pilot``, docs/benchmark_drl.md): the
#: continuous agents use the per-UE shared actor of :mod:`vektorran.rl.policies` (``set_arch``),
#: critics stay MLPs; MaskablePPO acts on ``rb_discrete``.
#: PT-BR: Benchmark v2 (após o piloto de ``run_v2.py --phase pilot``, docs/benchmark_drl.md): os agentes contínuos usam
#: o
#: ator compartilhado por UE de :mod:`vektorran.rl.policies` (``set_arch``), os críticos continuam MLPs; o
#: MaskablePPO age sobre ``rb_discrete``.
_OFF_V2 = {"buffer_size": 100_000, "learning_starts": 2_000, "batch_size": 256, "tau": 0.005, "gamma": 0.9,
           "train_freq": 1, "gradient_steps": 1, "net_arch": [256, 256], "set_arch": [64, 64]}  # fmt: skip
ALGO_DEFAULTS_V2: dict[str, dict[str, Any]] = {
    "ddpg": {**_OFF_V2, "learning_rate": 3e-4, "noise": 0.3},
    "td3": {**_OFF_V2, "learning_rate": 3e-4, "noise": 0.3, "policy_delay": 2, "target_policy_noise": 0.2},
    "sac": {**_OFF_V2, "learning_rate": 3e-4, "ent_coef": "auto"},
    "ppo": {**ALGO_DEFAULTS["ppo"]},
    "maskppo": {**ALGO_DEFAULTS["ppo"], "net_arch": [256, 256]},
}

#: Small hyperparameter search (learning rate), run on ``bench_fullbuffer_7`` by ``run_all.py``.
#: PT-BR: Pequena busca de hiperparâmetros (taxa de aprendizado), rodada em ``bench_fullbuffer_7`` por ``run_all.py``.
HP_GRID: dict[str, list[dict[str, Any]]] = {
    "ddpg": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
    "td3": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
    "sac": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
    "ppo": [{"learning_rate": 3e-4}, {"learning_rate": 1e-3}],
}

#: Settings of ``--quick`` (CI smoke run: tiny episodes, few seeds).
#: PT-BR: Configurações de ``--quick`` (execução rápida de CI: episódios minúsculos, poucas sementes).
QUICK = {"episode_slots": 30, "warmup_slots": 10, "n_val": 1, "n_eval": 2}


def env_kwargs_for(algo: str, spec: Any, quick: bool = False) -> dict[str, Any]:
    """Environment overrides of a run: PPO uses ``rule_choice`` over the benchmark baselines,
    MaskablePPO the per-RB action ``rb_discrete``.

    PT-BR: Sobrescritas de ambiente de uma execução: o PPO usa ``rule_choice`` sobre as referências do benchmark, o
    MaskablePPO a ação por RB ``rb_discrete``.
    """
    kw: dict[str, Any] = {}
    if algo == "ppo":
        kw["action"] = {"name": "rule_choice", "params": {"rules": list(spec.baselines)}}
    elif algo == "maskppo":
        kw["action"] = {"name": "rb_discrete"}
    if quick:
        kw["episode_slots"] = QUICK["episode_slots"]
        kw["warmup_slots"] = QUICK["warmup_slots"]
    return kw


def _seed_cycle(seeds: list[int], rng_seed: int) -> Any:
    rng = np.random.default_rng(rng_seed)
    while True:
        yield from rng.permutation(np.asarray(seeds)).tolist()


def make_train_venv(spec: Any, algo: str, seed: int, env_kw: dict[str, Any], skip: int = 0) -> Any:
    """Training ``VecEnv``: single-agent ``DummyVecEnv`` (Monitor) or, for multi-agent
    benchmarks, :class:`~vektorran.rl.marl.ParallelVecEnv` (shared policy); training seeds are
    the benchmark's ``train_seeds`` in a run-specific random order.

    PT-BR: ``VecEnv`` de treinamento: ``DummyVecEnv`` de agente único (Monitor) ou, em benchmarks multiagente,
    :class:`~vektorran.rl.marl.ParallelVecEnv` (política compartilhada); as sementes de treinamento são as
    ``train_seeds`` do benchmark numa ordem aleatória própria da execução.
    """
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    seeds = _seed_cycle(spec.train_seeds, seed)
    for _ in range(skip):  # resumed run: continue the episode order where it stopped
        # PT: execução retomada: continua a ordem dos episódios de onde parou
        next(seeds)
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
    ``scores``); PPO starts with a preference for the PF rule.

    PT-BR: Modelo SB3 com ``hp`` (ver :data:`ALGO_DEFAULTS`) e a inicialização como resíduo do PF: a última camada do
    ator é
    zerada, então a ação determinística inicial é ``a = 0`` (= PF para ``scores``); o PPO começa com preferência pela
    regra PF.
    """
    import torch as th

    from vektorran.rl.sb3 import algo_class

    hp = dict(hp)
    net = hp.pop("net_arch")
    noise = hp.pop("noise", None)
    set_arch = hp.pop("set_arch", None)
    cls = algo_class(algo)
    kw: dict[str, Any] = {"policy_kwargs": {"net_arch": list(net)}}
    policy: Any = "MlpPolicy"
    if set_arch and algo in ("ddpg", "td3", "sac"):  # per-UE shared actor (v2) / PT: ator compartilhado por UE (v2)
        from vektorran.rl.policies import SetSACPolicy, SetTD3Policy

        policy = SetSACPolicy if algo == "sac" else SetTD3Policy
        kw["policy_kwargs"].update(n_ues=int(venv.action_space.shape[0]), set_arch=list(set_arch))
    if algo in ("ddpg", "td3"):
        from stable_baselines3.common.noise import NormalActionNoise

        n_act = int(np.prod(venv.action_space.shape))
        kw["action_noise"] = NormalActionNoise(np.zeros(n_act), float(noise) * np.ones(n_act))
    kw.update(hp)
    model = cls(policy, venv, seed=seed, verbose=0, tensorboard_log=tb_dir, device="cpu", **kw)
    with th.no_grad():
        if algo in ("ddpg", "td3"):
            for actor in (model.actor, model.actor_target):
                last = [m for m in actor.mu.modules() if isinstance(m, th.nn.Linear)][-1]
                last.weight.zero_()
                last.bias.zero_()
        elif algo == "sac":
            mu = model.actor.mu if isinstance(model.actor.mu, th.nn.Linear) else model.actor.mu.linear
            ls = model.actor.log_std if isinstance(model.actor.log_std, th.nn.Linear) else model.actor.log_std.linear
            mu.weight.zero_()
            mu.bias.zero_()
            ls.bias.fill_(-1.0)  # initial std ≈ 0.37 before tanh / PT: desvio inicial ≈ 0,37 antes do tanh
        elif algo == "maskppo":
            # no PF-neutral action exists here: start close to uniform over the valid UEs and
            # rarely leave an RB empty (last choice of every RB)
            # PT: aqui não existe ação neutra equivalente ao PF: começa perto do uniforme sobre os UEs válidos e
            # raramente deixa
            # um RB vazio (última escolha de cada RB)
            an = model.policy.action_net
            an.weight.mul_(0.01)
            an.bias.zero_()
            nvec = np.asarray(venv.action_space.nvec)
            an.bias[np.cumsum(nvec) - 1] = -3.0
        elif algo == "ppo":
            an = model.policy.action_net
            an.weight.mul_(0.01)
            an.bias.zero_()
            if rules and "proportional_fair" in rules:
                an.bias[rules.index("proportional_fair")] = 1.5
    return model


class Validator:
    """Deterministic evaluation on the validation seeds (learning curve + best checkpoint).

    PT-BR: Avaliação determinística nas sementes de validação (curva de aprendizado + melhor checkpoint).
    """

    def __init__(self, spec: Any, env_kw: dict[str, Any], seeds: list[int], out: Path, algo: str):
        self.spec = spec
        self.env = spec.make_env(parallel=False, **env_kw)
        self.seeds = seeds
        self.out = out
        self.algo = algo
        self.best = -np.inf
        self.rows: list[dict[str, Any]] = []
        self.t0 = time.perf_counter()

    def restore(self, best: float, steps: int) -> None:
        """Resumed run: learning-curve rows up to the checkpoint and the best validation score.

        PT-BR: Execução retomada: linhas da curva de aprendizado até o checkpoint e a melhor pontuação de validação.
        """
        self.best = float(best)
        f = self.out / "val_curve.csv"
        if f.is_file():
            with open(f, encoding="utf-8") as fh:
                rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
            self.rows = [r for r in rows if r["steps"] <= steps]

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
    ``val_curve.csv``, ``progress.csv`` and TensorBoard events, and ``run.json``.

    PT-BR: Treina um agente; escreve ``<out>/<algo>_best.zip`` (+ ``_obs_norm.npz``), ``<algo>_final``,
    ``val_curve.csv``,
    ``progress.csv``, eventos do TensorBoard e ``run.json``.
    """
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
    hp = {**(ALGO_DEFAULTS_V2 if spec.version >= 2 else ALGO_DEFAULTS)[algo], **(hp_override or {})}
    if quick:
        on_policy = algo in ("ppo", "maskppo")
        hp.update({"n_steps": 64, "batch_size": 32} if on_policy else {"learning_starts": 50, "batch_size": 32})
    ck = _read_ckpt(out)
    off_policy = algo in ("ddpg", "td3", "sac")
    val_seeds = spec.val_seeds[: QUICK["n_val"] if quick else n_val]
    validator = Validator(spec, env_kw, val_seeds, out, algo)
    done = 0
    if ck is None:
        venv = make_train_venv(spec, algo, seed, env_kw)
        vecnorm = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=float(hp["gamma"]), clip_obs=10.0)
        model = build_model(algo, vecnorm, hp, seed, str(out / "tb"), rules=list(spec.baselines))
    else:  # resume from the last checkpoint (model + optimizer, VecNormalize, replay buffer, curve)
        # PT: retoma do último checkpoint (modelo + otimizador, VecNormalize, replay buffer, curva)
        from vektorran.rl.sb3 import load_model

        done = int(ck["steps"])
        n_ep = done // int(spec.rl.get("episode_slots", 300) if not quick else QUICK["episode_slots"])
        venv = make_train_venv(spec, algo, seed, env_kw, skip=n_ep)
        vecnorm = VecNormalize.load(str(out / "ckpt_vecnorm.pkl"), venv)
        model = load_model(out / "ckpt.zip", algo=algo, env=vecnorm, device="cpu", tensorboard_log=str(out / "tb"))
        if off_policy:
            model.load_replay_buffer(out / "ckpt_replay.pkl")
        validator.restore(ck["best"], done)
        k = 1
        while (out / f"progress_part{k}.csv").exists():
            k += 1
        if (out / "progress.csv").exists():
            (out / "progress.csv").rename(out / f"progress_part{k}.csv")
        print(f"[{bench}/{algo}] resumed at step {done}", flush=True)
    model.set_logger(configure(str(out), ["csv", "tensorboard"]))

    def checkpoint(n: int, nxt: int) -> None:
        model.save(out / "ckpt")
        vecnorm.save(str(out / "ckpt_vecnorm.pkl"))
        if off_policy:
            model.save_replay_buffer(out / "ckpt_replay.pkl")
        prev = float(ck["train_seconds"]) if ck else 0.0
        state = {"steps": n, "next": nxt, "best": validator.best, "train_seconds": prev + time.perf_counter() - t0}
        (out / "ckpt.json").write_text(json.dumps(state), encoding="utf-8")  # written last: marks a complete ckpt
        # PT: escrito por último: marca um checkpoint completo

    class ValCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.next = int(ck["next"]) if ck else 0

        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n >= self.next:
                row = validator(self.model, vecnorm, n)
                print(f"[{bench}/{algo}] steps {n}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
                self.next = n + eval_every
                if n > 0:
                    checkpoint(n, self.next)
            return True

    t0 = time.perf_counter()
    model.learn(
        total_timesteps=int(steps) - done, callback=ValCallback(), progress_bar=False, reset_num_timesteps=ck is None
    )
    secs = time.perf_counter() - t0 + (float(ck["train_seconds"]) if ck else 0.0)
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
    for f in ("ckpt.zip", "ckpt_vecnorm.pkl", "ckpt_replay.pkl", "ckpt.json"):  # finished: drop the checkpoint
        # PT: terminado: descarta o checkpoint
        (out / f).unlink(missing_ok=True)
    return info


def _read_ckpt(out: Path) -> dict[str, Any] | None:
    f = out / "ckpt.json"
    if not f.is_file() or (out / "run.json").is_file():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def scheduler_spec(policy: str) -> Any:
    """Scheduler of a baseline label: a registered name, or ``gpf_b<β>`` for the generalized PF
    ``M = r / R̄^β`` (``proportional_fair`` with ``beta = β``; β = 1 is PF, β = 0 Max C/I).

    PT-BR: Escalonador de um rótulo de referência: um nome registrado, ou ``gpf_b<β>`` para o PF generalizado
    ``M = r / R̄^β`` (``proportional_fair`` com ``beta = β``; β = 1 é o PF, β = 0 o Max C/I).
    """
    if policy.startswith("gpf_b"):
        return {"name": "proportional_fair", "params": {"beta": float(policy[5:])}}
    return policy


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
    name, or an algorithm name with ``run_dir`` (trained run).

    PT-BR: Métricas por semente de ``policy`` nas sementes de avaliação. ``policy`` é o nome de um escalonador de
    referência, ou o nome de um algoritmo com ``run_dir`` (execução treinada).
    """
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
        sched = scheduler_spec(policy)
        res = evaluate(None, env, baselines=[sched], seeds=seeds)
        label = policy
        res.metrics[label] = res.metrics.pop(sched if isinstance(sched, str) else sched["name"])
    else:
        # label "<algo>[<tag>]-..." (e.g. "sacg0.99-s0-final"): the algorithm is the longest known prefix
        # PT: rótulo "<algo>[<tag>]-..." (ex.: "sacg0.99-s0-final"): o algoritmo é o maior prefixo conhecido
        algo = next(a for a in sorted(ALGOS_V2, key=len, reverse=True) if policy.startswith(a))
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
