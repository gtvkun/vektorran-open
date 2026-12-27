"""``vektor rl``: train / evaluate SB3 agents and record offline-RL datasets (needs the ``rl`` extra).

PT-BR: ``vektor rl``: treinar / avaliar agentes SB3 e gravar conjuntos de dados de RL offline (precisa do extra ``rl``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from vektorran.cli._common import (
    AllowPluginsOpt,
    _allow_plugins,
    _fail,
    _parse_sets,
    _split,
    _study_error,
)

if TYPE_CHECKING:  # pragma: no cover
    pass

from vektorran.cli import rl_tools as _rl_tools

# ============================================================================ rl
rl_app = typer.Typer(help="Reinforcement learning: train / evaluate SB3 agents, record datasets (needs `rl`).")

RlScenarioOpt = typer.Option("drl_fullbuffer", "--scenario", "-s", help="Scenario with an `rl:` section.")
RlEnvOpt = typer.Option(None, "--env", help="Environment keyword, e.g. episode_slots=300 (repeatable).")
RlSetOpt = typer.Option(None, "--set", help="Scenario override, e.g. traffic=full_buffer (repeatable).")


def _rl_env_kwargs(scenario: str, env: list[str] | None, sets: list[str] | None) -> dict[str, Any]:
    from vektorran.core import registry
    from vektorran.studies.names import StudyError

    miss = registry.missing_extra("rl")
    if miss:
        raise _fail(
            f"`vektor rl` needs the optional extra [rl] ({', '.join(miss)} missing): pip install 'vektorran[rl]'", 1
        )
    from vektorran.studies import resolve_scenario
    from vektorran.studies.names import normalize_overrides

    try:
        resolve_scenario(scenario)
        kw: dict[str, Any] = {"scenario": scenario, **_parse_sets(env)}
        ov = normalize_overrides(_parse_sets(sets))
    except StudyError as exc:
        raise _study_error(exc)
    if ov:
        kw["overrides"] = ov
    return kw


def _baseline_names(baselines: str) -> list[str]:
    from vektorran.studies.names import StudyError, resolve_component

    try:
        return [resolve_component("scheduler", b) for b in _split(baselines)]
    except StudyError as exc:
        raise _study_error(exc)


def _write_eval(res: Any, out: Path | None, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(res.to_dict(), indent=2, default=float))
    else:
        typer.echo(res.to_markdown())
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            out.write_text(json.dumps(res.to_dict(), indent=2, default=float), encoding="utf-8")
        else:
            out.write_text(res.to_markdown() + "\n", encoding="utf-8")
        typer.echo(f"wrote {out}", err=True)


@rl_app.command("train")
def rl_train(
    scenario: str = RlScenarioOpt,
    algo: str = typer.Option("ddpg", "--algo", help="ddpg | td3 | sac | ppo | a2c (Stable-Baselines3)."),
    steps: int = typer.Option(5000, "--steps", help="Training environment steps."),
    out: Path = typer.Option(None, "--out", "-o", help="Output folder (default runs/<algo>_<scenario>)."),
    seed: int = typer.Option(0, "--seed", help="Seed of the agent (training episodes use seeds 0..999)."),
    gamma: float = typer.Option(None, "--gamma", help="Discount (default 0 off-policy, 0.95 on-policy)."),
    noise: float = typer.Option(0.1, "--noise", help="Gaussian exploration noise std (DDPG/TD3)."),
    eval_seeds: int = typer.Option(5, "--eval-seeds", help="Evaluate on seeds 1000.. after training (0 = skip)."),
    baselines: str = typer.Option("rr,pf,max_ci", "--baselines", help="Schedulers to compare with."),
    onnx: bool = typer.Option(True, "--onnx/--no-onnx", help="Export the actor to ONNX (needs `onnx`)."),
    n_envs: int = typer.Option(1, "--n-envs", "-n", help="Parallel training environments (subprocesses)."),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Train an SB3 agent on the scheduling environment, save it, evaluate it vs baselines.

    PT-BR: Treina um agente SB3 no ambiente de escalonamento, salva-o e o avalia contra as referências.
    """
    from vektorran.studies.names import did_you_mean

    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl.sb3 import ALGOS, train

    if algo.lower() not in ALGOS:
        raise _fail(f"unknown algorithm {algo!r}.{did_you_mean(algo.lower(), ALGOS)}")
    out = out or Path("runs") / f"{algo.lower()}_{Path(scenario).stem}"
    if n_envs < 1:
        raise _fail("--n-envs must be >= 1")
    par = f" with {n_envs} parallel envs" if n_envs > 1 else ""
    typer.echo(f"training {algo.upper()} on {scenario} for {steps} steps{par} ...", err=True)
    try:
        info = train(kw, algo, steps, out, seed=seed, gamma=gamma, noise=noise, onnx=onnx, n_envs=n_envs)
    except (ValueError, TypeError) as exc:
        raise _fail(str(exc))
    done = int(getattr(info["model"], "num_timesteps", steps) or steps)  # vector rollouts can overshoot
    # PT: rollouts vetoriais podem passar do pedido
    typer.echo(f"trained {done} steps in {info['seconds']:.0f} s ({done / max(info['seconds'], 1e-9):.1f} steps/s)",
               err=True)  # fmt: skip
    typer.echo(f"model: {info['path']}", err=True)
    if info.get("onnx"):
        typer.echo(
            f"ONNX actor: {info['onnx']['path']} (max |torch - onnx| = {info['onnx']['max_abs_err']:.2e})", err=True
        )
    elif onnx and info.get("onnx_error"):
        typer.echo(f"ONNX export skipped: {info['onnx_error']}", err=True)
    if eval_seeds > 0:
        from vektorran.rl import evaluate
        from vektorran.rl.env import VektorRanEnv

        names = _baseline_names(baselines)
        res = evaluate(
            info["model"],
            VektorRanEnv(**kw),
            name=algo.upper(),
            baselines=names,
            seeds=range(1000, 1000 + eval_seeds),
            reference=names[0] if names else None,
        )
        _write_eval(res, out / "results.md", False)
        (out / "results.json").write_text(json.dumps(res.to_dict(), indent=1, default=float), encoding="utf-8")


@rl_app.command("evaluate")
def rl_evaluate(
    policy: str = typer.Argument(
        None, help="(with --bench) SB3 .zip, ONNX .onnx, or Python policy 'file.py:name' / 'module:name'."
    ),
    bench: str = typer.Option(None, "--bench", help="Benchmark protocol: report vs all its baselines."),
    env_config: Path = typer.Option(None, "--env-config", help="(--bench) YAML giving the agent's observation/action."),
    extra: list[str] = typer.Option(None, "--extra", help="(--bench) extra baseline, e.g. gpf_b2 (repeatable)."),
    episode_slots: int = typer.Option(None, "--episode-slots", help="(--bench) shorter episodes (smoke tests)."),
    scenario: str = RlScenarioOpt,
    model: Path = typer.Option(None, "--model", "-m", help="SB3 checkpoint (.zip) to evaluate."),
    algo: str = typer.Option(None, "--algo", help="SB3 class of --model (inferred from the file name)."),
    baselines: str = typer.Option("rr,pf,max_ci", "--baselines", help="Schedulers to compare with."),
    seeds: str = typer.Option(
        None, "--seeds", help="Number of seeds (default 5); with --bench: eval | val | eval:5 | 1000-1004 | n."
    ),
    first_seed: int = typer.Option(1000, "--first-seed", help="First evaluation seed (training uses 0..999)."),
    reference: str = typer.Option(None, "--reference", help="Policy the paired differences refer to."),
    out: Path = typer.Option(None, "--out", "-o", help="Write the table (.md or .json); with --bench a folder."),
    as_json: bool = typer.Option(False, "--json"),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Evaluate a policy and baselines on the same seeds; with --bench, a full report vs all baselines.

    PT-BR: Avalia uma política e as referências nas mesmas sementes; com --bench, relatório completo contra todas.
    """
    from vektorran.studies.names import resolve_component

    if bench is not None or policy is not None:
        if bench is None or policy is None:
            raise _fail("give both the policy and --bench: vektor rl evaluate <model-or-policy> --bench <name>")
        from vektorran.cli.rl_tools import evaluate_bench

        evaluate_bench(policy, bench, seeds=seeds, env_config=env_config, out=out, algo=algo, name=None,
                       extra=extra, episode_slots=episode_slots)  # fmt: skip
        return
    seeds_n = int(seeds) if seeds else 5
    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl import evaluate
    from vektorran.rl.env import VektorRanEnv

    policy, name = None, None
    if model is not None:
        if not model.is_file():
            raise _fail(f"model file {model} not found")
        from vektorran.rl.sb3 import infer_algo, load_model

        try:
            policy = load_model(model, algo)
        except (ValueError, OSError, RuntimeError) as exc:
            raise _fail(f"cannot load {model}: {exc}")
        name = (algo or infer_algo(model) or "agent").upper()
    names = _baseline_names(baselines)
    if policy is None and not names:
        raise _fail("nothing to evaluate: give --model and/or --baselines")
    if reference is not None and reference not in names:
        reference = resolve_component("scheduler", reference) if reference != name else reference
    res = evaluate(
        policy,
        VektorRanEnv(**kw),
        name=name,
        baselines=names,
        seeds=range(first_seed, first_seed + seeds_n),
        reference=reference or (names[0] if names else None),
    )
    _write_eval(res, out, as_json)


@rl_app.command("record-dataset")
def rl_record_dataset(
    out: Path = typer.Option(..., "--out", "-o", help="Output file (.npz)."),
    scenario: str = RlScenarioOpt,
    behavior: str = typer.Option(
        "pf", "--behavior", "-b", help="Scheduler name, random_valid, pf_eps, or an SB3 .zip checkpoint."
    ),
    algo: str = typer.Option(None, "--algo", help="SB3 class when --behavior is a checkpoint."),
    episodes: int = typer.Option(5, "--episodes", help="Episodes to record."),
    first_seed: int = typer.Option(0, "--first-seed", help="Seed of the first episode."),
    epsilon: float = typer.Option(0.1, "--epsilon", help="Random-action probability for pf_eps."),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Record an offline-RL dataset (observations, actions, rewards, costs, masks).

    PT-BR: Grava um conjunto de dados de RL offline (observações, ações, recompensas, custos, máscaras).
    """
    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl.dataset import record_dataset
    from vektorran.rl.env import VektorRanEnv

    beh: Any = behavior
    if behavior.endswith(".zip"):
        from vektorran.rl.sb3 import load_model

        try:
            beh = load_model(behavior, algo)
        except (ValueError, OSError, RuntimeError) as exc:
            raise _fail(f"cannot load {behavior}: {exc}")
    elif behavior not in ("random_valid", "pf_eps"):
        beh = _baseline_names(behavior)[0]
    path = record_dataset(
        VektorRanEnv(**kw), beh, episodes, out, seeds=range(first_seed, first_seed + episodes), epsilon=epsilon
    )
    typer.echo(f"dataset written to {path}")


@rl_app.command("bench")
def rl_bench(
    scenario: str = typer.Option("drl_small", "--scenario", "-s", help="Scenario (name or YAML)."),
    n_envs: str = typer.Option("1,2,4,8", "--n-envs", "-n", help="Comma-separated numbers of parallel envs."),
    seconds: float = typer.Option(10.0, "--seconds", help="Measurement time per row."),
    backend: str = typer.Option("gymnasium", "--backend", help="gymnasium | sb3."),
    vectorization: str = typer.Option("auto", "--vectorization", help="auto | async | sync."),
    start_method: str = typer.Option(None, "--start-method", help="spawn | forkserver | fork."),
    as_json: bool = typer.Option(False, "--json"),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Environment throughput (env steps/s, random actions) with 1..N parallel envs.

    PT-BR: Vazão do ambiente (passos de ambiente/s, ações aleatórias) com 1..N ambientes paralelos.
    """
    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl.vec import bench_markdown, bench_vec_env

    if backend == "sb3":
        import importlib.util

        if importlib.util.find_spec("stable_baselines3") is None:
            raise _fail("--backend sb3 needs stable-baselines3: pip install 'vektorran[rl]'")

    try:
        ns = [int(x) for x in _split(n_envs)]
    except ValueError:
        raise _fail(f"--n-envs must be integers, got {n_envs!r}")
    if not ns or min(ns) < 1:
        raise _fail("--n-envs needs positive integers")
    scen = kw.pop("scenario")

    def show(r: dict[str, Any]) -> None:
        typer.echo(f"n_envs={r['n_envs']}: {r['steps_per_s']:.1f} env steps/s ({r['speedup']:.2f}x)", err=True)

    try:
        rows = bench_vec_env(scen, ns, seconds=seconds, backend=backend, vectorization=vectorization,
                             start_method=start_method, callback=show, **kw)  # fmt: skip
    except (ValueError, TypeError) as exc:
        raise _fail(str(exc))
    if as_json:
        typer.echo(json.dumps(rows, indent=2, default=float))
    else:
        typer.echo(bench_markdown(rows, f"{scen}: {backend}, {vectorization}"))


_rl_tools.register(rl_app)


def register(app: typer.Typer) -> None:
    """Add the ``rl`` group to the ``vektor`` app.

    PT-BR: Adiciona o grupo ``rl`` ao app ``vektor``.
    """
    app.add_typer(rl_app, name="rl")
