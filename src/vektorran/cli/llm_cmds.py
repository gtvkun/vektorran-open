"""``vektor llm``: LLM-assisted design loops (``docs/specs/llm_design.md``).

* ``evolve-scheduler`` — FunSearch-style evolution of a scheduling metric ``metric(v)``.
* ``design-reward`` — Eureka-style design of a DRL reward term (needs the ``rl`` extra).
* ``show`` / ``export`` — inspect a run's program database / export the best scheduler as a component.

``--provider mock`` (default) is offline and deterministic; ``anthropic`` needs the ``llm`` extra and
``ANTHROPIC_API_KEY`` (or an ``ant auth login`` profile); ``openai`` talks to any OpenAI-compatible server
(``--base-url`` for Ollama / vLLM). Generated code runs only in the subprocess sandbox.

PT-BR: ``vektor llm``: laços de projeto assistidos por LLM (``docs/specs/llm_design.md``).

* ``evolve-scheduler`` — evolução no estilo FunSearch de uma métrica de escalonamento ``metric(v)``.
* ``design-reward`` — projeto no estilo Eureka de um termo de recompensa DRL (precisa do extra ``rl``).
* ``show`` / ``export`` — inspeciona o banco de programas de uma execução / exporta o melhor escalonador como
  componente.

``--provider mock`` (padrão) é offline e determinístico; ``anthropic`` precisa do extra ``llm`` e de
``ANTHROPIC_API_KEY`` (ou de um perfil do ``ant auth login``); ``openai`` fala com qualquer servidor compatível
com a OpenAI (``--base-url`` para Ollama / vLLM). O código gerado é executado apenas no sandbox em subprocesso.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from vektorran.cli._common import _fail, _parse_sets, _split

llm_app = typer.Typer(help="LLM-assisted design: evolve scheduling metrics, design DRL rewards (mock offline).")

ProviderOpt = typer.Option("mock", "--provider", help="mock (offline) | anthropic | openai (OpenAI-compatible).")
ModelOpt = typer.Option(None, "--model", help="Model id (anthropic default: claude-opus-5-6).")
BaseUrlOpt = typer.Option(None, "--base-url", help="OpenAI-compatible base URL, e.g. http://localhost:11434/v1.")
KeyEnvOpt = typer.Option(None, "--api-key-env", help="Env var holding the key (openai; default OPENAI_API_KEY).")
EffortOpt = typer.Option("high", "--effort", help="anthropic effort: low | medium | high | xhigh | max.")
MaxCallsOpt = typer.Option(None, "--max-calls", help="Budget: maximum LLM calls in this invocation.")
MaxTokensOpt = typer.Option(None, "--max-tokens", help="Budget: maximum tokens (input + output) in this invocation.")
MaxWallOpt = typer.Option(None, "--max-wall-s", help="Budget: wall-time limit [s] (LLM calls + evaluations).")
JsonOpt = typer.Option(False, "--json", help="Print the summary as JSON.")


def _client(provider: str, model: str | None, base_url: str | None, key_env: str | None, effort: str, seed: int) -> Any:
    from vektorran.llm.client import LLMError, make_client

    try:
        return make_client(provider, model, base_url=base_url, api_key_env=key_env, effort=effort, seed=seed)
    except LLMError as exc:
        raise _fail(str(exc))


def _budget(max_calls: int | None, max_tokens: int | None, max_wall_s: float | None) -> Any:
    from vektorran.llm.client import Budget

    return Budget(max_calls=max_calls, max_tokens=max_tokens, wall_time_s=max_wall_s)


def _weights(spec: str, what: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in _split(spec):
        k, sep, v = item.partition("=")
        try:
            out[k.strip()] = float(v) if sep else 1.0
        except ValueError:
            raise typer.BadParameter(f"{what}: {item!r} is not KPI=weight")
    if not out:
        raise typer.BadParameter(f"{what}: give at least one KPI")
    return out


def _ints(spec: str, what: str) -> list[int]:
    try:
        return [int(x) for x in _split(spec)]
    except ValueError:
        raise typer.BadParameter(f"{what}: comma-separated integers expected")


def _echo(msg: str) -> None:
    typer.echo(msg, err=True)


def _report(summary: dict[str, Any], as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(summary, indent=2, default=str))
        return
    typer.echo(f"run folder: {summary['run_dir']}")
    typer.echo(f"stopped: {summary['stopped']}")
    typer.echo("programs: " + ", ".join(f"{k} {v}" for k, v in sorted(summary["programs"].items())))
    u = summary["usage_this_run"]
    typer.echo(f"LLM usage (this run): {u['calls']} calls, {u['tokens']} tokens, {u['elapsed_s']:.0f} s")
    b = summary.get("best")
    if b:
        typer.echo(f"best: #{b['id']} {b['name']} score {b['score']:+.4f}")


@llm_app.command("evolve-scheduler")
def evolve_cmd(
    run_dir: Path = typer.Option(Path("runs/llm_evolve"), "--run-dir", "-o", help="Run folder (resumed if it exists)."),
    provider: str = ProviderOpt,
    model: str = ModelOpt,
    base_url: str = BaseUrlOpt,
    api_key_env: str = KeyEnvOpt,
    effort: str = EffortOpt,
    scenario: str = typer.Option("minimal", "--scenario", "-s", help="Evaluation scenario."),
    seeds: str = typer.Option("1,2,3", "--seeds", help="Evaluation seeds (paired with PF)."),
    slots: int = typer.Option(200, "--slots", help="Slots per evaluation run."),
    sets: list[str] = typer.Option(None, "--set", help="Scenario override, e.g. traffic=full_buffer (repeatable)."),
    objective: str = typer.Option(
        "p5_ue_tput_mbps=1,mean_ue_tput_mbps=1", "--objective", help="KPI=weight list (run summary keys)."
    ),
    generations: int = typer.Option(
        3, "--generations", help="Generations (total proposals = generations x candidates)."
    ),
    candidates: int = typer.Option(2, "--candidates", help="Proposals (LLM calls) per generation."),
    top_k: int = typer.Option(2, "--top-k", help="Parents shown to the LLM."),
    crossover_rate: float = typer.Option(0.3, "--crossover-rate", help="Probability of a crossover proposal."),
    seed: int = typer.Option(0, "--seed", help="Seed of the operator choice (and of the mock)."),
    contracts: bool = typer.Option(True, "--contracts/--no-contracts", help="Run scheduler contract tests first."),
    timeout_s: float = typer.Option(300.0, "--timeout", help="Sandbox timeout per process [s]."),
    workers: int = typer.Option(2, "--workers", help="Sandboxed runs in parallel."),
    max_calls: int = MaxCallsOpt,
    max_tokens: int = MaxTokensOpt,
    max_wall_s: float = MaxWallOpt,
    export: str = typer.Option(None, "--export", help="At the end, export the best program as component NAME."),
    export_dir: Path = typer.Option(Path("."), "--export-dir", help="Folder for --export."),
    as_json: bool = JsonOpt,
) -> None:
    """Evolve a scheduling metric with an LLM (FunSearch-style), scored vs PF in the sandbox.

    PT-BR: Evolui uma métrica de escalonamento com um LLM (estilo FunSearch), pontuada vs PF no sandbox.
    """
    from vektorran.llm.evolve import EvolveConfig, SchedulerEvalConfig, evolve_scheduler, export_scheduler
    from vektorran.studies import StudyError
    from vektorran.studies.names import normalize_overrides, resolve_scenario

    try:
        resolve_scenario(scenario)
        overrides = normalize_overrides(_parse_sets(sets))
    except StudyError as exc:
        raise _fail(str(exc))
    ev = SchedulerEvalConfig(
        scenario=scenario,
        seeds=_ints(seeds, "--seeds"),
        slots=slots,
        overrides=dict(overrides),
        objective=_weights(objective, "--objective"),
        contracts=contracts,
        timeout_s=timeout_s,
        workers=workers,
    )
    cfg = EvolveConfig(generations, candidates, top_k, crossover_rate, seed, eval=ev)
    client = _client(provider, model, base_url, api_key_env, effort, seed)
    try:
        summary = evolve_scheduler(cfg, client, run_dir, _budget(max_calls, max_tokens, max_wall_s), progress=_echo)
    except (ValueError, RuntimeError) as exc:
        raise _fail(str(exc))
    if export:
        try:
            files = export_scheduler(run_dir, export, export_dir)
        except (ValueError, FileExistsError) as exc:
            raise _fail(f"export: {exc}")
        summary["exported"] = {k: str(v) for k, v in files.items()}
    _report(summary, as_json)
    if export and not as_json:
        typer.echo(f"exported: {summary['exported']['module']}")


@llm_app.command("design-reward")
def reward_cmd(
    objective_text: str = typer.Argument(..., help="Natural-language objective given to the LLM."),
    run_dir: Path = typer.Option(Path("runs/llm_reward"), "--run-dir", "-o", help="Run folder (resumed if it exists)."),
    provider: str = ProviderOpt,
    model: str = ModelOpt,
    base_url: str = BaseUrlOpt,
    api_key_env: str = KeyEnvOpt,
    effort: str = EffortOpt,
    scenario: str = typer.Option("drl_fullbuffer", "--scenario", "-s", help="Scenario with an `rl:` section."),
    kpis: str = typer.Option(
        "tput_p5_mbps=1,tput_mean_mbps=1", "--kpis", help="Fitness: KPI=weight (episode metrics)."
    ),
    algo: str = typer.Option("custom", "--algo", help="custom (scaffold TorchDDPG) | ddpg | td3 | sac | ppo."),
    steps: int = typer.Option(2000, "--steps", help="Training steps per candidate."),
    episode_slots: int = typer.Option(100, "--episode-slots", help="Slots per episode."),
    warmup_slots: int = typer.Option(20, "--warmup-slots", help="Warm-up slots per episode."),
    train_seeds: int = typer.Option(8, "--train-seeds", help="Training seeds 0..N-1 (cycled)."),
    eval_seeds: str = typer.Option("1000,1001", "--eval-seeds", help="Evaluation seeds (paired with PF)."),
    iterations: int = typer.Option(3, "--iterations", help="Eureka iterations."),
    samples: int = typer.Option(2, "--samples", help="Candidates (LLM calls) per iteration."),
    env_doc: Path = typer.Option(None, "--env-doc", help="Extra environment/observation notes for the prompt."),
    seed: int = typer.Option(0, "--seed", help="Seed of the agent (and of the mock)."),
    contracts: bool = typer.Option(True, "--contracts/--no-contracts", help="Run reward contract tests first."),
    timeout_s: float = typer.Option(1800.0, "--timeout", help="Sandbox timeout per training [s]."),
    max_calls: int = MaxCallsOpt,
    max_tokens: int = MaxTokensOpt,
    max_wall_s: float = MaxWallOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Design a DRL reward term with an LLM (Eureka-style): short sandboxed trainings, reflection.

    PT-BR: Projeta um termo de recompensa DRL com um LLM (estilo Eureka): execuções curtas de treinamento no sandbox,
    reflexão.
    """
    from vektorran.core import registry

    miss = registry.missing_extra("rl")
    if miss:
        raise _fail(f"design-reward needs the extra [rl] ({', '.join(miss)} missing): pip install 'vektorran[rl]'", 1)
    from vektorran.llm.reward import ALGOS, RewardDesignConfig, RewardEvalConfig, design_reward

    if algo not in ALGOS:
        raise _fail(f"--algo must be one of {', '.join(ALGOS)}")
    ev = RewardEvalConfig(
        scenario=scenario,
        algo=algo,
        steps=steps,
        episode_slots=episode_slots,
        warmup_slots=warmup_slots,
        train_seeds=list(range(max(1, train_seeds))),
        eval_seeds=_ints(eval_seeds, "--eval-seeds"),
        objective=_weights(kpis, "--kpis"),
        seed=seed,
        contracts=contracts,
        timeout_s=timeout_s,
    )
    cfg = RewardDesignConfig(objective_text, iterations, samples, eval=ev)
    client = _client(provider, model, base_url, api_key_env, effort, seed)
    doc = env_doc.read_text(encoding="utf-8") if env_doc else ""
    try:
        summary = design_reward(
            cfg, client, run_dir, _budget(max_calls, max_tokens, max_wall_s), env_doc=doc, progress=_echo
        )
    except (ValueError, RuntimeError) as exc:
        raise _fail(str(exc))
    _report(summary, as_json)
    if summary.get("best") and not as_json:
        typer.echo(f"best reward plugin: {summary['best']['plugin']} (reward name {summary['best']['name']})")


@llm_app.command("show")
def show_cmd(
    run_dir: Path = typer.Argument(..., help="Run folder of evolve-scheduler / design-reward."),
    top: int = typer.Option(10, "--top", help="Rows to show (best first)."),
    source: int = typer.Option(None, "--source", help="Print the source (and reflection) of program ID."),
    as_json: bool = typer.Option(False, "--json", help="Dump the whole database as JSON."),
) -> None:
    """Show the programs of a run (best first), or one program's source.

    PT-BR: Mostra os programas de uma execução (melhor primeiro), ou o código de um programa.
    """
    from vektorran.cli._common import _console, _rich_table
    from vektorran.llm.db import ProgramDB

    path = run_dir / "programs.sqlite"
    if not path.is_file():
        raise _fail(f"no program database in {run_dir}")
    with ProgramDB(path) as db:
        if as_json:
            typer.echo(json.dumps(db.to_json(), indent=2, default=str))
            return
        if source is not None:
            try:
                rec = db.get(source)
            except KeyError:
                raise _fail(f"no program #{source}")
            typer.echo(rec.source)
            if rec.reflection:
                typer.echo(rec.reflection)
            if rec.error:
                typer.echo(f"error: {rec.error}")
            return
        loop = db.get_meta("loop", "?")
        best = db.top(top)
        others = [r for r in db.all() if r.status != "ok"]
        usage = db.get_meta("usage", {})
    rows = [
        {
            "id": r.id,
            "gen": r.generation,
            "op": r.operator,
            "name": r.name,
            "score": r.score,
            "parents": ",".join(map(str, r.parents)),
            "llm": r.llm,
        }
        for r in best
    ]
    con = _console()
    con.print(_rich_table(rows, ["id", "gen", "op", "name", "score", "parents", "llm"], title=f"{loop}: best programs"))
    if others:
        counts: dict[str, int] = {}
        for r in others:
            counts[r.status] = counts.get(r.status, 0) + 1
        typer.echo("not scored: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if usage:
        typer.echo(f"LLM usage (all runs): {usage.get('calls', 0)} calls, {usage.get('tokens', 0)} tokens")


@llm_app.command("export")
def export_cmd(
    run_dir: Path = typer.Argument(..., help="Run folder of evolve-scheduler."),
    name: str = typer.Argument(..., help="Name of the new scheduler component (lower_snake_case)."),
    out: Path = typer.Option(Path("."), "--out", "-o", help="Parent folder of the component folder."),
    program_id: int = typer.Option(None, "--id", help="Program to export (default: the best)."),
) -> None:
    """Export an evolved metric as a scheduler component folder (``vektor new`` layout).

    PT-BR: Exporta uma métrica evoluída como pasta de componente de escalonador (layout do ``vektor new``).
    """
    from vektorran.llm.evolve import export_scheduler

    if not (run_dir / "programs.sqlite").is_file():
        raise _fail(f"no program database in {run_dir}")
    try:
        files = export_scheduler(run_dir, name, out, program_id)
    except (ValueError, FileExistsError, KeyError) as exc:
        raise _fail(str(exc))
    for k, p in files.items():
        typer.echo(f"{k}: {p}")
    typer.echo(f"next: pytest {files['module'].parent}  |  vektor compare --scenario {files['example']}")


def register(app: typer.Typer) -> None:
    """Add the ``llm`` group to the ``vektor`` app.

    PT-BR: Adiciona o grupo ``llm`` ao app ``vektor``.
    """
    app.add_typer(llm_app, name="llm")
