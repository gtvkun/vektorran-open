"""CLI back-ends for DRL-scheduler development (used by ``vektor new drl-scheduler``,
``vektor rl evaluate <policy> --bench`` and ``vektor rl inspect``).

PT-BR: Implementações da CLI para desenvolvimento de escalonadores DRL (usadas por ``vektor new
drl-scheduler``, ``vektor rl evaluate <política> --bench`` e ``vektor rl inspect``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

__all__ = ["evaluate_bench", "new_drl_scheduler", "register"]


def _fail(msg: str) -> typer.Exit:
    typer.echo(f"error: {msg}", err=True)
    return typer.Exit(2)


def new_drl_scheduler(name: str, directory: Path, bench: str, force: bool = False, author: str = "") -> Path:
    """Generate the project and print the next steps.

    PT-BR: Gera o projeto e mostra os próximos passos.
    """
    from vektorran.cli.drl_scaffold import generate_drl_project

    try:
        root = generate_drl_project(name, directory, bench=bench, author=author, force=force)
    except (ValueError, FileExistsError) as exc:
        raise _fail(str(exc))
    typer.echo(f"created DRL scheduler project: {root}")
    for f in sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()):
        typer.echo(f"  {f}")
    typer.echo(
        f"\nnext:\n  cd {root}\n  pytest tests              # contract tests\n"
        "  python train.py --quick   # 1-2 min smoke run\n"
        f"  python evaluate.py runs/ddpg_s0_quick/best_model.zip --quick"
    )
    return root


def _seeds_arg(seeds: str | None) -> Any:
    if seeds is None:
        return "eval"
    return int(seeds) if seeds.isdigit() else seeds


def evaluate_bench(
    policy: str,
    bench: str,
    *,
    seeds: str | None,
    env_config: Path | None,
    out: Path | None,
    algo: str | None,
    name: str | None,
    extra: list[str] | None,
    episode_slots: int | None,
) -> Any:
    """``vektor rl evaluate <policy> --bench <bench>``: paired report vs every baseline.

    PT-BR: ``vektor rl evaluate <política> --bench <bench>``: relatório pareado contra todas as referências.
    """
    from vektorran.rl.harness import evaluate_on_bench

    p = Path(policy)
    if p.suffix.lower() in (".zip", ".onnx") and not p.is_file():
        raise _fail(f"model file {p} not found")
    out = out or Path("eval") / f"{p.stem if p.suffix else policy.rpartition(':')[2]}_{bench}"
    try:
        rep = evaluate_on_bench(
            policy,
            bench,
            name=name,
            seeds=_seeds_arg(seeds),
            env_config=env_config,
            extra_baselines=extra or (),
            out=out,
            algo=algo,
            episode_slots=episode_slots,
            progress=lambda m: typer.echo(m, err=True),
        )
    except (ValueError, OSError, ImportError, AttributeError, KeyError) as exc:
        raise _fail(f"cannot evaluate {policy!r}: {exc}")
    typer.echo(rep.markdown)
    typer.echo(f"wrote {', '.join(rep.files.values())}", err=True)
    return rep


def register(rl_app: typer.Typer) -> None:
    """Add ``vektor rl inspect`` to the ``rl`` group.

    PT-BR: Acrescenta ``vektor rl inspect`` ao grupo ``rl``.
    """

    @rl_app.command("inspect")
    def rl_inspect(
        scenario: str = typer.Argument(..., help="Scenario name or YAML with an `rl:` section (e.g. env.yaml)."),
        policy: str = typer.Option("random", "--policy", help="random | neutral | SB3 .zip | .onnx | file.py:name"),
        steps: int = typer.Option(50, "--steps", help="Decisions to inspect."),
        seed: int = typer.Option(0, "--seed"),
        episode_slots: int = typer.Option(None, "--episode-slots", help="Shorter episodes (faster)."),
        dump: Path = typer.Option(None, "--dump", help="Write the per-step rows to this CSV."),
        decompose: bool = typer.Option(True, "--decompose/--no-decompose", help="Reward per term vs PF and random."),
    ) -> None:
        """Debug an RL environment: observation statistics, reward terms, problems, action sensitivity.

        PT-BR: Depura um ambiente de RL: estatísticas da observação, termos, problemas, sensibilidade da ação.
        """

        import csv

        from vektorran.rl.debug import action_sensitivity, inspect_env, reward_decomposition
        from vektorran.rl.env import VektorRanEnv

        kw: dict[str, Any] = {}
        if episode_slots:
            kw = {"episode_slots": int(episode_slots), "warmup_slots": min(int(episode_slots), 50)}
        pol: Any = policy
        if policy not in ("random", "neutral"):
            from vektorran.rl.harness import load_any_policy

            pol = load_any_policy(policy)[0]
        try:
            env = VektorRanEnv(scenario, **kw)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise _fail(str(exc))
        ins = inspect_env(env, policy=pol, steps=steps, seed=seed)
        typer.echo(ins.to_text())
        sens = action_sensitivity(env, n_states=min(steps, 20), seed=seed)
        typer.echo(
            f"\naction sensitivity: {100 * sens['changed_fraction']:.0f} % of random actions change the allocation "
            f"({100 * sens['rb_changed']:.0f} % of RBs on average)"
        )
        if sens["changed_fraction"] == 0:
            typer.echo("  -> the agent cannot influence the scheduler: check the action mapping")
        if decompose:
            pols: dict[str, Any] = {"proportional_fair": "proportional_fair", "random": "random"}
            if policy not in ("random", "neutral"):
                pols = {"policy": pol, **pols}
            rows = reward_decomposition(env, pols, seed=seed)
            terms = [k for k in rows[0] if k not in ("policy", "return")]
            typer.echo("\nreturn per term (one episode, weighted):")
            typer.echo(f"{'policy':<20}{'return':>10}" + "".join(f"{t[:12]:>13}" for t in terms))
            for r in rows:
                typer.echo(f"{r['policy'][:19]:<20}{r['return']:>10.3f}" + "".join(f"{r[t]:>13.3f}" for t in terms))
        if dump is not None:
            dump.parent.mkdir(parents=True, exist_ok=True)
            with open(dump, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(ins.rows[0]))
                w.writeheader()
                w.writerows(ins.rows)
            typer.echo(f"wrote {dump}", err=True)
