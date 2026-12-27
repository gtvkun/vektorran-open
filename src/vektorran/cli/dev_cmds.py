"""``vektor test`` and ``vektor new``: contract tests and scaffolding of components, scenarios and DRL projects.

PT-BR: ``vektor test`` e ``vektor new``: testes de contrato e scaffolding de componentes, cenários e projetos
DRL.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from vektorran.cli._common import (
    PluginOpt,
    _console,
    _fail,
    _load_plugins,
    _parse_sets,
    escape,
)

if TYPE_CHECKING:  # pragma: no cover
    pass


# ============================================================================ test
def test_cmd(
    kind: str = typer.Argument(..., help="Component kind."),
    name: str = typer.Argument(..., help="Component name."),
    plugin: list[str] = PluginOpt,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the contract tests of a component and suggest a status upgrade.

    PT-BR: Executa os testes de contrato de um componente e sugere uma promoção de status.
    """
    from vektorran.core import registry
    from vektorran.studies.names import StudyError, resolve_component
    from vektorran.testing.contracts import run_contracts

    _load_plugins(plugin)
    try:
        name = resolve_component(kind, name)
    except StudyError as exc:
        raise _fail(str(exc))
    card = registry.get_card(kind, name)
    missing = registry.missing_extra(card.requires_extra)
    if missing:
        typer.echo(
            f"skipped: {kind}/{name} needs the extra [{card.requires_extra}] ({', '.join(missing)} not installed)"
        )
        return
    results = run_contracts(kind, name)
    failed = [r for r in results if not r.passed and r.severity == "required"]
    warned = [r for r in results if not r.passed and r.severity != "required"]
    passed = len(results) - len(failed) - len(warned)
    suggestion = _status_suggestion(card.status, not failed)
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "component": card.ref,
                    "status": card.status,
                    "passed": passed,
                    "failed": len(failed),
                    "warnings": len(warned),
                    "suggested_status": suggestion[0],
                    "results": [str(r) for r in results],
                },
                indent=2,
            )
        )
    else:
        con = _console()
        for r in results:
            style = "green" if r.passed else ("red" if r.severity == "required" else "yellow")
            con.print(f"[{style}]{escape(str(r))}[/]", soft_wrap=True, markup=True)
        con.print(f"\n{passed} passed, {len(failed)} failed, {len(warned)} warnings")
        con.print(suggestion[1])
    if failed:
        raise typer.Exit(1)


def _status_suggestion(current: str, ok: bool) -> tuple[str, str]:
    if not ok:
        return current, f"status stays '{current}': fix the failing required contracts first."
    if current == "experimental":
        return "tested", (
            "status upgrade suggested: experimental -> tested (all required contracts pass). "
            "Set status='tested' in the @register card. 'validated' additionally needs a human "
            "review against a published reference."
        )
    return current, f"status '{current}' confirmed (all required contracts pass)."


# ============================================================================ new
def new_cmd(
    kind: str = typer.Argument(..., help="Component kind, 'scenario', or 'drl-scheduler'."),
    project: str = typer.Argument(None, help="(drl-scheduler) project name (lower_snake_case)."),
    base: str = typer.Option(None, "--from", help="Catalog component (or scenario) to derive from."),
    name: str = typer.Option(None, "--name", help="Name of the new component/scenario (lower_snake_case)."),
    bench: str = typer.Option("bench_fullbuffer_7_v2", "--bench", help="(drl-scheduler) benchmark to extend."),
    force: bool = typer.Option(False, "--force", help="(drl-scheduler) overwrite a non-empty folder."),
    directory: Path = typer.Option(Path("."), "--dir", help="Where to create the files."),
    sets: list[str] = typer.Option(None, "--set", help="(scenario) overrides written into the new YAML."),
    description: str = typer.Option("", "--description", help="(scenario) description."),
    plugin: list[str] = PluginOpt,
) -> None:
    """Create a component folder, a derived scenario, or a DRL-scheduler project (drl-scheduler <name>).

    PT-BR: Cria uma pasta de componente, um cenário derivado ou um projeto de escalonador DRL (drl-scheduler <nome>).
    """
    from vektorran.core import registry
    from vektorran.studies.names import StudyError, check_kind, resolve_component

    if kind in ("drl-scheduler", "drl_scheduler"):
        from vektorran.cli.rl_tools import new_drl_scheduler

        if not (project or name):
            raise _fail("give the project name: vektor new drl-scheduler <name>")
        new_drl_scheduler(project or name, directory, bench, force)
        return
    if base is None or name is None:
        raise _fail("--from and --name are required (or use: vektor new drl-scheduler <name>)")
    _load_plugins(plugin)
    if kind == "scenario":
        from vektorran.cli.scaffold import generate_scenario

        try:
            path = generate_scenario(base, name, directory, _parse_sets(sets), description)
        except (StudyError, ValueError, FileExistsError) as exc:
            raise _fail(str(exc))
        typer.echo(f"created scenario: {path}")
        typer.echo(f"\nnext: edit it, then `vektor run {path} --slots 200`")
        return
    from vektorran.cli.scaffold import generate

    try:
        check_kind(kind)
        base = resolve_component(kind, base)
        files = generate(kind, base, name, directory)
    except StudyError as exc:
        msg = str(exc)
        if "kind" in msg:
            msg += " (or 'scenario')"
        raise _fail(msg)
    except (ValueError, FileExistsError, registry.UnknownComponentError) as exc:
        raise _fail(str(exc))
    for k, p in files.items():
        typer.echo(f"created {k}: {p}")
    folder = files["module"].parent
    typer.echo(f"\nnext: edit {files['module'].name}, then run `pytest {folder}`")


def register(app: typer.Typer) -> None:
    """Add these commands to the ``vektor`` app (in the order of ``vektor --help``).

    PT-BR: Adiciona estes comandos ao app ``vektor`` (na ordem do ``vektor --help``).
    """
    app.command("test")(test_cmd)
    app.command("new")(new_cmd)
