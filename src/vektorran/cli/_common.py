"""Shared options and helpers of the ``vektor`` commands (console, errors, plugins, tables).

Everything heavy (registry, studies, NumPy, pydantic) is imported inside the functions, so that building the
command tree (``vektor --help``) stays cheap.

PT-BR: Opções e auxiliares compartilhados dos comandos do ``vektor`` (console, erros, plugins, tabelas).

Tudo o que é pesado (registry, estudos, NumPy, pydantic) é importado dentro das funções, para que montar a árvore de
comandos (``vektor --help``) continue barato.
"""

from __future__ import annotations

import math
import os
from typing import Any

import typer

PluginOpt = typer.Option(None, "--plugin", "-p", help="Module or .py file with extra components (repeatable).")
AllowPluginsOpt = typer.Option(
    False,
    "--allow-plugins",
    help="Trust every `plugins:` entry of the scenario files (default: only .py files in the scenario's folder).",
)
STATUSES = ("validated", "tested", "experimental")
STATUS_STYLE = {"validated": "green", "tested": "cyan", "experimental": "yellow"}


# ============================================================================ helpers / auxiliares
def escape(markup: str) -> str:
    """:func:`rich.markup.escape`, imported on first use.

    PT-BR: :func:`rich.markup.escape`, importado no primeiro uso.
    """
    from rich.markup import escape as _escape

    return _escape(markup)


def _console(stderr: bool = False) -> Any:
    from rich.console import Console

    probe = Console(stderr=stderr)
    width = None if probe.is_terminal else 200
    return Console(stderr=stderr, width=width, soft_wrap=False, highlight=False)


def _fail(msg: str, code: int = 2) -> typer.Exit:
    """Print an error to stderr and return the Exit to raise.

    PT-BR: Imprime um erro em stderr e devolve o Exit a ser levantado.
    """
    _console(stderr=True).print(f"[bold red]error:[/] {escape(msg)}", markup=True, soft_wrap=True)
    return typer.Exit(code)


def _allow_plugins(allow: bool) -> None:
    """``--allow-plugins``: make ``allow_plugins=True`` the default of this process and of its workers.

    PT-BR: ``--allow-plugins``: torna ``allow_plugins=True`` o padrão deste processo e dos seus workers.
    """
    if allow:
        from vektorran.core.config import ALLOW_PLUGINS_ENV

        os.environ[ALLOW_PLUGINS_ENV] = "1"


def _load_plugins(plugins: list[str] | None) -> None:
    from vektorran.core import registry

    for p in plugins or []:
        try:
            registry.import_path(p)
        except Exception as exc:
            raise _fail(f"cannot load plugin {p!r}: {exc}")


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4g}"
    return "" if v is None else str(v)


def _rich_table(rows: list[dict[str, Any]], cols: list[str], title: str | None = None) -> Any:
    from rich.table import Table
    from rich.text import Text

    t = Table(title=title, show_lines=False, header_style="bold")
    for c in cols:
        t.add_column(c, overflow="fold")
    for r in rows:
        t.add_row(*[Text(_fmt(r.get(c, ""))) for c in cols])
    return t


def _parse_sets(sets: list[str] | None) -> dict[str, Any]:
    from vektorran.studies import StudyError, parse_sets

    try:
        return parse_sets(sets)
    except StudyError as exc:
        raise typer.BadParameter(str(exc))


def _split(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _study_error(exc: Exception) -> typer.Exit:
    return _fail(str(exc))


def _scenario_names() -> list[str]:
    from vektorran.core.config import list_scenarios

    return list_scenarios()
