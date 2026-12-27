"""``vektor gui`` and ``vektor mcp``: the graphical interface and the MCP server (optional extras).

PT-BR: ``vektor gui`` e ``vektor mcp``: a interface gráfica e o servidor MCP (extras opcionais).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from vektorran.cli._common import (
    AllowPluginsOpt,
    _allow_plugins,
    _fail,
)

if TYPE_CHECKING:  # pragma: no cover
    pass


# ============================================================================ gui / mcp
def gui_cmd(
    port: int = typer.Option(5006, "--port", help="HTTP port."),
    show: bool = typer.Option(True, "--show/--no-show", help="Open a browser window."),
    workspace: Path = typer.Option(
        None, "--workspace", help="Folder for scenarios/results/components (default ./vektor_workspace)."
    ),
    allow_plugins: bool = AllowPluginsOpt,
    lang: str = typer.Option(
        None,
        "--lang",
        help="Interface language: en (default) or pt (pt-BR). Also $VEKTOR_LANG; ?lang= in the URL overrides it.",
    ),
) -> None:
    """Start the graphical interface (needs the `gui` extra).

    PT-BR: Inicia a interface gráfica (requer o extra `gui`).
    """
    from vektorran.core import registry
    from vektorran.gui.i18n import normalize_lang

    code = normalize_lang(lang)
    if lang is not None and code is None:
        raise _fail(f"unknown --lang {lang!r}: use en or pt (pt-BR)", 2)
    _allow_plugins(allow_plugins)
    miss = registry.missing_extra("gui")
    if miss:
        raise _fail(
            f"the GUI needs the optional extra [gui] ({', '.join(miss)} missing): pip install 'vektorran[gui]'", 1
        )
    try:
        from vektorran.gui.app import serve
    except ImportError as exc:
        raise _fail(f"the GUI is not available in this installation ({exc})", 1)
    serve(port=port, show=show, workspace=workspace, lang=code)


mcp_app = typer.Typer(help="Model Context Protocol server for LLM clients (needs the `mcp` extra).")


def _mcp_missing() -> typer.Exit | None:
    from vektorran.core import registry

    miss = registry.missing_extra("mcp")
    if miss:
        return _fail(
            f"the MCP server needs the optional extra [mcp] ({', '.join(miss)} missing): pip install 'vektorran[mcp]'",
            1,
        )
    return None


@mcp_app.callback(invoke_without_command=True)
def mcp_main(ctx: typer.Context) -> None:
    """Without a subcommand: `vektor mcp` = `vektor mcp serve`.

    PT-BR: Sem subcomando: `vektor mcp` = `vektor mcp serve`.
    """
    if ctx.invoked_subcommand is None:
        mcp_serve()


@mcp_app.command("serve")
def mcp_serve(
    transport: str = typer.Option("stdio", "--transport", help="stdio | http (streamable HTTP on 127.0.0.1)."),
    workspace: Path = typer.Option(
        None, "--workspace", help="Folder for scenarios/runs/components (default ~/.vektorran/workspace)."
    ),
    max_workers: int = typer.Option(2, "--max-workers", help="Simulation processes."),
    port: int = typer.Option(8765, "--port", help="Port for --transport http."),
) -> None:
    """Start the MCP server (stdio by default).

    PT-BR: Inicia o servidor MCP (stdio por default).
    """
    from vektorran.studies.names import did_you_mean

    err = _mcp_missing()
    if err is not None:
        raise err
    if transport not in ("stdio", "http"):
        raise _fail(f"unknown transport {transport!r}.{did_you_mean(transport, ['stdio', 'http'])}")
    from vektorran.mcp.server import serve

    serve(transport=transport, workspace=workspace, max_workers=max_workers, port=port)


@mcp_app.command("config")
def mcp_config(
    workspace: Path = typer.Option(None, "--workspace", help="Workspace folder to put in the config."),
) -> None:
    """Print a `.mcp.json` / Claude Desktop snippet that starts this server.

    PT-BR: Imprime um trecho de `.mcp.json` / Claude Desktop que inicia este servidor.
    """
    from vektorran.mcp.config import client_config

    typer.echo(json.dumps(client_config(workspace), indent=2))


def register(app: typer.Typer) -> None:
    """Add these commands to the ``vektor`` app (in the order of ``vektor --help``).

    PT-BR: Adiciona estes comandos ao app ``vektor`` (na ordem do ``vektor --help``).
    """
    app.command("gui")(gui_cmd)
    app.add_typer(mcp_app, name="mcp")
