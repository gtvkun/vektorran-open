"""``vektor`` command line interface (typer + rich).

Commands: ``catalog``, ``show``, ``scenarios``, ``new``, ``test``, ``run``, ``compare``,
``sweep``, ``rl``, ``csi``, ``llm``, ``gui``, ``mcp``. The heavy lifting lives in :mod:`vektorran.studies`
(shared with the MCP server); this module only parses arguments and renders output.

Each command group lives in its own module (``inspect_cmds``, ``study_cmds``, ``dev_cmds``, ``rl_cmds``,
``csi_tools``, ``llm_cmds``, ``service_cmds``); heavy modules are imported only when a command runs, so
``vektor --help`` is fast.

PT-BR: Interface de linha de comando ``vektor`` (typer + rich).

Comandos: ``catalog``, ``show``, ``scenarios``, ``new``, ``test``, ``run``, ``compare``, ``sweep``, ``rl``,
``csi``, ``llm``, ``gui``, ``mcp``. O trabalho pesado fica em :mod:`vektorran.studies` (compartilhado com o
servidor MCP); este módulo interpreta apenas argumentos e renderiza a saída. A ajuda dos comandos segue
``VEKTORRAN_LANG`` (``pt`` mostra a parte PT-BR das docstrings).

Cada grupo de comandos fica no seu módulo (``inspect_cmds``, ``study_cmds``, ``dev_cmds``, ``rl_cmds``,
``csi_tools``, ``llm_cmds``, ``service_cmds``); os módulos pesados são importados apenas quando um comando é executado,
então o ``vektor --help`` é rápido.
"""

from __future__ import annotations

import inspect
import os
import sys

import typer

from vektorran.cli import csi_tools, dev_cmds, inspect_cmds, llm_cmds, rl_cmds, service_cmds, study_cmds

# EN: Names that lived in this module before the split (kept importable from ``vektorran.cli.main``).
# PT: Nomes que ficavam neste módulo antes da divisão (continuam importáveis de ``vektorran.cli.main``).
from vektorran.cli._common import STATUS_STYLE as STATUS_STYLE
from vektorran.cli._common import STATUSES as STATUSES
from vektorran.cli._common import AllowPluginsOpt as AllowPluginsOpt
from vektorran.cli._common import PluginOpt as PluginOpt
from vektorran.cli.dev_cmds import new_cmd as new_cmd
from vektorran.cli.dev_cmds import test_cmd as test_cmd
from vektorran.cli.inspect_cmds import catalog_cmd as catalog_cmd
from vektorran.cli.inspect_cmds import scenarios_cmd as scenarios_cmd
from vektorran.cli.inspect_cmds import show_cmd as show_cmd
from vektorran.cli.rl_cmds import RlEnvOpt as RlEnvOpt
from vektorran.cli.rl_cmds import RlScenarioOpt as RlScenarioOpt
from vektorran.cli.rl_cmds import RlSetOpt as RlSetOpt
from vektorran.cli.rl_cmds import rl_app as rl_app
from vektorran.cli.rl_cmds import rl_evaluate as rl_evaluate
from vektorran.cli.rl_cmds import rl_record_dataset as rl_record_dataset
from vektorran.cli.rl_cmds import rl_train as rl_train
from vektorran.cli.service_cmds import gui_cmd as gui_cmd
from vektorran.cli.service_cmds import mcp_app as mcp_app
from vektorran.cli.service_cmds import mcp_config as mcp_config
from vektorran.cli.service_cmds import mcp_main as mcp_main
from vektorran.cli.service_cmds import mcp_serve as mcp_serve
from vektorran.cli.study_cmds import compare_cmd as compare_cmd
from vektorran.cli.study_cmds import run_cmd as run_cmd
from vektorran.cli.study_cmds import sweep_cmd as sweep_cmd

app = typer.Typer(
    help="VektorRAN - open-source system-level simulator for 5G/6G RANs.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@app.callback()
def _root() -> None:
    """VektorRAN - open-source system-level simulator for 5G/6G RANs.

    PT-BR: VektorRAN - simulador em nível de sistema de código aberto para RANs 5G/6G.
    """
    for stream in (sys.stdout, sys.stderr):  # never crash on a legacy (cp1252) Windows console
        # PT: nunca quebrar num console Windows legado (cp1252)
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(errors="replace")
            except (ValueError, OSError):  # pragma: no cover
                pass


# EN: Registration order = order of ``vektor --help``.
# PT: Ordem de registro = ordem do ``vektor --help``.
inspect_cmds.register(app)  # catalog, show, scenarios
study_cmds.register(app)  # run, compare, sweep
dev_cmds.register(app)  # test, new
rl_cmds.register(app)  # rl ...
csi_tools.register(app)  # csi ...
llm_cmds.register(app)  # llm ...
service_cmds.register(app)  # gui, mcp ...


# ============================================================================ help language
# EN: Command help follows VEKTORRAN_LANG: "pt" shows the PT-BR part of each docstring, anything else the English
# part. Option help strings stay in English.
# PT: A ajuda dos comandos segue VEKTORRAN_LANG: "pt" mostra a parte PT-BR de cada docstring, qualquer outro valor
# a parte em inglês. Os textos de ajuda das opções continuam em inglês.
_GROUP_HELP_PT = {
    "rl": "Aprendizado por reforço: treinar / avaliar agentes SB3, gravar datasets (precisa de `rl`).",
    "mcp": "Servidor Model Context Protocol para clientes LLM (precisa do extra `mcp`).",
    "llm": "Projeto assistido por LLM: evoluir métricas de escalonamento, projetar recompensas DRL (mock offline).",
}


def _help_lang() -> str:
    """``"pt"`` if ``VEKTORRAN_LANG`` starts with ``pt`` (case-insensitive), else ``"en"``.

    PT-BR: ``"pt"`` se ``VEKTORRAN_LANG`` começar com ``pt`` (sem diferenciar maiúsculas), senão ``"en"``.
    """
    return "pt" if os.environ.get("VEKTORRAN_LANG", "").strip().lower().startswith("pt") else "en"


def _pick_help(doc: str | None, lang: str) -> str | None:
    """English or PT-BR half of a bilingual docstring (split at ``PT-BR:``).

    PT-BR: Metade em inglês ou em PT-BR de uma docstring bilíngue (dividida em ``PT-BR:``).
    """
    if not doc:
        return doc
    en, sep, pt = inspect.cleandoc(doc).partition("PT-BR:")
    return (pt if lang == "pt" and sep else en).strip()


def _localize_help(tapp: typer.Typer, lang: str) -> None:
    """Set the help of every command / group of ``tapp`` from its docstring in ``lang`` (recursive).

    PT-BR: Define a ajuda de todo comando / grupo de ``tapp`` a partir da sua docstring em ``lang`` (recursivo).
    """
    cb = tapp.registered_callback
    if cb is not None and cb.callback is not None:
        if cb.help is None:
            cb.help = _pick_help(cb.callback.__doc__, lang)
        if lang == "pt":
            tapp.info.help = _pick_help(cb.callback.__doc__, lang)
    for cmd in tapp.registered_commands:
        if cmd.help is None and cmd.callback is not None:
            cmd.help = _pick_help(cmd.callback.__doc__, lang)
    for grp in tapp.registered_groups:
        sub = grp.typer_instance
        if sub is None:
            continue
        if lang == "pt" and grp.name in _GROUP_HELP_PT:
            sub.info.help = _GROUP_HELP_PT[grp.name]
        _localize_help(sub, lang)


_localize_help(app, _help_lang())


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
