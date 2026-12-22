"""Limits, workspace layout and client configuration of the MCP server (no ``mcp`` import).

PT-BR: Limites, layout do workspace e configuração de cliente do servidor MCP (sem import de ``mcp``).
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SAFE_NAME = re.compile(r"^[a-z0-9_-]{1,64}$")


@dataclass
class Limits:
    """Compute/size budget (llm_mcp.md §5). Every limit applies per tool call unless noted.

    PT-BR: Orçamento de computação/tamanho (llm_mcp.md §5). Todo limite vale por chamada de ferramenta, salvo indicação.
    """

    max_slots_per_run: int = 1_000_000
    max_ues: int = 2_000
    max_cells: int = 200
    max_seeds: int = 20
    max_runs_per_call: int = 50
    max_total_cpu_s_per_session: float = 3600.0
    max_unit_cost: float = 5e10  # sum over runs of cells * UEs * RBs * slots
    # PT: soma sobre as execuções de células * UEs * RBs * slots
    max_wait_s: float = 600.0
    max_concurrent_jobs: int = 8
    test_timeout_s: float = 120.0
    max_component_lines: int = 400
    max_yaml_chars: int = 50_000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_workspace() -> Path:
    env = os.environ.get("VEKTORRAN_WORKSPACE")
    return Path(env) if env else Path.home() / ".vektorran" / "workspace"


class Workspace:
    """Sandboxed folder: ``scenarios/``, ``runs/<run_id>/``, ``components/<name>/``.

    PT-BR: Pasta isolada: ``scenarios/``, ``runs/<run_id>/``, ``components/<name>/``.
    """

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or default_workspace()).expanduser().resolve()
        for sub in ("scenarios", "runs", "components"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    @property
    def scenarios(self) -> Path:
        return self.root / "scenarios"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def components(self) -> Path:
        return self.root / "components"

    def inside(self, path: str | Path) -> Path:
        """Resolve ``path`` and refuse anything outside the workspace.

        PT-BR: Resolve ``path`` e recusa qualquer coisa fora do workspace.
        """
        p = Path(path)
        p = (p if p.is_absolute() else self.root / p).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError(f"path {path!s} is outside the workspace")
        return p


def check_name(name: str, what: str = "name") -> str:
    if not isinstance(name, str) or not SAFE_NAME.match(name):
        raise ValueError(f"invalid {what} {name!r}: use 1-64 characters of [a-z0-9_-]")
    return name


def client_config(workspace: str | Path | None = None, use_python: bool = False) -> dict[str, Any]:
    """``.mcp.json`` (Claude Code) / ``claude_desktop_config.json`` (Claude Desktop) entry.

    PT-BR: Entrada de ``.mcp.json`` (Claude Code) / ``claude_desktop_config.json`` (Claude Desktop).
    """
    args = ["mcp", "serve"]
    if workspace is not None:
        args += ["--workspace", str(Path(workspace).expanduser().resolve())]
    if use_python:
        command, args = sys.executable, ["-m", "vektorran", *args]
    else:
        command = "vektor"
    return {"mcpServers": {"vektorran": {"command": command, "args": args}}}
