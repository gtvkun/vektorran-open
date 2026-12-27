"""MCP server for LLM clients (extra ``[mcp]``). See ``docs/mcp.md``.

The tool logic (:mod:`vektorran.mcp.tools`) has no dependency on the ``mcp`` SDK; only
:mod:`vektorran.mcp.server` imports it.

PT-BR: Servidor MCP para clientes LLM (extra ``[mcp]``). Ver ``docs/mcp.md``.

A lógica das ferramentas (:mod:`vektorran.mcp.tools`) não depende do SDK ``mcp``; apenas :mod:`vektorran.mcp.server`
o importa.
"""

from vektorran.mcp.config import Limits, Workspace, client_config
from vektorran.mcp.tools import VektorTools

__all__ = ["Limits", "VektorTools", "Workspace", "client_config"]
