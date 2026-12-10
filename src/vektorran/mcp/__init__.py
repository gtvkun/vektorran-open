"""MCP server for LLM clients (extra ``[mcp]``). See ``docs/mcp.md``.

The tool logic (:mod:`vektorran.mcp.tools`) has no dependency on the ``mcp`` SDK; only
:mod:`vektorran.mcp.server` imports it.
"""

from vektorran.mcp.config import Limits, Workspace, client_config
from vektorran.mcp.tools import VektorTools

__all__ = ["Limits", "VektorTools", "Workspace", "client_config"]
