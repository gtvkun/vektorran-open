"""Deprecated alias of :mod:`vektorran.phy.mimo_path` (interfaces v1.6, ``docs/ARCHITECTURE.md``).

The MIMO path is physics and moved out of ``core``; import it from ``vektorran.phy.mimo_path``.
This shim re-exports the public names and will be removed in a future minor release.

PT-BR: Alias obsoleto de :mod:`vektorran.phy.mimo_path` (interfaces v1.6, ``docs/ARCHITECTURE.md``).

O caminho MIMO é física e saiu do ``core``; importe-o de ``vektorran.phy.mimo_path``. Este shim reexporta os nomes
públicos e será removido numa versão minor futura.
"""

from __future__ import annotations

import warnings

from vektorran.phy.mimo_path import LinkChannels, MimoPath, SpatialFallback, is_mimo, port_layout_for  # noqa: F401

warnings.warn(
    "vektorran.core.mimo is deprecated; import from vektorran.phy.mimo_path",
    DeprecationWarning,
    stacklevel=2,
)
