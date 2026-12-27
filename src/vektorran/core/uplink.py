"""Deprecated alias of :mod:`vektorran.uplink.path` (interfaces v1.6, ``docs/ARCHITECTURE.md``).

The uplink (PUSCH) path is physics and moved out of ``core``; import it from
``vektorran.uplink.path``. This shim re-exports the public names and will be removed in a future
minor release.

PT-BR: Alias obsoleto de :mod:`vektorran.uplink.path` (interfaces v1.6, ``docs/ARCHITECTURE.md``).

O caminho de enlace de subida (UL, PUSCH) é física e saiu do ``core``; importe-o de ``vektorran.uplink.path``. Este shim
reexporta os nomes públicos e será removido numa versão minor futura.
"""

from __future__ import annotations

import warnings

from vektorran.uplink.path import PHR_RANGE_DB, UlGain, UplinkPath, quantize_phr  # noqa: F401

warnings.warn(
    "vektorran.core.uplink is deprecated; import from vektorran.uplink.path",
    DeprecationWarning,
    stacklevel=2,
)
