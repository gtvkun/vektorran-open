"""Core of VektorRAN: config, registry, RNG, state, events, engine, results, interfaces.

The names below are imported lazily (PEP 562), so that importing a light submodule (e.g. ``vektorran.core._kinds``
for ``vektor --help``) does not pull in NumPy and pydantic.

PT-BR: Núcleo do VektorRAN: config, registry, RNG, estado, eventos, motor, resultados, interfaces.

Os nomes abaixo são importados sob demanda (PEP 562), para que importar um submódulo leve (p.ex.
``vektorran.core._kinds`` para o ``vektor --help``) não carregue o NumPy e o pydantic.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

#: Public name -> module that defines it.
# PT: Nome público -> módulo que o define.
_LAZY: dict[str, str] = {
    "Allocation": "vektorran.core.interfaces",
    "Component": "vektorran.core.component",
    "LaDecision": "vektorran.core.interfaces",
    "Layout": "vektorran.core.interfaces",
    "ParamsModel": "vektorran.core.component",
    "SlotContext": "vektorran.core.interfaces",
    "SlotReport": "vektorran.core.interfaces",
    "SystemInfo": "vektorran.core.interfaces",
}

__all__ = [
    "Allocation",
    "Component",
    "LaDecision",
    "Layout",
    "ParamsModel",
    "SlotContext",
    "SlotReport",
    "SystemInfo",
]

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.component import Component, ParamsModel
    from vektorran.core.interfaces import (
        Allocation,
        LaDecision,
        Layout,
        SlotContext,
        SlotReport,
        SystemInfo,
    )


def __getattr__(name: str) -> Any:
    """Import a public name (or a submodule, e.g. ``vektorran.core.interfaces``) on first access.

    PT-BR: Importa um nome público (ou um submódulo, p.ex. ``vektorran.core.interfaces``) no primeiro acesso.
    """
    module = _LAZY.get(name)
    if module is not None:
        value = getattr(importlib.import_module(module), name)
        globals()[name] = value
        return value
    if name.startswith("__"):
        raise AttributeError(f"module 'vektorran.core' has no attribute {name!r}")
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module 'vektorran.core' has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
