"""VektorRAN — open-source, vectorized system-level simulator for 5G/6G RANs.

The public names below are imported lazily (PEP 562): ``import vektorran`` is cheap, and the
engine (NumPy/SciPy and the slot pipeline) is loaded on first use of ``vektorran.Simulator``.

PT-BR: VektorRAN — simulador em nível de sistema, vetorizado e de código aberto, para RANs 5G/6G.

Os nomes públicos abaixo são importados sob demanda (PEP 562): ``import vektorran`` é barato, e o motor
(NumPy/SciPy e o pipeline do slot) é carregado no primeiro uso de ``vektorran.Simulator``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

#: Public name -> module that defines it.
# PT: Nome público -> módulo que o define.
_LAZY: dict[str, str] = {
    "ScenarioConfig": "vektorran.core.config",
    "list_scenarios": "vektorran.core.config",
    "load_scenario": "vektorran.core.config",
    "Simulator": "vektorran.core.engine",
    "catalog": "vektorran.core.registry",
    "get": "vektorran.core.registry",
    "register": "vektorran.core.registry",
}

__all__ = [
    "ScenarioConfig",
    "Simulator",
    "__version__",
    "catalog",
    "get",
    "list_scenarios",
    "load_scenario",
    "register",
]

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.config import ScenarioConfig, list_scenarios, load_scenario
    from vektorran.core.engine import Simulator
    from vektorran.core.registry import catalog, get, register


def __getattr__(name: str) -> Any:
    """Import a public name on first access and cache it in the module.

    PT-BR: Importa um nome público no primeiro acesso e o guarda em cache no módulo.
    """
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'vektorran' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
