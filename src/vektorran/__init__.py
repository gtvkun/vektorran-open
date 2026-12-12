"""VektorRAN — open-source, vectorized system-level simulator for 5G/6G RANs.

PT-BR: VektorRAN — simulador sistêmico vetorizado e de código aberto para RANs 5G/6G.
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

from vektorran.core.config import ScenarioConfig, list_scenarios, load_scenario
from vektorran.core.engine import Simulator
from vektorran.core.registry import catalog, get, register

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
