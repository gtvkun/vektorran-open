"""Propagation-scenario names for the channel components: re-export of :mod:`vektorran.core.scenarios`
(``Scenario``, ``SCENARIOS``, ``ALIASES``, ``canonical``, ``resolve``; TR 38.901 §7.2).

PT-BR: Nomes de cenários de propagação para os componentes de canal: reexportação de
:mod:`vektorran.core.scenarios` (``Scenario``, ``SCENARIOS``, ``ALIASES``, ``canonical``, ``resolve``; TR 38.901 §7.2).
"""

from __future__ import annotations

from vektorran.core.scenarios import ALIASES, SCENARIOS, Scenario, canonical, resolve

__all__ = ["ALIASES", "SCENARIOS", "Scenario", "canonical", "resolve"]
