"""Propagation-scenario names shared by the channel components (interfaces v1.1).

The scenario of a run is ``SystemInfo.scenario`` (config ``channel.scenario``, or inferred from
the deployment name). A component's own ``scenario`` parameter, when set, overrides it.
Names follow TR 38.901 §7.2 (Tab. 7.2-1 / 7.2-2).
"""

from __future__ import annotations

from typing import Any, Literal

#: Scenarios with TR 38.901 pathloss/LOS/LSP tables in VektorRAN.
Scenario = Literal["uma", "umi", "rma", "inh_office"]
SCENARIOS: tuple[str, ...] = ("uma", "umi", "rma", "inh_office")

#: Accepted spellings → canonical name.
ALIASES: dict[str, str] = {
    "uma": "uma",
    "umi": "umi",
    "umi_street_canyon": "umi",
    "rma": "rma",
    "inh": "inh_office",
    "inh_office": "inh_office",
    "inh_mixed": "inh_office",
    "inh_open": "inh_office",
    # IMT-2020 (ITU-R M.2412) test environments built on the same channel models
    "imt2020_dense_urban": "uma",
    "imt2020_rural": "rma",
}


def canonical(name: str | None) -> str | None:
    """Canonical scenario name (``None`` if unknown/None)."""
    if name is None:
        return None
    return ALIASES.get(str(name).lower())


def resolve(param: str | None, info: Any, default: str = "uma") -> str:
    """Scenario a component should use: its ``param`` if set, else ``info.scenario``, else
    ``default``."""
    if param:
        return canonical(param) or param
    sc = canonical(getattr(info, "scenario", None)) if info is not None else None
    return sc or default
