"""Engine hook of the ``slicing:`` scenario section (``docs/specs/slicing.md`` §5).

:func:`wrap_scheduler` is the only call the engine makes (in ``Simulator.reset``, only when
``config.slicing`` is set): it builds ``scheduler/sliced`` from the section, with ``mac.scheduler`` as the
intra-slice scheduler of the slices that name none, and hands it the engine's ``slicing.allocator`` component.

PT-BR: Gancho do motor para a seção de cenário ``slicing:`` (``docs/specs/slicing.md`` §5).

:func:`wrap_scheduler` é a única chamada que o motor faz (em ``Simulator.reset``, só quando ``config.slicing`` está
definido): ela constrói o ``scheduler/sliced`` a partir da seção, com ``mac.scheduler`` como escalonador intra-fatia
das fatias que não nomeiam nenhum, e lhe entrega o componente ``slicing.allocator`` do motor.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vektorran.core import registry

__all__ = ["traffic_group_names", "wrap_scheduler"]

#: ``MetricScheduler`` parameters of ``mac.scheduler`` that the wrapper inherits (retransmission placement).
# PT: Parâmetros de ``MetricScheduler`` do ``mac.scheduler`` que o wrapper herda (posicionamento de retx).
_INHERITED = ("retx_priority", "retx_mode")


def traffic_group_names(traffic: Any) -> list[str] | None:
    """Names of the traffic groups by index of a ``mix`` model (possibly inside wrappers such as ``rlc_am``).

    PT-BR: Nomes dos grupos de tráfego por índice de um modelo ``mix`` (possivelmente dentro de wrappers como
    ``rlc_am``).
    """
    t, depth = traffic, 0
    while t is not None and depth < 8:
        groups = getattr(getattr(t, "params", None), "groups", None)
        if groups and all(hasattr(g, "name") for g in groups):
            return [str(g.name) for g in groups]
        t = getattr(t, "inner", None)
        depth += 1
    return None


def wrap_scheduler(cfg: Any, comps: Mapping[str, Any]) -> Any:
    """``scheduler/sliced`` for ``cfg.slicing`` (see module docstring).

    PT-BR: ``scheduler/sliced`` para ``cfg.slicing`` (ver a docstring do módulo).
    """
    sl = cfg.slicing
    base = cfg.mac.scheduler
    params: dict[str, Any] = {
        "slices": [s.model_dump(mode="json", exclude_none=True) for s in sl.slices],
        "allocator": sl.allocator.model_dump(mode="json"),
        "period_slots": sl.period_slots,
        "default_slice": sl.default_slice,
        "default_scheduler": base.model_dump(mode="json"),
        "group_names": traffic_group_names(comps.get("traffic")),
    }
    params.update({k: base.params[k] for k in _INHERITED if k in base.params})
    sched = registry.create("scheduler", "sliced", params)
    allocator = comps.get("slicing.allocator")
    if allocator is not None:
        sched.use_allocator(allocator)  # type: ignore[attr-defined]
    return sched
