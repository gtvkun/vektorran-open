"""Common base class for every catalog component.

A *component* is a small class that implements the Protocol of its *kind* (see
:mod:`vektorran.core.interfaces`) and is registered with
:func:`vektorran.core.registry.register`. Every component:

* declares its parameters as a nested pydantic model ``Params`` (subclass of
  :class:`ParamsModel`). Unknown keys are rejected; give every field a default,
  a description and (if physical) a unit via ``json_schema_extra={"unit": "dB"}``.
* is constructed with ``Component(params)`` where ``params`` is a ``Params`` instance,
  a mapping, or ``None`` (defaults), plus optional keyword overrides.
* receives the deployment in :meth:`bind`, the run dimensions in :meth:`reset` (both
  called by the engine on every ``Simulator.reset``, in that order) and slot feedback in
  :meth:`observe` (optional; the spec name ``on_slot_end`` means the same).

Random numbers are never drawn from global state: the engine passes a
``numpy.random.Generator`` (one stream per purpose, see :mod:`vektorran.core.rng`)
to every method that needs randomness.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.interfaces import Layout, SlotReport, SystemInfo
    from vektorran.core.registry import ComponentCard


class ParamsModel(BaseModel):
    """Base for component parameter models (strict: unknown keys are an error)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Component:
    """Base class of all registered components (see module docstring)."""

    #: Filled by ``@register``.
    kind: ClassVar[str] = ""
    name: ClassVar[str] = ""
    card: ClassVar[ComponentCard | None] = None

    #: Parameter model; subclasses override with ``class Params(Parent.Params): ...``.
    Params: ClassVar[type[ParamsModel]] = ParamsModel

    def __init__(self, params: ParamsModel | Mapping[str, Any] | None = None, **overrides: Any):
        if params is None:
            data: dict[str, Any] = {}
        elif isinstance(params, BaseModel):
            data = params.model_dump()
        else:
            data = dict(params)
        data.update(overrides)
        self.params = self.Params.model_validate(data)
        self.info: SystemInfo | None = None
        self.layout: Layout | None = None

    # ------------------------------------------------------------------ lifecycle
    def bind(self, layout: Layout) -> None:
        """Called by the engine with the deployment :class:`Layout` *before* ``reset``
        (gives access to cell positions/sites, area, wrap offsets, indoor flags)."""
        self.layout = layout

    def reset(self, info: SystemInfo) -> None:
        """Called at ``Simulator.reset`` with the run dimensions. Clear all state here."""
        self.info = info

    def observe(self, report: SlotReport) -> None:
        """Optional: receive the :class:`SlotReport` at the end of every slot."""

    # ------------------------------------------------------------------ helpers
    @classmethod
    def ref(cls) -> str:
        """``"kind/name"`` reference of the registered class."""
        return f"{cls.kind}/{cls.name}"

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v!r}" for k, v in self.params.model_dump().items())
        return f"{type(self).__name__}({p})"
