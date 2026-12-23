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

PT-BR: Classe base comum de todo componente do catálogo.

Um *componente* é uma classe pequena que implementa o Protocol do seu *kind* (ver
:mod:`vektorran.core.interfaces`) e é registrada com :func:`vektorran.core.registry.register`. Todo componente:

* declara seus parâmetros como um modelo pydantic aninhado ``Params`` (subclasse de :class:`ParamsModel`).
  Chaves desconhecidas são rejeitadas; dê a todo campo um default, uma descrição e (se físico) uma unidade via
  ``json_schema_extra={"unit": "dB"}``.
* é construído com ``Component(params)``, onde ``params`` é uma instância de ``Params``, um mapeamento ou
  ``None`` (defaults), mais substituições opcionais por palavra-chave.
* recebe a implantação em :meth:`bind`, as dimensões da execução em :meth:`reset` (ambos chamados pelo motor a
  cada ``Simulator.reset``, nessa ordem) e o feedback do slot em :meth:`observe` (opcional; o nome da spec
  ``on_slot_end`` significa o mesmo).

Números aleatórios nunca são sorteados de estado global: o motor passa um ``numpy.random.Generator`` (um stream
por finalidade, ver :mod:`vektorran.core.rng`) para todo método que precise de aleatoriedade.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.interfaces import Layout, SlotReport, SystemInfo
    from vektorran.core.registry import ComponentCard


def accepts(fn: Any, name: str) -> bool:
    """True if callable ``fn`` takes a parameter ``name`` (or ``**kwargs``): how the engine decides
    to pass an optional interface keyword (``docs/INTERFACES.md``, v1.1 hooks).

    PT-BR: True se o callable ``fn`` recebe um parâmetro ``name`` (ou ``**kwargs``): é como o motor decide passar
    uma palavra-chave opcional da interface (``docs/INTERFACES.md``, hooks da v1.1).
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class ParamsModel(BaseModel):
    """Base for component parameter models (strict: unknown keys are an error).

    PT-BR: Base dos modelos de parâmetros dos componentes (estrita: chaves desconhecidas são erro).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class Component:
    """Base class of all registered components (see module docstring).

    PT-BR: Classe base de todos os componentes registrados (ver a docstring do módulo).
    """

    #: Filled by ``@register``.
    # PT: Preenchido por ``@register``.
    kind: ClassVar[str] = ""
    name: ClassVar[str] = ""
    card: ClassVar[ComponentCard | None] = None

    #: Parameter model; subclasses override with ``class Params(Parent.Params): ...``.
    # PT: Modelo de parâmetros; as subclasses sobrescrevem com ``class Params(Parent.Params): ...``.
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

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def bind(self, layout: Layout) -> None:
        """Called by the engine with the deployment :class:`Layout` *before* ``reset``
        (gives access to cell positions/sites, area, wrap offsets, indoor flags).

        PT-BR: Chamado pelo motor com o :class:`Layout` da implantação *antes* de ``reset`` (dá acesso a posições/sítios
        das
        células, área, deslocamentos de wrap, flags indoor).
        """
        self.layout = layout

    def reset(self, info: SystemInfo) -> None:
        """Called at ``Simulator.reset`` with the run dimensions. Clear all state here.

        PT-BR: Chamado em ``Simulator.reset`` com as dimensões da execução. Limpe todo o estado aqui.
        """
        self.info = info

    def observe(self, report: SlotReport) -> None:
        """Optional: receive the :class:`SlotReport` at the end of every slot.

        PT-BR: Opcional: recebe o :class:`SlotReport` ao fim de cada slot.
        """

    # ------------------------------------------------------------------ helpers / auxiliares
    @classmethod
    def ref(cls) -> str:
        """``"kind/name"`` reference of the registered class.

        PT-BR: Referência ``"kind/name"`` da classe registrada.
        """
        return f"{cls.kind}/{cls.name}"

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v!r}" for k, v in self.params.model_dump().items())
        return f"{type(self).__name__}({p})"
