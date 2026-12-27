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
* may declare in its card the optional interface keywords it takes (``capabilities``, see
  :func:`accepts` and :data:`OPTIONAL_KEYWORDS`); otherwise the engine reads the signatures.

Random numbers are never drawn from global state: the engine passes a
``numpy.random.Generator`` (one stream per purpose, see :mod:`vektorran.core.rng`)
to every method that needs randomness.

PT-BR: Classe base comum de todo componente do catálogo.

Um *componente* é uma classe pequena que implementa o Protocol do seu *kind* (ver
:mod:`vektorran.core.interfaces`) e é registrada com :func:`vektorran.core.registry.register`. Todo componente:

* declara seus parâmetros como um modelo pydantic aninhado ``Params`` (subclasse de :class:`ParamsModel`).
  Chaves desconhecidas são rejeitadas; dê a todo campo um valor padrão, uma descrição e (se físico) uma unidade via
  ``json_schema_extra={"unit": "dB"}``.
* é construído com ``Component(params)``, onde ``params`` é uma instância de ``Params``, um mapeamento ou
  ``None`` (valores padrão), mais substituições opcionais por palavra-chave.
* recebe a implantação em :meth:`bind`, as dimensões da execução em :meth:`reset` (ambos chamados pelo motor a
  cada ``Simulator.reset``, nessa ordem) e o feedback do slot em :meth:`observe` (opcional; o nome da especificação
  ``on_slot_end`` significa o mesmo).
* pode declarar na ficha as palavras-chave opcionais da interface que recebe (``capabilities``, ver
  :func:`accepts` e :data:`OPTIONAL_KEYWORDS`); senão o motor lê as assinaturas.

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


#: Optional interface keywords (``"method.keyword"``) that the engine passes only to components that
#: take them (``docs/INTERFACES.md``). A card may declare the ones it takes in
#: ``ComponentCard.capabilities``; otherwise they are detected from the method signatures.
# PT: Palavras-chave opcionais da interface (``"método.palavra"``) que o motor passa apenas aos componentes que as
# recebem (``docs/INTERFACES.md``). Uma ficha pode declarar as que recebe em ``ComponentCard.capabilities``;
# senão elas são detectadas pelas assinaturas dos métodos.
OPTIONAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "los": ("sample.ue_idx", "sample.ue_pos_m"),
    "pathloss": ("compute.ue_idx", "compute.cell_site"),
    "precoder": ("weights.ues", "weights.layers"),
    "csi": ("measure.rng",),
    "harq": ("register_tx.modcod",),
    "scheduler": ("allocate.cells",),
    "traffic": ("delivered.tx_slot",),
    "handover": ("start.rng", "step.rng"),
}


def signature_accepts(fn: Any, name: str) -> bool:
    """True if callable ``fn`` takes a parameter ``name`` (or ``**kwargs``), by signature introspection.

    PT-BR: True se o callable ``fn`` recebe um parâmetro ``name`` (ou ``**kwargs``), por introspecção da
    assinatura.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def declared_capabilities(cls: type) -> frozenset[str] | None:
    """Capabilities declared by the card of ``cls`` itself (``None`` if the card declares none, or if
    ``cls`` only inherits the card of a registered parent).

    PT-BR: Capabilities declaradas pela ficha da própria ``cls`` (``None`` se a ficha não declara nenhuma, ou se
    ``cls`` herda apenas a ficha de um pai registrado).
    """
    card = getattr(cls, "card", None)
    caps = getattr(card, "capabilities", None)
    if caps is None or getattr(card, "class_path", "") != f"{cls.__module__}:{cls.__qualname__}":
        return None
    return frozenset(caps)


def accepts(fn: Any, name: str) -> bool:
    """Whether the engine passes the optional interface keyword ``name`` to the bound method ``fn``
    (``docs/INTERFACES.md``).

    If the component's card declares ``capabilities``, the answer is ``"<method>.<name>" in
    capabilities`` (the signature is not consulted). Otherwise the signature decides: ``True`` if
    ``fn`` takes a parameter ``name`` or ``**kwargs``.

    PT-BR: Se o motor passa a palavra-chave opcional da interface ``name`` ao método ligado ``fn``
    (``docs/INTERFACES.md``).

    Se a ficha do componente declara ``capabilities``, a resposta é ``"<método>.<name>" in capabilities`` (a
    assinatura não é consultada). Senão a assinatura decide: ``True`` se ``fn`` recebe um parâmetro ``name`` ou
    ``**kwargs``.
    """
    owner = getattr(fn, "__self__", None)
    if owner is not None:
        caps = declared_capabilities(owner if isinstance(owner, type) else type(owner))
        if caps is not None:
            return f"{getattr(fn, '__name__', '')}.{name}" in caps
    return signature_accepts(fn, name)


def capabilities_of(cls: type, kind: str | None = None) -> frozenset[str]:
    """Effective capabilities of ``cls``: the declared ones, or the :data:`OPTIONAL_KEYWORDS` of ``kind``
    (default: ``cls.kind``) that its method signatures take.

    PT-BR: Capabilities efetivas de ``cls``: as declaradas, ou as :data:`OPTIONAL_KEYWORDS` de ``kind`` (padrão:
    ``cls.kind``) que as assinaturas dos seus métodos recebem.
    """
    caps = declared_capabilities(cls)
    if caps is not None:
        return caps
    out = set()
    for cap in OPTIONAL_KEYWORDS.get(str(kind or getattr(cls, "kind", "")), ()):
        method, _, kw = cap.partition(".")
        fn = getattr(cls, method, None)
        if callable(fn) and signature_accepts(fn, kw):
            out.add(cap)
    return frozenset(out)


def check_capabilities(cls: type, kind: str, capabilities: list[str]) -> list[str]:
    """Validate declared ``capabilities`` against ``cls``; return the ones unknown for ``kind``.

    Raises :class:`TypeError` if an entry is not ``"method.keyword"`` or if the method of ``cls`` does
    not take that keyword (a typo would otherwise switch the feature off in silence).

    PT-BR: Valida as ``capabilities`` declaradas contra ``cls``; retorna as desconhecidas para ``kind``.

    Levanta :class:`TypeError` se uma entrada não é ``"método.palavra"`` ou se o método de ``cls`` não recebe essa
    palavra-chave (um erro de digitação, senão, desligaria o recurso em silêncio).
    """
    for cap in capabilities:
        method, dot, kw = cap.partition(".")
        if not (dot and method and kw):
            raise TypeError(f"{cls.__name__}: capability {cap!r} is not of the form 'method.keyword'")
        fn = getattr(cls, method, None)
        if not callable(fn):
            raise TypeError(f"{cls.__name__}: capability {cap!r} names a missing method {method!r}")
        if not signature_accepts(fn, kw):
            raise TypeError(f"{cls.__name__}: capability {cap!r} declared but {method}() does not take {kw!r}")
    known = set(OPTIONAL_KEYWORDS.get(kind, ()))
    return [c for c in capabilities if c not in known]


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
        das células, área, deslocamentos de wrap, flags indoor).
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
