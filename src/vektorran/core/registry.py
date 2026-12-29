"""Component registry and component cards (*fichas*).

Usage::

    from vektorran.core.registry import register
    from vektorran.mac.base import MetricScheduler

    @register("scheduler", "my_pf", summary="PF with a twist", references=["..."])
    class MyPF(ProportionalFair):
        class Params(ProportionalFair.Params):
            alpha: float = 1.0

Rules
-----
* ``(kind, name)`` is unique. Re-registering the same class (same module + qualname,
  e.g. a module re-import) replaces the entry; a different class raises. The names and
  aliases of the built-in components are reserved even before their module is imported.
* Card inheritance: if the class inherits from another registered class, every card
  field not given explicitly is copied from the parent card, *except* ``status``
  (defaults to ``experimental``), ``version`` (``0.1.0``), ``examples``, ``aliases`` and
  ``capabilities``. The card records ``parent = "kind/name"``.
* The class must implement the methods of its kind's Protocol
  (:data:`vektorran.core.interfaces.KIND_PROTOCOLS`).
* A card may declare ``interface_version`` (the minimum interface version it needs: another
  major raises :class:`InterfaceVersionError`, a newer minor warns) and ``capabilities`` (the
  optional interface keywords it takes, see :func:`vektorran.core.component.accepts`).
* External packages register through entry points in group ``vektorran.<kind>``
  (value: a module, or ``module:Class``; a class not yet registered is registered under
  the entry point name).

Single source of truth and lazy loading
---------------------------------------
The ``@register`` decorators are the only declaration of a built-in component. The generated
index :mod:`vektorran.core._builtin_index` (``python scripts/gen_cards.py``) maps every
built-in ``kind/name`` (and alias) to its ``module:Class``, so :func:`get` / :func:`create`
import only the module of the component asked for. Entry points are read from the package
metadata and imported only when a name is not built in, or by :func:`catalog` /
:func:`load_plugins`, which load everything. :class:`Registry` holds the state; the module
functions use a default instance, and tests can build an isolated ``Registry()``.

PT-BR: Registry de componentes e fichas de componente (*component cards*).

Uso: ver o exemplo acima.

Regras:

* ``(kind, name)`` é único. Registrar de novo a mesma classe (mesmo módulo + qualname, p.ex. uma reimportação
  do módulo) substitui a entrada; uma classe diferente gera erro. Os nomes e aliases dos componentes embutidos
  ficam reservados mesmo antes de o módulo deles ser importado.
* Herança de fichas: se a classe herda de outra classe registrada, todo campo da ficha não dado explicitamente
  é copiado da ficha do pai, *exceto* ``status`` (padrão ``experimental``), ``version`` (``0.1.0``),
  ``examples``, ``aliases`` e ``capabilities``. A ficha registra ``parent = "kind/name"``.
* A classe deve implementar os métodos do Protocol do seu kind (:data:`vektorran.core.interfaces.KIND_PROTOCOLS`).
* Uma ficha pode declarar ``interface_version`` (a versão mínima de interface de que precisa: outra major gera
  :class:`InterfaceVersionError`, uma minor mais nova gera aviso) e ``capabilities`` (as palavras-chave opcionais
  da interface que recebe, ver :func:`vektorran.core.component.accepts`).
* Pacotes externos se registram por entry points no grupo ``vektorran.<kind>`` (valor: um módulo, ou
  ``module:Class``; uma classe ainda não registrada é registrada com o nome do entry point).

Fonte única de verdade e carregamento preguiçoso: os decoradores ``@register`` são a única declaração de um
componente embutido. O índice gerado :mod:`vektorran.core._builtin_index` (``python scripts/gen_cards.py``) mapeia
todo ``kind/name`` embutido (e alias) para o seu ``module:Class``, então :func:`get` / :func:`create` importam apenas o
módulo do componente pedido. Os entry points são lidos dos metadados dos pacotes e importados apenas quando um nome não
é embutido, ou por :func:`catalog` / :func:`load_plugins`, que carregam tudo. :class:`Registry` guarda o estado; as
funções do módulo usam uma instância padrão, e os testes podem criar um ``Registry()`` isolado.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import operator
import pkgutil
import re
import sys
import threading
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from vektorran.core import _builtin_index
from vektorran.core.component import Component, ParamsModel, check_capabilities
from vektorran.core.interfaces import INTERFACE_VERSION, KINDS, required_methods

Status = Literal["validated", "tested", "experimental"]
T = TypeVar("T", bound="type[Component]")

#: Modules with the built-in components, derived from the generated index (kept for
#: compatibility; the registry imports them lazily, one at a time).
# PT: Módulos com os componentes embutidos, derivados do índice gerado (mantido por compatibilidade; o registry os
# importa sob demanda, um de cada vez).
BUILTIN_MODULES: tuple[str, ...] = tuple(
    sorted({path.partition(":")[0] for names in _builtin_index.COMPONENTS.values() for path in names.values()})
)

#: Importable module(s) proving that an optional extra (``pip install vektorran[<extra>]``) is
#: installed; used by :func:`missing_extra` (checked with ``find_spec``, nothing is imported).
# PT: Módulo(s) importáveis que provam que um extra opcional (``pip install vektorran[<extra>]``) está instalado;
# usado por :func:`missing_extra` (verificado com ``find_spec``, nada é importado).
EXTRA_MODULES: dict[str, tuple[str, ...]] = {
    "gui": ("panel",),
    "rl": ("gymnasium",),
    "optim": ("cvxpy",),
    "bler": ("sionna",),
    "mcp": ("mcp",),
    "io": ("pandas", "pyarrow"),
    "onnx": ("onnxruntime",),
    "ml": ("torch",),
}


class MissingExtraError(ImportError):
    """An optional dependency group (``pip install vektorran[<extra>]``) is not installed.

    PT-BR: Um grupo de dependências opcional (``pip install vektorran[<extra>]``) não está instalado.
    """

    def __init__(self, extra: str, missing: str = ""):
        self.extra = extra
        what = f" ({missing})" if missing else ""
        super().__init__(f"this feature needs the optional extra [{extra}]{what}: pip install 'vektorran[{extra}]'")


def missing_extra(extra: str | None) -> list[str]:
    """Modules of ``extra`` that are not importable (empty list = available / no extra).

    PT-BR: Módulos de ``extra`` que não podem ser importados (lista vazia = disponível / sem extra).
    """
    if not extra:
        return []
    out = []
    for mod in EXTRA_MODULES.get(extra, (extra,)):
        try:
            found = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            out.append(mod)
    return out


class DuplicateComponentError(ValueError):
    """``(kind, name)`` or an alias is already taken by another class.

    PT-BR: ``(kind, name)`` ou um alias já está ocupado por outra classe.
    """


class UnknownComponentError(KeyError):
    """No component (or no kind) with that name.

    PT-BR: Nenhum componente (ou nenhum kind) com esse nome.
    """


class InterfaceVersionError(ValueError):
    """A component needs an interface major version other than the engine's.

    PT-BR: Um componente precisa de uma versão major de interface diferente da do motor.
    """


class ComponentCard(BaseModel):
    """The *ficha* of a component: what it is, its parameters, where it comes from.

    PT-BR: A *ficha* de um componente: o que ele é, seus parâmetros, de onde vem.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    kind: str
    summary: str = ""
    summary_pt: str = Field(
        "", description="Brazilian Portuguese version of ``summary`` (shown by the GUI in PT-BR); empty = use summary."
    )
    description: str = ""
    params: type[ParamsModel] = ParamsModel
    references: list[str] = Field(default_factory=list)
    status: Status = "experimental"
    version: str = "0.1.0"
    author: str = ""
    examples: list[dict[str, Any]] = Field(
        default_factory=list, description="Example parameter sets (used by contract tests)."
    )
    parent: str | None = None
    class_path: str = ""
    requires_extra: str | None = Field(
        None, description="Optional dependency group needed to run the component (e.g. 'optim')."
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Short alternative names (e.g. 'pf'); resolved case-insensitively by get/create/config.",
    )
    interface_version: str | None = Field(
        None,
        pattern=r"^\d+(\.\d+){0,2}$",
        description="Minimum interface version the component needs (e.g. '1.7'); None = any of the current major.",
    )
    capabilities: list[str] | None = Field(
        None,
        description="Optional interface keywords the component takes, as 'method.keyword' (e.g. 'measure.rng'); "
        "None = detected from the method signatures. Not inherited.",
    )

    @property
    def available(self) -> bool:
        """False if ``requires_extra`` is set and not installed.

        PT-BR: False se ``requires_extra`` estiver definido e não instalado.
        """
        return not missing_extra(self.requires_extra)

    @property
    def ref(self) -> str:
        """``"kind/name"``.

        PT-BR: ``"kind/name"``.
        """
        return f"{self.kind}/{self.name}"

    def params_table(self) -> list[dict[str, Any]]:
        """One row per parameter: name, type, default, unit, range, description, description_pt.

        ``description_pt`` is the Brazilian Portuguese text from ``json_schema_extra["description_pt"]``
        (empty if absent).

        PT-BR: Uma linha por parâmetro: nome, tipo, padrão, unidade, faixa, descrição e ``description_pt``, o texto
        em português do Brasil vindo de ``json_schema_extra["description_pt"]`` (vazio se ausente).
        """
        schema = self.params.model_json_schema()
        rows = []
        for pname, fld in self.params.model_fields.items():
            prop = schema.get("properties", {}).get(pname, {})
            rng = []
            for key, sym in (
                ("minimum", ">="),
                ("exclusiveMinimum", ">"),
                ("maximum", "<="),
                ("exclusiveMaximum", "<"),
            ):
                if key in prop:
                    rng.append(f"{sym}{prop[key]}")
            if "enum" in prop:
                rng.append("in " + "|".join(map(str, prop["enum"])))
            extra = fld.json_schema_extra if isinstance(fld.json_schema_extra, dict) else {}
            rows.append(
                {
                    "name": pname,
                    "type": prop.get("type", getattr(fld.annotation, "__name__", str(fld.annotation))),
                    "default": None if fld.is_required() else fld.default,
                    "unit": extra.get("unit", ""),
                    "range": " ".join(rng),
                    "description": fld.description or "",
                    "description_pt": str(extra.get("description_pt", "")),
                }
            )
        return rows

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly card (``params`` as :meth:`params_table` rows).

        PT-BR: Ficha serializável em JSON (``params`` como as linhas de :meth:`params_table`).
        """
        d = self.model_dump(exclude={"params"})
        d["params"] = self.params_table()
        return d


# ----------------------------------------------------------------------------- helpers / auxiliares
def _card_of(cls: type) -> ComponentCard | None:
    """Card defined on ``cls`` itself (not inherited).

    PT-BR: Ficha definida na própria ``cls`` (não herdada).
    """
    return cls.__dict__.get("card") if isinstance(cls.__dict__.get("card"), ComponentCard) else None


def _parent_card(cls: type) -> ComponentCard | None:
    """Card of the nearest registered base class.

    PT-BR: Ficha da classe base registrada mais próxima.
    """
    for base in cls.__mro__[1:]:
        c = _card_of(base)
        if c is not None:
            return c
    return None


def _version_tuple(version: str) -> tuple[int, ...]:
    """``"1.7"`` -> ``(1, 7)``.

    PT-BR: ``"1.7"`` -> ``(1, 7)``.
    """
    return tuple(int(x) for x in version.split("."))


def _check_interface_version(cls: type, card: ComponentCard) -> None:
    """Compare the card's ``interface_version`` with :data:`INTERFACE_VERSION`.

    PT-BR: Compara o ``interface_version`` da ficha com :data:`INTERFACE_VERSION`.
    """
    if not card.interface_version:
        return
    need, have = _version_tuple(card.interface_version), _version_tuple(INTERFACE_VERSION)
    if need[0] != have[0]:
        raise InterfaceVersionError(
            f"{card.ref} ({cls.__module__}:{cls.__qualname__}) needs interfaces v{card.interface_version}; "
            f"this VektorRAN provides v{INTERFACE_VERSION} (different major version)"
        )
    if need > have:
        warnings.warn(
            f"{card.ref} needs interfaces v{card.interface_version} but this VektorRAN provides "
            f"v{INTERFACE_VERSION}: newer optional features will not be used",
            stacklevel=3,
        )


def _is_builtin_class(cls: type) -> bool:
    """True for classes defined inside the ``vektorran`` package (their names come from the index).

    PT-BR: True para classes definidas dentro do pacote ``vektorran`` (os nomes delas vêm do índice).
    """
    return cls.__module__.startswith("vektorran.")


# ----------------------------------------------------------------------------- registry / registro
class Registry:
    """Registered components of every kind, with lazy loading of the built-ins and entry points.

    ``builtins`` (``{kind: {name: "module:Class"}}``) and ``builtin_aliases``
    (``{kind: {alias: name}}``) default to the generated index; ``entry_points=False`` ignores
    installed plugins. The module-level functions of :mod:`vektorran.core.registry` use one
    default instance (:func:`default_registry`).

    PT-BR: Componentes registrados de todos os kinds, com carregamento preguiçoso dos embutidos e dos entry points.

    ``builtins`` (``{kind: {name: "module:Class"}}``) e ``builtin_aliases`` (``{kind: {alias: name}}``) têm como
    padrão o índice gerado; ``entry_points=False`` ignora os plugins instalados. As funções de módulo de
    :mod:`vektorran.core.registry` usam uma instância padrão (:func:`default_registry`).
    """

    def __init__(
        self,
        builtins: Mapping[str, Mapping[str, str]] | None = None,
        builtin_aliases: Mapping[str, Mapping[str, str]] | None = None,
        *,
        entry_points: bool = True,
    ) -> None:
        src = _builtin_index.COMPONENTS if builtins is None else builtins
        als = _builtin_index.ALIASES if builtin_aliases is None else builtin_aliases
        self._builtin: dict[str, dict[str, str]] = {k: dict(src.get(k, {})) for k in KINDS}
        self._builtin_aliases: dict[str, dict[str, str]] = {
            k: {a.lower(): n for a, n in als.get(k, {}).items()} for k in KINDS
        }
        self._builtin_values = {p for d in self._builtin.values() for p in d.values()}
        self._builtin_values |= {p.partition(":")[0] for p in self._builtin_values}
        self._use_entry_points = entry_points
        self._components: dict[str, dict[str, type[Component]]] = {k: {} for k in KINDS}
        #: ``{kind: {alias (lower case): canonical name}}`` of the registered classes.
        # PT: ``{kind: {alias (minúsculo): nome canônico}}`` das classes registradas.
        self._aliases: dict[str, dict[str, str]] = {k: {} for k in KINDS}
        #: Guards the tables only; imports never run under it (no deadlock with the import locks).
        # PT: Protege apenas as tabelas; importações nunca são executadas sob ele (sem deadlock com os locks de
        # PT: importação).
        self._lock = threading.RLock()
        self._loaded = False
        self._loading = False
        self._eps: dict[str, list[importlib.metadata.EntryPoint]] | None = None
        self._eps_loaded: set[str] = set()

    # ------------------------------------------------------------------ registration / registro
    def register(
        self,
        kind: str,
        name: str,
        card: ComponentCard | dict[str, Any] | None = None,
        **card_fields: Any,
    ) -> Callable[[T], T]:
        """Class decorator registering a component under ``(kind, name)`` with its card.

        PT-BR: Decorador de classe que registra um componente sob ``(kind, name)`` com a sua ficha.
        """
        if kind not in self._components:
            raise ValueError(f"unknown kind {kind!r}; valid kinds: {', '.join(KINDS)}")

        def deco(cls: T) -> T:
            missing = [m for m in required_methods(kind) if not callable(getattr(cls, m, None))]
            if missing:
                raise TypeError(f"{cls.__name__} registered as {kind!r} lacks methods: {missing}")
            given: dict[str, Any] = {}
            if isinstance(card, ComponentCard):
                given.update(card.model_dump(exclude_unset=True))
            elif card:
                given.update(card)
            given.update(card_fields)
            parent = _parent_card(cls)
            base: dict[str, Any] = {}
            if parent is not None:
                base = parent.model_dump(exclude={"status", "version", "examples", "parent", "aliases", "capabilities"})
                base["parent"] = parent.ref
            if "summary" in given and "summary_pt" not in given:
                # A child that rewrites the summary must not inherit the parent's translation.
                # PT: Um filho que reescreve o resumo não pode herdar a tradução do pai.
                base.pop("summary_pt", None)
            base.update(given)
            base.update(
                name=name,
                kind=kind,
                params=getattr(cls, "Params", ParamsModel),
                class_path=f"{cls.__module__}:{cls.__qualname__}",
            )
            if not base.get("summary"):
                doc = (cls.__doc__ or "").strip().splitlines()
                base["summary"] = doc[0] if doc else ""
            new_card = ComponentCard(**base)
            _check_interface_version(cls, new_card)
            if new_card.capabilities is not None:
                unknown = check_capabilities(cls, kind, new_card.capabilities)
                if unknown:
                    warnings.warn(
                        f"{kind}/{name}: capabilities {unknown} are not optional keywords of interfaces "
                        f"v{INTERFACE_VERSION} (ignored by this engine)",
                        stacklevel=2,
                    )
            with self._lock:
                self._check_free(kind, name, cls, new_card)
                cls.kind = kind
                cls.name = name
                cls.card = new_card
                self._insert(kind, name, cls, new_card)
            return cls

        return deco

    def _check_free(self, kind: str, name: str, cls: type, card: ComponentCard) -> None:
        """Raise :class:`DuplicateComponentError` if the name or an alias belongs to another class.

        PT-BR: Levanta :class:`DuplicateComponentError` se o nome ou um alias pertence a outra classe.
        """
        path = f"{cls.__module__}:{cls.__qualname__}"
        existing = self._components[kind].get(name)
        if existing is not None and existing is not cls:
            if (existing.__module__, existing.__qualname__) != (cls.__module__, cls.__qualname__):
                raise DuplicateComponentError(
                    f"{kind}/{name} already registered by {existing.__module__}:{existing.__qualname__}"
                )
        reserved = not _is_builtin_class(cls)
        builtin_path = self._builtin[kind].get(name)
        if reserved and builtin_path is not None and builtin_path != path:
            raise DuplicateComponentError(f"{kind}/{name} is a built-in component ({builtin_path})")
        owner_of_name = self._aliases[kind].get(name.lower()) or (
            self._builtin_aliases[kind].get(name.lower()) if reserved else None
        )
        if owner_of_name is not None and owner_of_name != name:
            raise DuplicateComponentError(f"{kind}/{name} is already an alias of {owner_of_name!r}")
        for alias in card.aliases:
            key = alias.lower()
            owner = self._aliases[kind].get(key)
            if reserved and owner is None:
                owner = self._builtin_aliases[kind].get(key)
            taken = key in self._components[kind] or (reserved and key in self._builtin[kind])
            if (taken and key != name) or (owner is not None and owner != name):
                raise DuplicateComponentError(f"{kind} alias {alias!r} already used by {owner or key!r}")

    def _insert(self, kind: str, name: str, cls: type[Component], card: ComponentCard) -> None:
        """Store ``cls`` and its aliases (no checks).

        PT-BR: Guarda ``cls`` e os seus aliases (sem verificações).
        """
        self._components[kind][name] = cls
        for alias in card.aliases:
            self._aliases[kind][alias.lower()] = name

    def _adopt(self, cls: type, kind: str | None = None, name: str | None = None) -> None:
        """Add an already-decorated class (its own card) to this registry; register an undecorated
        class under ``(kind, name)``.

        PT-BR: Adiciona a este registry uma classe já decorada (com ficha própria); registra uma classe não decorada
        sob ``(kind, name)``.
        """
        card = _card_of(cls)
        if card is None:
            if kind is not None and name is not None:
                self.register(kind, name)(cls)
            return
        with self._lock:
            if self._components.get(card.kind, {}).get(card.name) is cls:
                return
            self._check_free(card.kind, card.name, cls, card)
            self._insert(card.kind, card.name, cls, card)

    def unregister(self, kind: str, name: str) -> None:
        """Remove ``(kind, name)`` and its aliases (a built-in comes back on the next lookup).

        PT-BR: Remove ``(kind, name)`` e os seus aliases (um embutido volta na próxima consulta).
        """
        with self._lock:
            self._components[kind].pop(name, None)
            for alias in [a for a, n in self._aliases[kind].items() if n == name]:
                del self._aliases[kind][alias]

    # ------------------------------------------------------------------ loading / carregamento
    def _resolve_builtin(self, kind: str, name: str) -> type[Component] | None:
        """Import the module of built-in ``kind/name`` and return its class (``None`` if not built in).

        PT-BR: Importa o módulo do embutido ``kind/name`` e retorna a sua classe (``None`` se não for embutido).
        """
        path = self._builtin[kind].get(name)
        if path is None:
            return None
        modname, _, qualname = path.partition(":")
        cls = operator.attrgetter(qualname)(importlib.import_module(modname))
        card = _card_of(cls)
        if card is None or (card.kind, card.name) != (kind, name):
            raise RuntimeError(
                f"stale built-in index: {kind}/{name} -> {path} is not registered under that name; "
                "regenerate it with `python scripts/gen_cards.py`"
            )
        self._adopt(cls)
        return cls

    def _entry_points(self) -> dict[str, list[importlib.metadata.EntryPoint]]:
        """Installed ``vektorran.<kind>`` entry points (metadata only, nothing imported), without the
        stale built-in ones of an old ``vektorran`` install.

        PT-BR: Entry points ``vektorran.<kind>`` instalados (apenas metadados, nada é importado), sem os embutidos
        obsoletos de uma instalação antiga do ``vektorran``.
        """
        if self._eps is None:
            eps: dict[str, list[importlib.metadata.EntryPoint]] = {k: [] for k in KINDS}
            if self._use_entry_points:
                try:
                    found = importlib.metadata.entry_points()
                    for kind in KINDS:
                        eps[kind] = [
                            ep
                            for ep in found.select(group=f"vektorran.{kind}")
                            if ep.value.strip() not in self._builtin_values
                        ]
                except Exception:  # pragma: no cover - metadata backend issues
                    # PT: problemas no backend de metadados
                    pass
            self._eps = eps
        return self._eps

    def _load_entry_points(self, kind: str) -> None:
        """Import every entry point of group ``vektorran.<kind>`` (once).

        PT-BR: Importa todo entry point do grupo ``vektorran.<kind>`` (uma vez).
        """
        if kind in self._eps_loaded:
            return
        self._eps_loaded.add(kind)
        for ep in self._entry_points().get(kind, []):
            try:
                obj = ep.load()
            except Exception as exc:  # a broken plugin must not break the simulator
                # PT: um plugin quebrado não pode quebrar o simulador
                warnings.warn(f"failed to load plugin {ep.group}:{ep.name}: {exc}", stacklevel=3)
                continue
            try:
                if isinstance(obj, type):
                    self._adopt(obj, kind, ep.name)
                else:
                    for value in list(vars(obj).values()):
                        if isinstance(value, type) and _card_of(value) is not None:
                            self._adopt(value)
            except Exception as exc:
                warnings.warn(f"failed to register plugin {ep.group}:{ep.name}: {exc}", stacklevel=3)

    def load_plugins(self, force: bool = False) -> None:
        """Import every built-in component module and every ``vektorran.<kind>`` entry point.

        PT-BR: Importa todo módulo de componente embutido e todo entry point ``vektorran.<kind>``.
        """
        if (self._loaded and not force) or self._loading:
            return
        self._loading = True
        try:
            for kind, names in self._builtin.items():
                for name in names:
                    if name not in self._components[kind]:
                        self._resolve_builtin(kind, name)
            if force:
                self._eps = None
                self._eps_loaded.clear()
            for kind in KINDS:
                self._load_entry_points(kind)
            self._loaded = True
        finally:
            self._loading = False

    # ------------------------------------------------------------------ queries / consultas
    def _lookup(self, kind: str, name: str) -> type[Component] | None:
        """Registered or built-in class for a name or alias, without loading plugins.

        PT-BR: Classe registrada ou embutida para um nome ou alias, sem carregar plugins.
        """
        reg = self._components[kind]
        if name in reg:
            return reg[name]
        if name in self._builtin[kind]:
            return self._resolve_builtin(kind, name)
        key = str(name).lower()
        canon = self._aliases[kind].get(key) or self._builtin_aliases[kind].get(key)
        if canon is None:
            return None
        return reg.get(canon) or self._resolve_builtin(kind, canon)

    def _find(self, kind: str, name: str) -> type[Component] | None:
        """:meth:`_lookup`, then the entry points of ``kind``, then everything.

        PT-BR: :meth:`_lookup`, depois os entry points de ``kind``, depois tudo.
        """
        if kind not in self._components:
            raise UnknownComponentError(f"unknown kind {kind!r}")
        cls = self._lookup(kind, name)
        if cls is None and not self._loaded:
            self._load_entry_points(kind)
            cls = self._lookup(kind, name)
            if cls is None:
                self.load_plugins()
                cls = self._lookup(kind, name)
        return cls

    def canonical_name(self, kind: str, name: str) -> str:
        """Registered name for ``name`` (exact name, or an alias, case-insensitive); ``name``
        unchanged if neither matches (``get`` then raises).

        PT-BR: Nome registrado para ``name`` (nome exato, ou um alias, sem diferenciar maiúsculas); ``name``
        inalterado se nenhum corresponder (``get`` então gera erro).
        """
        if kind not in self._components:
            return name
        cls = self._find(kind, name)
        if cls is None:
            return name
        card = _card_of(cls)
        assert card is not None, "a registered class carries its own card"
        return str(card.name)

    def get(self, kind: str, name: str) -> type[Component]:
        """Return the registered class for ``(kind, name)`` (aliases accepted).

        PT-BR: Retorna a classe registrada para ``(kind, name)`` (aliases aceitos).
        """
        cls = self._find(kind, name)
        if cls is None:
            avail = ", ".join(sorted(self._components[kind])) or "(none)"
            raise UnknownComponentError(f"no {kind} named {name!r}; available: {avail}")
        return cls

    def get_card(self, kind: str, name: str) -> ComponentCard:
        """Card of ``(kind, name)``.

        PT-BR: Ficha de ``(kind, name)``.
        """
        card = self.get(kind, name).card
        assert card is not None
        return card

    def create(self, kind: str, name: str, params: dict[str, Any] | None = None) -> Component:
        """Instantiate a registered component with ``params`` (raises :class:`MissingExtraError`
        if the component's ``requires_extra`` is not installed).

        PT-BR: Instancia um componente registrado com ``params`` (levanta :class:`MissingExtraError` se o
        ``requires_extra`` do componente não estiver instalado).
        """
        cls = self.get(kind, name)
        card = cls.card
        if card is not None and card.requires_extra:
            miss = missing_extra(card.requires_extra)
            if miss:
                raise MissingExtraError(card.requires_extra, ", ".join(miss))
        return cls(params or {})

    def catalog(self, kind: str | None = None) -> list[ComponentCard]:
        """Cards of all registered components (optionally of one kind), sorted.

        PT-BR: Fichas de todos os componentes registrados (opcionalmente de um kind), ordenadas.
        """
        self.load_plugins()
        kinds = [kind] if kind else list(KINDS)
        out: list[ComponentCard] = []
        for k in kinds:
            if k not in self._components:
                raise UnknownComponentError(f"unknown kind {k!r}")
            for n in sorted(self._components[k]):
                c = self._components[k][n].card
                assert c is not None
                out.append(c)
        return out

    def aliases(self, kind: str | None = None) -> dict[str, dict[str, str]]:
        """``{kind: {alias: canonical name}}`` of the registered aliases (one kind or all).

        PT-BR: ``{kind: {alias: nome canônico}}`` dos aliases registrados (um kind ou todos).
        """
        self.load_plugins()
        kinds = [kind] if kind else list(KINDS)
        return {k: dict(self._aliases.get(k, {})) for k in kinds}

    def names(self, kind: str) -> list[str]:
        """Sorted component names of ``kind`` (loads every plugin).

        PT-BR: Nomes de componentes de ``kind``, ordenados (carrega todos os plugins).
        """
        self.load_plugins()
        if kind not in self._components:
            raise UnknownComponentError(f"unknown kind {kind!r}")
        return sorted(self._components[kind])


# ----------------------------------------------------------------------------- default instance / instância padrão
_DEFAULT = Registry()
#: Live views of the default registry (kept for compatibility; prefer the functions).
# PT: Visões vivas do registry padrão (mantidas por compatibilidade; prefira as funções).
_REGISTRY = _DEFAULT._components
_ALIASES = _DEFAULT._aliases


def default_registry() -> Registry:
    """The :class:`Registry` behind the module-level functions.

    PT-BR: O :class:`Registry` por trás das funções do módulo.
    """
    return _DEFAULT


def register(
    kind: str,
    name: str,
    card: ComponentCard | dict[str, Any] | None = None,
    **card_fields: Any,
) -> Callable[[T], T]:
    """Class decorator registering a component under ``(kind, name)`` with its card.

    PT-BR: Decorador de classe que registra um componente sob ``(kind, name)`` com a sua ficha.
    """
    return _DEFAULT.register(kind, name, card, **card_fields)


def unregister(kind: str, name: str) -> None:
    """Remove ``(kind, name)`` from the default registry.

    PT-BR: Remove ``(kind, name)`` do registry padrão.
    """
    _DEFAULT.unregister(kind, name)


def load_plugins(force: bool = False) -> None:
    """Import every built-in component module and every ``vektorran.<kind>`` entry point.

    PT-BR: Importa todo módulo de componente embutido e todo entry point ``vektorran.<kind>``.
    """
    _DEFAULT.load_plugins(force)


def import_path(path: str | Path) -> Any:
    """Import a module from a file path or dotted name (registering its components).

    File modules get a stable name derived from the absolute path, so importing the same
    file twice returns the cached module.

    PT-BR: Importa um módulo a partir de um caminho de arquivo ou nome pontuado (registrando os seus componentes).

    Módulos de arquivo recebem um nome estável derivado do caminho absoluto, então importar o mesmo arquivo duas
    vezes retorna o módulo em cache.
    """
    p = Path(path)
    if p.suffix == ".py" or p.exists():
        p = p.resolve()
        digest = hashlib.sha1(str(p).encode()).hexdigest()[:8]
        modname = f"vektorran_plugin_{p.stem}_{digest}"
        if modname in sys.modules:
            return sys.modules[modname]
        spec = importlib.util.spec_from_file_location(modname, p)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {p}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(modname, None)
            raise
        return module
    return importlib.import_module(str(path))


def aliases(kind: str | None = None) -> dict[str, dict[str, str]]:
    """``{kind: {alias: canonical name}}`` of the registered aliases (one kind or all).

    PT-BR: ``{kind: {alias: nome canônico}}`` dos aliases registrados (um kind ou todos).
    """
    return _DEFAULT.aliases(kind)


def canonical_name(kind: str, name: str) -> str:
    """Registered name for ``name`` (exact name, or an alias, case-insensitive); ``name``
    unchanged if neither matches (``get`` then raises).

    PT-BR: Nome registrado para ``name`` (nome exato, ou um alias, sem diferenciar maiúsculas); ``name`` inalterado se
    nenhum corresponder (``get`` então gera erro).
    """
    return _DEFAULT.canonical_name(kind, name)


def get(kind: str, name: str) -> type[Component]:
    """Return the registered class for ``(kind, name)`` (aliases accepted).

    PT-BR: Retorna a classe registrada para ``(kind, name)`` (aliases aceitos).
    """
    return _DEFAULT.get(kind, name)


def get_card(kind: str, name: str) -> ComponentCard:
    """Card of ``(kind, name)``.

    PT-BR: Ficha de ``(kind, name)``.
    """
    return _DEFAULT.get_card(kind, name)


def create(kind: str, name: str, params: dict[str, Any] | None = None) -> Component:
    """Instantiate a registered component with ``params`` (raises :class:`MissingExtraError`
    if the component's ``requires_extra`` is not installed).

    PT-BR: Instancia um componente registrado com ``params`` (levanta :class:`MissingExtraError` se o ``requires_extra``
    do componente não estiver instalado).
    """
    return _DEFAULT.create(kind, name, params)


def catalog(kind: str | None = None) -> list[ComponentCard]:
    """Cards of all registered components (optionally of one kind), sorted.

    PT-BR: Fichas de todos os componentes registrados (opcionalmente de um kind), ordenadas.
    """
    return _DEFAULT.catalog(kind)


def kinds() -> tuple[str, ...]:
    """Every component kind.

    PT-BR: Todos os kinds de componente.
    """
    return KINDS


# ----------------------------------------------------------------------------- index / índice
#: Subpackages never scanned for built-in components (front-ends and test helpers).
# PT: Subpacotes nunca varridos em busca de componentes embutidos (front-ends e auxiliares de teste).
_SCAN_SKIP = ("vektorran.cli", "vektorran.gui", "vektorran.mcp", "vektorran.testing")
_DECORATOR_RE = re.compile(r"^\s*@register\(", re.MULTILINE)


def build_builtin_index() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Scan the ``vektorran`` package and return ``(components, aliases)`` of every built-in
    ``@register`` (the content of :mod:`vektorran.core._builtin_index`). Development tool: imports
    every module that calls ``register`` and fails loudly if one cannot be imported.

    PT-BR: Varre o pacote ``vektorran`` e retorna ``(components, aliases)`` de todo ``@register`` embutido (o
    conteúdo de :mod:`vektorran.core._builtin_index`). Ferramenta de desenvolvimento: importa todo módulo que chama
    ``register`` e falha de forma explícita se algum não puder ser importado.
    """
    import vektorran

    for mi in pkgutil.walk_packages(vektorran.__path__, "vektorran."):
        if mi.ispkg or mi.name.startswith(_SCAN_SKIP) or mi.name.endswith(("__main__", "_builtin_index")):
            continue
        spec = importlib.util.find_spec(mi.name)
        origin = getattr(spec, "origin", None)
        if not origin or not origin.endswith(".py"):
            continue
        if _DECORATOR_RE.search(Path(origin).read_text(encoding="utf-8")):
            importlib.import_module(mi.name)  # a failure here is a real error, not a missing extra
            # PT: uma falha aqui é um erro real, não um extra ausente
    components: dict[str, dict[str, str]] = {}
    alias_map: dict[str, dict[str, str]] = {}
    for kind in KINDS:
        for name, cls in sorted(_REGISTRY[kind].items()):
            if not _is_builtin_class(cls) or cls.__module__.startswith(_SCAN_SKIP):
                continue
            card = _card_of(cls)
            assert card is not None
            components.setdefault(kind, {})[name] = card.class_path
            for alias in card.aliases:
                alias_map.setdefault(kind, {})[alias] = name
    return components, {k: dict(sorted(v.items())) for k, v in alias_map.items()}
