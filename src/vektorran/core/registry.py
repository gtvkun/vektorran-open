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
  e.g. a module re-import) replaces the entry; a different class raises.
* Card inheritance: if the class inherits from another registered class, every card
  field not given explicitly is copied from the parent card, *except* ``status``
  (defaults to ``experimental``), ``version`` (``0.1.0``) and ``examples``. The card
  records ``parent = "kind/name"``.
* The class must implement the methods of its kind's Protocol
  (:data:`vektorran.core.interfaces.KIND_PROTOCOLS`).
* External packages register through entry points in group ``vektorran.<kind>``
  (value: a module, or ``module:Class``; a class not yet registered is registered under
  the entry point name).

PT-BR: Registry de componentes e fichas de componente (*component cards*).

Uso: ver o exemplo acima.

Regras:

* ``(kind, name)`` é único. Registrar de novo a mesma classe (mesmo módulo + qualname, p.ex. uma reimportação
  do módulo) substitui a entrada; uma classe diferente gera erro.
* Herança de fichas: se a classe herda de outra classe registrada, todo campo da ficha não dado explicitamente
  é copiado da ficha do pai, *exceto* ``status`` (default ``experimental``), ``version`` (``0.1.0``) e
  ``examples``. A ficha registra ``parent = "kind/name"``.
* A classe deve implementar os métodos do Protocol do seu kind (:data:`vektorran.core.interfaces.KIND_PROTOCOLS`).
* Pacotes externos se registram por entry points no grupo ``vektorran.<kind>`` (valor: um módulo, ou
  ``module:Class``; uma classe ainda não registrada é registrada com o nome do entry point).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import sys
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import KINDS, required_methods

Status = Literal["validated", "tested", "experimental"]
T = TypeVar("T", bound=type)

#: Modules with the built-in components (imported lazily on first registry access).
# PT: Módulos com os componentes embutidos (importados sob demanda no primeiro acesso ao registry).
BUILTIN_MODULES: tuple[str, ...] = (
    "vektorran.deployment.hexagonal",
    "vektorran.mobility.static",
    "vektorran.channel.los.simple",
    "vektorran.channel.pathloss.free_space",
    "vektorran.channel.shadowing.none",
    "vektorran.channel.fading.flat",
    "vektorran.antenna.omni",
    "vektorran.antenna.sector",
    "vektorran.phy.csi",
    "vektorran.phy.shannon",
    "vektorran.phy.harq",
    "vektorran.mac.round_robin",
    "vektorran.mac.proportional_fair",
    "vektorran.traffic.full_buffer",
    "vektorran.rrm.association",
    "vektorran.metrics.basic",
    # Phase 1
    # PT: Fase 1
    "vektorran.deployment.tr38901",
    "vektorran.deployment.ppp",
    "vektorran.deployment.explicit",
    "vektorran.mobility.models",
    "vektorran.channel.los.tr38901",
    "vektorran.channel.pathloss.tr38901",
    "vektorran.antenna.tr38901",
    "vektorran.channel.shadowing.lognormal",
    "vektorran.channel.fading.tdl",
    "vektorran.channel.fading.block",
    "vektorran.phy.abstraction.component",
    "vektorran.phy.csi_3gpp",
    "vektorran.phy.la_olla",
    "vektorran.phy.harq_nr",
    "vektorran.traffic.models",
    "vektorran.mac.rules.channel",
    "vektorran.mac.rules.qos",
    "vektorran.mac.rules.fls",
    "vektorran.mac.rules.external",
    "vektorran.mac.optim.milp",  # needs the [optim] extra to *run* (card.requires_extra)
    # PT: precisa do extra [optim] para *rodar* (card.requires_extra)
    # RRM / mobility (handover, trajectories)
    # PT: RRM / mobilidade (handover, trajetórias)
    "vektorran.rrm.handover",
    "vektorran.rrm.metrics",
    "vektorran.mobility.trajectory",
    # MIMO (interfaces v1.2)
    "vektorran.phy.precoding.components",
    "vektorran.phy.csi_mimo",
    "vektorran.mac.mumimo",
    # Ray-based fading (TR 38.901 §7.5 / §7.7.1) and coupled LSPs
    # PT: desvanecimento baseado em raios (TR 38.901 §7.5 / §7.7.1) e LSPs acoplados
    "vektorran.channel.shadowing.lsp",
    "vektorran.channel.fading.cdl",
    "vektorran.channel.fading.stochastic",
    # RLC AM traffic wrapper
    # PT: wrapper de tráfego RLC AM
    "vektorran.traffic.rlc_am",
    # RL building blocks (interfaces v1.3; NumPy only, gymnasium imported lazily)
    # PT: blocos de RL (interfaces v1.3; só NumPy, gymnasium importado sob demanda)
    "vektorran.rl.observations",
    "vektorran.rl.actions",
    "vektorran.rl.rewards",
    "vektorran.rl.onnx_scheduler",  # runs only with the [onnx] extra (card.requires_extra)
    # PT: roda só com o extra [onnx] (card.requires_extra)
    # CSI prediction (csi_predictor kind + csi/predictive)
    # PT: predição de CSI (kind csi_predictor + csi/predictive)
    "vektorran.phy.prediction.classical",
    "vektorran.phy.prediction.learned",
    "vektorran.phy.csi_predict",
    "vektorran.rl.csi_pred_obs",  # RL observation with predicted-vs-reported CSI
    # PT: observação de RL com CSI prevista vs reportada
    # Uplink (interfaces v1.4): power control, duplexing, BSR, UL metric, UL observation
    # PT: Uplink (interfaces v1.4): controle de potência, duplexação, BSR, métrica de UL, observação de UL
    "vektorran.uplink.power_control",
    "vektorran.uplink.duplex",
    "vektorran.uplink.bsr",
    "vektorran.uplink.metrics",
    "vektorran.rl.ul_observations",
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
    pass


class UnknownComponentError(KeyError):
    pass


class ComponentCard(BaseModel):
    """The *ficha* of a component: what it is, its parameters, where it comes from.

    PT-BR: A *ficha* de um componente: o que ele é, seus parâmetros, de onde vem.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    kind: str
    summary: str = ""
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

    @property
    def available(self) -> bool:
        """False if ``requires_extra`` is set and not installed.

        PT-BR: False se ``requires_extra`` estiver definido e não instalado.
        """
        return not missing_extra(self.requires_extra)

    @property
    def ref(self) -> str:
        return f"{self.kind}/{self.name}"

    def params_table(self) -> list[dict[str, Any]]:
        """One row per parameter: name, type, default, unit, range, description.

        PT-BR: Uma linha por parâmetro: nome, tipo, default, unidade, faixa, descrição.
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
                }
            )
        return rows

    def to_dict(self) -> dict[str, Any]:
        d = self.model_dump(exclude={"params"})
        d["params"] = self.params_table()
        return d


# ----------------------------------------------------------------------------- state / estado
_REGISTRY: dict[str, dict[str, type[Component]]] = {k: {} for k in KINDS}
#: ``{kind: {alias (lower case): canonical name}}``
# PT: ``{kind: {alias (minúsculo): nome canônico}}``
_ALIASES: dict[str, dict[str, str]] = {k: {} for k in KINDS}
_LOADED = False
_LOADING = False


def _card_of(cls: type) -> ComponentCard | None:
    return cls.__dict__.get("card") if isinstance(cls.__dict__.get("card"), ComponentCard) else None


def _parent_card(cls: type) -> ComponentCard | None:
    for base in cls.__mro__[1:]:
        c = _card_of(base)
        if c is not None:
            return c
    return None


def register(
    kind: str,
    name: str,
    card: ComponentCard | dict[str, Any] | None = None,
    **card_fields: Any,
) -> Callable[[T], T]:
    """Class decorator registering a component under ``(kind, name)`` with its card.

    PT-BR: Decorador de classe que registra um componente sob ``(kind, name)`` com a sua ficha.
    """
    if kind not in _REGISTRY:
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
            base = parent.model_dump(exclude={"status", "version", "examples", "parent", "aliases"})
            base["parent"] = parent.ref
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

        existing = _REGISTRY[kind].get(name)
        if existing is not None and existing is not cls:
            same = (existing.__module__, existing.__qualname__) == (cls.__module__, cls.__qualname__)
            if not same:
                raise DuplicateComponentError(
                    f"{kind}/{name} already registered by {existing.__module__}:{existing.__qualname__}"
                )
        for alias in new_card.aliases:
            key = alias.lower()
            owner = _ALIASES[kind].get(key)
            if (key in _REGISTRY[kind] and key != name) or (owner is not None and owner != name):
                raise DuplicateComponentError(f"{kind} alias {alias!r} already used by {owner or key!r}")
        cls.kind = kind  # type: ignore[attr-defined]
        cls.name = name  # type: ignore[attr-defined]
        cls.card = new_card  # type: ignore[attr-defined]
        _REGISTRY[kind][name] = cls  # type: ignore[assignment]
        for alias in new_card.aliases:
            _ALIASES[kind][alias.lower()] = name
        return cls

    return deco


def unregister(kind: str, name: str) -> None:
    _REGISTRY[kind].pop(name, None)
    for alias in [a for a, n in _ALIASES[kind].items() if n == name]:
        del _ALIASES[kind][alias]


# ----------------------------------------------------------------------------- loading / carregamento
def load_plugins(force: bool = False) -> None:
    """Import built-in component modules and every ``vektorran.<kind>`` entry point.

    PT-BR: Importa os módulos de componentes embutidos e todo entry point ``vektorran.<kind>``.
    """
    global _LOADED, _LOADING
    if (_LOADED and not force) or _LOADING:
        return
    _LOADING = True
    try:
        for mod in BUILTIN_MODULES:
            importlib.import_module(mod)
        for kind in KINDS:
            try:
                eps: Iterable[importlib.metadata.EntryPoint] = importlib.metadata.entry_points(
                    group=f"vektorran.{kind}"
                )
            except Exception:  # pragma: no cover - metadata backend issues
                continue
            for ep in eps:
                try:
                    obj = ep.load()
                except Exception as exc:  # a broken plugin must not break the simulator
                    # PT: um plugin quebrado não pode quebrar o simulador
                    warnings.warn(f"failed to load plugin {ep.group}:{ep.name}: {exc}", stacklevel=2)
                    continue
                if isinstance(obj, type) and _card_of(obj) is None:
                    register(kind, ep.name)(obj)
        _LOADED = True
    finally:
        _LOADING = False


def import_path(path: str | Path) -> Any:
    """Import a module from a file path or dotted name (registering its components).

    File modules get a stable name derived from the absolute path, so importing the same
    file twice returns the cached module.

    PT-BR: Importa um módulo a partir de um caminho de arquivo ou nome pontuado (registrando os seus componentes).

    Módulos de arquivo recebem um nome estável derivado do caminho absoluto, então importar o mesmo arquivo duas
    vezes devolve o módulo em cache.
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


# ----------------------------------------------------------------------------- queries / consultas
def aliases(kind: str | None = None) -> dict[str, dict[str, str]]:
    """``{kind: {alias: canonical name}}`` of the registered aliases (one kind or all).

    PT-BR: ``{kind: {alias: nome canônico}}`` dos aliases registrados (um kind ou todos).
    """
    load_plugins()
    kinds = [kind] if kind else list(KINDS)
    return {k: dict(_ALIASES.get(k, {})) for k in kinds}


def canonical_name(kind: str, name: str) -> str:
    """Registered name for ``name`` (exact name, or an alias, case-insensitive); ``name``
    unchanged if neither matches (``get`` then raises).

    PT-BR: Nome registrado para ``name`` (nome exato, ou um alias, sem diferenciar maiúsculas); ``name`` inalterado se
    nenhum casar (``get`` então gera erro).
    """
    load_plugins()
    reg = _REGISTRY.get(kind, {})
    if name in reg:
        return name
    return _ALIASES.get(kind, {}).get(str(name).lower(), name)


def get(kind: str, name: str) -> type[Component]:
    """Return the registered class for ``(kind, name)`` (aliases accepted).

    PT-BR: Devolve a classe registrada para ``(kind, name)`` (aliases aceitos).
    """
    load_plugins()
    try:
        return _REGISTRY[kind][canonical_name(kind, name)]
    except KeyError:
        if kind not in _REGISTRY:
            raise UnknownComponentError(f"unknown kind {kind!r}") from None
        avail = ", ".join(sorted(_REGISTRY[kind])) or "(none)"
        raise UnknownComponentError(f"no {kind} named {name!r}; available: {avail}") from None


def get_card(kind: str, name: str) -> ComponentCard:
    card = get(kind, name).card
    assert card is not None
    return card


def create(kind: str, name: str, params: dict[str, Any] | None = None) -> Component:
    """Instantiate a registered component with ``params`` (raises :class:`MissingExtraError`
    if the component's ``requires_extra`` is not installed).

    PT-BR: Instancia um componente registrado com ``params`` (levanta :class:`MissingExtraError` se o ``requires_extra``
    do componente não estiver instalado).
    """
    cls = get(kind, name)
    card = cls.card
    if card is not None and card.requires_extra:
        miss = missing_extra(card.requires_extra)
        if miss:
            raise MissingExtraError(card.requires_extra, ", ".join(miss))
    return cls(params or {})


def catalog(kind: str | None = None) -> list[ComponentCard]:
    """Cards of all registered components (optionally of one kind), sorted.

    PT-BR: Fichas de todos os componentes registrados (opcionalmente de um kind), ordenadas.
    """
    load_plugins()
    kinds = [kind] if kind else list(KINDS)
    out: list[ComponentCard] = []
    for k in kinds:
        if k not in _REGISTRY:
            raise UnknownComponentError(f"unknown kind {k!r}")
        for n in sorted(_REGISTRY[k]):
            c = _REGISTRY[k][n].card
            assert c is not None
            out.append(c)
    return out


def kinds() -> tuple[str, ...]:
    return KINDS
