"""GUI backend: everything the graphical interface does, without any GUI toolkit.

The Panel app (:mod:`vektorran.gui.app`) is a thin layer over these functions, so they
are unit-tested directly and can also be used from notebooks or other front ends.

Sections
--------
* **Catalog** — :func:`list_components`, :func:`component_detail`, :func:`list_scenarios`,
  :func:`scenario_tree`.
* **Widget specs** — :func:`widget_specs` turns a pydantic ``Params`` (or config section)
  model into a list of :class:`WidgetSpec` (type, default, bounds, unit, options).
* **Scenario drafts** — :func:`editor_state` (values of a base scenario),
  :func:`make_child` (minimal ``extends`` child from edited values), :func:`validate_child`,
  :func:`child_yaml`, :func:`save_scenario`.
* **New component** — :func:`create_component` (wraps ``vektor new``'s scaffold),
  :func:`test_component` (contract tests + smoke run), :func:`run_pytest`.
* **Runs** — :class:`RunJob` (background thread, progress, cancel, live snapshot, layout).
* **Compare** — :func:`compare_schedulers` (same scenario and seed = common random numbers),
  :func:`compare_to_csv`.
* **Results** — :func:`load_results`, :func:`results_curves`, :func:`list_saved_results`.
* :class:`Task` — generic cancellable background task with progress.

PT-BR: Backend da GUI: tudo o que a interface gráfica faz, sem nenhum toolkit gráfico.

A aplicação Panel (:mod:`vektorran.gui.app`) é uma camada fina sobre estas funções, então elas são testadas
diretamente e também podem ser usadas a partir de notebooks ou outros front-ends.

Seções:

* **Catálogo** — :func:`list_components`, :func:`component_detail`, :func:`list_scenarios`,
  :func:`scenario_tree`.
* **Especificações de widgets** — :func:`widget_specs` transforma um modelo pydantic ``Params`` (ou de seção da
  config) numa lista de :class:`WidgetSpec` (tipo, default, limites, unidade, opções).
* **Rascunhos de cenário** — :func:`editor_state` (valores de um cenário base), :func:`make_child` (filho
  ``extends`` mínimo a partir dos valores editados), :func:`validate_child`, :func:`child_yaml`,
  :func:`save_scenario`.
* **Novo componente** — :func:`create_component` (envolve o scaffold do ``vektor new``), :func:`test_component`
  (testes de contrato + execução de fumaça), :func:`run_pytest`.
* **Execuções** — :class:`RunJob` (thread em segundo plano, progresso, cancelamento, snapshot ao vivo, layout).
* **Comparação** — :func:`compare_schedulers` (mesmo cenário e semente = números aleatórios comuns),
  :func:`compare_to_csv`.
* **Resultados** — :func:`load_results`, :func:`results_curves`, :func:`list_saved_results`.
* :class:`Task` — tarefa genérica cancelável em segundo plano com progresso.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ValidationError

from vektorran.core import registry
from vektorran.core.config import (
    COMPONENT_FIELDS,
    CarrierConfig,
    ChannelConfig,
    MacConfig,
    MimoConfig,
    PhyConfig,
    ResultsConfig,
    RrmConfig,
    ScenarioConfig,
    SimulationConfig,
    apply_overrides,
    catalog_dir,
    find_scenario,
    load_raw,
    load_scenario,
)
from vektorran.core.interfaces import KINDS

STATUS_ORDER = {"validated": 0, "tested": 1, "experimental": 2}

#: Component choices that may be absent from a scenario (``None``).
# PT: Escolhas de componente que podem estar ausentes de um cenário (``None``).
OPTIONAL_COMPONENTS = frozenset({"phy.precoder", "rrm.handover"})

#: Scalar (non-component) sections of a scenario shown in the editor: (dotted path, model).
# PT: Seções escalares (não componentes) de um cenário mostradas no editor: (caminho pontuado, modelo).
SCALAR_SECTIONS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("simulation", SimulationConfig),
    ("carrier", CarrierConfig),
    ("channel", ChannelConfig),
    ("phy", PhyConfig),
    ("phy.mimo", MimoConfig),
    ("mac", MacConfig),
    ("rrm", RrmConfig),
    ("results", ResultsConfig),
)

#: Fields derived by the config validators: when the field they depend on is edited and they
#: are not, the child sets them to ``None`` so they are recomputed (key -> dependencies).
# PT: Campos derivados pelos validadores da config: quando o campo do qual dependem é editado e eles não, o filho os
# define como ``None`` para que sejam recalculados (chave -> dependências).
DERIVED_FIELDS: dict[str, tuple[str, ...]] = {
    "simulation.scs_khz": ("simulation.numerology",),
    "carrier.n_rb": ("carrier.bandwidth_mhz", "simulation.numerology", "simulation.scs_khz", "carrier.fc_ghz"),
}


# ============================================================================ helpers / auxiliares
def _jsonable(v: Any) -> Any:
    """Normalize a value for comparisons/YAML (tuples -> lists, numpy -> Python).

    PT-BR: Normaliza um valor para comparações/YAML (tuplas -> listas, numpy -> Python).
    """
    if isinstance(v, BaseModel):
        return v.model_dump(mode="json")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _equal(a: Any, b: Any) -> bool:
    a, b = _jsonable(a), _jsonable(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (a == b and type(a) is type(b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return float(a) == float(b)
    return bool(a == b)


def get_path(data: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    obj: Any = data
    for part in dotted.split("."):
        if not isinstance(obj, Mapping) or part not in obj:
            return default
        obj = obj[part]
    return obj


def ecdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF ``(x sorted, F(x))`` of the finite values.

    PT-BR: CDF empírica ``(x ordenado, F(x))`` dos valores finitos.
    """
    x = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float).ravel()
    x = np.sort(x[np.isfinite(x)])
    if x.size == 0:
        return x, x
    return x, np.arange(1, x.size + 1) / x.size


# ============================================================================ catalog / catálogo
def card_dict(card: registry.ComponentCard) -> dict[str, Any]:
    """JSON-friendly card with params table, availability, lineage and source file.

    PT-BR: Ficha amigável a JSON com tabela de params, disponibilidade, linhagem e arquivo-fonte.
    """
    d = card.to_dict()
    d["ref"] = card.ref
    d["available"] = card.available
    d["lineage"] = component_lineage(card.kind, card.name)
    d["source_file"] = component_source_file(card.kind, card.name)
    return d


def component_lineage(kind: str, name: str) -> list[str]:
    """``["kind/root", ..., "kind/name"]`` following the card ``parent`` links.

    PT-BR: ``["kind/root", ..., "kind/name"]`` seguindo os links ``parent`` das fichas.
    """
    chain = [f"{kind}/{name}"]
    card = registry.get_card(kind, name)
    seen = {card.ref}
    while card.parent and card.parent not in seen:
        seen.add(card.parent)
        chain.insert(0, card.parent)
        pk, _, pn = card.parent.partition("/")
        try:
            card = registry.get_card(pk, pn)
        except registry.UnknownComponentError:
            break
    return chain


def component_source_file(kind: str, name: str) -> str | None:
    cls = registry.get(kind, name)
    mod = sys.modules.get(cls.__module__)
    f = getattr(mod, "__file__", None)
    return str(Path(f).resolve()) if f else None


def plugin_file_for(kind: str, name: str) -> str | None:
    """Source file of a component loaded from a ``.py`` file (``plugins:`` entry), else None.

    PT-BR: Arquivo-fonte de um componente carregado de um arquivo ``.py`` (entrada ``plugins:``), senão None.
    """
    cls = registry.get(kind, name)
    if cls.__module__.startswith("vektorran_plugin_"):
        return component_source_file(kind, name)
    return None


def list_components(
    kind: str | None = None,
    query: str = "",
    status: str | Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Cards (as dicts) filtered by kind, status and a case-insensitive text query over
    name, summary, description, references and parameter names.

    PT-BR: Fichas (como dicts) filtradas por kind, status e uma consulta de texto sem diferenciar maiúsculas sobre nome,
    resumo, descrição, referências e nomes de parâmetros.
    """
    cards = registry.catalog(kind or None)
    if isinstance(status, str):
        status = [status] if status else None
    allowed = set(status) if status else None
    q = query.strip().lower()
    out = []
    for c in cards:
        if allowed is not None and c.status not in allowed:
            continue
        if q:
            hay = " ".join(
                [c.name, c.kind, c.summary, c.description, *c.references, *c.params.model_fields.keys()]
            ).lower()
            if not all(tok in hay for tok in q.split()):
                continue
        out.append(card_dict(c))
    return out


def component_names(kind: str) -> list[str]:
    return [c.name for c in registry.catalog(kind)]


def kinds_with_components() -> list[str]:
    return [k for k in KINDS if registry.catalog(k)]


def catalog_counts() -> dict[str, int]:
    return {k: len(registry.catalog(k)) for k in KINDS}


def _scenario_files(workspace: str | Path | None) -> list[Path]:
    files = sorted(catalog_dir().glob("*.yaml"))
    if workspace is not None:
        ws = Path(workspace) / "scenarios"
        if ws.is_dir():
            files += sorted(ws.glob("*.yaml")) + sorted(ws.glob("*.yml"))
    return files


def list_scenarios(workspace: str | Path | None = None) -> list[dict[str, Any]]:
    """Catalog scenarios (+ the workspace's ``scenarios/*.yaml``): name, description,
    ``extends``, lineage, path, origin (``catalog`` | ``workspace``) and summary numbers.
    Parsed entries are cached per file (path, mtime, size).

    PT-BR: Cenários do catálogo (+ os ``scenarios/*.yaml`` do workspace): nome, descrição, ``extends``, linhagem,
    caminho,
    origem (``catalog`` | ``workspace``) e números de resumo. As entradas interpretadas ficam em cache por arquivo
    (caminho, mtime, tamanho).
    """
    out = []
    cat = catalog_dir().resolve()
    for p in _scenario_files(workspace):
        try:
            st = p.stat()
            key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
        except OSError:
            continue
        if key in _SCENARIO_CACHE:
            out.append(copy.deepcopy(_SCENARIO_CACHE[key]))
            continue
        origin = "catalog" if p.parent.resolve() == cat else "workspace"
        ref = p.stem if origin == "catalog" else str(p.resolve())
        try:
            with open(p, encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            merged, lineage = load_raw(p)
            err = ""
        except Exception as exc:  # a broken user file must not break the listing
            # PT: um arquivo de usuário quebrado não pode quebrar a listagem
            data, merged, lineage, err = {}, {}, [], str(exc)
        ext = data.get("extends")
        out.append(
            {
                "name": data.get("name", p.stem),
                "ref": ref,
                "file": str(p.resolve()),
                "origin": origin,
                "description": merged.get("description", data.get("description", "")),
                "extends": ext,
                "lineage": lineage,
                "scheduler": _spec_name(get_path(merged, "mac.scheduler")),
                "deployment": _spec_name(merged.get("deployment")),
                "traffic": _spec_name(merged.get("traffic")),
                "error": err,
            }
        )
        if not err:
            _SCENARIO_CACHE[key] = copy.deepcopy(out[-1])
    return out


_SCENARIO_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _spec_name(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, Mapping):
        return str(spec.get("name", ""))
    return ""


def scenario_tree(scenarios: list[dict[str, Any]] | None = None) -> dict[str, list[str]]:
    """``{parent label: [child labels]}`` from the lineage of every scenario (roots under ``""``).

    PT-BR: ``{rótulo do pai: [rótulos dos filhos]}`` a partir da linhagem de todo cenário (raízes sob ``""``).
    """
    scenarios = list_scenarios() if scenarios is None else scenarios
    tree: dict[str, list[str]] = {}
    for s in scenarios:
        lin = [_label(x) for x in s["lineage"]] or [s["name"]]
        parent = lin[-2] if len(lin) > 1 else ""
        tree.setdefault(parent, [])
        if lin[-1] not in tree[parent]:
            tree[parent].append(lin[-1])
    return tree


def _label(lineage_entry: str) -> str:
    if lineage_entry.startswith("catalog:"):
        return lineage_entry.split(":", 1)[1]
    return Path(lineage_entry).stem


# ============================================================================ widget specs / especificações de widgets
@dataclass
class WidgetSpec:
    """How to edit one field: ``widget`` in ``float | int | bool | select | text | yaml``.

    PT-BR: Como editar um campo: ``widget`` em ``float | int | bool | select | text | yaml``.
    """

    name: str
    widget: str
    default: Any = None
    label: str = ""
    description: str = ""
    unit: str = ""
    start: float | None = None
    end: float | None = None
    start_exclusive: bool = False
    end_exclusive: bool = False
    options: list[Any] = field(default_factory=list)
    nullable: bool = False
    required: bool = False

    @property
    def range_text(self) -> str:
        parts = []
        if self.start is not None:
            parts.append(f"{'>' if self.start_exclusive else '>='}{self.start:g}")
        if self.end is not None:
            parts.append(f"{'<' if self.end_exclusive else '<='}{self.end:g}")
        if self.options:
            parts.append("in " + "|".join(map(str, self.options)))
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["range"] = self.range_text
        return d

    def parse(self, raw: Any) -> Any:
        """Convert a widget value (text for ``text``/``yaml``/nullable fields) to the field value.

        PT-BR: Converte um valor de widget (texto para campos ``text``/``yaml``/anuláveis) no valor do campo.
        """
        if self.widget in ("yaml", "text") or (self.nullable and isinstance(raw, str)):
            if isinstance(raw, str):
                s = raw.strip()
                if s == "" or s.lower() in ("none", "null", "~"):
                    return None if (self.nullable or self.widget == "yaml") else ""
                if self.widget == "text" and not self.nullable:
                    return raw
                try:
                    return yaml.safe_load(s)
                except yaml.YAMLError as exc:
                    raise ValueError(f"{self.name}: invalid YAML: {exc}") from None
            return raw
        if self.widget == "int" and raw is not None:
            return int(raw)
        if self.widget == "float" and raw is not None:
            return float(raw)
        return raw

    def format(self, value: Any) -> Any:
        """Value -> widget value (inverse of :meth:`parse`).

        PT-BR: Valor -> valor do widget (inversa de :meth:`parse`).
        """
        if self.widget == "yaml" or (self.nullable and self.widget not in ("select", "bool")):
            if value is None:
                return ""
            if self.widget == "text":
                return str(value)
            return yaml.safe_dump(_jsonable(value), default_flow_style=True, sort_keys=False).strip()
        return value


def _is_model_type(tp: Any) -> bool:
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return True
    return any(_is_model_type(a) for a in typing.get_args(tp))


def widget_specs(model: type[BaseModel], skip_models: bool = False) -> list[WidgetSpec]:
    """One :class:`WidgetSpec` per field of a pydantic model (component ``Params`` or a
    config section). ``skip_models`` drops fields whose type is itself a model (nested
    sections, component specs).

    PT-BR: Um :class:`WidgetSpec` por campo de um modelo pydantic (``Params`` de componente ou uma seção da config).
    ``skip_models`` descarta campos cujo tipo é ele mesmo um modelo (seções aninhadas, specs de componente).
    """
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})
    props = schema.get("properties", {})
    out = []
    for name, fld in model.model_fields.items():
        if skip_models and _is_model_type(fld.annotation):
            continue
        prop = dict(props.get(name, {}))
        nullable = False
        if "anyOf" in prop:
            variants = [v for v in prop["anyOf"] if v.get("type") != "null"]
            nullable = len(variants) < len(prop["anyOf"])
            if len(variants) == 1:
                merged = {k: v for k, v in prop.items() if k != "anyOf"}
                merged.update(variants[0])
                prop = merged
            else:
                prop = {k: v for k, v in prop.items() if k != "anyOf"} | {"type": "mixed"}
        if "$ref" in prop:
            ref = defs.get(prop["$ref"].split("/")[-1], {})
            prop = {**ref, **{k: v for k, v in prop.items() if k != "$ref"}}
        if "allOf" in prop and len(prop["allOf"]) == 1 and "$ref" in prop["allOf"][0]:
            ref = defs.get(prop["allOf"][0]["$ref"].split("/")[-1], {})
            prop = {**ref, **{k: v for k, v in prop.items() if k != "allOf"}}
        typ = prop.get("type")
        if "enum" in prop or "const" in prop:
            widget = "select"
            options = list(prop.get("enum", [prop.get("const")]))
            if nullable:
                options = [None, *options]
        elif typ == "boolean" and not nullable:
            widget, options = "bool", []
        elif typ == "integer":
            widget, options = "int", []
        elif typ == "number":
            widget, options = "float", []
        elif typ == "string":
            widget, options = "text", []
        else:
            widget, options = "yaml", []
        extra = fld.json_schema_extra if isinstance(fld.json_schema_extra, dict) else {}
        required = fld.is_required()
        default = None if required else _jsonable(fld.get_default(call_default_factory=True))
        spec = WidgetSpec(
            name=name,
            widget=widget,
            default=default,
            label=prop.get("title", name),
            description=fld.description or "",
            unit=str(extra.get("unit", prop.get("unit", "")) or ""),
            options=options,
            nullable=nullable,
            required=required,
        )
        if "minimum" in prop:
            spec.start = float(prop["minimum"])
        if "exclusiveMinimum" in prop:
            spec.start, spec.start_exclusive = float(prop["exclusiveMinimum"]), True
        if "maximum" in prop:
            spec.end = float(prop["maximum"])
        if "exclusiveMaximum" in prop:
            spec.end, spec.end_exclusive = float(prop["exclusiveMaximum"]), True
        out.append(spec)
    return out


def component_widget_specs(kind: str, name: str) -> list[WidgetSpec]:
    return widget_specs(registry.get(kind, name).Params)


def section_widget_specs(path: str) -> list[WidgetSpec]:
    model = dict(SCALAR_SECTIONS)[path]
    return widget_specs(model, skip_models=True)


def validate_params(kind: str, name: str, params: Mapping[str, Any]) -> list[str]:
    """Errors (``"field: message"``) of ``params`` for a component (empty = valid).

    PT-BR: Erros (``"field: message"``) de ``params`` para um componente (vazio = válido).
    """
    try:
        registry.get(kind, name).Params.model_validate(dict(params))
    except ValidationError as exc:
        return [_fmt_err(e) for e in exc.errors()]
    return []


def _fmt_err(e: Mapping[str, Any]) -> str:
    loc = ".".join(str(x) for x in e.get("loc", ()) if x != "__root__")
    msg = str(e.get("msg", ""))
    return f"{loc}: {msg}" if loc else msg


# ============================================================================ scenario drafts / rascunhos de cenário
def resolve_ref(ref: str | Path) -> str:
    """Absolute file path of a scenario reference (catalog name or path).

    PT-BR: Caminho absoluto do arquivo de uma referência de cenário (nome do catálogo ou caminho).
    """
    return str(find_scenario(ref))


def base_config(base: str | Path | None) -> ScenarioConfig:
    """Validated config of the base scenario (``None`` = the built-in defaults).

    PT-BR: Config validada do cenário base (``None`` = os defaults embutidos).
    """
    if base in (None, ""):
        return ScenarioConfig()
    return load_scenario(str(base))


def editor_state(base: str | Path | None) -> dict[str, Any]:
    """Resolved values of a base scenario in the editor's flat form:
    ``{"components": {path: {"kind", "name", "params"}}, "scalars": {"sec.field": v}, "metrics": [...]}``.

    PT-BR: Valores resolvidos de um cenário base na forma plana do editor:
    ``{"components": {path: {"kind", "name", "params"}}, "scalars": {"sec.field": v}, "metrics": [...]}``.
    """
    cfg = base_config(base)
    raw = cfg.resolved()
    comps = {}
    for path, kind in COMPONENT_FIELDS:
        spec = get_path(raw, path)
        comps[path] = {
            "kind": kind,
            "name": spec["name"] if spec else None,
            "params": dict(spec["params"]) if spec else {},
        }
    scalars = {}
    for sec, _model in SCALAR_SECTIONS:
        for ws in section_widget_specs(sec):
            scalars[f"{sec}.{ws.name}"] = get_path(raw, f"{sec}.{ws.name}")
    return {
        "name": cfg.name,
        "description": cfg.description,
        "lineage": list(cfg.lineage),
        "components": comps,
        "scalars": scalars,
        "metrics": [m["name"] for m in raw["metrics"]],
        "metric_params": {m["name"]: m["params"] for m in raw["metrics"]},
        "plugins": list(cfg.plugins),
    }


def make_child(
    base: str | Path | None,
    name: str,
    description: str = "",
    components: Mapping[str, Mapping[str, Any] | None] | None = None,
    scalars: Mapping[str, Any] | None = None,
    metrics: list[str] | None = None,
    plugins: Iterable[str] = (),
) -> dict[str, Any]:
    """Minimal child scenario (dict) that ``extends`` ``base`` and overrides only what differs.

    ``components``: ``{path: {"name": ..., "params": {...}} | None}`` (``None`` removes an
    optional component); ``scalars``: ``{"section.field": value}``; ``metrics``: list of
    metric names. Values equal to the base's resolved values are dropped. A component whose
    name changes keeps only the parameters that differ from the new component's defaults.
    Plugins needed by file-loaded components are added automatically.

    PT-BR: Cenário filho mínimo (dict) que faz ``extends`` de ``base`` e substitui só o que difere.

    ``components``: ``{path: {"name": ..., "params": {...}} | None}`` (``None`` remove um componente opcional);
    ``scalars``: ``{"section.field": value}``; ``metrics``: lista de nomes de métricas. Valores iguais aos valores
    resolvidos da base são descartados. Um componente cujo nome muda mantém só os parâmetros que diferem dos
    defaults do novo componente. Plugins necessários a componentes carregados de arquivo são adicionados
    automaticamente.
    """
    state = editor_state(base)
    overrides: dict[str, Any] = {}
    plugin_list = [str(p) for p in plugins]
    for path, new in (components or {}).items():
        old = state["components"][path]
        if new is None or not new.get("name"):
            if old["name"] is not None:
                if path not in OPTIONAL_COMPONENTS:
                    raise ValueError(f"{path} is required")
                overrides[path] = None
            continue
        kind = dict(COMPONENT_FIELDS)[path]
        nname, nparams = str(new["name"]), dict(new.get("params") or {})
        pf = plugin_file_for(kind, nname)
        if pf and pf not in plugin_list:
            plugin_list.append(pf)
        if nname == old["name"]:
            diff = {k: v for k, v in nparams.items() if not _equal(v, old["params"].get(k))}
            for k, v in diff.items():
                overrides[f"{path}.params.{k}"] = _jsonable(v)
        else:
            defaults = {s.name: s.default for s in component_widget_specs(kind, nname)}
            diff = {k: _jsonable(v) for k, v in nparams.items() if k not in defaults or not _equal(v, defaults[k])}
            overrides[path] = {"name": nname, "params": diff} if diff else nname
    changed = set()
    for key, val in (scalars or {}).items():
        if not _equal(val, state["scalars"].get(key)):
            overrides[key] = _jsonable(val)
            changed.add(key)
    for derived, deps in DERIVED_FIELDS.items():
        if derived not in changed and any(d in changed for d in deps):
            overrides[derived] = None
    if metrics is not None and list(metrics) != state["metrics"]:
        mp = state["metric_params"]
        overrides["metrics"] = [{"name": m, "params": mp[m]} if mp.get(m) else m for m in metrics]
    child: dict[str, Any] = {}
    if base not in (None, ""):
        child["extends"] = str(base)
    child["name"] = name or "my_scenario"
    if description:
        child["description"] = description
    plugin_list = [p for p in plugin_list if p not in state["plugins"]]
    if plugin_list:
        child["plugins"] = plugin_list
    body = apply_overrides({}, {k: v for k, v in overrides.items() if k != "metrics"})
    child.update(body)
    if "metrics" in overrides:
        child["metrics"] = overrides["metrics"]
    return child


def validate_child(child: Mapping[str, Any]) -> tuple[ScenarioConfig | None, list[str]]:
    """Validate a child scenario dict; returns ``(config, [])`` or ``(None, errors)``.

    PT-BR: Valida um dict de cenário filho; devolve ``(config, [])`` ou ``(None, errors)``.
    """
    try:
        cfg = load_scenario(copy.deepcopy(dict(child)))
    except ValidationError as exc:
        return None, [_fmt_err(e) for e in exc.errors()]
    except (ValueError, FileNotFoundError, ImportError, registry.UnknownComponentError) as exc:
        return None, [str(exc)]
    return cfg, []


def child_yaml(child: Mapping[str, Any], header: str = "") -> str:
    text = yaml.safe_dump(_jsonable(dict(child)), sort_keys=False, allow_unicode=True)
    if header:
        text = "".join(f"# {line}\n" for line in header.splitlines()) + text
    return text


def save_scenario(child: Mapping[str, Any], path: str | Path, header: str | None = None) -> Path:
    """Write the child scenario YAML. ``extends``/``plugins`` that are absolute paths are made
    relative to the target folder when possible, so the files can be moved together.

    PT-BR: Escreve o YAML do cenário filho. ``extends``/``plugins`` que são caminhos absolutos são tornados relativos à
    pasta de destino quando possível, para que os arquivos possam ser movidos juntos.
    """
    path = Path(path)
    if path.suffix not in (".yaml", ".yml"):
        path = path.with_suffix(".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = copy.deepcopy(dict(child))

    def rel(p: str) -> str:
        if not os.path.isabs(p):
            return p
        try:
            return Path(os.path.relpath(p, path.parent.resolve())).as_posix()
        except ValueError:  # other drive (Windows) / PT: outra unidade de disco (Windows)
            return p

    ext = data.get("extends")
    if isinstance(ext, str):
        data["extends"] = rel(ext)
    elif isinstance(ext, list):
        data["extends"] = [rel(e) for e in ext]
    if data.get("plugins"):
        data["plugins"] = [rel(p) if p.endswith(".py") else p for p in data["plugins"]]
    if header is None:
        header = f"Scenario created with the VektorRAN GUI on {time.strftime('%Y-%m-%d %H:%M')}."
    path.write_text(child_yaml(data, header), encoding="utf-8")
    return path


def load_scenario_file(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ============================================================================ new component / novo componente
def create_component(kind: str, base: str, name: str, out_dir: str | Path) -> dict[str, dict[str, str]]:
    """Run the ``vektor new`` scaffold; returns ``{role: {"path", "content"}}``
    (roles ``module``, ``test``, ``example``).

    PT-BR: Roda o scaffold do ``vektor new``; devolve ``{role: {"path", "content"}}`` (papéis ``module``, ``test``,
    ``example``).
    """
    from vektorran.cli.scaffold import generate

    files = generate(kind, base, name, Path(out_dir))
    return {k: {"path": str(p.resolve()), "content": p.read_text(encoding="utf-8")} for k, p in files.items()}


def import_component_file(path: str | Path, reload: bool = True) -> None:
    """Import (or re-import after edits) a component ``.py`` file, registering its components.

    PT-BR: Importa (ou reimporta após edições) um arquivo ``.py`` de componente, registrando os seus componentes.
    """
    p = Path(path).resolve()
    if reload:
        for modname, mod in list(sys.modules.items()):
            f = getattr(mod, "__file__", None)
            if modname.startswith("vektorran_plugin_") and f and Path(f).resolve() == p:
                del sys.modules[modname]
    registry.import_path(p)


def test_component(
    kind: str,
    name: str,
    module_path: str | Path | None = None,
    smoke_scenario: str | Path | None = None,
    smoke_slots: int = 5,
) -> dict[str, Any]:
    """Contract tests of ``kind/name`` (after (re)importing ``module_path``) plus an optional
    smoke run of ``smoke_scenario``. Returns ``{"results": [...], "passed", "failed",
    "warnings", "ok", "smoke": {"ok", "message"} | None, "error"}``.

    PT-BR: Testes de contrato de ``kind/name`` (após (re)importar ``module_path``) mais uma execução de fumaça opcional
    de
    ``smoke_scenario``. Devolve ``{"results": [...], "passed", "failed", "warnings", "ok", "smoke": {"ok",
    "message"} | None, "error"}``.
    """
    from vektorran.testing.contracts import run_contracts

    out: dict[str, Any] = {"results": [], "passed": 0, "failed": 0, "warnings": 0, "ok": False, "smoke": None}
    try:
        if module_path is not None:
            import_component_file(module_path)
        card = registry.get_card(kind, name)
        miss = registry.missing_extra(card.requires_extra)
        if miss:
            out["error"] = f"skipped: needs extra [{card.requires_extra}] ({', '.join(miss)})"
            return out
        res = run_contracts(kind, name)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
        return out
    out["results"] = [
        {
            "check": r.check,
            "status": "PASS" if r.passed else ("FAIL" if r.severity == "required" else "WARN"),
            "severity": r.severity,
            "message": r.message,
            "params": json.dumps(r.params) if r.params else "",
        }
        for r in res
    ]
    out["failed"] = sum(1 for r in res if not r.passed and r.severity == "required")
    out["warnings"] = sum(1 for r in res if not r.passed and r.severity != "required")
    out["passed"] = len(res) - out["failed"] - out["warnings"]
    out["ok"] = out["failed"] == 0
    if smoke_scenario is not None:
        try:
            from vektorran.core.engine import Simulator

            sim = Simulator(str(smoke_scenario), overrides={"results.record": False})
            for _ in range(int(smoke_slots)):
                sim.step()
            out["smoke"] = {"ok": True, "message": f"{smoke_slots} slots OK: {_short_summary(sim.summary())}"}
        except Exception as exc:
            out["smoke"] = {"ok": False, "message": f"{type(exc).__name__}: {exc}"}
            out["ok"] = False
    return out


def _short_summary(s: Mapping[str, float]) -> str:
    keys = [k for k in ("mean_ue_tput_mbps", "p5_ue_tput_mbps", "jain_index") if k in s]
    return ", ".join(f"{k}={s[k]:.3g}" for k in keys)


def run_pytest(folder: str | Path, timeout: float = 600) -> dict[str, Any]:
    """Run ``pytest -q`` on a generated component folder in a subprocess.

    PT-BR: Roda ``pytest -q`` numa pasta de componente gerada, num subprocesso.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(folder)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(folder),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "output": f"timeout after {timeout} s"}
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "output": proc.stdout + proc.stderr}


# ========================================================================== background tasks / tarefas em segundo plano
class Cancelled(Exception):
    """Raised inside a task when cancellation was requested.

    PT-BR: Levantada dentro de uma tarefa quando o cancelamento foi pedido.
    """


class Task:
    """Run ``fn(progress, cancelled)`` in a daemon thread.

    ``progress(fraction, message)`` updates :attr:`fraction`/:attr:`message`;
    ``cancelled()`` returns True once :meth:`cancel` was called (the function should then
    stop, e.g. by raising :class:`Cancelled`). States: ``idle, running, done, cancelled, error``.

    PT-BR: Roda ``fn(progress, cancelled)`` numa thread daemon.

    ``progress(fraction, message)`` atualiza :attr:`fraction`/:attr:`message`; ``cancelled()`` devolve True depois
    que :meth:`cancel` foi chamado (a função deve então parar, p.ex. levantando :class:`Cancelled`). Estados:
    ``idle, running, done, cancelled, error``.
    """

    def __init__(self, fn: Callable[[Callable[[float, str], None], Callable[[], bool]], Any]):
        self.fn = fn
        self.state = "idle"
        self.fraction = 0.0
        self.message = ""
        self.result: Any = None
        self.error = ""
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def _progress(self, fraction: float, message: str = "") -> None:
        self.fraction = float(min(max(fraction, 0.0), 1.0))
        self.message = message

    def _run(self) -> None:
        try:
            self.result = self.fn(self._progress, self._cancel.is_set)
            self.state = "cancelled" if self._cancel.is_set() else "done"
        except Cancelled:
            self.state = "cancelled"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            self.state = "error"

    def start(self) -> Task:
        if self.state == "running":
            raise RuntimeError("task already running")
        self.state = "running"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self.state == "running"


class RunJob:
    """A scenario run in a background thread with live statistics.

    Usage: ``job = RunJob("minimal", n_slots=200).start()``; poll :meth:`snapshot` and
    :meth:`layout`; :meth:`cancel` stops after the current slot (partial results are kept);
    :attr:`results` is the :class:`~vektorran.core.results.Results` at the end.

    PT-BR: Uma execução de cenário numa thread em segundo plano com estatísticas ao vivo.

    Uso: ``job = RunJob("minimal", n_slots=200).start()``; consulte :meth:`snapshot` e :meth:`layout`;
    :meth:`cancel` para após o slot atual (os resultados parciais são mantidos); :attr:`results` é o
    :class:`~vektorran.core.results.Results` ao final.
    """

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig,
        n_slots: int | None = None,
        seed: int | None = None,
        overrides: Mapping[str, Any] | None = None,
        record: bool = True,
    ):
        self.scenario = scenario
        self.n_slots_req = n_slots
        self.seed = seed
        self.overrides = dict(overrides or {})
        self.overrides.setdefault("results.record", bool(record))
        self.sim: Any = None
        self.results: Any = None
        self.n_slots = int(n_slots or 0)
        self.slot = 0
        self.state = "idle"
        self.error = ""
        self.wall_s = 0.0
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._cell_tput: list[np.ndarray] = []
        self._nack: list[float] = []
        self._bits: np.ndarray | None = None
        self._eff_sum: np.ndarray | None = None
        self._eff_n: np.ndarray | None = None
        self._wb: np.ndarray | None = None
        self._serving: np.ndarray | None = None
        self._ue_pos: np.ndarray | None = None

    # ------------------------------------------------------------------ control / controle
    def start(self) -> RunJob:
        if self.state in ("building", "running"):
            raise RuntimeError("run already in progress")
        self.state = "building"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def run_sync(self) -> RunJob:
        """Run in the calling thread (tests, scripts).

        PT-BR: Roda na thread chamadora (testes, scripts).
        """
        self.state = "building"
        self._run()
        return self

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def done(self) -> bool:
        return self.state in ("done", "cancelled", "error")

    @property
    def fraction(self) -> float:
        return self.slot / self.n_slots if self.n_slots else 0.0

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        from vektorran.core.engine import Simulator

        t0 = time.perf_counter()
        try:
            sim = Simulator(self.scenario, seed=self.seed, overrides=self.overrides)  # type: ignore[arg-type]
            self.sim = sim
            n = int(self.n_slots_req or sim.config.simulation.n_slots)
            info = sim.info
            with self._lock:
                self.n_slots = n
                self._bits = np.zeros(info.n_ues)
                self._eff_sum = np.zeros(info.n_ues)
                self._eff_n = np.zeros(info.n_ues)
                self._wb = np.asarray(sim.wideband_sinr_db, dtype=float).copy()
                self._serving = np.asarray(sim.ues.serving_cell).copy()
                self._ue_pos = np.asarray(sim.ues.pos_m).copy()
            self.state = "running"
            dt = info.slot_duration_s
            for _ in range(n):
                if self._cancel.is_set():
                    break
                rep = sim.step()
                ue = rep.ue
                sched = np.asarray(ue["scheduled"], dtype=bool)
                eff = np.asarray(ue["sinr_eff_db"], dtype=float)
                ok = sched & np.isfinite(eff)
                nack = float(1.0 - np.asarray(ue["ack"], dtype=bool)[sched].mean()) if sched.any() else float("nan")
                with self._lock:
                    self._bits += np.asarray(ue["served_bits"], dtype=float)
                    self._eff_sum[ok] += eff[ok]  # type: ignore[index]
                    self._eff_n[ok] += 1  # type: ignore[index]
                    self._cell_tput.append(np.asarray(rep.cell["served_bits"], dtype=float) / dt / 1e6)
                    self._nack.append(nack)
                    self._wb = np.asarray(ue["wideband_sinr_db"], dtype=float).copy()
                    self._serving = np.asarray(ue["serving_cell"]).copy()
                    self._ue_pos = np.asarray(sim.ues.pos_m).copy()
                    self.slot = rep.slot + 1
            self.results = sim.results()
            self.state = "cancelled" if self._cancel.is_set() else "done"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            self.state = "error"
        finally:
            self.wall_s = time.perf_counter() - t0

    # ------------------------------------------------------------------ views / visões
    def snapshot(self, window: int = 20) -> dict[str, Any]:
        """Live statistics: per-slot mean/total cell throughput (Mb/s, + moving average over
        ``window`` slots), per-slot NACK ratio of the scheduled UEs ("BLER"), per-UE
        throughput so far, wideband SINR and mean effective SINR per UE.

        PT-BR: Estatísticas ao vivo: vazão de célula média/total por slot (Mb/s, + média móvel sobre ``window`` slots),
        razão
        de NACK por slot dos UEs escalonados ("BLER"), vazão por UE até agora, SINR wideband e SINR efetiva média por
        UE.
        """
        with self._lock:
            n = len(self._cell_tput)
            cell = np.stack(self._cell_tput) if n else np.zeros((0, 0))
            nack = np.asarray(self._nack, dtype=float)
            bits = None if self._bits is None else self._bits.copy()
            eff = None
            if self._eff_sum is not None and self._eff_n is not None:
                with np.errstate(invalid="ignore", divide="ignore"):
                    eff = np.where(self._eff_n > 0, self._eff_sum / np.maximum(self._eff_n, 1), np.nan)
            wb = None if self._wb is None else self._wb.copy()
        slots = np.arange(n)
        mean_cell = cell.mean(axis=1) if n else np.zeros(0)
        dt = self.sim.info.slot_duration_s if self.sim is not None else 1e-3
        ue_tput = bits / (max(n, 1) * dt) / 1e6 if bits is not None else np.zeros(0)
        return {
            "state": self.state,
            "slot": self.slot,
            "n_slots": self.n_slots,
            "slots": slots,
            "mean_cell_tput_mbps": mean_cell,
            "mean_cell_tput_mbps_ma": _moving_average(mean_cell, window),
            "total_tput_mbps": cell.sum(axis=1) if n else np.zeros(0),
            "bler": nack,
            "bler_ma": _moving_average(nack, window),
            "ue_tput_mbps": ue_tput,
            "wideband_sinr_db": wb if wb is not None else np.zeros(0),
            "eff_sinr_db": eff if eff is not None else np.zeros(0),
        }

    def layout(self) -> dict[str, Any] | None:
        """Cell/UE positions, sector azimuths and current serving cells (None before build).

        PT-BR: Posições de células/UEs, azimutes dos setores e células servidoras atuais (None antes da construção).
        """
        sim = self.sim
        if sim is None or self._ue_pos is None:
            return None
        lay = sim.layout
        with self._lock:
            ue_pos = self._ue_pos.copy()
            serving = self._serving.copy() if self._serving is not None else None
        return layout_dict(lay.cell_pos_m, lay.cell_azimuth_deg, ue_pos, serving, lay.ue_indoor)

    def summary(self) -> dict[str, float]:
        if self.results is not None:
            return dict(self.results.summary)
        return {}

    def save(self, out_dir: str | Path, formats: tuple[str, ...] = ("netcdf",)) -> dict[str, Path]:
        if self.results is None:
            raise RuntimeError("no results yet")
        return self.results.save(out_dir, formats)


def layout_dict(
    cell_pos_m: np.ndarray,
    cell_azimuth_deg: np.ndarray,
    ue_pos_m: np.ndarray,
    serving: np.ndarray | None,
    ue_indoor: np.ndarray | None = None,
) -> dict[str, Any]:
    cp = np.asarray(cell_pos_m, dtype=float)
    up = np.asarray(ue_pos_m, dtype=float)
    out: dict[str, Any] = {
        "cell_x": cp[:, 0],
        "cell_y": cp[:, 1],
        "cell_azimuth_deg": np.asarray(cell_azimuth_deg, dtype=float),
        "ue_x": up[:, 0],
        "ue_y": up[:, 1],
        "serving": None if serving is None else np.asarray(serving, dtype=int),
        "ue_indoor": None if ue_indoor is None else np.asarray(ue_indoor, dtype=bool),
    }
    if serving is not None:
        s = np.asarray(serving, dtype=int)
        valid = (s >= 0) & (s < cp.shape[0])
        xs = [[float(cp[c, 0]), float(up[u, 0])] for u, c in enumerate(s) if valid[u]]
        ys = [[float(cp[c, 1]), float(up[u, 1])] for u, c in enumerate(s) if valid[u]]
        out["serving_xs"], out["serving_ys"] = xs, ys
    else:
        out["serving_xs"], out["serving_ys"] = [], []
    span = float(np.ptp(np.concatenate([cp[:, 0], up[:, 0]]))) if up.size else 1.0
    L = 0.06 * max(span, 1.0)
    az = np.deg2rad(out["cell_azimuth_deg"])
    out["boresight_xs"] = [[float(x), float(x + L * np.cos(a))] for x, a in zip(cp[:, 0], az, strict=True)]
    out["boresight_ys"] = [[float(y), float(y + L * np.sin(a))] for y, a in zip(cp[:, 1], az, strict=True)]
    return out


def _moving_average(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0 or w <= 1:
        return x.copy()
    v = np.where(np.isfinite(x), x, 0.0)
    m = np.isfinite(x).astype(float)
    cs, cm = np.cumsum(np.insert(v, 0, 0.0)), np.cumsum(np.insert(m, 0, 0.0))
    idx = np.arange(1, x.size + 1)
    lo = np.maximum(idx - w, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cs[idx] - cs[lo]) / (cm[idx] - cm[lo])


# ============================================================================ compare / comparação
@dataclass
class CompareResult:
    scenario: str
    seed: int
    n_slots: int
    rows: list[dict[str, Any]]
    ue_tput_mbps: dict[str, np.ndarray]
    eff_sinr_db: dict[str, np.ndarray]
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def metric_keys(self) -> list[str]:
        keys: list[str] = []
        for r in self.rows:
            keys += [k for k in r if k not in keys and k != "scheduler"]
        return keys


def compare_schedulers(
    scenario: str | Path | Mapping[str, Any] | ScenarioConfig,
    schedulers: list[str],
    n_slots: int | None = None,
    seed: int | None = None,
    scheduler_params: Mapping[str, Mapping[str, Any]] | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> CompareResult:
    """Run the same scenario and seed with each scheduler (common random numbers: the
    deployment, channel and traffic streams are identical across runs). A scheduler that
    fails is reported in ``errors`` and skipped.

    PT-BR: Roda o mesmo cenário e semente com cada escalonador (números aleatórios comuns: os streams de implantação,
    canal
    e tráfego são idênticos entre as execuções). Um escalonador que falha é reportado em ``errors`` e pulado.
    """
    from vektorran.core.engine import Simulator

    base = load_scenario(scenario if not isinstance(scenario, Path) else str(scenario), {"results.record": False})
    n = int(n_slots or base.simulation.n_slots)
    s_used = base.simulation.seed if seed is None else int(seed)
    rows, tput, eff, errors = [], {}, {}, {}
    total = max(len(schedulers) * n, 1)
    done = 0
    for name in schedulers:
        if cancelled is not None and cancelled():
            raise Cancelled()
        params = dict((scheduler_params or {}).get(name, {}))
        try:
            cfg = base.with_overrides({"mac.scheduler": {"name": name, "params": params} if params else name})
            sim = Simulator(cfg, seed=s_used)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            done += n
            continue
        bits = np.zeros(sim.info.n_ues)
        es, en = np.zeros(sim.info.n_ues), np.zeros(sim.info.n_ues)
        t0 = time.perf_counter()
        try:
            for i in range(n):
                if cancelled is not None and cancelled():
                    raise Cancelled()
                rep = sim.step()
                bits += rep.ue["served_bits"]
                e = np.asarray(rep.ue["sinr_eff_db"], dtype=float)
                ok = np.asarray(rep.ue["scheduled"], dtype=bool) & np.isfinite(e)
                es[ok] += e[ok]
                en[ok] += 1
                done += 1
                if progress is not None and (i % 10 == 0 or i == n - 1):
                    progress(done / total, f"{name}: slot {i + 1}/{n}")
        except Cancelled:
            raise
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            done += n - i - 1
            continue
        wall = time.perf_counter() - t0
        rows.append({"scheduler": name, **sim.summary(), "wall_s": wall})
        tput[name] = bits / (n * sim.info.slot_duration_s) / 1e6
        with np.errstate(invalid="ignore", divide="ignore"):
            eff[name] = np.where(en > 0, es / np.maximum(en, 1), np.nan)
    if progress is not None:
        progress(1.0, "done")
    return CompareResult(
        scenario=base.name, seed=s_used, n_slots=n, rows=rows, ue_tput_mbps=tput, eff_sinr_db=eff, errors=errors
    )


def compare_to_csv(result: CompareResult | list[dict[str, Any]], path: str | Path | None = None) -> str:
    """CSV text of the comparison table (also written to ``path`` when given).

    PT-BR: Texto CSV da tabela de comparação (também escrito em ``path`` quando dado).
    """
    rows = result.rows if isinstance(result, CompareResult) else result
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    text = buf.getvalue()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


# ============================================================================ results / resultados
def load_results(path: str | Path) -> dict[str, Any]:
    """Load saved results: a folder written by ``Results.save`` / ``vektor run --out`` or a
    ``results.nc`` file. Returns ``{"path", "summary", "provenance", "dataset"}`` (dataset
    loaded into memory, file closed; ``None`` if absent).

    PT-BR: Carrega resultados salvos: uma pasta escrita por ``Results.save`` / ``vektor run --out`` ou um arquivo
    ``results.nc``. Devolve ``{"path", "summary", "provenance", "dataset"}`` (dataset carregado em memória, arquivo
    fechado; ``None`` se ausente).
    """
    p = Path(path)
    if p.is_dir():
        nc = p / "results.nc"
        folder = p
    elif p.is_file():
        nc, folder = p, p.parent
    else:
        raise FileNotFoundError(f"{p} does not exist")
    summary: dict[str, Any] = {}
    prov: dict[str, Any] = {}
    ds = None
    if nc.is_file() and nc.suffix == ".nc":
        import xarray as xr

        last: Exception | None = None
        for engine in (None, "scipy", "h5netcdf", "netcdf4"):
            try:
                with xr.open_dataset(nc, engine=engine) as f:  # type: ignore[arg-type]
                    ds = f.load()
                break
            except Exception as exc:
                last = exc
        if ds is None and last is not None:
            raise last
        if "summary" in ds.attrs:
            summary = json.loads(ds.attrs["summary"])
        if "provenance" in ds.attrs:
            prov = json.loads(ds.attrs["provenance"])
    if (folder / "summary.json").is_file() and (p.is_dir() or not summary):
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (folder / "provenance.json").is_file() and (p.is_dir() or not prov):
        prov = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    if ds is None and not summary and not prov:
        raise FileNotFoundError(f"no results (results.nc / summary.json / provenance.json) in {p}")
    return {"path": str(p.resolve()), "summary": summary, "provenance": prov, "dataset": ds}


def results_curves(loaded: Mapping[str, Any]) -> dict[str, Any]:
    """Arrays for plotting saved results: per-UE throughput (Mb/s), per-slot mean cell
    throughput, wideband/effective SINR per UE and the layout (if recorded).

    PT-BR: Arrays para plotar resultados salvos: vazão por UE (Mb/s), vazão de célula média por slot, SINR
    wideband/efetiva por UE e o layout (se gravado).
    """
    ds = loaded.get("dataset")
    prov = loaded.get("provenance") or {}
    out: dict[str, Any] = {}
    if ds is None:
        return out
    dt = get_path(prov, "config.simulation.slot_duration_s") or get_path(prov, "system.slot_duration_s")
    if not dt:
        t = np.asarray(ds["t_s"].values) if "t_s" in ds.coords else np.zeros(0)
        slots = np.asarray(ds["slot"].values) if "slot" in ds.coords else np.zeros(0)
        dt = float((t[-1] - t[0]) / (slots[-1] - slots[0])) if t.size > 1 and slots[-1] != slots[0] else 1e-3
    dt = float(dt)
    out["slot_duration_s"] = dt
    out["slots"] = np.asarray(ds["slot"].values) if "slot" in ds.coords else None
    if "ue_served_bits" in ds:
        b = np.asarray(ds["ue_served_bits"].values, dtype=float)
        out["ue_tput_mbps"] = b.mean(axis=0) / dt / 1e6 if b.shape[0] else np.zeros(b.shape[1])
    if "cell_served_bits" in ds:
        c = np.asarray(ds["cell_served_bits"].values, dtype=float)
        out["mean_cell_tput_mbps"] = c.mean(axis=1) / dt / 1e6
    if "ue_wideband_sinr_db" in ds:
        w = np.asarray(ds["ue_wideband_sinr_db"].values, dtype=float)
        out["wideband_sinr_db"] = w[-1] if w.shape[0] else np.zeros(0)
    if "ue_sinr_eff_db" in ds:
        e = np.asarray(ds["ue_sinr_eff_db"].values, dtype=float)
        with np.errstate(invalid="ignore"), _warnings_off():
            out["eff_sinr_db"] = np.nanmean(e, axis=0) if e.shape[0] else np.zeros(0)
    if all(k in ds.coords for k in ("cell_x_m", "cell_y_m", "ue_x_m", "ue_y_m")):
        serving = None
        if "ue_serving_cell" in ds and ds["ue_serving_cell"].shape[0]:
            serving = np.asarray(ds["ue_serving_cell"].values)[-1]
        cells = np.stack([ds["cell_x_m"].values, ds["cell_y_m"].values, np.zeros(ds.sizes["cell"])], axis=1)
        ues = np.stack([ds["ue_x_m"].values, ds["ue_y_m"].values, np.zeros(ds.sizes["ue"])], axis=1)
        if "cell_azimuth_deg" in ds.coords:
            az = np.asarray(ds["cell_azimuth_deg"].values, dtype=float)
        else:  # results saved before 0.1.0 (no boresight stored)
            # PT: resultados salvos antes da 0.1.0 (apontamento não guardado)
            az = get_path(prov, "layout.cell_azimuth_deg")
            az = np.asarray(az, dtype=float) if az is not None else np.full(ds.sizes["cell"], np.nan)
        out["layout"] = layout_dict(cells, az, ues, serving)
    return out


class _warnings_off:
    def __enter__(self) -> None:
        import warnings

        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a: Any) -> None:
        self._cm.__exit__(*a)


def list_saved_results(root: str | Path) -> list[dict[str, Any]]:
    """Result folders under ``root`` (those with ``summary.json`` or ``results.nc``), newest first.

    PT-BR: Pastas de resultados sob ``root`` (as que têm ``summary.json`` ou ``results.nc``), as mais novas primeiro.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    for p in root.rglob("*"):
        if p.is_dir() and ((p / "summary.json").is_file() or (p / "results.nc").is_file()):
            found.append(p)
    found.sort(key=lambda q: q.stat().st_mtime, reverse=True)
    out = []
    for p in found:
        name = p.name
        try:
            prov = json.loads((p / "provenance.json").read_text(encoding="utf-8"))
            name = prov.get("scenario", name)
        except (OSError, ValueError):
            prov = {}
        out.append(
            {
                "path": str(p.resolve()),
                "folder": p.name,
                "scenario": name,
                "created": prov.get("created_utc", ""),
                "scheduler": ((prov.get("components") or {}).get("mac.scheduler") or {}).get("ref", ""),
            }
        )
    return out


def provenance_overview(prov: Mapping[str, Any]) -> dict[str, Any]:
    """Compact provenance: scenario, lineage, versions, git, seeds and components (ref, version, status).

    PT-BR: Proveniência compacta: cenário, linhagem, versões, git, sementes e componentes (ref, versão, status).
    """
    comps = prov.get("components") or {}
    return {
        "scenario": prov.get("scenario"),
        "lineage": prov.get("lineage"),
        "created_utc": prov.get("created_utc"),
        "vektorran_version": prov.get("vektorran_version"),
        "interface_version": prov.get("interface_version"),
        "python": prov.get("python"),
        "numpy": prov.get("numpy"),
        "git": prov.get("git"),
        "seed": get_path(prov, "rng.seed", get_path(prov, "config.simulation.seed")),
        "components": [
            {
                "path": path,
                "ref": c.get("ref"),
                "version": c.get("version"),
                "status": c.get("status"),
                "parent": c.get("parent"),
            }
            for path, c in comps.items()
        ],
    }


# ============================================================================ workspace
def default_workspace() -> Path:
    return Path.cwd() / "vektor_workspace"


def ensure_workspace(path: str | Path | None = None) -> Path:
    ws = Path(path) if path else default_workspace()
    for sub in ("scenarios", "components", "results", "compare"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
