"""Scenario drafts: editor state of a base scenario, minimal ``extends`` children, validation and saving.

PT-BR: Rascunhos de cenário: estado do editor de um cenário base, filhos ``extends`` mínimos, validação e
gravação.
"""

from __future__ import annotations

import copy
import os
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from vektorran.core import registry
from vektorran.core.config import (
    COMPONENT_FIELDS,
    ScenarioConfig,
    apply_overrides,
    find_scenario,
    load_scenario,
)
from vektorran.gui.backend.catalog import plugin_file_for
from vektorran.gui.backend.common import (
    DERIVED_FIELDS,
    OPTIONAL_COMPONENTS,
    SCALAR_SECTIONS,
    _equal,
    _jsonable,
    get_path,
)
from vektorran.gui.backend.widgets import _fmt_err, component_widget_specs, section_widget_specs
from vektorran.gui.i18n import t as _t


# ============================================================================ scenario drafts / rascunhos de cenário
def resolve_ref(ref: str | Path) -> str:
    """Absolute file path of a scenario reference (catalog name or path).

    PT-BR: Caminho absoluto do arquivo de uma referência de cenário (nome do catálogo ou caminho).
    """
    return str(find_scenario(ref))


def base_config(base: str | Path | None) -> ScenarioConfig:
    """Validated config of the base scenario (``None`` = the built-in defaults).

    PT-BR: Configuração validada do cenário base (``None`` = valores padrão embutidos).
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
    lang: str | None = None,
) -> dict[str, Any]:
    """Minimal child scenario (dict) that ``extends`` ``base`` and overrides only what differs.

    ``components``: ``{path: {"name": ..., "params": {...}} | None}`` (``None`` removes an
    optional component); ``scalars``: ``{"section.field": value}``; ``metrics``: list of
    metric names. Values equal to the base's resolved values are dropped. A component whose
    name changes keeps only the parameters that differ from the new component's defaults.
    Plugins needed by file-loaded components are added automatically. ``lang`` is the language of the error messages.

    PT-BR: Cenário filho mínimo (dict) que faz ``extends`` de ``base`` e substitui só o que difere.

    ``components``: ``{path: {"name": ..., "params": {...}} | None}`` (``None`` remove um componente opcional);
    ``scalars``: ``{"section.field": value}``; ``metrics``: lista de nomes de métricas. Valores iguais aos valores
    resolvidos da base são descartados. Um componente cujo nome muda mantém só os parâmetros que diferem dos
    valores padrão do novo componente. Plugins necessários a componentes carregados de arquivo são adicionados
    automaticamente. ``lang`` define o idioma das mensagens de erro.
    """
    state = editor_state(base)
    overrides: dict[str, Any] = {}
    plugin_list = [str(p) for p in plugins]
    for path, new in (components or {}).items():
        old = state["components"][path]
        if new is None or not new.get("name"):
            if old["name"] is not None:
                if path not in OPTIONAL_COMPONENTS:
                    raise ValueError(_t("be.required", lang, path=path))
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

    PT-BR: Escreve o YAML do cenário filho. ``extends``/``plugins`` que são caminhos absolutos passam a ser relativos à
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
