"""Catalog: component cards, lineage, source files, and the scenario list / tree.

PT-BR: Catálogo: fichas de componentes, linhagem, arquivos-fonte e a lista / árvore de cenários.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from vektorran.core import registry
from vektorran.core.config import (
    catalog_dir,
    load_raw,
)
from vektorran.core.interfaces import KINDS
from vektorran.gui.backend.common import get_path


# ============================================================================ catalog / catálogo
def card_dict(card: registry.ComponentCard) -> dict[str, Any]:
    """JSON-friendly card with params table, availability, lineage and source file.

    PT-BR: Ficha serializável em JSON, com a tabela de parâmetros, a disponibilidade, a linhagem e o arquivo-fonte.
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
    name, summary (EN/PT), description, references and parameter names and descriptions (EN/PT).

    PT-BR: Fichas (como dicts) filtradas por tipo (kind), status e por uma busca textual, sem distinção entre maiúsculas
    e minúsculas, em nome, resumo (EN/PT), descrição, referências e nomes e descrições (EN/PT) de parâmetros.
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
                [
                    c.name,
                    c.kind,
                    c.summary,
                    c.summary_pt,
                    c.description,
                    *c.references,
                    *c.params.model_fields.keys(),
                    *_param_texts(c),
                ]
            ).lower()
            if not all(tok in hay for tok in q.split()):
                continue
        out.append(card_dict(c))
    return out


def _param_texts(card: Any) -> list[str]:
    """English and Portuguese descriptions of a card's parameters (for the text search).

    PT-BR: Descrições em inglês e em português dos parâmetros de uma ficha (para a busca textual).
    """
    out: list[str] = []
    for fld in card.params.model_fields.values():
        out.append(fld.description or "")
        extra = fld.json_schema_extra
        if isinstance(extra, dict):
            out.append(str(extra.get("description_pt") or ""))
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

    PT-BR: Cenários do catálogo (+ os ``scenarios/*.yaml`` da área de trabalho): nome, descrição, ``extends``, linhagem,
    caminho, origem (``catalog`` | ``workspace``) e valores-resumo. As entradas interpretadas ficam em cache por
    arquivo (caminho, mtime, tamanho).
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
                # load_raw keeps description/description_pt from the same layer (core.config.merge_layer).
                # PT: load_raw mantém description/description_pt da mesma camada (core.config.merge_layer).
                "description_pt": merged.get("description_pt", ""),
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

    PT-BR: ``{rótulo do pai: [rótulos dos filhos]}`` a partir da linhagem de cada cenário (raízes sob ``""``).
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
