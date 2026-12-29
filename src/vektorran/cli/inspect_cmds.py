"""``vektor catalog``, ``vektor show`` and ``vektor scenarios``: browse components and scenarios.

PT-BR: ``vektor catalog``, ``vektor show`` e ``vektor scenarios``: navegar por componentes e cenários.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from vektorran.cli._common import (
    STATUS_STYLE,
    STATUSES,
    PluginOpt,
    _console,
    _fail,
    _load_plugins,
    _rich_table,
    _scenario_names,
    escape,
)
from vektorran.core._kinds import KIND_NAMES as KINDS

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core import registry


# ============================================================================ catalog
def catalog_cmd(
    kind: str = typer.Argument(None, help=f"Component kind ({', '.join(KINDS)})."),
    status: str = typer.Option(None, "--status", help="Only this status: validated|tested|experimental."),
    query: str = typer.Option(None, "--query", "-q", help="Substring searched in name/summary."),
    plugin: list[str] = PluginOpt,
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """List registered components (optionally of one kind / status).

    PT-BR: Lista os componentes registrados (opcionalmente de um kind / status).
    """
    from vektorran.core import registry
    from vektorran.studies.names import StudyError, check_kind, did_you_mean

    _load_plugins(plugin)
    try:
        if kind:
            check_kind(kind)
        cards = registry.catalog(kind)
    except (StudyError, registry.UnknownComponentError) as exc:
        raise _fail(str(exc).strip("'\""))
    if status:
        if status not in STATUSES:
            raise _fail(f"unknown status {status!r}.{did_you_mean(status, STATUSES)}")
        cards = [c for c in cards if c.status == status]
    if query:
        q = query.lower()
        cards = [c for c in cards if q in c.name.lower() or q in c.summary.lower()]
    if as_json:
        typer.echo(json.dumps([c.to_dict() for c in cards], indent=2, default=str))
        return
    from rich.table import Table

    t = Table(header_style="bold", title=f"{len(cards)} component(s)")
    for col in ("kind", "name", "status", "version", "summary"):
        t.add_column(col, overflow="fold")
    for c in cards:
        st = f"[{STATUS_STYLE[c.status]}]{c.status}[/]"
        extra = f" [dim](needs [{c.requires_extra}])[/]" if c.requires_extra and not c.available else ""
        t.add_row(c.kind, escape(c.name), st, c.version, escape(c.summary) + extra)
    _console().print(t)


# ============================================================================ show
def _lineage(card: registry.ComponentCard) -> list[str]:
    from vektorran.core import registry

    chain, seen = [card.ref], {card.ref}
    parent = card.parent
    while parent and parent not in seen:
        chain.append(parent)
        seen.add(parent)
        k, n = parent.split("/", 1)
        try:
            parent = registry.get_card(k, n).parent
        except registry.UnknownComponentError:
            break
    return chain


def _used_by(card: registry.ComponentCard) -> list[str]:
    """Catalog scenarios whose resolved config selects this component.

    PT-BR: Cenários do catálogo cuja config resolvida seleciona este componente.
    """
    from vektorran.core.config import COMPONENT_FIELDS, find_scenario, load_raw

    paths = [p for p, k in COMPONENT_FIELDS if k == card.kind]
    out = []
    for n in _scenario_names():
        try:
            raw, _ = load_raw(find_scenario(n))
        except Exception:
            continue
        for p in paths:
            node: Any = raw
            for part in p.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            name = node if isinstance(node, str) else (node or {}).get("name") if isinstance(node, dict) else None
            if name == card.name:
                out.append(n)
                break
        if card.kind == "metric":
            ms = raw.get("metrics") or []
            if any((m if isinstance(m, str) else m.get("name")) == card.name for m in ms):
                out.append(n)
    return out


def show_cmd(
    kind_or_name: str = typer.Argument(..., metavar="[KIND] NAME", help="Component kind (optional) and name."),
    name: str = typer.Argument(None, show_default=False, hidden=True),
    plugin: list[str] = PluginOpt,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show the card (ficha) of a component: parameters, references, lineage, scenarios using it.

    PT-BR: Mostra a ficha de um componente: parâmetros, referências, linhagem, cenários que o usam.
    """
    from vektorran.core import registry
    from vektorran.studies.names import StudyError, did_you_mean, find_component, resolve_component

    _load_plugins(plugin)
    try:
        if name is None:
            hits = find_component(kind_or_name)
            if not hits:
                allnames = sorted({c.name for c in registry.catalog()})
                raise StudyError(f"no component named {kind_or_name!r}.{did_you_mean(kind_or_name, allnames)}")
            if len(hits) > 1:
                opts = ", ".join(f"`vektor show {k} {n}`" for k, n in hits)
                raise StudyError(f"{kind_or_name!r} is ambiguous; use one of: {opts}")
            kind, cname = hits[0]
        else:
            kind, cname = kind_or_name, resolve_component(kind_or_name, name)
        card = registry.get_card(kind, cname)
    except StudyError as exc:
        raise _fail(str(exc))
    lineage = _lineage(card)
    if as_json:
        d = card.to_dict()
        d["lineage"] = lineage
        from vektorran.core.config import params_json_schema

        d["params_schema"] = params_json_schema(card.params)  # PT-BR only in d["params"]
        # PT: o PT-BR fica só em d["params"]
        typer.echo(json.dumps(d, indent=2, default=str))
        return
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text

    parts: list[Any] = [Text(card.summary or "(no summary)", style="italic")]
    if card.description:
        parts += [Text(""), Text(card.description)]
    meta = [
        ("class", card.class_path),
        ("aliases", ", ".join(card.aliases)),
        ("lineage", " <- ".join(lineage)),
        ("author", card.author),
        ("requires", f"[{card.requires_extra}]" + ("" if card.available else " (not installed)"))
        if card.requires_extra
        else ("", ""),
        ("used by", ", ".join(_used_by(card))),
    ]
    parts.append(Text(""))
    for k, v in meta:
        if k and v:
            parts.append(Text.assemble((f"{k:9}", "bold"), str(v)))
    rows = card.params_table()
    parts.append(Text("\nparameters", style="bold"))
    parts.append(
        _rich_table(rows, ["name", "type", "default", "unit", "range", "description"]) if rows else Text("  (none)")
    )
    if card.references:
        parts.append(Text("\nreferences", style="bold"))
        parts += [Text(f"  - {r}") for r in card.references]
    if card.examples:
        parts.append(Text("\nexamples", style="bold"))
        parts += [Text(f"  - {e}") for e in card.examples]
    title = f"[bold]{card.kind}/{card.name}[/]  v{card.version}  [{STATUS_STYLE[card.status]}]{card.status}[/]"
    _console().print(Panel(Group(*parts), title=title, title_align="left"))


# ============================================================================ scenarios
def scenarios_cmd(
    directory: list[Path] = typer.Option(None, "--dir", help="Extra folder(s) with scenario YAML files."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show the scenarios as a tree of `extends` (catalog + optional folders).

    PT-BR: Mostra os cenários como uma árvore de `extends` (catálogo + pastas opcionais).
    """
    import yaml

    from vektorran.core.config import find_scenario

    files: dict[str, Path] = {n: find_scenario(n) for n in _scenario_names()}
    for folder in directory or []:
        for p in sorted(Path(folder).glob("*.y*ml")):
            files.setdefault(p.stem, p)
    info: dict[str, dict[str, Any]] = {}
    for n, p in files.items():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        ext = data.get("extends")
        parents = [ext] if isinstance(ext, str) else list(ext or [])
        info[n] = {"extends": parents, "description": data.get("description", ""), "path": str(p)}
    if as_json:
        typer.echo(json.dumps(info, indent=2))
        return
    from rich.tree import Tree

    children: dict[str, list[str]] = {}
    roots = []
    for n, d in info.items():
        parent = next((Path(x).stem for x in d["extends"] if Path(x).stem in info), None)
        if parent is None:
            roots.append(n)
        else:
            children.setdefault(parent, []).append(n)
    tree = Tree("[bold]scenarios[/]")

    def add(node: Any, n: str) -> None:
        sub = node.add(f"[bold cyan]{n}[/]  [dim]{info[n]['description']}[/]")
        for c in sorted(children.get(n, [])):
            add(sub, c)

    for r in sorted(roots):
        add(tree, r)
    _console().print(tree)


def register(app: typer.Typer) -> None:
    """Add these commands to the ``vektor`` app (in the order of ``vektor --help``).

    PT-BR: Adiciona estes comandos ao app ``vektor`` (na ordem do ``vektor --help``).
    """
    app.command("catalog")(catalog_cmd)
    app.command("show")(show_cmd)
    app.command("scenarios")(scenarios_cmd)
