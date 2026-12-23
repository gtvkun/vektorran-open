"""``vektor`` command line interface (typer + rich).

Commands: ``catalog``, ``show``, ``scenarios``, ``new``, ``test``, ``run``, ``compare``,
``sweep``, ``rl``, ``gui``, ``mcp``. The heavy lifting lives in :mod:`vektorran.studies` (shared with
the MCP server); this module only parses arguments and renders output.

PT-BR: Interface de linha de comando ``vektor`` (typer + rich).

Comandos: ``catalog``, ``show``, ``scenarios``, ``new``, ``test``, ``run``, ``compare``, ``sweep``, ``rl``,
``gui``, ``mcp``. O trabalho pesado fica em :mod:`vektorran.studies` (compartilhado com o servidor MCP); este
módulo só interpreta argumentos e renderiza a saída. A ajuda dos comandos segue ``VEKTORRAN_LANG`` (``pt`` mostra
a parte PT-BR das docstrings).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.markup import escape

from vektorran.core import registry
from vektorran.core.interfaces import KINDS
from vektorran.studies.names import StudyError, check_kind, did_you_mean, find_component, resolve_component

app = typer.Typer(
    help="VektorRAN - open-source system-level simulator for 5G/6G RANs.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

PluginOpt = typer.Option(None, "--plugin", "-p", help="Module or .py file with extra components (repeatable).")
AllowPluginsOpt = typer.Option(
    False,
    "--allow-plugins",
    help="Trust every `plugins:` entry of the scenario files (default: only .py files in the scenario's folder).",
)
STATUSES = ("validated", "tested", "experimental")
STATUS_STYLE = {"validated": "green", "tested": "cyan", "experimental": "yellow"}


@app.callback()
def _root() -> None:
    """VektorRAN - open-source system-level simulator for 5G/6G RANs.

    PT-BR: VektorRAN - simulador sistêmico de código aberto para RANs 5G/6G.
    """
    for stream in (sys.stdout, sys.stderr):  # never crash on a legacy (cp1252) Windows console
        # PT: nunca quebrar num console Windows legado (cp1252)
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(errors="replace")
            except (ValueError, OSError):  # pragma: no cover
                pass


# ============================================================================ helpers / auxiliares
def _console(stderr: bool = False) -> Any:
    from rich.console import Console

    probe = Console(stderr=stderr)
    width = None if probe.is_terminal else 200
    return Console(stderr=stderr, width=width, soft_wrap=False, highlight=False)


def _fail(msg: str, code: int = 2) -> typer.Exit:
    """Print an error to stderr and return the Exit to raise.

    PT-BR: Imprime um erro em stderr e devolve o Exit a ser levantado.
    """
    _console(stderr=True).print(f"[bold red]error:[/] {escape(msg)}", markup=True, soft_wrap=True)
    return typer.Exit(code)


def _allow_plugins(allow: bool) -> None:
    """``--allow-plugins``: make ``allow_plugins=True`` the default of this process and of its workers.

    PT-BR: ``--allow-plugins``: torna ``allow_plugins=True`` o padrão deste processo e dos seus workers.
    """
    if allow:
        from vektorran.core.config import ALLOW_PLUGINS_ENV

        os.environ[ALLOW_PLUGINS_ENV] = "1"


def _load_plugins(plugins: list[str] | None) -> None:
    for p in plugins or []:
        try:
            registry.import_path(p)
        except Exception as exc:
            raise _fail(f"cannot load plugin {p!r}: {exc}")


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4g}"
    return "" if v is None else str(v)


def _rich_table(rows: list[dict[str, Any]], cols: list[str], title: str | None = None) -> Any:
    from rich.table import Table
    from rich.text import Text

    t = Table(title=title, show_lines=False, header_style="bold")
    for c in cols:
        t.add_column(c, overflow="fold")
    for r in rows:
        t.add_row(*[Text(_fmt(r.get(c, ""))) for c in cols])
    return t


def _parse_sets(sets: list[str] | None) -> dict[str, Any]:
    from vektorran.studies import parse_sets

    try:
        return parse_sets(sets)
    except StudyError as exc:
        raise typer.BadParameter(str(exc))


def _split(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _study_error(exc: Exception) -> typer.Exit:
    return _fail(str(exc))


def _scenario_names() -> list[str]:
    from vektorran.core.config import list_scenarios

    return list_scenarios()


# ============================================================================ catalog
@app.command("catalog")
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


@app.command("show")
def show_cmd(
    kind_or_name: str = typer.Argument(..., metavar="[KIND] NAME", help="Component kind (optional) and name."),
    name: str = typer.Argument(None, show_default=False, hidden=True),
    plugin: list[str] = PluginOpt,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show the card (ficha) of a component: parameters, references, lineage, scenarios using it.

    PT-BR: Mostra a ficha de um componente: parâmetros, referências, linhagem, cenários que o usam.
    """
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
        d["params_schema"] = card.params.model_json_schema()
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
@app.command("scenarios")
def scenarios_cmd(
    directory: list[Path] = typer.Option(None, "--dir", help="Extra folder(s) with scenario YAML files."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show the scenarios as a tree of `extends` (catalog + optional folders).

    PT-BR: Mostra os cenários como uma árvore de `extends` (catálogo + pastas opcionais).
    """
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


# ============================================================================ run
@app.command("run")
def run_cmd(
    scenario: str = typer.Argument(..., help="Scenario YAML path or catalog name."),
    slots: int = typer.Option(None, "--slots", "-n", help="Number of slots (default: simulation.n_slots)."),
    seed: int = typer.Option(None, "--seed", help="Override the master seed (first seed with --seeds)."),
    seeds: int = typer.Option(1, "--seeds", help="Number of seeds (seed, seed+1, ...)."),
    workers: int = typer.Option(1, "--workers", "-j", help="Parallel processes for --seeds > 1."),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory (NetCDF + summary/provenance JSON)."),
    fmt: str = typer.Option("netcdf", "--format", help="Comma list: netcdf,parquet."),
    sets: list[str] = typer.Option(None, "--set", help="Override, e.g. --set mac.scheduler=round_robin"),
    plugin: list[str] = PluginOpt,
    allow_plugins: bool = AllowPluginsOpt,
    show_config: bool = typer.Option(False, "--show-config", help="Print the resolved config and exit."),
    as_json: bool = typer.Option(False, "--json", help="Print the summary as JSON."),
    quiet: bool = typer.Option(False, "--quiet", help="No progress bar."),
) -> None:
    """Run a scenario (one or several seeds) and print the summary metrics.

    PT-BR: Executa um cenário (uma ou várias sementes) e imprime as métricas de resumo.
    """
    from vektorran.studies import StudyResult, Variant, make_jobs, prepare_config, run_jobs

    _allow_plugins(allow_plugins)
    _load_plugins(plugin)
    overrides = _parse_sets(sets)
    if seed is not None:
        overrides["simulation.seed"] = seed
    try:
        cfg = prepare_config(scenario, overrides)
    except StudyError as exc:
        raise _study_error(exc)
    if show_config:
        typer.echo(cfg.to_yaml())
        return
    if seeds < 1:
        raise _fail("--seeds must be >= 1")
    formats = tuple(_split(fmt))
    n = slots or cfg.simulation.n_slots
    con = _console()
    t0 = time.perf_counter()
    if seeds == 1:
        from vektorran.core.engine import Simulator

        if out is None:
            cfg = cfg.with_overrides({"results.record": False})
        sim = Simulator(cfg)
        if quiet or as_json:
            res = sim.run(n)
        else:
            from rich.progress import Progress

            with Progress(console=_console(stderr=True), transient=True) as prog:
                task = prog.add_task(f"{cfg.name}", total=n)
                res = sim.run(n, progress=lambda i: prog.update(task, completed=i + 1))
        dt = time.perf_counter() - t0
        res.provenance["origin"] = "cli"
        if as_json:
            typer.echo(json.dumps(res.summary, indent=2))
        else:
            con.print(
                f"scenario [bold]{cfg.name}[/] ({' -> '.join(cfg.lineage)}): {n} slots, "
                f"{sim.info.n_cells} cells, {sim.info.n_ues} UEs, {sim.info.n_rb} RBs, seed {sim.seed} "
                f"in {dt:.2f} s ({n / max(dt, 1e-9):.0f} slots/s)"
            )
            con.print(_rich_table([{"metric": k, "value": v} for k, v in res.summary.items()], ["metric", "value"]))
        if out is not None:
            for k, p in res.save(out, formats).items():
                typer.echo(f"wrote {k}: {p}", err=as_json)
        return

    try:
        jobs, seed_l, _ = make_jobs(
            scenario,
            [Variant(cfg.name, {})],
            seeds,
            n,
            overrides,
            plugin or [],
            (),
            False,
            out,
            formats,
            "cli",
        )
    except StudyError as exc:
        raise _study_error(exc)
    progress_cb, ctx = _progress(len(jobs), f"{cfg.name} x {seeds} seeds", quiet or as_json)
    with ctx:
        runs = run_jobs(jobs, workers, progress_cb)
    res_s = StudyResult(cfg.name, [Variant(cfg.name, {})], seed_l, runs)
    _report_study(res_s, None, as_json, title=f"{cfg.name}: {n} slots, seeds {seed_l}")
    if out is not None:
        p = Path(out) / "summary.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res_s.to_dict(), indent=2, default=str), encoding="utf-8")
        typer.echo(f"wrote summary: {p}", err=as_json)
    if res_s.errors:
        raise typer.Exit(1)


def _progress(total: int, label: str, quiet: bool) -> tuple[Any, Any]:
    import contextlib

    if quiet:
        return None, contextlib.nullcontext()
    from rich.progress import Progress

    prog = Progress(console=_console(stderr=True), transient=True)
    task = prog.add_task(label, total=total)
    return (lambda done, _n, _r: prog.update(task, completed=done)), prog


def _report_study(res: Any, metrics: list[str] | None, as_json: bool, title: str, markdown: bool = False) -> None:
    if as_json:
        typer.echo(json.dumps(res.to_dict(metrics), indent=2, default=str))
        return
    if markdown:
        typer.echo(res.to_markdown(metrics))
    else:
        con = _console()
        rows = res.table(metrics)
        if len(rows) == 1:  # one configuration: one metric per line / PT: uma configuração: uma métrica por linha
            rows = [{"metric": k, "mean ± 95% CI": v} for k, v in rows[0].items() if k != "variant"]
        elif len(rows[0]) > 6:  # many metrics: variants as columns / PT: muitas métricas: variantes como colunas
            rows = [{"metric": m, **{r["variant"]: r[m] for r in rows}} for m in rows[0] if m != "variant"]
        con.print(_rich_table(rows, list(rows[0]) if rows else ["variant"], title=title))
        con.print(f"[dim]mean ± 95% CI over {len(res.seeds)} seed(s); same seeds for every variant (CRN)[/]")
    for w in res.warnings():
        _console(stderr=True).print(f"[yellow]warning:[/] {escape(w)}", soft_wrap=True)


# ============================================================================ compare / sweep
def _parse_variant(s: str) -> Any:
    from vektorran.studies import Variant, parse_sets

    if ":" not in s:
        raise typer.BadParameter(f"--variant expects LABEL:key=val[;key=val], got {s!r}")
    label, rest = s.split(":", 1)
    return Variant(label.strip(), parse_sets([x for x in rest.split(";") if x.strip()]))


def _write_table(res: Any, out: Path, metrics: list[str] | None) -> None:
    if out.suffix.lower() in (".md", ".markdown"):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(res.to_markdown(metrics) + "\n", encoding="utf-8")
    elif out.suffix.lower() == ".json":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res.to_dict(metrics), indent=2, default=str), encoding="utf-8")
    elif out.suffix.lower() == ".nc":
        from vektorran.core.results import _to_netcdf

        out.parent.mkdir(parents=True, exist_ok=True)
        _to_netcdf(res.dataset(), out)
    else:
        res.to_csv(out, metrics)
    typer.echo(f"wrote {out}")


@app.command("compare")
def compare_cmd(
    scenario: str = typer.Option(..., "--scenario", "-s", help="Scenario YAML path or catalog name."),
    schedulers: str = typer.Option(None, "--schedulers", help="Comma-separated scheduler names (aliases pf, rr)."),
    variant: list[str] = typer.Option(None, "--variant", help="LABEL:key=val[;key=val] (repeatable)."),
    slots: int = typer.Option(None, "--slots", "-n"),
    seeds: int = typer.Option(3, "--seeds", help="Seeds per variant (same seeds for all variants)."),
    seed: int = typer.Option(None, "--seed", help="First seed (default: simulation.seed)."),
    workers: int = typer.Option(1, "--workers", "-j", help="Parallel processes."),
    metrics: str = typer.Option(None, "--metrics", help="Comma list of summary keys to show."),
    sets: list[str] = typer.Option(None, "--set", help="Override applied to every variant."),
    out: Path = typer.Option(None, "--out", "-o", help="Write the table (.csv, .md, .json or .nc)."),
    markdown: bool = typer.Option(False, "--markdown", help="Print a markdown table."),
    as_json: bool = typer.Option(False, "--json"),
    plugin: list[str] = PluginOpt,
    allow_plugins: bool = AllowPluginsOpt,
    quiet: bool = typer.Option(False, "--quiet"),
) -> None:
    """Compare schedulers / variants on the same seeds: mean ± 95% CI (paired vs the first).

    PT-BR: Compara escalonadores / variantes nas mesmas sementes: média ± IC de 95% (pareado contra o primeiro).
    """
    from vektorran.studies import Variant, compare

    _allow_plugins(allow_plugins)
    _load_plugins(plugin)
    vs = [Variant(s, {"mac.scheduler": s}) for s in _split(schedulers)] + [_parse_variant(v) for v in variant or []]
    if not vs:
        raise _fail("give --schedulers and/or --variant")
    base = _parse_sets(sets)
    seed_arg: Any = seeds if seed is None else [seed + i for i in range(seeds)]
    n_jobs = len(vs) * seeds
    cb, ctx = _progress(n_jobs, f"compare {len(vs)} variants x {seeds} seeds", quiet or as_json)
    try:
        with ctx:
            res = compare(scenario, vs, seed_arg, slots, overrides=base, workers=workers, progress=cb, origin="cli")
    except StudyError as exc:
        raise _study_error(exc)
    keys = _split(metrics) or None
    if keys:
        unknown = [k for k in keys if k not in res.metrics]
        if unknown:
            raise _fail(f"unknown metric(s) {unknown}.{did_you_mean(unknown[0], res.metrics)}")
    _report_study(res, keys, as_json, f"{res.scenario}: {len(vs)} variants, seeds {res.seeds}", markdown)
    if out is not None:
        _write_table(res, out, keys)
    if res.errors:
        raise typer.Exit(1)


@app.command("sweep")
def sweep_cmd(
    scenario: str = typer.Option(..., "--scenario", "-s", help="Scenario YAML path or catalog name."),
    grid: list[str] = typer.Option(..., "--grid", "-g", help="path=v1,v2 (repeatable; cartesian product)."),
    slots: int = typer.Option(None, "--slots", "-n"),
    seeds: int = typer.Option(1, "--seeds"),
    seed: int = typer.Option(None, "--seed", help="First seed (default: simulation.seed)."),
    workers: int = typer.Option(1, "--workers", "-j"),
    metrics: str = typer.Option(None, "--metrics", help="Comma list of summary keys to show."),
    sets: list[str] = typer.Option(None, "--set", help="Override applied to every point."),
    max_runs: int = typer.Option(500, "--max-runs", help="Refuse grids with more runs than this."),
    out: Path = typer.Option(None, "--out", "-o", help="Write the table (.csv, .md, .json or .nc)."),
    markdown: bool = typer.Option(False, "--markdown"),
    as_json: bool = typer.Option(False, "--json"),
    plugin: list[str] = PluginOpt,
    allow_plugins: bool = AllowPluginsOpt,
    quiet: bool = typer.Option(False, "--quiet"),
) -> None:
    """Parameter sweep, e.g. --grid mac.scheduler=pf,rr --grid deployment.params.ue_per_cell=5,10

    PT-BR: Varredura de parâmetros, p.ex. --grid mac.scheduler=pf,rr --grid deployment.params.ue_per_cell=5,10
    """
    from vektorran.studies import parse_grid, sweep

    _allow_plugins(allow_plugins)
    _load_plugins(plugin)
    try:
        g = parse_grid(grid)
    except StudyError as exc:
        raise _study_error(exc)
    n_jobs = math.prod(len(v) for v in g.values()) * seeds
    seed_arg: Any = seeds if seed is None else [seed + i for i in range(seeds)]
    cb, ctx = _progress(n_jobs, f"sweep {n_jobs} runs", quiet or as_json)
    try:
        with ctx:
            res = sweep(
                scenario,
                g,
                seed_arg,
                slots,
                overrides=_parse_sets(sets),
                max_runs=max_runs,
                workers=workers,
                progress=cb,
                origin="cli",
            )
    except StudyError as exc:
        raise _study_error(exc)
    keys = _split(metrics) or None
    _report_study(res, keys, as_json, f"{res.scenario}: sweep {len(res.variants)} points, seeds {res.seeds}", markdown)
    if out is not None:
        _write_table(res, out, keys)
    if res.errors:
        raise typer.Exit(1)


# ============================================================================ test
@app.command("test")
def test_cmd(
    kind: str = typer.Argument(..., help="Component kind."),
    name: str = typer.Argument(..., help="Component name."),
    plugin: list[str] = PluginOpt,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the contract tests of a component and suggest a status upgrade.

    PT-BR: Roda os testes de contrato de um componente e sugere uma promoção de status.
    """
    from vektorran.testing.contracts import run_contracts

    _load_plugins(plugin)
    try:
        name = resolve_component(kind, name)
    except StudyError as exc:
        raise _fail(str(exc))
    card = registry.get_card(kind, name)
    missing = registry.missing_extra(card.requires_extra)
    if missing:
        typer.echo(
            f"skipped: {kind}/{name} needs the extra [{card.requires_extra}] ({', '.join(missing)} not installed)"
        )
        return
    results = run_contracts(kind, name)
    failed = [r for r in results if not r.passed and r.severity == "required"]
    warned = [r for r in results if not r.passed and r.severity != "required"]
    passed = len(results) - len(failed) - len(warned)
    suggestion = _status_suggestion(card.status, not failed)
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "component": card.ref,
                    "status": card.status,
                    "passed": passed,
                    "failed": len(failed),
                    "warnings": len(warned),
                    "suggested_status": suggestion[0],
                    "results": [str(r) for r in results],
                },
                indent=2,
            )
        )
    else:
        con = _console()
        for r in results:
            style = "green" if r.passed else ("red" if r.severity == "required" else "yellow")
            con.print(f"[{style}]{escape(str(r))}[/]", soft_wrap=True, markup=True)
        con.print(f"\n{passed} passed, {len(failed)} failed, {len(warned)} warnings")
        con.print(suggestion[1])
    if failed:
        raise typer.Exit(1)


def _status_suggestion(current: str, ok: bool) -> tuple[str, str]:
    if not ok:
        return current, f"status stays '{current}': fix the failing required contracts first."
    if current == "experimental":
        return "tested", (
            "status upgrade suggested: experimental -> tested (all required contracts pass). "
            "Set status='tested' in the @register card. 'validated' additionally needs a human "
            "review against a published reference."
        )
    return current, f"status '{current}' confirmed (all required contracts pass)."


# ============================================================================ new
@app.command("new")
def new_cmd(
    kind: str = typer.Argument(..., help="Component kind, 'scenario', or 'drl-scheduler'."),
    project: str = typer.Argument(None, help="(drl-scheduler) project name (lower_snake_case)."),
    base: str = typer.Option(None, "--from", help="Catalog component (or scenario) to derive from."),
    name: str = typer.Option(None, "--name", help="Name of the new component/scenario (lower_snake_case)."),
    bench: str = typer.Option("bench_fullbuffer_7_v2", "--bench", help="(drl-scheduler) benchmark to extend."),
    force: bool = typer.Option(False, "--force", help="(drl-scheduler) overwrite a non-empty folder."),
    directory: Path = typer.Option(Path("."), "--dir", help="Where to create the files."),
    sets: list[str] = typer.Option(None, "--set", help="(scenario) overrides written into the new YAML."),
    description: str = typer.Option("", "--description", help="(scenario) description."),
    plugin: list[str] = PluginOpt,
) -> None:
    """Create a component folder, a derived scenario, or a DRL-scheduler project (drl-scheduler <name>).

    PT-BR: Cria uma pasta de componente, um cenário derivado ou um projeto de escalonador DRL (drl-scheduler <nome>).
    """
    if kind in ("drl-scheduler", "drl_scheduler"):
        from vektorran.cli.rl_tools import new_drl_scheduler

        if not (project or name):
            raise _fail("give the project name: vektor new drl-scheduler <name>")
        new_drl_scheduler(project or name, directory, bench, force)
        return
    if base is None or name is None:
        raise _fail("--from and --name are required (or use: vektor new drl-scheduler <name>)")
    _load_plugins(plugin)
    if kind == "scenario":
        from vektorran.cli.scaffold import generate_scenario

        try:
            path = generate_scenario(base, name, directory, _parse_sets(sets), description)
        except (StudyError, ValueError, FileExistsError) as exc:
            raise _fail(str(exc))
        typer.echo(f"created scenario: {path}")
        typer.echo(f"\nnext: edit it, then `vektor run {path} --slots 200`")
        return
    from vektorran.cli.scaffold import generate

    try:
        check_kind(kind)
        base = resolve_component(kind, base)
        files = generate(kind, base, name, directory)
    except StudyError as exc:
        msg = str(exc)
        if "kind" in msg:
            msg += " (or 'scenario')"
        raise _fail(msg)
    except (ValueError, FileExistsError, registry.UnknownComponentError) as exc:
        raise _fail(str(exc))
    for k, p in files.items():
        typer.echo(f"created {k}: {p}")
    folder = files["module"].parent
    typer.echo(f"\nnext: edit {files['module'].name}, then run `pytest {folder}`")


# ============================================================================ rl
rl_app = typer.Typer(help="Reinforcement learning: train / evaluate SB3 agents, record datasets (needs `rl`).")
app.add_typer(rl_app, name="rl")

RlScenarioOpt = typer.Option("drl_fullbuffer", "--scenario", "-s", help="Scenario with an `rl:` section.")
RlEnvOpt = typer.Option(None, "--env", help="Environment keyword, e.g. episode_slots=300 (repeatable).")
RlSetOpt = typer.Option(None, "--set", help="Scenario override, e.g. traffic=full_buffer (repeatable).")


def _rl_env_kwargs(scenario: str, env: list[str] | None, sets: list[str] | None) -> dict[str, Any]:
    miss = registry.missing_extra("rl")
    if miss:
        raise _fail(
            f"`vektor rl` needs the optional extra [rl] ({', '.join(miss)} missing): pip install 'vektorran[rl]'", 1
        )
    from vektorran.studies import resolve_scenario
    from vektorran.studies.names import normalize_overrides

    try:
        resolve_scenario(scenario)
        kw: dict[str, Any] = {"scenario": scenario, **_parse_sets(env)}
        ov = normalize_overrides(_parse_sets(sets))
    except StudyError as exc:
        raise _study_error(exc)
    if ov:
        kw["overrides"] = ov
    return kw


def _baseline_names(baselines: str) -> list[str]:
    try:
        return [resolve_component("scheduler", b) for b in _split(baselines)]
    except StudyError as exc:
        raise _study_error(exc)


def _write_eval(res: Any, out: Path | None, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(res.to_dict(), indent=2, default=float))
    else:
        typer.echo(res.to_markdown())
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            out.write_text(json.dumps(res.to_dict(), indent=2, default=float), encoding="utf-8")
        else:
            out.write_text(res.to_markdown() + "\n", encoding="utf-8")
        typer.echo(f"wrote {out}", err=True)


@rl_app.command("train")
def rl_train(
    scenario: str = RlScenarioOpt,
    algo: str = typer.Option("ddpg", "--algo", help="ddpg | td3 | sac | ppo | a2c (Stable-Baselines3)."),
    steps: int = typer.Option(5000, "--steps", help="Training environment steps."),
    out: Path = typer.Option(None, "--out", "-o", help="Output folder (default runs/<algo>_<scenario>)."),
    seed: int = typer.Option(0, "--seed", help="Seed of the agent (training episodes use seeds 0..999)."),
    gamma: float = typer.Option(None, "--gamma", help="Discount (default 0 off-policy, 0.95 on-policy)."),
    noise: float = typer.Option(0.1, "--noise", help="Gaussian exploration noise std (DDPG/TD3)."),
    eval_seeds: int = typer.Option(5, "--eval-seeds", help="Evaluate on seeds 1000.. after training (0 = skip)."),
    baselines: str = typer.Option("rr,pf,max_ci", "--baselines", help="Schedulers to compare with."),
    onnx: bool = typer.Option(True, "--onnx/--no-onnx", help="Export the actor to ONNX (needs `onnx`)."),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Train an SB3 agent on the scheduling environment, save it, evaluate it vs baselines.

    PT-BR: Treina um agente SB3 no ambiente de escalonamento, salva-o e o avalia contra as referências.
    """
    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl.sb3 import ALGOS, train

    if algo.lower() not in ALGOS:
        raise _fail(f"unknown algorithm {algo!r}.{did_you_mean(algo.lower(), ALGOS)}")
    out = out or Path("runs") / f"{algo.lower()}_{Path(scenario).stem}"
    typer.echo(f"training {algo.upper()} on {scenario} for {steps} steps ...", err=True)
    try:
        info = train(kw, algo, steps, out, seed=seed, gamma=gamma, noise=noise, onnx=onnx)
    except (ValueError, TypeError) as exc:
        raise _fail(str(exc))
    typer.echo(f"trained in {info['seconds']:.0f} s ({steps / max(info['seconds'], 1e-9):.1f} steps/s)", err=True)
    typer.echo(f"model: {info['path']}", err=True)
    if info.get("onnx"):
        typer.echo(
            f"ONNX actor: {info['onnx']['path']} (max |torch - onnx| = {info['onnx']['max_abs_err']:.2e})", err=True
        )
    elif onnx and info.get("onnx_error"):
        typer.echo(f"ONNX export skipped: {info['onnx_error']}", err=True)
    if eval_seeds > 0:
        from vektorran.rl import evaluate
        from vektorran.rl.env import VektorRanEnv

        names = _baseline_names(baselines)
        res = evaluate(
            info["model"],
            VektorRanEnv(**kw),
            name=algo.upper(),
            baselines=names,
            seeds=range(1000, 1000 + eval_seeds),
            reference=names[0] if names else None,
        )
        _write_eval(res, out / "results.md", False)
        (out / "results.json").write_text(json.dumps(res.to_dict(), indent=1, default=float), encoding="utf-8")


@rl_app.command("evaluate")
def rl_evaluate(
    policy: str = typer.Argument(
        None, help="(with --bench) SB3 .zip, ONNX .onnx, or Python policy 'file.py:name' / 'module:name'."
    ),
    bench: str = typer.Option(None, "--bench", help="Benchmark protocol: report vs all its baselines."),
    env_config: Path = typer.Option(None, "--env-config", help="(--bench) YAML giving the agent's observation/action."),
    extra: list[str] = typer.Option(None, "--extra", help="(--bench) extra baseline, e.g. gpf_b2 (repeatable)."),
    episode_slots: int = typer.Option(None, "--episode-slots", help="(--bench) shorter episodes (smoke tests)."),
    scenario: str = RlScenarioOpt,
    model: Path = typer.Option(None, "--model", "-m", help="SB3 checkpoint (.zip) to evaluate."),
    algo: str = typer.Option(None, "--algo", help="SB3 class of --model (inferred from the file name)."),
    baselines: str = typer.Option("rr,pf,max_ci", "--baselines", help="Schedulers to compare with."),
    seeds: str = typer.Option(
        None, "--seeds", help="Number of seeds (default 5); with --bench: eval | val | eval:5 | 1000-1004 | n."
    ),
    first_seed: int = typer.Option(1000, "--first-seed", help="First evaluation seed (training uses 0..999)."),
    reference: str = typer.Option(None, "--reference", help="Policy the paired differences refer to."),
    out: Path = typer.Option(None, "--out", "-o", help="Write the table (.md or .json); with --bench a folder."),
    as_json: bool = typer.Option(False, "--json"),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Evaluate a policy and baselines on the same seeds; with --bench, a full report vs all baselines.

    PT-BR: Avalia uma política e as referências nas mesmas sementes; com --bench, relatório completo contra todas.
    """
    if bench is not None or policy is not None:
        if bench is None or policy is None:
            raise _fail("give both the policy and --bench: vektor rl evaluate <model-or-policy> --bench <name>")
        from vektorran.cli.rl_tools import evaluate_bench

        evaluate_bench(policy, bench, seeds=seeds, env_config=env_config, out=out, algo=algo, name=None,
                       extra=extra, episode_slots=episode_slots)  # fmt: skip
        return
    seeds_n = int(seeds) if seeds else 5
    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl import evaluate
    from vektorran.rl.env import VektorRanEnv

    policy, name = None, None
    if model is not None:
        if not model.is_file():
            raise _fail(f"model file {model} not found")
        from vektorran.rl.sb3 import infer_algo, load_model

        try:
            policy = load_model(model, algo)
        except (ValueError, OSError, RuntimeError) as exc:
            raise _fail(f"cannot load {model}: {exc}")
        name = (algo or infer_algo(model) or "agent").upper()
    names = _baseline_names(baselines)
    if policy is None and not names:
        raise _fail("nothing to evaluate: give --model and/or --baselines")
    if reference is not None and reference not in names:
        reference = resolve_component("scheduler", reference) if reference != name else reference
    res = evaluate(
        policy,
        VektorRanEnv(**kw),
        name=name,
        baselines=names,
        seeds=range(first_seed, first_seed + seeds_n),
        reference=reference or (names[0] if names else None),
    )
    _write_eval(res, out, as_json)


@rl_app.command("record-dataset")
def rl_record_dataset(
    out: Path = typer.Option(..., "--out", "-o", help="Output file (.npz)."),
    scenario: str = RlScenarioOpt,
    behavior: str = typer.Option(
        "pf", "--behavior", "-b", help="Scheduler name, random_valid, pf_eps, or an SB3 .zip checkpoint."
    ),
    algo: str = typer.Option(None, "--algo", help="SB3 class when --behavior is a checkpoint."),
    episodes: int = typer.Option(5, "--episodes", help="Episodes to record."),
    first_seed: int = typer.Option(0, "--first-seed", help="Seed of the first episode."),
    epsilon: float = typer.Option(0.1, "--epsilon", help="Random-action probability for pf_eps."),
    env: list[str] = RlEnvOpt,
    sets: list[str] = RlSetOpt,
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Record an offline-RL dataset (observations, actions, rewards, costs, masks).

    PT-BR: Grava um dataset de RL offline (observações, ações, recompensas, custos, máscaras).
    """
    _allow_plugins(allow_plugins)
    kw = _rl_env_kwargs(scenario, env, sets)
    from vektorran.rl.dataset import record_dataset
    from vektorran.rl.env import VektorRanEnv

    beh: Any = behavior
    if behavior.endswith(".zip"):
        from vektorran.rl.sb3 import load_model

        try:
            beh = load_model(behavior, algo)
        except (ValueError, OSError, RuntimeError) as exc:
            raise _fail(f"cannot load {behavior}: {exc}")
    elif behavior not in ("random_valid", "pf_eps"):
        beh = _baseline_names(behavior)[0]
    path = record_dataset(
        VektorRanEnv(**kw), beh, episodes, out, seeds=range(first_seed, first_seed + episodes), epsilon=epsilon
    )
    typer.echo(f"dataset written to {path}")


from vektorran.cli import rl_tools as _rl_tools  # noqa: E402  (vektor rl inspect)

_rl_tools.register(rl_app)

from vektorran.cli import csi_tools as _csi_tools  # noqa: E402  (vektor csi dataset|train|evaluate)

_csi_tools.register(app)


# ============================================================================ gui / mcp
@app.command("gui")
def gui_cmd(
    port: int = typer.Option(5006, "--port", help="HTTP port."),
    show: bool = typer.Option(True, "--show/--no-show", help="Open a browser window."),
    workspace: Path = typer.Option(
        None, "--workspace", help="Folder for scenarios/results/components (default ./vektor_workspace)."
    ),
    allow_plugins: bool = AllowPluginsOpt,
) -> None:
    """Start the graphical interface (needs the `gui` extra).

    PT-BR: Inicia a interface gráfica (precisa do extra `gui`).
    """
    _allow_plugins(allow_plugins)
    miss = registry.missing_extra("gui")
    if miss:
        raise _fail(
            f"the GUI needs the optional extra [gui] ({', '.join(miss)} missing): pip install 'vektorran[gui]'", 1
        )
    try:
        from vektorran.gui.app import serve
    except ImportError as exc:
        raise _fail(f"the GUI is not available in this installation ({exc})", 1)
    serve(port=port, show=show, workspace=workspace)


mcp_app = typer.Typer(help="Model Context Protocol server for LLM clients (needs the `mcp` extra).")
app.add_typer(mcp_app, name="mcp")


def _mcp_missing() -> typer.Exit | None:
    miss = registry.missing_extra("mcp")
    if miss:
        return _fail(
            f"the MCP server needs the optional extra [mcp] ({', '.join(miss)} missing): pip install 'vektorran[mcp]'",
            1,
        )
    return None


@mcp_app.callback(invoke_without_command=True)
def mcp_main(ctx: typer.Context) -> None:
    """Without a subcommand: `vektor mcp` = `vektor mcp serve`.

    PT-BR: Sem subcomando: `vektor mcp` = `vektor mcp serve`.
    """
    if ctx.invoked_subcommand is None:
        mcp_serve()


@mcp_app.command("serve")
def mcp_serve(
    transport: str = typer.Option("stdio", "--transport", help="stdio | http (streamable HTTP on 127.0.0.1)."),
    workspace: Path = typer.Option(
        None, "--workspace", help="Folder for scenarios/runs/components (default ~/.vektorran/workspace)."
    ),
    max_workers: int = typer.Option(2, "--max-workers", help="Simulation processes."),
    port: int = typer.Option(8765, "--port", help="Port for --transport http."),
) -> None:
    """Start the MCP server (stdio by default).

    PT-BR: Inicia o servidor MCP (stdio por default).
    """
    err = _mcp_missing()
    if err is not None:
        raise err
    if transport not in ("stdio", "http"):
        raise _fail(f"unknown transport {transport!r}.{did_you_mean(transport, ['stdio', 'http'])}")
    from vektorran.mcp.server import serve

    serve(transport=transport, workspace=workspace, max_workers=max_workers, port=port)


@mcp_app.command("config")
def mcp_config(
    workspace: Path = typer.Option(None, "--workspace", help="Workspace folder to put in the config."),
) -> None:
    """Print a `.mcp.json` / Claude Desktop snippet that starts this server.

    PT-BR: Imprime um trecho de `.mcp.json` / Claude Desktop que inicia este servidor.
    """
    from vektorran.mcp.config import client_config

    typer.echo(json.dumps(client_config(workspace), indent=2))


# ============================================================================ help language
# EN: Command help follows VEKTORRAN_LANG: "pt" shows the PT-BR part of each docstring, anything else the English
# part. Option help strings stay in English.
# PT: A ajuda dos comandos segue VEKTORRAN_LANG: "pt" mostra a parte PT-BR de cada docstring, qualquer outro valor
# a parte em inglês. Os textos de ajuda das opções continuam em inglês.
_GROUP_HELP_PT = {
    "rl": "Aprendizado por reforço: treinar / avaliar agentes SB3, gravar datasets (precisa de `rl`).",
    "mcp": "Servidor Model Context Protocol para clientes LLM (precisa do extra `mcp`).",
}


def _help_lang() -> str:
    """``"pt"`` if ``VEKTORRAN_LANG`` starts with ``pt`` (case-insensitive), else ``"en"``.

    PT-BR: ``"pt"`` se ``VEKTORRAN_LANG`` começar com ``pt`` (sem diferenciar maiúsculas), senão ``"en"``.
    """
    return "pt" if os.environ.get("VEKTORRAN_LANG", "").strip().lower().startswith("pt") else "en"


def _pick_help(doc: str | None, lang: str) -> str | None:
    """English or PT-BR half of a bilingual docstring (split at ``PT-BR:``).

    PT-BR: Metade em inglês ou em PT-BR de uma docstring bilíngue (dividida em ``PT-BR:``).
    """
    if not doc:
        return doc
    en, sep, pt = inspect.cleandoc(doc).partition("PT-BR:")
    return (pt if lang == "pt" and sep else en).strip()


def _localize_help(tapp: typer.Typer, lang: str) -> None:
    """Set the help of every command / group of ``tapp`` from its docstring in ``lang`` (recursive).

    PT-BR: Define a ajuda de todo comando / grupo de ``tapp`` a partir da sua docstring em ``lang`` (recursivo).
    """
    cb = tapp.registered_callback
    if cb is not None and cb.callback is not None:
        if cb.help is None:
            cb.help = _pick_help(cb.callback.__doc__, lang)
        if lang == "pt":
            tapp.info.help = _pick_help(cb.callback.__doc__, lang)
    for cmd in tapp.registered_commands:
        if cmd.help is None and cmd.callback is not None:
            cmd.help = _pick_help(cmd.callback.__doc__, lang)
    for grp in tapp.registered_groups:
        sub = grp.typer_instance
        if sub is None:
            continue
        if lang == "pt" and grp.name in _GROUP_HELP_PT:
            sub.info.help = _GROUP_HELP_PT[grp.name]
        _localize_help(sub, lang)


_localize_help(app, _help_lang())


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
