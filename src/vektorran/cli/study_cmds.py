"""``vektor run``, ``vektor compare`` and ``vektor sweep``: run scenarios and multi-seed studies.

PT-BR: ``vektor run``, ``vektor compare`` e ``vektor sweep``: executar cenários e estudos com várias sementes.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from vektorran.cli._common import (
    AllowPluginsOpt,
    PluginOpt,
    _allow_plugins,
    _console,
    _fail,
    _load_plugins,
    _parse_sets,
    _rich_table,
    _split,
    _study_error,
    escape,
)

if TYPE_CHECKING:  # pragma: no cover
    pass


# ============================================================================ run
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
    from vektorran.studies.names import StudyError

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
    from vektorran.studies.names import StudyError, did_you_mean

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
    from vektorran.studies.names import StudyError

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


def register(app: typer.Typer) -> None:
    """Add these commands to the ``vektor`` app (in the order of ``vektor --help``).

    PT-BR: Adiciona estes comandos ao app ``vektor`` (na ordem do ``vektor --help``).
    """
    app.command("run")(run_cmd)
    app.command("compare")(compare_cmd)
    app.command("sweep")(sweep_cmd)
