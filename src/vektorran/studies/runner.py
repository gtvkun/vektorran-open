"""Multi-run studies: several seeds, variants (e.g. schedulers) and parameter sweeps.

Design
------
* **Common random numbers (CRN)**: every variant of a study runs with the *same* list of
  seeds. Because the engine derives one independent stream per purpose from the master
  seed (:mod:`vektorran.core.rng`), two variants that only differ in, e.g., the scheduler
  see identical deployments, channels and traffic for a given seed — differences between
  variants are therefore paired, and :meth:`StudyResult.stats` reports the paired
  difference to a baseline variant.
* **Validation first**: every variant config is built and validated in the calling process
  (unknown names / keys raise :class:`~vektorran.studies.names.StudyError` with
  suggestions) before any simulation starts.
* **Parallelism**: ``workers > 1`` uses a ``ProcessPoolExecutor`` with the ``spawn`` start
  method (the only one on Windows, and safe everywhere). Jobs carry the fully resolved
  config (plain JSON), so workers do not depend on the caller's working directory.
* Outputs are xarray / plain dicts (no pandas).

PT-BR: Estudos com várias execuções: várias sementes, variantes (p.ex. escalonadores) e varreduras de parâmetros.

Projeto:

* **Números aleatórios comuns (CRN)**: toda variante de um estudo é executada com a *mesma* lista de sementes. Como o
  motor deriva um stream independente por finalidade a partir da semente mestre (:mod:`vektorran.core.rng`), duas
  variantes que diferem apenas, p.ex., no escalonador veem implantações, canais e tráfego idênticos para uma dada
  semente — as diferenças entre variantes são, portanto, pareadas, e :meth:`StudyResult.stats` reporta a
  diferença pareada para uma variante de referência.
* **Validação primeiro**: toda config de variante é montada e validada no processo chamador (nomes / chaves
  desconhecidos levantam :class:`~vektorran.studies.names.StudyError` com sugestões) antes de qualquer simulação
  começar.
* **Paralelismo**: ``workers > 1`` usa um ``ProcessPoolExecutor`` com o método de início ``spawn`` (o único no
  Windows, e seguro em qualquer lugar). Os jobs carregam a config totalmente resolvida (JSON simples), então os
  workers não dependem do diretório de trabalho do chamador.
* As saídas são xarray / dicts simples (sem pandas).
"""

from __future__ import annotations

import csv
import itertools
import math
import multiprocessing
import re
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from vektorran.core.config import PluginPolicy, ScenarioConfig, import_plugins, load_scenario
from vektorran.studies.names import (
    StudyError,
    check_override_paths,
    normalize_overrides,
    resolve_scenario,
)
from vektorran.studies.stats import fmt_ci, mean_ci

Progress = Callable[[int, int, dict[str, Any]], Any]

#: Summary keys that describe the run rather than measure it.
# PT: Chaves de resumo que descrevem a execução em vez de medi-la.
NON_METRICS = ("n_slots",)


# ============================================================================ config
def prepare_config(
    scenario: str | Path | Mapping[str, Any] | ScenarioConfig,
    overrides: Mapping[str, Any] | None = None,
    plugins: Iterable[str] = (),
    search_paths: Iterable[str | Path] = (),
    *,
    allow_plugins: PluginPolicy = None,
) -> ScenarioConfig:
    """Load + validate a scenario with dotted overrides; errors are :class:`StudyError`.

    ``plugins`` are imported explicitly (trusted by the caller); the scenario's own ``plugins:``
    follow ``allow_plugins`` (see :func:`vektorran.core.config.load_scenario`).

    PT-BR: Carrega + valida um cenário com substituições pontuadas; os erros são :class:`StudyError`.

    ``plugins`` são importados explicitamente (confiados por quem chama); os ``plugins:`` do próprio cenário
    seguem ``allow_plugins`` (ver :func:`vektorran.core.config.load_scenario`).
    """
    import_plugins(plugins)
    search_paths = list(search_paths)
    if isinstance(scenario, (str, Path)):
        resolve_scenario(str(scenario), search_paths)
    try:
        base = load_scenario(scenario, None, search_paths, allow_plugins=allow_plugins)
    except StudyError:
        raise
    except FileNotFoundError as exc:
        raise StudyError(str(exc), "not_found") from None
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        # PT: o ValidationError do pydantic é um ValueError
        raise StudyError(f"invalid scenario: {exc}") from None
    if not overrides:
        return base
    ov = normalize_overrides(overrides)
    check_override_paths(base.resolved(), ov)
    try:
        return base.with_overrides(ov)
    except ValueError as exc:
        raise StudyError(f"invalid override {dict(ov)}: {exc}") from None


def parse_sets(items: Iterable[str] | None) -> dict[str, Any]:
    """``["a.b=1", "c=pf"]`` → ``{"a.b": 1, "c": "pf"}`` (values parsed as YAML).

    PT-BR: ``["a.b=1", "c=pf"]`` → ``{"a.b": 1, "c": "pf"}`` (valores interpretados como YAML).
    """
    import yaml

    out: dict[str, Any] = {}
    for s in items or []:
        if "=" not in s:
            raise StudyError(f"expected key=value, got {s!r}")
        k, v = s.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_grid(items: Iterable[str] | Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    """``["mac.scheduler=pf,rr", "x=1,2"]`` (or a mapping) → ``{"mac.scheduler": ["pf","rr"], ...}``.

    PT-BR: ``["mac.scheduler=pf,rr", "x=1,2"]`` (ou um mapeamento) → ``{"mac.scheduler": ["pf","rr"], ...}``.
    """
    import yaml

    if isinstance(items, Mapping):
        return {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in items.items()}
    grid: dict[str, list[Any]] = {}
    for s in items:
        if "=" not in s:
            raise StudyError(f"--grid expects path=v1,v2,..., got {s!r}")
        k, v = s.split("=", 1)
        vals = [yaml.safe_load(x.strip()) for x in v.split(",") if x.strip()]
        if not vals:
            raise StudyError(f"--grid {k}: no values")
        grid[k.strip()] = vals
    return grid


def seed_list(seeds: int | Sequence[int] | None, base_seed: int) -> list[int]:
    if seeds is None:
        return [base_seed]
    if isinstance(seeds, int):
        if seeds < 1:
            raise StudyError("seeds must be >= 1")
        return [base_seed + i for i in range(seeds)]
    out = [int(s) for s in seeds]
    if not out:
        raise StudyError("empty seed list")
    return out


# ============================================================================ variants / variantes
@dataclass
class Variant:
    """One configuration of a study: a label, its overrides and (for sweeps) grid coords.

    PT-BR: Uma configuração de um estudo: um rótulo, as suas substituições e (para varreduras) coordenadas da grade.
    """

    label: str
    overrides: dict[str, Any] = field(default_factory=dict)
    coords: dict[str, Any] = field(default_factory=dict)


def variants_from_schedulers(names: Iterable[str]) -> list[Variant]:
    return [Variant(n, {"mac.scheduler": n}) for n in names]


def variants_from_grid(grid: Mapping[str, Sequence[Any]]) -> list[Variant]:
    keys = list(grid)
    out = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        ov = dict(zip(keys, combo, strict=True))
        label = ",".join(f"{k.split('.')[-1]}={v}" for k, v in ov.items())
        out.append(Variant(label, ov, dict(ov)))
    labels = [v.label for v in out]
    if len(set(labels)) != len(labels):  # short labels collide: use full paths
        # PT: rótulos curtos colidem: usar caminhos completos
        for v in out:
            v.label = ",".join(f"{k}={x}" for k, x in v.overrides.items())
    return out


def _safe(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", label)[:120] or "variant"


# ============================================================================ jobs
def _job_config(cfg: Any) -> dict[str, Any]:
    """JSON config of a job; the optional sections left unset (``slicing``) are omitted, so a worker that
    predates them still reads the config.

    PT-BR: Config JSON de um job; as seções opcionais não definidas (``slicing``) são omitidas, então um worker
    anterior a elas ainda lê a config.
    """
    d: dict[str, Any] = cfg.model_dump(mode="json")
    if d.get("slicing", 0) is None:
        d.pop("slicing")
    return d


def make_jobs(
    scenario: Any,
    variants: Sequence[Variant],
    seeds: int | Sequence[int] | None = None,
    slots: int | None = None,
    base_overrides: Mapping[str, Any] | None = None,
    plugins: Iterable[str] = (),
    search_paths: Iterable[str | Path] = (),
    record: bool = False,
    out_dir: str | Path | None = None,
    formats: Sequence[str] = ("netcdf",),
    origin: str = "python",
    *,
    allow_plugins: PluginPolicy = None,
) -> tuple[list[dict[str, Any]], list[int], dict[str, ScenarioConfig]]:
    """Validate every variant and build picklable job dicts (one per variant x seed).

    PT-BR: Valida toda variante e monta dicts de job serializáveis (um por variante x semente).
    """
    plugins = [str(Path(p).resolve()) if str(p).endswith(".py") else str(p) for p in plugins]
    search_paths = list(search_paths)
    if not variants:
        raise StudyError("no variants")
    labels = [v.label for v in variants]
    if len(set(labels)) != len(labels):
        raise StudyError(f"duplicate variant labels: {labels}")
    cfgs: dict[str, ScenarioConfig] = {}
    for v in variants:
        ov = {**dict(base_overrides or {}), **v.overrides}
        ov.setdefault("results.record", bool(record or out_dir is not None))
        cfgs[v.label] = prepare_config(scenario, ov, plugins, search_paths, allow_plugins=allow_plugins)
    first = cfgs[variants[0].label]
    seeds_ = seed_list(seeds, first.simulation.seed)
    jobs = []
    single_v, single_s = len(variants) == 1, len(seeds_) == 1
    for v in variants:
        cfg = cfgs[v.label]
        for s in seeds_:
            out: str | None = None
            if out_dir is not None:
                folder = Path(out_dir)
                if not single_v:
                    folder = folder / _safe(v.label)
                if not single_s:
                    folder = folder / f"seed_{s}"
                out = str(folder.resolve())
            jobs.append(
                {
                    "label": v.label,
                    "seed": int(s),
                    "config": _job_config(cfg),
                    "slots": int(slots or cfg.simulation.n_slots),
                    "plugins": plugins,
                    "out_dir": out,
                    "formats": list(formats),
                    "origin": origin,
                    "keep_dataset": bool(record and out_dir is None),
                }
            )
    return jobs, seeds_, cfgs


def execute_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Run one job (top-level function: picklable for process pools).

    PT-BR: Executa um job (função de nível superior: serializável para pools de processos).
    """
    from vektorran.core.engine import Simulator

    rec: dict[str, Any] = {"label": job["label"], "seed": job["seed"], "out_dir": job.get("out_dir")}
    t0 = time.perf_counter()
    try:
        # the parent already applied the trust policy when it built the job: import what it vetted
        # PT: o pai já aplicou a política de confiança ao montar o job: importar o que ele aprovou
        plugins = [str(p) for p in job.get("plugins") or []]
        plugins += [str(p) for p in job["config"].get("plugins") or [] if str(p) not in plugins]
        import_plugins(plugins)
        cfg = ScenarioConfig.model_validate(job["config"])
        sim = Simulator(cfg, seed=job["seed"])
        res = sim.run(job["slots"])
        res.provenance["origin"] = job.get("origin", "python")
        rec["summary"] = {k: float(v) for k, v in res.summary.items()}
        rec["n_ues"], rec["n_cells"], rec["n_rb"] = sim.info.n_ues, sim.info.n_cells, sim.info.n_rb
        if job.get("out_dir"):
            written = res.save(job["out_dir"], tuple(job.get("formats") or ("netcdf",)))
            rec["files"] = {k: str(p) for k, p in written.items()}
        if job.get("keep_dataset"):
            rec["dataset"] = res.dataset
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=8)
    rec["wall_s"] = time.perf_counter() - t0
    return rec


def make_executor(workers: int) -> Executor:
    """Process pool with the ``spawn`` start method (Windows-safe).

    PT-BR: Pool de processos com o método de início ``spawn`` (seguro no Windows).
    """
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def run_jobs(jobs: Sequence[Mapping[str, Any]], workers: int = 1, progress: Progress | None = None) -> list[dict]:
    """Execute jobs inline (``workers <= 1``) or in a spawn process pool; keeps job order.

    PT-BR: Executa os jobs em linha (``workers <= 1``) ou num pool de processos spawn; mantém a ordem dos jobs.
    """
    out: list[dict[str, Any] | None] = [None] * len(jobs)
    n = len(jobs)
    if workers <= 1 or n <= 1:
        for i, j in enumerate(jobs):
            res = out[i] = execute_job(j)
            if progress:
                progress(i + 1, n, res)
        return cast(list[dict], out)  # every slot filled / PT: toda posição preenchida
    with make_executor(min(workers, n)) as ex:
        futs = {ex.submit(execute_job, dict(j)): i for i, j in enumerate(jobs)}
        for done, f in enumerate(as_completed(futs), 1):
            res = out[futs[f]] = f.result()
            if progress:
                progress(done, n, res)
    return cast(list[dict], out)  # every slot filled / PT: toda posição preenchida


# ============================================================================ results / resultados
@dataclass
class StudyResult:
    """Outcome of a study: per-run records plus an xarray Dataset ``(variant, seed)``.

    PT-BR: Resultado de um estudo: registros por execução mais um xarray Dataset ``(variant, seed)``.
    """

    scenario: str
    variants: list[Variant]
    seeds: list[int]
    runs: list[dict[str, Any]]
    baseline: str | None = None

    @property
    def errors(self) -> list[dict[str, Any]]:
        return [r for r in self.runs if "error" in r]

    @property
    def metrics(self) -> list[str]:
        keys: list[str] = []
        for r in self.runs:
            for k in r.get("summary", {}):
                if k not in keys and k not in NON_METRICS:
                    keys.append(k)
        return keys

    def values(self, metric: str) -> np.ndarray:
        """``[variant, seed]`` array of a summary metric (``wall_s`` also available).

        PT-BR: Array ``[variant, seed]`` de uma métrica de resumo (``wall_s`` também disponível).
        """
        vi = {v.label: i for i, v in enumerate(self.variants)}
        si = {s: i for i, s in enumerate(self.seeds)}
        arr = np.full((len(self.variants), len(self.seeds)), np.nan)
        for r in self.runs:
            val = r.get("wall_s") if metric == "wall_s" else r.get("summary", {}).get(metric)
            if val is not None:
                arr[vi[r["label"]], si[r["seed"]]] = float(val)
        return arr

    def dataset(self) -> Any:
        """``xarray.Dataset`` with dims ``(variant, seed)``; one variable per metric + ``wall_s``;
        sweep parameters as coordinates along ``variant``.

        PT-BR: ``xarray.Dataset`` com dims ``(variant, seed)``; uma variável por métrica + ``wall_s``; parâmetros da
        varredura como coordenadas ao longo de ``variant``.
        """
        import xarray as xr

        data = {m: (("variant", "seed"), self.values(m)) for m in [*self.metrics, "wall_s"]}
        coords: dict[str, Any] = {"variant": [v.label for v in self.variants], "seed": self.seeds}
        for key in {k for v in self.variants for k in v.coords}:
            vals = [v.coords.get(key) for v in self.variants]
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
                vals = [str(x) for x in vals]
            coords[key] = ("variant", vals)
        ds = xr.Dataset(data, coords=coords)
        ds.attrs.update(scenario=self.scenario, crn="same seed list for every variant")
        return ds

    def stats(self, metrics: Sequence[str] | None = None, level: float = 0.95) -> dict[str, dict[str, dict]]:
        """``{variant: {metric: {mean, ci, std, n[, diff, diff_ci]}}}``; ``diff`` is the paired
        (same-seed) difference to the baseline variant (CRN).

        PT-BR: ``{variant: {metric: {mean, ci, std, n[, diff, diff_ci]}}}``; ``diff`` é a diferença pareada (mesma
        semente) para a variante de referência (CRN).
        """
        metrics = list(metrics or self.metrics)
        base_i = next((i for i, v in enumerate(self.variants) if v.label == self.baseline), None)
        out: dict[str, dict[str, dict]] = {}
        for m in metrics:
            arr = self.values(m)
            for i, v in enumerate(self.variants):
                d = mean_ci(arr[i], level)
                if base_i is not None and i != base_i:
                    dd = mean_ci(arr[i] - arr[base_i], level)
                    d["diff"], d["diff_ci"] = dd["mean"], dd["ci"]
                out.setdefault(v.label, {})[m] = d
        return out

    def warnings(self) -> list[str]:
        w = []
        if len(self.seeds) < 3:
            w.append(f"weak evidence: only {len(self.seeds)} seed(s); use >= 3 for confidence intervals")
        if self.errors:
            w.append(f"{len(self.errors)} run(s) failed: " + "; ".join(e["error"] for e in self.errors[:3]))
        return w

    def table(self, metrics: Sequence[str] | None = None, key: str = "variant") -> list[dict[str, Any]]:
        """Rows ``{variant, <metric>: "mean ± ci", ...}`` for display.

        PT-BR: Linhas ``{variant, <metric>: "mean ± ci", ...}`` para exibição.
        """
        metrics = list(metrics or self.metrics)
        st = self.stats(metrics)
        return [{key: v.label, **{m: fmt_ci(st[v.label][m]) for m in metrics}} for v in self.variants]

    def rows(self, metrics: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Flat numeric rows (``<metric>_mean``, ``<metric>_ci95``, ``n``) for CSV/JSON.

        PT-BR: Linhas numéricas planas (``<metric>_mean``, ``<metric>_ci95``, ``n``) para CSV/JSON.
        """
        metrics = list(metrics or self.metrics)
        st = self.stats(metrics)
        rows = []
        for v in self.variants:
            row: dict[str, Any] = {"variant": v.label, **{k: v.coords[k] for k in v.coords}}
            row["n_seeds"] = max((st[v.label][m]["n"] for m in metrics), default=0)
            for m in metrics:
                d = st[v.label][m]
                row[f"{m}_mean"], row[f"{m}_ci95"] = d["mean"], d["ci"]
                if "diff" in d:
                    row[f"{m}_diff"], row[f"{m}_diff_ci95"] = d["diff"], d["diff_ci"]
            rows.append(row)
        return rows

    def to_csv(self, path: str | Path, metrics: Sequence[str] | None = None) -> Path:
        rows = self.rows(metrics)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cols: list[str] = []
        for r in rows:
            cols += [c for c in r if c not in cols]
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        return p

    def to_markdown(self, metrics: Sequence[str] | None = None) -> str:
        rows = self.table(metrics)
        cols = list(rows[0]) if rows else ["variant"]
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
        lines.append(f"\nmean ± 95% CI over {len(self.seeds)} seed(s) {self.seeds} (common random numbers).")
        return "\n".join(lines)

    def to_dict(self, metrics: Sequence[str] | None = None) -> dict[str, Any]:
        """JSON-friendly summary (no datasets).

        PT-BR: Resumo amigável a JSON (sem conjuntos de dados).
        """

        def clean(x: Any) -> Any:
            if isinstance(x, float) and not math.isfinite(x):
                return None
            if isinstance(x, dict):
                return {k: clean(v) for k, v in x.items()}
            if isinstance(x, list):
                return [clean(v) for v in x]
            return x

        return clean(
            {
                "scenario": self.scenario,
                "seeds": self.seeds,
                "baseline": self.baseline,
                "variants": [{"label": v.label, "overrides": v.overrides} for v in self.variants],
                "stats": self.stats(metrics),
                "warnings": self.warnings(),
                "runs": [{k: v for k, v in r.items() if k not in ("dataset", "traceback")} for r in self.runs],
            }
        )


# ============================================================================ public API / API pública
def run_study(
    scenario: Any,
    variants: Sequence[Variant],
    seeds: int | Sequence[int] | None = None,
    slots: int | None = None,
    *,
    base_overrides: Mapping[str, Any] | None = None,
    workers: int = 1,
    plugins: Iterable[str] = (),
    search_paths: Iterable[str | Path] = (),
    record: bool = False,
    out_dir: str | Path | None = None,
    formats: Sequence[str] = ("netcdf",),
    progress: Progress | None = None,
    baseline: str | None = None,
    origin: str = "python",
    allow_plugins: PluginPolicy = None,
) -> StudyResult:
    """Run every variant on the same seeds (CRN). See module docstring.

    PT-BR: Executa toda variante nas mesmas sementes (CRN). Ver a docstring do módulo.
    """
    jobs, seeds_, cfgs = make_jobs(
        scenario,
        variants,
        seeds,
        slots,
        base_overrides,
        plugins,
        search_paths,
        record,
        out_dir,
        formats,
        origin,
        allow_plugins=allow_plugins,
    )
    runs = run_jobs(jobs, workers, progress)
    name = next(iter(cfgs.values())).name
    return StudyResult(name, list(variants), seeds_, runs, baseline)


def run_many(
    scenario: Any,
    seeds: int | Sequence[int] | None = None,
    slots: int | None = None,
    overrides: Mapping[str, Any] | None = None,
    **kw: Any,
) -> StudyResult:
    """One configuration, several seeds.

    PT-BR: Uma configuração, várias sementes.
    """
    return run_study(scenario, [Variant("run", dict(overrides or {}))], seeds, slots, **kw)


def compare(
    scenario: Any,
    variants: Sequence[str] | Mapping[str, Mapping[str, Any]] | Sequence[Variant],
    seeds: int | Sequence[int] | None = 3,
    slots: int | None = None,
    overrides: Mapping[str, Any] | None = None,
    **kw: Any,
) -> StudyResult:
    """Compare variants on the same seeds. ``variants`` = scheduler names, ``{label: overrides}``
    or :class:`Variant` objects. The first variant is the baseline of the paired differences.

    PT-BR: Compara variantes nas mesmas sementes. ``variants`` = nomes de escalonadores, ``{label: overrides}`` ou
    objetos
    :class:`Variant`. A primeira variante é a referência das diferenças pareadas.
    """
    if isinstance(variants, Mapping):
        vs = [Variant(k, dict(v)) for k, v in variants.items()]
    else:
        vs = [v if isinstance(v, Variant) else Variant(v, {"mac.scheduler": v}) for v in variants]
    kw.setdefault("baseline", vs[0].label if vs else None)
    return run_study(scenario, vs, seeds, slots, base_overrides=overrides, **kw)


def sweep(
    scenario: Any,
    grid: Mapping[str, Sequence[Any]] | Sequence[str],
    seeds: int | Sequence[int] | None = 1,
    slots: int | None = None,
    overrides: Mapping[str, Any] | None = None,
    max_runs: int | None = None,
    **kw: Any,
) -> StudyResult:
    """Cartesian parameter grid (dotted paths) x seeds; ``max_runs`` guards the size.

    PT-BR: Grade cartesiana de parâmetros (caminhos pontuados) x sementes; ``max_runs`` limita o tamanho.
    """
    vs = variants_from_grid(parse_grid(grid))
    n_seeds = seeds if isinstance(seeds, int) else len(seeds or [0])
    if max_runs is not None and len(vs) * n_seeds > max_runs:
        raise StudyError(
            f"sweep needs {len(vs)} points x {n_seeds} seeds = {len(vs) * n_seeds} runs > max_runs={max_runs}",
            "budget_exceeded",
            {"n_runs": len(vs) * n_seeds, "max_runs": max_runs},
        )
    return run_study(scenario, vs, seeds, slots, base_overrides=overrides, **kw)
