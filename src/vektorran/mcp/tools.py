"""Implementation of the MCP tools as plain Python (no ``mcp`` import; testable in-process).

Every public method of :class:`VektorTools` takes JSON-like arguments and returns a JSON-like
dict. Failures return ``{"error": {"code", "message", "details"}}`` (llm_mcp.md §1.1) instead
of raising. The server never calls an LLM; it never writes outside its workspace; scenario
references are catalog or workspace *names* (never file paths); ``plugins`` may only name
workspace components that pass the AST check.

PT-BR: Implementação das ferramentas MCP em Python puro (sem import de ``mcp``; testável no mesmo processo).

Todo método público de :class:`VektorTools` recebe argumentos tipo JSON e devolve um dict tipo JSON. Falhas
devolvem ``{"error": {"code", "message", "details"}}`` (llm_mcp.md §1.1) em vez de levantar exceção. O servidor
nunca chama um LLM; nunca escreve fora do seu workspace; referências a cenários são *nomes* do catálogo ou do
workspace (nunca caminhos de arquivo); ``plugins`` só podem nomear componentes do workspace que passam na
verificação de AST.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from vektorran.core import registry
from vektorran.core.config import (
    _NRB_FR1,
    _NRB_FR2,
    ScenarioConfig,
    catalog_dir,
    list_scenarios,
    load_scenario,
)
from vektorran.core.interfaces import KINDS
from vektorran.mcp.config import Limits, Workspace, check_name
from vektorran.mcp.jobs import Job, JobManager
from vektorran.mcp.sandbox import check_source, run_contracts_sandboxed
from vektorran.studies.names import StudyError, check_kind, did_you_mean, find_component, resolve_component
from vektorran.studies.runner import (
    NON_METRICS,
    StudyResult,
    Variant,
    make_jobs,
    parse_grid,
    variants_from_grid,
)

STATUSES = ("validated", "tested", "experimental")

#: keyword -> suggested base scenario (simple lexical search, llm_mcp.md §2 step 1).
# PT: palavra-chave -> cenário base sugerido (busca léxica simples, llm_mcp.md §2 passo 1).
_KEYWORDS = {
    "3gpp_uma_mimo": ("mimo", "layers", "rank", "pmi", "4t", "8t", "precod"),
    "3gpp_uma_mobility": ("mobility", "handover", "speed", "km/h", "a3"),
    "3gpp_uma_cdl": ("cdl", "cluster", "ray"),
    "qos_mix": ("voip", "video", "qos", "5qi", "mix", "latency", "delay"),
    "drl_small": ("rl", "drl", "reinforcement", "ddpg", "ppo", "agent"),
    "3gpp_umi": ("umi", "street", "micro"),
    "3gpp_rma": ("rma", "rural"),
    "3gpp_inh": ("inh", "indoor", "office"),
    "minimal": ("minimal", "simple", "quick", "smoke", "free space", "1 cell", "single cell"),
    "3gpp_uma": ("uma", "macro", "urban", "38.901", "3gpp"),
}


class ToolError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details or {}


def _err(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details or {}}}


def tool(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Convert exceptions into the structured error object.

    PT-BR: Converte exceções no objeto de erro estruturado.
    """

    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> dict[str, Any]:
        try:
            return fn(*a, **k)
        except ToolError as exc:
            return _err(exc.code, exc.message, exc.details)
        except StudyError as exc:
            return _err(exc.code, str(exc), exc.details)
        except PermissionError as exc:
            return _err("forbidden", str(exc))
        except FileNotFoundError as exc:
            return _err("not_found", str(exc))
        except (ValueError, TypeError, KeyError) as exc:
            return _err("invalid_input", str(exc).strip("'\""))
        except Exception as exc:  # pragma: no cover - last resort, keep the server alive
            return _err("internal", f"{type(exc).__name__}: {exc}")

    wrapper.is_tool = True  # type: ignore[attr-defined]
    return wrapper


def _clean(x: Any) -> Any:
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _validation_errors(exc: Exception) -> list[dict[str, str]]:
    errs = getattr(exc, "errors", None)
    if callable(errs):
        out = []
        for e in errs():
            loc = ".".join(str(x) for x in e.get("loc", ()))
            msg = str(e.get("msg", ""))
            if not loc and ":" in msg:  # component errors: "Value error, mac.scheduler: no scheduler ..."
                # PT: erros de componente: "Value error, mac.scheduler: no scheduler ..."
                head, rest = msg.split(":", 1)
                loc = head.replace("Value error,", "").strip()
                msg = rest.strip()
            out.append({"path": loc, "message": msg.strip().strip("'\"")})
        return out
    return [{"path": "", "message": str(exc)}]


class VektorTools:
    """State of one MCP server: workspace, limits and job queue.

    PT-BR: Estado de um servidor MCP: workspace, limites e fila de jobs.
    """

    def __init__(
        self,
        workspace: str | Path | None = None,
        limits: Limits | None = None,
        max_workers: int = 2,
        executor: str = "process",
    ):
        self.ws = Workspace(workspace)
        self.limits = limits or Limits()
        self.jobs = JobManager(self.ws.runs, max_workers, executor)

    # ================================================================ helpers / auxiliares
    def _scenario_path(self, name: str) -> Path:
        """Workspace scenario first, then the built-in catalog; names only.

        PT-BR: Cenário do workspace primeiro, depois o catálogo embutido; só nomes.
        """
        check_name(name, "scenario name")
        p = self.ws.scenarios / f"{name}.yaml"
        if p.is_file():
            return p
        c = catalog_dir() / f"{name}.yaml"
        if c.is_file():
            return c
        names = list_scenarios() + [q.stem for q in self.ws.scenarios.glob("*.yaml")]
        raise StudyError(f"scenario {name!r} not found.{did_you_mean(name, names)}", "not_found", {"available": names})

    def _sanitize_raw(self, raw: Any) -> dict[str, Any]:
        """Check an LLM-provided scenario mapping: extends -> names, plugins -> workspace components.

        PT-BR: Verifica um mapeamento de cenário fornecido por LLM: extends -> nomes, plugins -> componentes do
        workspace.
        """
        if not isinstance(raw, Mapping):
            raise ToolError("invalid_input", "scenario must be a YAML mapping")
        raw = dict(raw)
        raw.pop("lineage", None)
        ext = raw.get("extends")
        if ext is not None:
            parents = [ext] if isinstance(ext, str) else list(ext)
            raw["extends"] = [str(self._scenario_path(str(p))) for p in parents]
        if raw.get("plugins"):
            raw["plugins"] = [str(self._component_module(str(p), check=True)) for p in raw["plugins"]]
        return raw

    def _component_module(self, name: str, check: bool = True) -> Path:
        check_name(name, "component name")
        p = self.ws.components / name / f"{name}.py"
        if not p.is_file():
            raise ToolError("not_found", f"no workspace component {name!r} (use scaffold_component first)")
        if check:
            problems = check_source(p.read_text(encoding="utf-8"), self.limits.max_component_lines)
            if problems:
                raise ToolError("forbidden", f"component {name!r} rejected by the static check", {"problems": problems})
        return p

    def _parse_yaml(self, text: str) -> dict[str, Any]:
        if len(text) > self.limits.max_yaml_chars:
            raise ToolError("invalid_input", f"YAML too long ({len(text)} > {self.limits.max_yaml_chars} chars)")
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ToolError("invalid_input", f"YAML syntax error: {exc}") from None
        return self._sanitize_raw(data or {})

    def _scenario_ref(self, scenario: str | None, yaml_text: str | None) -> Any:
        if yaml_text:
            return self._parse_yaml(yaml_text)
        if not scenario:
            raise ToolError("invalid_input", "give `scenario` (catalog/workspace name) or `yaml`")
        p = self._scenario_path(scenario)
        if p.parent == self.ws.scenarios:  # workspace files are untrusted: sanitize like inline YAML
            # PT: arquivos do workspace não são confiáveis: sanitizar como YAML inline
            return self._parse_yaml(p.read_text(encoding="utf-8"))
        return p

    def _check_budget(self, cfgs: Mapping[str, ScenarioConfig], n_seeds: int, slots: int | None) -> dict[str, Any]:
        """Raise ``budget_exceeded`` if the study is too large; returns the estimate.

        PT-BR: Levanta ``budget_exceeded`` se o estudo for grande demais; devolve a estimativa.
        """
        lim = self.limits
        if n_seeds > lim.max_seeds:
            raise ToolError("budget_exceeded", f"{n_seeds} seeds > max_seeds={lim.max_seeds}")
        n_runs = len(cfgs) * n_seeds
        if n_runs > lim.max_runs_per_call:
            raise ToolError(
                "budget_exceeded",
                f"{n_runs} runs > max_runs_per_call={lim.max_runs_per_call}; reduce the grid or the seeds",
                {"n_runs": n_runs},
            )
        cost = 0.0
        sizes = {}
        from vektorran.core.rng import RngStreams

        for label, cfg in cfgs.items():
            n = int(slots or cfg.simulation.n_slots)
            if n > lim.max_slots_per_run:
                raise ToolError("budget_exceeded", f"{n} slots > max_slots_per_run={lim.max_slots_per_run}")
            layout = registry.create("deployment", cfg.deployment.name, cfg.deployment.params).place(  # type: ignore[attr-defined]
                RngStreams(cfg.simulation.seed)["deployment"]
            )
            c, u = int(layout.n_cells), int(layout.n_ues)
            if u > lim.max_ues or c > lim.max_cells:
                raise ToolError(
                    "budget_exceeded",
                    f"{label}: {c} cells / {u} UEs exceed max_cells={lim.max_cells} / max_ues={lim.max_ues}",
                )
            sizes[label] = {"cells": c, "ues": u, "rbs": int(cfg.carrier.n_rb or 0), "slots": n}
            cost += c * u * int(cfg.carrier.n_rb or 1) * n * n_seeds
        if cost > lim.max_unit_cost:
            raise ToolError("budget_exceeded", f"estimated cost {cost:.3g} > max_unit_cost={lim.max_unit_cost:.3g}")
        if self.jobs.cpu_used_s > lim.max_total_cpu_s_per_session:
            raise ToolError(
                "budget_exceeded", f"session compute budget used up ({self.jobs.cpu_used_s:.0f} s of simulation)"
            )
        if self.jobs.active() >= lim.max_concurrent_jobs:
            raise ToolError("busy", f"{self.jobs.active()} jobs still running; wait or cancel one")
        return {"n_runs": n_runs, "unit_cost": cost, "sizes": sizes}

    def _submit(
        self,
        tool_name: str,
        scenario_ref: Any,
        variants: list[Variant],
        seeds: int | list[int] | None,
        slots: int | None,
        base_overrides: Mapping[str, Any] | None,
        record: bool,
        wait: bool,
        baseline: str | None,
        inputs: dict[str, Any],
        metrics: list[str] | None,
    ) -> dict[str, Any]:
        if isinstance(seeds, list) and len(seeds) > self.limits.max_seeds:
            raise ToolError("budget_exceeded", f"{len(seeds)} seeds > max_seeds={self.limits.max_seeds}")
        if isinstance(seeds, int) and seeds > self.limits.max_seeds:
            raise ToolError("budget_exceeded", f"{seeds} seeds > max_seeds={self.limits.max_seeds}")
        run_id = self.jobs.new_id(tool_name)
        folder = self.ws.runs / run_id
        plugins = list(scenario_ref.get("plugins", [])) if isinstance(scenario_ref, Mapping) else []
        study_jobs, seed_l, cfgs = make_jobs(
            scenario_ref,
            variants,
            seeds,
            slots,
            base_overrides,
            plugins,
            [self.ws.scenarios],
            False,
            folder if record else None,
            ("netcdf",),
            "mcp",
        )
        est = self._check_budget(cfgs, len(seed_l), slots)
        name = next(iter(cfgs.values())).name
        job = Job(run_id, tool_name, name, variants, seed_l, baseline, folder, _clean(inputs))
        self.jobs.submit(job, study_jobs)
        if wait:
            self.jobs.wait(run_id, self.limits.max_wait_s)
        out = self._status(job)
        out["estimate"] = est
        if job.status in ("done", "failed"):
            out["results"] = self._results(job.result(), metrics, "mean")
        return out

    def _status(self, job: Job) -> dict[str, Any]:
        return {
            "run_id": job.run_id,
            "status": job.status,
            "done": job.n_done,
            "total": job.n_total,
            "scenario": job.scenario,
            "variants": [v.label for v in job.variants],
            "seeds": job.seeds,
            "folder": str(job.folder),
            "message": f"{job.tool} {job.run_id}: {job.status} ({job.n_done}/{job.n_total} runs)",
        }

    def _results(self, res: StudyResult, metrics: list[str] | None, aggregate: str) -> dict[str, Any]:
        keys = list(metrics or res.metrics)
        unknown = [m for m in keys if m not in res.metrics and m != "wall_s"]
        if unknown:
            raise ToolError(
                "invalid_input",
                f"unknown metric(s) {unknown}.{did_you_mean(unknown[0], res.metrics)}",
                {"metrics": res.metrics},
            )
        out: dict[str, Any] = {
            "scenario": res.scenario,
            "n_seeds": len(res.seeds),
            "seeds": res.seeds,
            "baseline": res.baseline,
            "warnings": res.warnings(),
            "note": "mean and 95% Student-t CI over seeds; every variant uses the same seeds (common random numbers);"
            " diff = paired difference to the baseline variant.",
        }
        if aggregate == "per_seed":
            out["per_seed"] = {
                m: {v.label: list(row) for v, row in zip(res.variants, res.values(m), strict=True)} for m in keys
            }
        else:
            out["stats"] = res.stats(keys)
            rank = {}
            for m in keys:
                means = {v: d[m]["mean"] for v, d in out["stats"].items()}
                rank[m] = sorted((v for v in means if math.isfinite(means[v])), key=lambda v: -means[v])
            out["ranking_desc"] = rank
        if res.errors:
            out["errors"] = [{"label": e.get("label"), "seed": e.get("seed"), "error": e["error"]} for e in res.errors]
        return _clean(out)

    # ================================================================ catalog / catálogo
    @tool
    def list_catalog(self, kind: str | None = None, status: str | None = None, query: str | None = None) -> dict:
        """Registered components ``{name, kind, summary, status, version}``.

        PT-BR: Componentes registrados ``{name, kind, summary, status, version}``.
        """
        if kind:
            check_kind(kind)
        if status and status not in STATUSES:
            raise ToolError("invalid_input", f"unknown status {status!r}.{did_you_mean(status, STATUSES)}")
        out = []
        for c in registry.catalog(kind or None):
            if status and c.status != status:
                continue
            if query and query.lower() not in (c.name + " " + c.summary).lower():
                continue
            item = {"name": c.name, "kind": c.kind, "summary": c.summary, "status": c.status, "version": c.version}
            if not c.class_path.startswith("vektorran."):
                item["untrusted"] = True
            if c.requires_extra:
                item["requires_extra"] = c.requires_extra
                item["available"] = c.available
            if c.aliases:
                item["aliases"] = list(c.aliases)
            out.append(item)
        return {"components": out, "count": len(out), "kinds": list(KINDS), "message": f"{len(out)} component(s)"}

    @tool
    def show_component(self, name: str, kind: str | None = None) -> dict:
        """Full card + JSON Schema of the parameters.

        PT-BR: Ficha completa + JSON Schema dos parâmetros.
        """
        hits = find_component(name, kind)
        if not hits:
            allnames = sorted({c.name for c in registry.catalog(kind or None)})
            raise StudyError(f"no component named {name!r}.{did_you_mean(name, allnames)}", "not_found")
        if len(hits) > 1:
            raise ToolError("ambiguous", f"{name!r} exists in several kinds; give `kind`", {"matches": hits})
        k, n = hits[0]
        card = registry.get_card(k, n)
        d = card.to_dict()
        d["params_schema"] = card.params.model_json_schema()
        d["untrusted"] = not card.class_path.startswith("vektorran.")
        d["message"] = f"{card.ref} v{card.version} [{card.status}]: {card.summary}"
        return _clean(json.loads(json.dumps(d, default=str)))

    # ================================================================ scenarios / cenários
    @tool
    def list_scenarios(self) -> dict:
        """Catalog + workspace scenarios with their `extends` parent and description.

        PT-BR: Cenários do catálogo + workspace com o seu pai de `extends` e descrição.
        """
        out = []
        files = [(n, catalog_dir() / f"{n}.yaml", "catalog") for n in list_scenarios()]
        files += [(p.stem, p, "workspace") for p in sorted(self.ws.scenarios.glob("*.yaml"))]
        for n, p, src in files:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            item = {
                "name": n,
                "source": src,
                "extends": data.get("extends"),
                "description": data.get("description", ""),
            }
            if src == "workspace":
                item["untrusted"] = True
            out.append(item)
        return {"scenarios": out, "count": len(out), "message": f"{len(out)} scenario(s)"}

    @tool
    def show_scenario(self, name: str, resolved: bool = False) -> dict:
        """YAML of a scenario (and the resolved config with the `extends` chain).

        PT-BR: YAML de um cenário (e a config resolvida com a cadeia `extends`).
        """
        p = self._scenario_path(name)
        out: dict[str, Any] = {"name": name, "yaml": p.read_text(encoding="utf-8")}
        if resolved:
            cfg = load_scenario(p, None, [self.ws.scenarios])
            out["lineage"] = cfg.lineage
            out["resolved_config"] = cfg.resolved()
        return out

    @tool
    def scenario_schema(self, description: str | None = None) -> dict:
        """JSON Schema of a scenario + a suggested base for a free-text description (no LLM).

        PT-BR: JSON Schema de um cenário + uma base sugerida para uma descrição em texto livre (sem LLM).
        """
        out: dict[str, Any] = {"schema": ScenarioConfig.model_json_schema()}
        out["component_fields"] = {
            "deployment": "deployment",
            "mobility": "mobility",
            "channel.los/pathloss/shadowing/fading": "los/pathloss/shadowing/fading",
            "antenna": "antenna",
            "phy.csi/link_abstraction/link_adaptation/harq": "csi/link_abstraction/link_adaptation/harq",
            "mac.scheduler": "scheduler",
            "traffic": "traffic",
            "rrm.association/handover": "association/handover",
            "metrics": "list of metric",
        }
        out["howto"] = (
            "Write a YAML with `extends: <base>` and only the keys that change; component sections are "
            "`{name: <catalog name>, params: {...}}` (see show_component for params). Then call "
            "validate_scenario and create_scenario."
        )
        if description:
            text = description.lower()
            scores = {b: sum(k in text for k in kws) for b, kws in _KEYWORDS.items()}
            best = max(scores, key=lambda b: scores[b])
            out["suggested_base"] = best if scores[best] > 0 else "minimal"
            out["base_yaml"] = (catalog_dir() / f"{out['suggested_base']}.yaml").read_text(encoding="utf-8")
        return out

    def _validate(self, raw: dict[str, Any], dry_run: bool) -> dict[str, Any]:
        warnings: list[str] = []
        try:
            cfg = load_scenario(raw, None, [self.ws.scenarios])
        except FileNotFoundError as exc:
            return {"valid": False, "errors": [{"path": "extends", "message": str(exc)}], "warnings": []}
        except ValueError as exc:
            return {"valid": False, "errors": _validation_errors(exc), "warnings": []}
        # semantic checks (llm_mcp.md §2 step 2b)
        # PT: verificações semânticas (llm_mcp.md §2 passo 2b)
        car, sim = cfg.carrier, cfg.simulation
        table = _NRB_FR2 if car.fc_ghz > 7.125 else _NRB_FR1
        scs = int(sim.scs_khz or 15)
        if scs not in table:
            warnings.append(f"SCS {scs} kHz is not defined for {'FR2' if car.fc_ghz > 7.125 else 'FR1'}")
        elif float(car.bandwidth_mhz) not in table[scs] and raw.get("carrier", {}).get("n_rb") is None:
            warnings.append(
                f"carrier.bandwidth_mhz={car.bandwidth_mhz} is not in TS 38.101 Table 5.3.2-1 for {scs} kHz "
                f"(valid: {sorted(table[scs])}); N_RB={car.n_rb} was estimated"
            )
        try:
            est = self._check_budget({cfg.name: cfg}, 1, None)
        except ToolError as exc:
            return {
                "valid": False,
                "errors": [{"path": "", "message": exc.message, "code": exc.code}],
                "warnings": warnings,
            }
        out: dict[str, Any] = {
            "valid": True,
            "errors": [],
            "warnings": warnings,
            "lineage": cfg.lineage,
            "resolved_config": cfg.resolved(),
            "size": est["sizes"][cfg.name],
        }
        if dry_run:
            from vektorran.core.engine import Simulator

            try:
                for p in cfg.plugins:
                    registry.import_path(p)
                Simulator(cfg.with_overrides({"results.record": False})).run(10)
                out["dry_run"] = "ok (10 slots)"
            except Exception as exc:
                out["valid"] = False
                out["errors"].append({"path": "", "message": f"dry run failed: {type(exc).__name__}: {exc}"})
        return out

    @tool
    def validate_scenario(self, yaml_text: str, dry_run: bool = False) -> dict:
        """Validate a scenario YAML: schema + semantic checks + budget (+ optional 10-slot dry run).

        PT-BR: Valida um YAML de cenário: schema + verificações semânticas + orçamento (+ dry run opcional de 10 slots).
        """
        out = self._validate(self._parse_yaml(yaml_text), dry_run)
        out["message"] = "valid" if out["valid"] else f"{len(out['errors'])} error(s)"
        return _clean(out)

    @tool
    def create_scenario(
        self,
        name: str,
        yaml_text: str | None = None,
        config: dict[str, Any] | None = None,
        overwrite: bool = False,
        dry_run: bool = True,
    ) -> dict:
        """Validate and save a scenario to the workspace (`scenarios/<name>.yaml`).

        PT-BR: Valida e salva um cenário no workspace (`scenarios/<name>.yaml`).
        """
        check_name(name, "scenario name")
        if name in list_scenarios():
            raise ToolError("conflict", f"{name!r} is a catalog scenario; choose another name")
        if (yaml_text is None) == (config is None):
            raise ToolError("invalid_input", "give exactly one of `yaml_text` or `config`")
        original = yaml.safe_load(yaml_text) if yaml_text is not None else dict(config or {})
        if not isinstance(original, dict):
            raise ToolError("invalid_input", "scenario must be a mapping")
        original["name"] = name
        text = yaml.safe_dump(original, sort_keys=False, allow_unicode=True)
        res = self._validate(self._parse_yaml(text), dry_run)
        if not res["valid"]:
            res["message"] = "not saved: invalid scenario"
            return _clean(res)
        path = self.ws.inside(self.ws.scenarios / f"{name}.yaml")
        if path.exists() and not overwrite:
            raise ToolError("conflict", f"workspace scenario {name!r} exists (pass overwrite=true)")
        path.write_text("# created via MCP (origin: mcp)\n" + text, encoding="utf-8")
        res.update(saved=True, name=name, path=str(path), yaml=text, message=f"saved scenario {name!r}")
        res.pop("resolved_config", None)
        return _clean(res)

    # ================================================================ runs / execuções
    @tool
    def run_scenario(
        self,
        scenario: str | None = None,
        yaml_text: str | None = None,
        overrides: dict[str, Any] | None = None,
        seeds: int | list[int] = 1,
        slots: int | None = None,
        record: bool = False,
        wait: bool = False,
        metrics: list[str] | None = None,
    ) -> dict:
        """Start a (multi-seed) run as a job; `wait=true` blocks until done (bounded).

        PT-BR: Inicia uma execução (com várias sementes) como job; `wait=true` bloqueia até terminar (com limite).
        """
        ref = self._scenario_ref(scenario, yaml_text)
        inputs = {"scenario": scenario, "yaml": yaml_text, "overrides": overrides, "seeds": seeds, "slots": slots}
        return self._submit(
            "run", ref, [Variant("run", {})], seeds, slots, overrides, record, wait, None, inputs, metrics
        )

    @tool
    def job_status(self, run_id: str) -> dict:
        job = self.jobs.jobs.get(run_id)
        if job is None:
            return self._stored(run_id, status_only=True)
        return self._status(job)

    @tool
    def cancel_job(self, run_id: str) -> dict:
        if run_id not in self.jobs.jobs:
            raise ToolError("not_found", f"no active job {run_id!r}")
        job = self.jobs.cancel(run_id)
        out = self._status(job)
        out["message"] = f"{run_id}: cancelled (runs already executing finish but are not awaited)"
        return out

    def _stored(self, run_id: str, status_only: bool = False) -> dict:
        check_name(run_id, "run_id")
        p = self.ws.inside(self.ws.runs / run_id / "summary.json")
        if not p.is_file():
            known = [d.name for d in self.ws.runs.iterdir() if d.is_dir()] + list(self.jobs.jobs)
            raise StudyError(f"unknown run_id {run_id!r}.{did_you_mean(run_id, known)}", "not_found")
        data = json.loads(p.read_text(encoding="utf-8"))
        if status_only:
            return {"run_id": run_id, "status": data.get("status", "done"), "stored": True}
        return data

    @tool
    def get_results(self, run_id: str, metrics: list[str] | None = None, aggregate: str = "mean") -> dict:
        """Summary metrics of a job: `aggregate` = mean (mean ± 95% CI) | per_seed.

        PT-BR: Métricas de resumo de um job: `aggregate` = mean (média ± IC de 95%) | per_seed.
        """
        if aggregate not in ("mean", "per_seed"):
            raise ToolError("invalid_input", "aggregate must be 'mean' or 'per_seed'")
        job = self.jobs.jobs.get(run_id)
        if job is None:
            data = self._stored(run_id)
            return {"run_id": run_id, "stored": True, "stats": data.get("stats"), "warnings": data.get("warnings")}
        if job.status not in ("done", "failed", "cancelled"):
            out = self._status(job)
            out["message"] = f"{run_id} is still {job.status}; poll job_status"
            return out
        out = self._results(job.result(), metrics, aggregate)
        out.update(run_id=run_id, status=job.status, folder=str(job.folder))
        return out

    @tool
    def compare(
        self,
        scenario: str | None = None,
        yaml_text: str | None = None,
        schedulers: list[str] | None = None,
        variants: dict[str, dict[str, Any]] | None = None,
        seeds: int | list[int] = 3,
        slots: int | None = None,
        overrides: dict[str, Any] | None = None,
        metrics: list[str] | None = None,
        wait: bool = True,
    ) -> dict:
        """Compare schedulers or variants on the same seeds: mean, 95% CI, paired diff vs the first.

        PT-BR: Compara escalonadores ou variantes nas mesmas sementes: média, IC de 95%, diferença pareada contra a
        primeira.
        """
        ref = self._scenario_ref(scenario, yaml_text)
        vs = [Variant(s, {"mac.scheduler": s}) for s in schedulers or []]
        vs += [Variant(k, dict(v)) for k, v in (variants or {}).items()]
        if len(vs) < 1:
            raise ToolError("invalid_input", "give `schedulers` and/or `variants`")
        inputs = {"scenario": scenario, "schedulers": schedulers, "variants": variants, "seeds": seeds, "slots": slots}
        return self._submit("compare", ref, vs, seeds, slots, overrides, False, wait, vs[0].label, inputs, metrics)

    @tool
    def sweep(
        self,
        grid: dict[str, list[Any]],
        scenario: str | None = None,
        yaml_text: str | None = None,
        seeds: int | list[int] = 1,
        slots: int | None = None,
        overrides: dict[str, Any] | None = None,
        metrics: list[str] | None = None,
        wait: bool = True,
    ) -> dict:
        """Cartesian grid over dotted parameter paths (e.g. {"mac.scheduler": ["pf","rr"]}).

        PT-BR: Grade cartesiana sobre caminhos pontuados de parâmetros (p.ex. {"mac.scheduler": ["pf","rr"]}).
        """
        ref = self._scenario_ref(scenario, yaml_text)
        vs = variants_from_grid(parse_grid(grid))
        n_seeds = seeds if isinstance(seeds, int) else len(seeds)
        if len(vs) * n_seeds > self.limits.max_runs_per_call:
            raise ToolError(
                "budget_exceeded",
                f"sweep needs {len(vs)} points x {n_seeds} seeds = {len(vs) * n_seeds} runs "
                f"> max_runs_per_call={self.limits.max_runs_per_call}; no job created",
                {"n_runs": len(vs) * n_seeds},
            )
        inputs = {"scenario": scenario, "grid": grid, "seeds": seeds, "slots": slots}
        return self._submit("sweep", ref, vs, seeds, slots, overrides, False, wait, None, inputs, metrics)

    # ================================================================ components / componentes
    @tool
    def scaffold_component(self, kind: str, base: str, name: str) -> dict:
        """Create `components/<name>/` (module + card, contract test, example) derived from `base`.

        PT-BR: Cria `components/<name>/` (módulo + ficha, teste de contrato, exemplo) derivado de `base`.
        """
        from vektorran.cli.scaffold import generate

        check_kind(kind)
        check_name(name, "component name")
        base = resolve_component(kind, base)
        files = generate(kind, base, name, self.ws.components)
        return {
            "files": {k: str(p) for k, p in files.items()},
            "module_source": files["module"].read_text(encoding="utf-8"),
            "rules": "Edit the module (imports only numpy/scipy/math/typing/dataclasses/pydantic/vektorran; no "
            "open/exec/eval/os/subprocess/socket; <= 400 lines), then call test_component. Status stays "
            "'experimental' until a human reviews it.",
            "message": f"scaffolded {kind}/{name} from {kind}/{base}",
        }

    @tool
    def write_component(self, name: str, source: str) -> dict:
        """Replace the module of a workspace component (static check first; not imported here).

        PT-BR: Substitui o módulo de um componente do workspace (verificação estática primeiro; não é importado aqui).
        """
        check_name(name, "component name")
        folder = self.ws.inside(self.ws.components / name)
        if not folder.is_dir():
            raise ToolError("not_found", f"no workspace component {name!r} (use scaffold_component first)")
        problems = check_source(source, self.limits.max_component_lines)
        if problems:
            raise ToolError("forbidden", "source rejected by the static check; nothing written", {"problems": problems})
        (folder / f"{name}.py").write_text(source, encoding="utf-8")
        return {"written": str(folder / f"{name}.py"), "message": "written; run test_component"}

    @tool
    def test_component(self, kind: str, name: str) -> dict:
        """Contract tests in a sandboxed subprocess (workspace component or registered one).

        PT-BR: Testes de contrato num subprocesso isolado (componente do workspace ou registrado).
        """
        check_kind(kind)
        module = None
        if _safe(name) and (self.ws.components / name / f"{name}.py").is_file():
            module = self._component_module(name, check=True)
            reg_name = name
            current = "experimental"
        else:
            reg_name = resolve_component(kind, name)
            card = registry.get_card(kind, reg_name)
            current = card.status
            miss = registry.missing_extra(card.requires_extra)
            if miss:
                return {"skipped": True, "message": f"needs the extra [{card.requires_extra}] ({', '.join(miss)})"}
        rep = run_contracts_sandboxed(kind, reg_name, module, self.limits.test_timeout_s)
        ok = bool(rep.get("ok"))
        rep["component"] = f"{kind}/{reg_name}"
        rep["status"] = current
        rep["suggested_status"] = "tested" if ok and current == "experimental" else current
        rep["message"] = (
            "all required contracts pass" if ok else "contract failures"
        ) + f"; status {current} -> {rep['suggested_status']} (never 'validated' automatically)"
        return _clean(rep)

    # ================================================================ misc / diversos
    @tool
    def get_limits(self) -> dict:
        lim = self.limits.to_dict()
        return {
            "limits": lim,
            "cpu_used_s": self.jobs.cpu_used_s,
            "workspace": str(self.ws.root),
            "metrics_note": f"summary metrics come from the scenario's `metrics` components; {NON_METRICS} excluded",
        }


def _safe(name: str) -> bool:
    try:
        check_name(name)
        return True
    except ValueError:
        return False


def docs_dir() -> Path | None:
    """The Markdown documentation: the repository ``docs/`` folder (source / editable install),
    else the copy shipped in the wheel as ``vektorran/_docs`` (see ``setup.py``).

    PT-BR: A documentação Markdown: a pasta ``docs/`` do repositório (fonte / instalação editável), senão a cópia
    distribuída no wheel como ``vektorran/_docs`` (ver ``setup.py``).
    """
    import vektorran

    pkg = Path(vektorran.__file__).resolve().parent
    for parent in pkg.parents[:3]:
        d = parent / "docs"
        if (d / "INTERFACES.md").is_file():
            return d
    d = pkg / "_docs"
    if (d / "INTERFACES.md").is_file():
        return d
    return None


def list_docs() -> dict[str, Path]:
    d = docs_dir()
    if d is None:
        return {}
    out = {p.stem.lower(): p for p in d.glob("*.md")}
    for sub in ("specs", "tutorials", "howto"):
        out.update({f"{sub}/{p.stem}": p for p in (d / sub).glob("*.md")})
    return out
