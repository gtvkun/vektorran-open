"""Plain-data helpers of the O-RAN-style interface shared by the MCP tools and the GUI backend
(``docs/specs/oran.md`` §12).

* :func:`xapp_catalog` — the registered xApps with their parameter tables;
* :func:`oran_section` — the ``oran:`` section of a scenario with some fields replaced (xApps, node scope,
  conflict policy, control delay, policy for invalid controls);
* :func:`describe_nodes` — the E2 nodes of a scenario for a node scope (builds the simulator, runs no slot);
* :func:`run_with_ric` — runs a scenario that has an ``oran:`` section and returns the summary metrics, the E2 nodes
  and the RIC log (:meth:`~vektorran.oran.ric.NearRtRic.log`).

Every function takes and returns JSON-like data (dicts, lists, numbers, strings) and runs only registered
components: callers decide where it runs (the MCP server runs workspace plugins in its sandbox).

PT-BR: Funções auxiliares em dados simples da interface no estilo O-RAN, compartilhadas pelas ferramentas MCP e
pelo backend da GUI (``docs/specs/oran.md`` §12).

* :func:`xapp_catalog` — os xApps registrados com as suas tabelas de parâmetros;
* :func:`oran_section` — a seção ``oran:`` de um cenário com alguns campos substituídos (xApps, escopo de nós,
  política de conflito, atraso de controle, política para controles inválidos);
* :func:`describe_nodes` — os nós E2 de um cenário para um escopo de nós (constrói o simulador, sem executar
  nenhum slot);
* :func:`run_with_ric` — executa um cenário que tem uma seção ``oran:`` e devolve as métricas de resumo, os nós E2
  e o log do RIC (:meth:`~vektorran.oran.ric.NearRtRic.log`).

Toda função recebe e devolve dados tipo JSON (dicts, listas, números, strings) e executa apenas componentes
registrados: quem chama decide onde ela é executada (o servidor MCP executa os plugins do workspace no seu
sandbox).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from vektorran.oran.model import NODE_SCOPES
from vektorran.oran.ric import CONFLICT_POLICIES

__all__ = ["MAX_XAPPS", "describe_nodes", "oran_section", "run_oran_job", "run_with_ric", "xapp_catalog"]

#: Most xApps accepted by :func:`oran_section`. / PT: Número máximo de xApps aceito por :func:`oran_section`.
MAX_XAPPS = 16


def xapp_catalog() -> list[dict[str, Any]]:
    """Registered xApps: ``name``, ``summary``, ``status``, ``version`` and ``params`` (one row per parameter:
    ``name``, ``type``, ``default``, ``unit``, ``range``, ``description``).

    PT-BR: xApps registrados: ``name``, ``summary``, ``status``, ``version`` e ``params`` (uma linha por parâmetro:
    ``name``, ``type``, ``default``, ``unit``, ``range``, ``description``).
    """
    from vektorran.core import registry

    out = []
    for c in registry.catalog("xapp"):
        d = c.to_dict()
        out.append(
            {
                "name": c.name,
                "summary": c.summary,
                "status": c.status,
                "version": c.version,
                "params": [_finite(p) for p in d.get("params", [])],
                "untrusted": not c.class_path.startswith("vektorran."),
            }
        )
    return out


def _finite(x: Any) -> Any:
    """JSON-safe copy: non-finite floats -> ``None``, other non-JSON values (e.g. a "required" marker) -> ``str``.

    PT-BR: Cópia segura para JSON: floats não finitos -> ``None``, outros valores fora do JSON (p.ex. um marcador
    de "obrigatório") -> ``str``.
    """
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return str(x)


def _xapp_specs(xapps: Sequence[Any]) -> list[dict[str, Any]]:
    """``[name | {name, params}]`` -> ``[{name, params}]`` (``ValueError`` for anything else).

    PT-BR: ``[nome | {name, params}]`` -> ``[{name, params}]`` (``ValueError`` para qualquer outra coisa).
    """
    if isinstance(xapps, (str, bytes)) or not isinstance(xapps, Sequence):
        raise ValueError("xapps must be a list of xApp names or {name, params} mappings")
    if len(xapps) > MAX_XAPPS:
        raise ValueError(f"at most {MAX_XAPPS} xApps, got {len(xapps)}")
    out = []
    for x in xapps:
        if isinstance(x, str):
            out.append({"name": x, "params": {}})
        elif isinstance(x, Mapping) and isinstance(x.get("name"), str):
            extra = set(x) - {"name", "params"}
            params = x.get("params") or {}
            if extra or not isinstance(params, Mapping):
                raise ValueError(f"xApp spec {dict(x)!r}: give only `name` and a `params` mapping")
            out.append({"name": x["name"], "params": dict(params)})
        else:
            raise ValueError(f"xApp spec must be a name or a {{name, params}} mapping, got {x!r}")
    return out


def oran_section(
    cfg: Any,
    xapps: Sequence[Any] | None = None,
    node_scope: str | None = None,
    conflict: str | None = None,
    control_delay_slots: int | None = None,
    on_invalid: str | None = None,
) -> dict[str, Any]:
    """The ``oran:`` section of ``cfg`` (a :class:`~vektorran.core.config.ScenarioConfig`; empty if it has none)
    with the given fields replaced and ``enabled: true``. ``xapps`` replaces the whole list. The result is plain
    data for ``cfg.with_overrides({"oran": ...})``, which validates it.

    PT-BR: A seção ``oran:`` de ``cfg`` (um :class:`~vektorran.core.config.ScenarioConfig`; vazia se ele não tem
    uma) com os campos dados substituídos e ``enabled: true``. ``xapps`` substitui a lista inteira. O resultado são
    dados simples para ``cfg.with_overrides({"oran": ...})``, que os valida.
    """
    sec: dict[str, Any] = {} if cfg.oran is None else cfg.oran.model_dump(mode="json")
    sec["enabled"] = True
    if xapps is not None:
        sec["xapps"] = _xapp_specs(xapps)
    if node_scope is not None:
        if node_scope not in NODE_SCOPES:
            raise ValueError(f"node_scope must be one of {list(NODE_SCOPES)}, got {node_scope!r}")
        sec["node_scope"] = node_scope
    if conflict is not None:
        if conflict not in CONFLICT_POLICIES:
            raise ValueError(f"conflict must be one of {list(CONFLICT_POLICIES)}, got {conflict!r}")
        sec["conflict"] = conflict
    if control_delay_slots is not None:
        sec["control_delay_slots"] = int(control_delay_slots)
    if on_invalid is not None:
        sec["on_invalid"] = on_invalid
    return sec


def describe_nodes(cfg: Any, node_scope: str = "per_gnb") -> dict[str, Any]:
    """E2 nodes of the scenario ``cfg`` with ``node_scope`` (the xApps of its ``oran:`` section are not started):
    sizes of the RAN, the controls it accepts and one row per node (``id``, ``cells``, ``n_cells``,
    ``controls``).

    PT-BR: Nós E2 do cenário ``cfg`` com ``node_scope`` (os xApps da sua seção ``oran:`` não são iniciados):
    dimensões da RAN, os controles que ela aceita e uma linha por nó (``id``, ``cells``, ``n_cells``,
    ``controls``).
    """
    from vektorran.core.engine import Simulator
    from vektorran.oran.ric import NearRtRic

    if node_scope not in NODE_SCOPES:
        raise ValueError(f"node_scope must be one of {list(NODE_SCOPES)}, got {node_scope!r}")
    ov: dict[str, Any] = {"results.record": False}
    if cfg.oran is not None:
        ov["oran.enabled"] = False
    sim = Simulator(cfg.with_overrides(ov))
    ric = NearRtRic.attach(sim, [], node_scope=node_scope)
    info = ric.node.info  # type: ignore[union-attr]
    nodes = ric.nodes()
    for r in nodes:
        r.pop("xapps", None)
    return {
        "node_scope": node_scope,
        "n_nodes": len(nodes),
        "n_cells": info.n_cells,
        "n_ues": info.n_ues,
        "n_rb": info.n_rb,
        "slot_duration_s": info.slot_duration_s,
        "slices": list(info.slice_names),
        "controls": list(info.controls),
        "ran_wide_controls": [k for k in info.controls if k not in nodes[0]["controls"]] if len(nodes) > 1 else [],
        "nodes": nodes,
    }


def run_with_ric(cfg: Any, slots: int | None = None, seed: int | None = None, max_rows: int = 50) -> dict[str, Any]:
    """Run ``cfg`` (which must enable an ``oran:`` section) for ``slots`` slots (default ``simulation.n_slots``)
    and return ``summary`` (metrics), ``nodes`` (with the xApps of each), ``ric`` (counts and at most ``max_rows``
    rows of the applied, rejected and conflicting controls), ``n_slots``, ``seed`` and ``wall_s``.

    PT-BR: Executa ``cfg`` (que precisa habilitar uma seção ``oran:``) por ``slots`` slots (padrão
    ``simulation.n_slots``) e devolve ``summary`` (métricas), ``nodes`` (com os xApps de cada um), ``ric``
    (contagens e no máximo ``max_rows`` linhas dos controles aplicados, rejeitados e conflitantes), ``n_slots``,
    ``seed`` e ``wall_s``.
    """
    from vektorran.core.engine import Simulator

    if cfg.oran is None or not cfg.oran.enabled:
        raise ValueError("the scenario has no enabled oran: section (give xapps)")
    t0 = time.perf_counter()
    sim = Simulator(cfg.with_overrides({"results.record": False}), seed=seed)
    n = int(slots or cfg.simulation.n_slots)
    sim.run(n)
    ric = sim.ric
    return _finite(
        {
            "scenario": cfg.name,
            "seed": int(sim.seed),
            "n_slots": n,
            "summary": {k: float(v) for k, v in sim.summary().items()},
            "nodes": ric.nodes(),
            "ric": ric.log(max_rows),
            "wall_s": time.perf_counter() - t0,
        }
    )


def run_oran_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`run_with_ric` as a job of a process pool (top-level function, picklable): ``job`` holds the JSON
    ``config`` of the scenario (built-in components only), ``slots``, ``seed`` and ``max_rows``. Errors come back
    as ``{"error": ...}``; ``wall_s`` is always set.

    PT-BR: :func:`run_with_ric` como job de um pool de processos (função de nível superior, serializável): ``job``
    contém a ``config`` JSON do cenário (apenas componentes embutidos), ``slots``, ``seed`` e ``max_rows``. Erros
    voltam como ``{"error": ...}``; ``wall_s`` é sempre definido.
    """
    from vektorran.core.config import ScenarioConfig

    t0 = time.perf_counter()
    try:
        cfg = ScenarioConfig.model_validate(job["config"])
        out = run_with_ric(cfg, job.get("slots"), job.get("seed"), int(job.get("max_rows") or 50))
    except Exception as exc:
        out = {"error": f"{type(exc).__name__}: {exc}"}
    out["wall_s"] = time.perf_counter() - t0
    return out
