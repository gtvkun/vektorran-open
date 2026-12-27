"""O-RAN-style RIC in the GUI (``docs/specs/oran.md`` §12): the ``oran:`` overrides of a run, the E2 nodes of a
scenario and the RIC log of a finished run, as plain data.

PT-BR: RIC no estilo O-RAN na GUI (``docs/specs/oran.md`` §12): as substituições ``oran:`` de uma execução, os nós
E2 de um cenário e o log do RIC de uma execução concluída, em dados simples.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vektorran.core import registry
from vektorran.gui.backend.widgets import validate_params

# Values of ``oran.node_scope`` / ``oran.conflict`` (identifiers; the app translates their labels).
# PT: Valores de ``oran.node_scope`` / ``oran.conflict`` (identificadores; a aplicação traduz os rótulos).
from vektorran.oran.model import NODE_SCOPES
from vektorran.oran.ric import CONFLICT_POLICIES

__all__ = [
    "CONFLICT_POLICIES",
    "NODE_SCOPES",
    "RIC_COLUMNS",
    "RIC_MAX_ROWS",
    "control_text",
    "e2_nodes",
    "oran_overrides",
    "ric_log",
    "ric_rows",
    "xapp_names",
]

#: Columns of :func:`ric_rows`. / PT: Colunas de :func:`ric_rows`.
RIC_COLUMNS: tuple[str, ...] = ("event", "report_slot", "apply_slot", "xapp", "control", "detail")
#: Rows kept per list by :func:`ric_log`. / PT: Linhas mantidas por lista em :func:`ric_log`.
RIC_MAX_ROWS = 500


def xapp_names() -> list[str]:
    """Names of the registered xApps (kind ``xapp``), sorted.

    PT-BR: Nomes dos xApps registrados (kind ``xapp``), em ordem alfabética.
    """
    return sorted(c.name for c in registry.catalog("xapp"))


def oran_overrides(
    xapps: Sequence[Mapping[str, Any]],
    node_scope: str = "ran",
    conflict: str = "last_wins",
    control_delay_slots: int = 0,
    on_invalid: str = "drop",
) -> dict[str, Any]:
    """Overrides ``{"oran": {...}}`` that enable the RIC of a run with ``xapps`` (``[{name, params}]``, replacing
    the scenario's list). ``ValueError`` lists every problem (unknown xApp, invalid parameter, bad option), so the
    app can show them before the run starts.

    PT-BR: Substituições ``{"oran": {...}}`` que habilitam o RIC de uma execução com ``xapps`` (``[{name, params}]``,
    substituindo a lista do cenário). ``ValueError`` lista todos os problemas (xApp desconhecido, parâmetro
    inválido, opção errada), para que a aplicação possa exibi-los antes de a execução começar.
    """
    errs: list[str] = []
    if node_scope not in NODE_SCOPES:
        errs.append(f"node_scope: {node_scope!r} not in {list(NODE_SCOPES)}")
    if conflict not in CONFLICT_POLICIES:
        errs.append(f"conflict: {conflict!r} not in {list(CONFLICT_POLICIES)}")
    if on_invalid not in ("raise", "drop"):
        errs.append(f"on_invalid: {on_invalid!r} not in ['raise', 'drop']")
    if control_delay_slots is None or int(control_delay_slots) < 0:
        errs.append("control_delay_slots: must be >= 0")
    names = set(xapp_names())
    specs = []
    for i, x in enumerate(xapps):
        name, params = str(x.get("name", "")), dict(x.get("params") or {})
        if name not in names:
            errs.append(f"xapps[{i}]: unknown xApp {name!r}")
            continue
        errs += [f"xapps[{i}] {name}: {e}" for e in validate_params("xapp", name, params)]
        specs.append({"name": name, "params": params})
    if errs:
        raise ValueError("; ".join(errs))
    return {
        "oran": {
            "enabled": True,
            "xapps": specs,
            "node_scope": node_scope,
            "conflict": conflict,
            "control_delay_slots": int(control_delay_slots),
            "on_invalid": on_invalid,
        }
    }


def e2_nodes(scenario: str | Path | Mapping[str, Any], node_scope: str = "per_gnb") -> dict[str, Any]:
    """E2 nodes of ``scenario`` (a name, a path or a mapping) for ``node_scope``
    (:func:`vektorran.oran.service.describe_nodes`).

    PT-BR: Nós E2 de ``scenario`` (um nome, um caminho ou um mapeamento) para ``node_scope``
    (:func:`vektorran.oran.service.describe_nodes`).
    """
    from vektorran.core.config import load_scenario
    from vektorran.oran.service import describe_nodes

    return describe_nodes(load_scenario(scenario), node_scope)


def ric_log(sim: Any, max_rows: int | None = RIC_MAX_ROWS) -> dict[str, Any] | None:
    """The RIC log of ``sim`` (:meth:`~vektorran.oran.ric.NearRtRic.log`, plus ``nodes``), or ``None`` without a
    RIC.

    PT-BR: O log do RIC de ``sim`` (:meth:`~vektorran.oran.ric.NearRtRic.log`, mais ``nodes``), ou ``None`` sem RIC.
    """
    ric = getattr(sim, "ric", None)
    if ric is None or ric.node is None:
        return None
    out = ric.log(max_rows)
    out["nodes"] = ric.nodes()
    return out


def control_text(c: Mapping[str, Any]) -> str:
    """Short text of a control in plain-data form, e.g. ``slice_quota cell=3 shares=[0.3, 0.7]``.

    PT-BR: Texto curto de um controle em dados simples, p.ex. ``slice_quota cell=3 shares=[0.3, 0.7]``.
    """

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        if isinstance(v, list):
            if len(v) > 6:
                return "[" + ", ".join(fmt(x) for x in v[:6]) + f", … ({len(v)})]"
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        if isinstance(v, dict):
            items = list(v.items())
            body = ", ".join(f"{k}: {fmt(x)}" for k, x in items[:6])
            return "{" + body + (f", … ({len(items)})" if len(items) > 6 else "") + "}"
        return str(v)

    kind = str(c.get("kind", "?"))
    rest = " ".join(f"{k}={fmt(v)}" for k, v in c.items() if k != "kind" and v is not None)
    return f"{kind} {rest}".strip()


def ric_rows(log: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """One row per logged control (columns :data:`RIC_COLUMNS`): ``event`` is ``applied``, ``rejected`` or
    ``conflict``; ``detail`` is the rejection reason, or the holders, targets and resolution of a conflict. Rows
    are sorted by report slot (stable: applied, rejected, conflict).

    PT-BR: Uma linha por controle registrado (colunas :data:`RIC_COLUMNS`): ``event`` vale ``applied``,
    ``rejected`` ou ``conflict``; ``detail`` é o motivo da rejeição, ou os detentores, os alvos e a resolução de um
    conflito. As linhas são ordenadas pelo slot do relatório (de forma estável: aplicados, rejeitados, conflitos).
    """
    if not log:
        return []
    rows = []
    for ev in ("applied", "rejected", "conflicts"):
        for r in log.get(ev, []):
            if ev == "conflicts":
                tg = ", ".join(r["targets"]) + (" …" if r["n_targets"] > len(r["targets"]) else "")
                detail = f"{r['resolution']} ({r['policy']}) vs {', '.join(r['holders'])}: {tg}"
            else:
                detail = r.get("reason", "")
            rows.append(
                {
                    "event": "conflict" if ev == "conflicts" else ev,
                    "report_slot": r["report_slot"],
                    "apply_slot": r["apply_slot"],
                    "xapp": r["xapp"],
                    "control": control_text(r["control"]),
                    "detail": detail,
                }
            )
    rows.sort(key=lambda r: r["report_slot"])
    return rows
