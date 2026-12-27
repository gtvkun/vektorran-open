"""In-process near-RT RIC (``docs/specs/oran.md`` §5).

:class:`NearRtRic` runs inside the simulator loop: the engine calls :meth:`NearRtRic.on_slot` at the end of every
slot (after the metrics and observers) and :meth:`NearRtRic.on_reset` at every ``Simulator.reset``. Timing, for a
report period of ``P`` slots and a control delay of ``d`` slots:

* a report covers the slots ``[s0 + kP, s0 + (k+1)P − 1]`` and is delivered at the end of slot
  ``t = s0 + (k+1)P − 1``, where ``s0`` is the slot at which the RIC was attached (0 when it is configured in
  the scenario; the current slot when :meth:`NearRtRic.attach` is called mid-run);
* the xApp's ``control()`` runs at once (decision time is zero in simulated time);
* a valid control is scheduled on the engine event queue (``Simulator.events``) for the start of slot
  ``t + 1 + d``: it acts on the scheduling decision of that slot. ``d = 0`` therefore means "next slot".

Controls are validated when they are submitted (:meth:`RcControl.check` against the current
:class:`~vektorran.oran.model.E2NodeInfo`); with ``on_invalid: raise`` an invalid control raises
:class:`~vektorran.oran.model.ControlError`, with ``drop`` it is logged in :attr:`NearRtRic.rejected`. A control
that passed validation but fails when it is applied (the node changed in between) is always dropped, logged in
:attr:`NearRtRic.rejected` and reported with a ``logging`` warning, whatever ``on_invalid`` says: raising there
would abort the slot half-way. Applied controls are logged in :attr:`NearRtRic.applied`. The RIC draws no random
numbers; each xApp gets its own stream ``sim.rng.get("oran", i)`` as ``xapp.rng``.

Node scope (``node_scope``): with ``"ran"`` (default) the RAN is one E2 node; with ``"per_gnb"`` every gNB is one.
The scope of an xApp is the union of the nodes of its subscriptions (``KpmSubscription.node``; ``None`` = every
node). Its reports are masked to that scope and its controls are validated against
``E2NodeInfo.select(scope)``: a control aimed at a cell or UE of another node, or a RAN-wide control from a
partial scope, is invalid (handled by ``on_invalid``).

Conflicts (``conflict``): every validated xApp control claims its targets (:meth:`RcControl.claims`, e.g. one
label per cell for a slice quota). A control whose targets were last claimed by another xApp is a conflict,
logged in :attr:`NearRtRic.conflicts` (:class:`ConflictRecord`) and resolved by the policy: ``last_wins``
(default, the former behaviour: applied, it takes the claim), ``reject`` (rejected, the earlier xApp keeps the
claim) or ``priority`` (applied only if the xApp's ``priority`` is higher than every holder's; ties are rejected).
A rejected conflict is also logged in :attr:`NearRtRic.rejected` with a reason that starts with ``conflict``; it
never raises. Controls submitted from outside the xApps (``submit(..., xapp=None)``) are neither scoped nor
conflict-checked.

PT-BR: RIC near-RT interno ao processo (``docs/specs/oran.md`` §5).

:class:`NearRtRic` executa dentro do laço do simulador: o motor chama :meth:`NearRtRic.on_slot` ao fim de cada slot
(depois das métricas e dos observadores) e :meth:`NearRtRic.on_reset` a cada ``Simulator.reset``. Temporização,
para um período de relatório de ``P`` slots e um atraso de controle de ``d`` slots:

* um relatório cobre os slots ``[s0 + kP, s0 + (k+1)P − 1]`` e é entregue ao fim do slot
  ``t = s0 + (k+1)P − 1``, em que ``s0`` é o slot em que o RIC foi acoplado (0 quando ele é configurado no
  cenário; o slot atual quando :meth:`NearRtRic.attach` é chamado no meio da execução);
* o ``control()`` do xApp é executado imediatamente (o tempo de decisão é zero em tempo simulado);
* um controle válido é agendado na fila de eventos do motor (``Simulator.events``) para o início do slot
  ``t + 1 + d``: ele atua na decisão de escalonamento desse slot. Portanto, ``d = 0`` significa "no slot seguinte".

Os controles são validados quando submetidos (:meth:`RcControl.check` contra o
:class:`~vektorran.oran.model.E2NodeInfo` atual); com ``on_invalid: raise`` um controle inválido levanta
:class:`~vektorran.oran.model.ControlError`, com ``drop`` ele é registrado em :attr:`NearRtRic.rejected`. Um
controle que passou na validação mas falha ao ser aplicado (o nó mudou nesse intervalo) é sempre descartado,
registrado em :attr:`NearRtRic.rejected` e informado com um aviso de ``logging``, independentemente de
``on_invalid``: levantar uma exceção nesse ponto interromperia o slot pela metade. Os controles aplicados são
registrados em :attr:`NearRtRic.applied`. O RIC não sorteia números aleatórios; cada xApp recebe o seu próprio
stream ``sim.rng.get("oran", i)`` como ``xapp.rng``.

Escopo de nós (``node_scope``): com ``"ran"`` (padrão) a RAN é um nó E2; com ``"per_gnb"`` cada gNB é um. O escopo
de um xApp é a união dos nós das suas assinaturas (``KpmSubscription.node``; ``None`` = todos os nós). Os seus
relatórios são mascarados para esse escopo e os seus controles são validados contra ``E2NodeInfo.select(escopo)``:
um controle dirigido a uma célula ou a um UE de outro nó, ou um controle de alcance global vindo de um escopo
parcial, é inválido (tratado conforme ``on_invalid``).

Conflitos (``conflict``): todo controle validado de um xApp reivindica os seus alvos (:meth:`RcControl.claims`,
p.ex. um rótulo por célula para uma cota de fatia). Um controle cujos alvos foram reivindicados por último por
outro xApp é um conflito, registrado em :attr:`NearRtRic.conflicts` (:class:`ConflictRecord`) e resolvido pela
política: ``last_wins`` (padrão, o comportamento anterior: é aplicado e assume a reivindicação), ``reject``
(rejeitado; o xApp anterior mantém a reivindicação) ou ``priority`` (aplicado apenas se a ``priority`` do xApp for
maior que a de todo detentor; empates são rejeitados). Um conflito rejeitado também é registrado em
:attr:`NearRtRic.rejected`, com um motivo que começa com ``conflict``; ele nunca levanta exceção. Controles
submetidos de fora dos xApps (``submit(..., xapp=None)``) não passam por escopo nem por verificação de conflito.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vektorran.oran.e2node import E2Node, node_table
from vektorran.oran.kpm import KpmCollector
from vektorran.oran.model import NODE_SCOPES, ControlError, RcControl, UeWeightControl, as_controls

_log = logging.getLogger(__name__)

__all__ = ["CONFLICT_POLICIES", "NEAR_RT_RANGE_S", "ConflictRecord", "ControlRecord", "NearRtRic"]

#: Near-RT control-loop range (s). / PT: Faixa do laço de controle near-RT (s).
NEAR_RT_RANGE_S: tuple[float, float] = (0.010, 1.0)

#: Values of ``oran.conflict``. / PT: Valores de ``oran.conflict``.
CONFLICT_POLICIES: tuple[str, ...] = ("last_wins", "reject", "priority")


@dataclass(frozen=True)
class ControlRecord:
    """One control in the RIC log: ``report_slot`` (last slot of the report it answers), ``apply_slot``, the
    xApp, the control and, for a rejected one, the reason.

    PT-BR: Um controle no log do RIC: ``report_slot`` (último slot do relatório a que responde), ``apply_slot``, o
    xApp, o controle e, para um controle rejeitado, o motivo.
    """

    report_slot: int
    apply_slot: int
    xapp: str
    control: RcControl
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form (JSON-like, for the MCP tools and the GUI).

        PT-BR: Forma em dados simples (tipo JSON, para as ferramentas MCP e a GUI).
        """
        return {
            "report_slot": self.report_slot,
            "apply_slot": self.apply_slot,
            "xapp": self.xapp,
            "control": _plain(self.control.to_dict()),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ConflictRecord:
    """One conflict in the RIC log: the control of ``xapp`` touched ``targets`` last claimed by ``holders``;
    ``resolution`` is ``"applied"`` or ``"rejected"`` under ``policy``.

    PT-BR: Um conflito no log do RIC: o controle de ``xapp`` atingiu ``targets`` reivindicados por último por
    ``holders``; ``resolution`` vale ``"applied"`` ou ``"rejected"`` sob a política ``policy``.
    """

    report_slot: int
    apply_slot: int
    xapp: str
    holders: tuple[str, ...]
    targets: tuple[str, ...]
    control: RcControl
    resolution: str
    policy: str

    def to_dict(self, max_targets: int = 16) -> dict[str, Any]:
        """Plain-data form; at most ``max_targets`` target labels (``n_targets`` gives the total).

        PT-BR: Forma em dados simples; no máximo ``max_targets`` rótulos de alvo (``n_targets`` dá o total).
        """
        return {
            "report_slot": self.report_slot,
            "apply_slot": self.apply_slot,
            "xapp": self.xapp,
            "holders": list(self.holders),
            "targets": list(self.targets[:max_targets]),
            "n_targets": len(self.targets),
            "control": _plain(self.control.to_dict()),
            "resolution": self.resolution,
            "policy": self.policy,
        }


def _plain(x: Any) -> Any:
    """JSON-like copy (tuples -> lists, numpy scalars -> Python, int keys -> str).

    PT-BR: Cópia tipo JSON (tuplas -> listas, escalares numpy -> Python, chaves inteiras -> str).
    """
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _target_key(label: str) -> tuple[Any, ...]:
    """Natural sort key of a target label (``cell10`` after ``cell9``).

    PT-BR: Chave de ordenação natural de um rótulo de alvo (``cell10`` depois de ``cell9``).
    """
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", label))


class NearRtRic:
    """In-process near-RT RIC (module docstring).

    PT-BR: RIC near-RT interno ao processo (docstring do módulo).
    """

    def __init__(
        self,
        xapps: Sequence[Any],
        control_delay_slots: int = 0,
        near_rt_bounds: bool = True,
        on_invalid: str = "raise",
        node_scope: str = "ran",
        conflict: str = "last_wins",
    ):
        if int(control_delay_slots) < 0:
            raise ValueError(f"control_delay_slots must be >= 0, got {control_delay_slots}")
        if on_invalid not in ("raise", "drop"):
            raise ValueError(f"on_invalid must be 'raise' or 'drop', got {on_invalid!r}")
        if node_scope not in NODE_SCOPES:
            raise ValueError(f"node_scope must be one of {NODE_SCOPES}, got {node_scope!r}")
        if conflict not in CONFLICT_POLICIES:
            raise ValueError(f"conflict must be one of {CONFLICT_POLICIES}, got {conflict!r}")
        self.xapps = list(xapps)
        self.control_delay_slots = int(control_delay_slots)
        self.near_rt_bounds = bool(near_rt_bounds)
        self.on_invalid = on_invalid
        self.node_scope = node_scope
        self.conflict = conflict
        #: Priority of every xApp (its ``priority`` parameter, default 0). / PT: Prioridade de cada xApp.
        self.priorities = [_priority(x) for x in self.xapps]
        self.sim: Any = None
        self.node: E2Node | None = None
        self.names = [f"{i}:{getattr(x, 'name', '') or type(x).__name__}" for i, x in enumerate(self.xapps)]
        self.applied: list[ControlRecord] = []
        self.rejected: list[ControlRecord] = []
        self.conflicts: list[ConflictRecord] = []
        self.n_reports = 0
        self._pending = 0
        self._levels: set[str] = set()
        self._collectors: list[list[KpmCollector]] = []
        #: Node scope of every xApp (``None`` = the whole RAN). / PT: Escopo de nós de cada xApp.
        self.scopes: list[tuple[int, ...] | None] = []
        self._claims: dict[str, int] = {}

    # ------------------------------------------------------------------ construction / construção
    @classmethod
    def from_config(cls, sim: Any, cfg: Any) -> NearRtRic:
        """Build the RIC of an ``oran:`` section (:class:`~vektorran.core.config.OranConfig`).

        PT-BR: Constrói o RIC de uma seção ``oran:`` (:class:`~vektorran.core.config.OranConfig`).
        """
        from vektorran.core import registry

        xapps = [registry.create("xapp", s.name, s.params) for s in cfg.xapps]
        return cls(
            xapps,
            cfg.control_delay_slots,
            cfg.near_rt_bounds,
            cfg.on_invalid,
            node_scope=getattr(cfg, "node_scope", "ran"),
            conflict=getattr(cfg, "conflict", "last_wins"),
        )

    @classmethod
    def attach(cls, sim: Any, xapps: Sequence[Any], **kw: Any) -> NearRtRic:
        """Build a RIC with ``xapps`` and attach it to ``sim`` (replacing a RIC already attached). The report windows
        start at the current slot; the RIC survives ``sim.reset()``.

        PT-BR: Constrói um RIC com ``xapps`` e o anexa a ``sim`` (substituindo um RIC já anexado). As janelas de
        relatório começam no slot atual; o RIC sobrevive a ``sim.reset()``.
        """
        ric = cls(xapps, **kw)
        sim.ric = ric
        ric.on_reset(sim)
        return ric

    # ------------------------------------------------------------------ engine hooks / ganchos do motor
    def on_reset(self, sim: Any) -> None:
        """(Re)start: new E2 node view, xApps bound/reset/started, subscriptions checked, logs cleared.

        PT-BR: (Re)início: nova visão de nó E2, xApps ligados/reiniciados/iniciados, assinaturas verificadas, logs
        zerados.
        """
        self.sim = sim
        self.node = E2Node(sim, self.node_scope)
        info = self.node.info
        self.applied, self.rejected, self.conflicts, self.n_reports = [], [], [], 0
        self._pending = 0
        self._collectors = []
        self.scopes = []
        self._claims = {}
        levels: set[str] = set()
        lo, hi = NEAR_RT_RANGE_S
        for i, x in enumerate(self.xapps):
            x.bind(sim.layout)
            x.reset(sim.info)
            x.rng = sim.rng.get("oran", i)
            subs = list(x.start(info) or [])
            cols = []
            ids: set[int] = set()
            whole = not subs
            for j, sub in enumerate(subs):
                period_s = sub.period_slots * info.slot_duration_s
                if self.near_rt_bounds and not lo - 1e-12 <= period_s <= hi + 1e-12:
                    raise ValueError(
                        f"xApp {self.names[i]}: report period {period_s * 1e3:g} ms ({sub.period_slots} slots) is "
                        f"outside the near-RT range {lo * 1e3:g} ms to {hi * 1e3:g} ms (oran.near_rt_bounds)"
                    )
                try:
                    view = info.select(sub.node)
                except ValueError as exc:
                    raise ValueError(f"xApp {self.names[i]}: {exc}") from None
                scope = None if view.full_scope else view.cells
                cols.append(KpmCollector(sub, self.names[i], j, info, start_slot=sim.slot, scope=scope))
                levels.update(sub.levels)
                if sub.node is None:
                    whole = True
                else:
                    ids.update(sub.node)
            self._collectors.append(cols)
            self.scopes.append(None if whole else tuple(sorted(ids)))
        self._levels = levels

    def on_slot(self, report: Any, ctx: Any) -> None:
        """End of a slot: accumulate the KPM sample, deliver the due reports, collect and submit the controls.

        PT-BR: Fim de um slot: acumula a amostra KPM, entrega os relatórios devidos, coleta e submete os controles.
        """
        if not self._levels:
            return
        assert self.node is not None
        sample = self.node.sample(report, ctx, self._levels)
        slot = int(report.slot)
        for i, x in enumerate(self.xapps):
            got = False
            for col in self._collectors[i]:
                col.add(sample)
                if col.ready:
                    x.on_indication(col.pop_report(slot))
                    self.n_reports += 1
                    got = True
            if got:
                self.submit(x.control(), xapp=i, report_slot=slot)

    # ------------------------------------------------------------------ controls / controles
    def submit(self, controls: Any, xapp: int | None = None, report_slot: int | None = None) -> list[RcControl]:
        """Validate ``controls`` and schedule them for slot ``report_slot + 1 + control_delay_slots``
        (``report_slot`` default: the last simulated slot). Returns the validated controls.

        PT-BR: Valida ``controls`` e os agenda para o slot ``report_slot + 1 + control_delay_slots``
        (``report_slot`` padrão: o último slot simulado). Devolve os controles validados.
        """
        assert self.node is not None, "the RIC is not attached to a simulator"
        base = int(self.sim.slot - 1 if report_slot is None else report_slot)
        apply = base + 1 + self.control_delay_slots
        name = self.names[xapp] if xapp is not None else "external"
        info = self.node.info
        view = info if xapp is None else self.view(xapp)
        out = []
        for c in as_controls(controls):
            try:
                v = c.check(view)
                if not view.full_scope and isinstance(v, UeWeightControl):
                    self._check_ues(v, view)
            except ControlError as exc:
                if self.on_invalid == "raise":
                    raise ControlError(f"xApp {name}: {exc}") from None
                self.rejected.append(ControlRecord(base, apply, name, c, str(exc)))
                continue
            if xapp is not None and not self._resolve(xapp, v, info, base, apply):
                continue
            self.sim.events.schedule(apply, self._apply, payload=(base, apply, name, v), tag="oran")
            self._pending += 1
            out.append(v)
        return out

    def _apply(self, sim: Any, payload: tuple[int, int, str, RcControl]) -> None:
        base, _, name, c = payload
        assert self.node is not None
        self._pending -= 1
        try:
            self.node.apply(c)
        except (ValueError, TypeError) as exc:  # e.g. state changed since validation / PT: estado mudou
            # Always drop here (raising would abort the slot half-way); validation errors raise at submit.
            # PT: Sempre descarta aqui (levantar interromperia o slot pela metade); erros de validação levantam
            # PT: no submit.
            _log.warning("O-RAN control of xApp %s dropped at slot %d: %s", name, int(sim.slot), exc)
            self.rejected.append(ControlRecord(base, int(sim.slot), name, c, str(exc)))
            return
        self.applied.append(ControlRecord(base, int(sim.slot), name, c))

    def view(self, xapp: int) -> Any:
        """The current :class:`~vektorran.oran.model.E2NodeInfo` restricted to the node scope of xApp ``xapp``.

        PT-BR: O :class:`~vektorran.oran.model.E2NodeInfo` atual restrito ao escopo de nós do xApp ``xapp``.
        """
        assert self.node is not None, "the RIC is not attached to a simulator"
        scope = self.scopes[xapp] if xapp < len(self.scopes) else None
        return self.node.info.select(scope)

    def _check_ues(self, c: UeWeightControl, view: Any) -> None:
        """A per-UE control from a partial scope may name only UEs served now by a cell in scope.

        PT-BR: Um controle por UE vindo de um escopo parcial só pode citar UEs servidos agora por uma célula do
        escopo.
        """
        serving = np.asarray(self.sim.ues.serving_cell)
        bad = [int(u) for u in c.weights if not view.in_scope(int(serving[int(u)]))]
        if bad:
            raise ControlError(
                f"ue_weight: UE(s) {bad} are served by cells outside the scope of E2 node(s) {list(view.node or ())}"
            )

    def _resolve(self, xapp: int, c: RcControl, info: Any, base: int, apply: int) -> bool:
        """Conflict check of a validated control of xApp ``xapp``; returns True if it goes ahead (module docstring).

        PT-BR: Verificação de conflito de um controle validado do xApp ``xapp``; devolve True se ele segue adiante
        (docstring do módulo).
        """
        targets = c.claims(info)
        holders = sorted({h for k in targets if (h := self._claims.get(k, xapp)) != xapp})
        ok = True
        if holders:
            if self.conflict == "reject":
                ok = False
            elif self.conflict == "priority":
                ok = self.priorities[xapp] > max(self.priorities[h] for h in holders)
            hit = tuple(sorted((k for k in targets if self._claims.get(k, xapp) != xapp), key=_target_key))
            rec = ConflictRecord(
                base,
                apply,
                self.names[xapp],
                tuple(self.names[h] for h in holders),
                hit,
                c,
                "applied" if ok else "rejected",
                self.conflict,
            )
            self.conflicts.append(rec)
            _log.info(
                "O-RAN conflict at slot %d: xApp %s vs %s on %s (%s: %s)",
                base,
                rec.xapp,
                ", ".join(rec.holders),
                ", ".join(hit[:4]) + (" ..." if len(hit) > 4 else ""),
                self.conflict,
                rec.resolution,
            )
            if not ok:
                reason = f"conflict with {', '.join(rec.holders)} on {', '.join(hit[:4])} (policy {self.conflict})"
                self.rejected.append(ControlRecord(base, apply, self.names[xapp], c, reason))
                return False
        for k in targets:
            self._claims[k] = xapp
        return True

    @property
    def pending(self) -> int:
        """Controls scheduled but not yet applied.

        PT-BR: Controles agendados mas ainda não aplicados.
        """
        return self._pending

    # ------------------------------------------------------------------ log / registro
    def nodes(self) -> list[dict[str, Any]]:
        """The E2 nodes (:func:`~vektorran.oran.e2node.node_table`) and the xApps subscribed to each.

        PT-BR: Os nós E2 (:func:`~vektorran.oran.e2node.node_table`) e os xApps assinantes de cada um.
        """
        assert self.node is not None, "the RIC is not attached to a simulator"
        rows = node_table(self.node.info)
        for r in rows:
            r["xapps"] = [n for n, sc in zip(self.names, self.scopes, strict=True) if sc is None or r["id"] in sc]
        return rows

    def log(self, max_rows: int | None = 200) -> dict[str, Any]:
        """JSON-like summary of the RIC log: counts, the policies, the node scopes of the xApps and at most
        ``max_rows`` rows (the first ones) of ``applied``, ``rejected`` and ``conflicts`` (``None`` = all).

        PT-BR: Resumo tipo JSON do log do RIC: contagens, as políticas, os escopos de nós dos xApps e no máximo
        ``max_rows`` linhas (as primeiras) de ``applied``, ``rejected`` e ``conflicts`` (``None`` = todas).
        """
        n = None if max_rows is None else max(0, int(max_rows))
        return {
            "counts": {
                "reports": self.n_reports,
                "applied": len(self.applied),
                "rejected": len(self.rejected),
                "conflicts": len(self.conflicts),
                "pending": self.pending,
            },
            "node_scope": self.node_scope,
            "conflict_policy": self.conflict,
            "xapps": [
                {"name": nm, "scope": None if sc is None else list(sc), "priority": pr}
                for nm, sc, pr in zip(self.names, self.scopes, self.priorities, strict=True)
            ],
            "applied": [r.to_dict() for r in self.applied[:n]],
            "rejected": [r.to_dict() for r in self.rejected[:n]],
            "conflicts": [r.to_dict() for r in self.conflicts[:n]],
            "truncated": n is not None and max(len(self.applied), len(self.rejected), len(self.conflicts)) > n,
        }


def _priority(x: Any) -> float:
    """Priority of an xApp: its ``priority`` parameter (default 0).

    PT-BR: Prioridade de um xApp: o seu parâmetro ``priority`` (padrão 0).
    """
    p = getattr(getattr(x, "params", None), "priority", 0)
    return float(p or 0)
