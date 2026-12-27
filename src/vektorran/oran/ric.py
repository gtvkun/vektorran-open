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
partial scope, is invalid (handled by ``on_invalid``). A per-UE control is checked again when it is applied (a UE
may have moved in between; it is then dropped and logged), and a UE that leaves the scope of the xApp that weighted
it is released: the claim is dropped and its weight goes back to 1 (:attr:`NearRtRic.released`).

Conflicts (``conflict``): every validated xApp control claims its targets (:meth:`RcControl.claims`, e.g. one
label per cell for a slice quota). A control whose targets were last claimed by another xApp is a conflict,
logged in :attr:`NearRtRic.conflicts` (:class:`ConflictRecord`) and resolved by the policy: ``last_wins``
(default, the former behaviour: applied, it takes the claim), ``reject`` (rejected, the earlier xApp keeps the
claim) or ``priority`` (applied only if the xApp's ``priority`` is higher than every holder's; ties are rejected,
so with the default priority 0 everywhere it acts like ``reject``). A claim lapses when its holder has not asserted
it for more than ``claim_ttl_slots`` (default: the holder's shortest report period). At most ``max_log`` conflict
records are kept (the counters stay exact). A rejected conflict is also logged in :attr:`NearRtRic.rejected` with
a reason that starts with ``conflict``; it never raises. Controls submitted from outside the xApps
(``submit(..., xapp=None)``) are neither scoped nor conflict-checked, and claim nothing.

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
parcial, é inválido (tratado conforme ``on_invalid``). Um controle por UE é verificado novamente ao ser aplicado (um
UE pode ter mudado de célula nesse intervalo; o controle é então descartado e registrado), e um UE que sai do
escopo do xApp que o ponderou é liberado: a reivindicação é removida e o seu peso volta a 1
(:attr:`NearRtRic.released`).

Conflitos (``conflict``): todo controle validado de um xApp reivindica os seus alvos (:meth:`RcControl.claims`,
p.ex. um rótulo por célula para uma cota de fatia). Um controle cujos alvos foram reivindicados por último por
outro xApp é um conflito, registrado em :attr:`NearRtRic.conflicts` (:class:`ConflictRecord`) e resolvido pela
política: ``last_wins`` (padrão, o comportamento anterior: é aplicado e assume a reivindicação), ``reject``
(rejeitado; o xApp anterior mantém a reivindicação) ou ``priority`` (aplicado apenas se a ``priority`` do xApp for
maior que a de todo detentor; empates são rejeitados, de modo que, com a prioridade padrão 0 em todos, ela equivale a
``reject``). Uma reivindicação caduca quando o seu detentor não a reafirma por mais de ``claim_ttl_slots`` slots
(padrão: o menor período de relatório do detentor). São mantidos no máximo ``max_log`` registros de conflito (as
contagens continuam exatas). Um conflito rejeitado também é registrado em
:attr:`NearRtRic.rejected`, com um motivo que começa com ``conflict``; ele nunca levanta exceção. Controles
submetidos de fora dos xApps (``submit(..., xapp=None)``) não passam por escopo nem por verificação de conflito, e
não reivindicam nada.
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

__all__ = [
    "CONFLICT_POLICIES",
    "DEFAULT_MAX_LOG",
    "MAX_TARGET_LABELS",
    "NEAR_RT_RANGE_S",
    "ConflictRecord",
    "ControlRecord",
    "NearRtRic",
]

#: Near-RT control-loop range (s). / PT: Faixa do laço de controle near-RT (s).
NEAR_RT_RANGE_S: tuple[float, float] = (0.010, 1.0)

#: Values of ``oran.conflict``. / PT: Valores de ``oran.conflict``.
CONFLICT_POLICIES: tuple[str, ...] = ("last_wins", "reject", "priority")

#: Target labels kept per :class:`ConflictRecord`. / PT: Rótulos de alvo guardados por :class:`ConflictRecord`.
MAX_TARGET_LABELS = 16

#: Default of ``oran.max_log`` (conflict and release records kept). / PT: Padrão de ``oran.max_log``.
DEFAULT_MAX_LOG = 10_000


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
        """Plain-data form (JSON-like, for the MCP tools and the GUI); a vector or mapping longer than
        :data:`MAX_TARGET_LABELS` is summarized as ``{"head": first entries, "len": n}``.

        PT-BR: Forma em dados simples (tipo JSON, para as ferramentas MCP e a GUI); um vetor ou mapeamento com mais
        de :data:`MAX_TARGET_LABELS` entradas é resumido como ``{"head": primeiras entradas, "len": n}``.
        """
        return {
            "report_slot": self.report_slot,
            "apply_slot": self.apply_slot,
            "xapp": self.xapp,
            "control": _summary(_plain(self.control.to_dict())),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ConflictRecord:
    """One conflict in the RIC log: the control of ``xapp`` touched ``targets`` last claimed by ``holders``;
    ``resolution`` is ``"applied"`` or ``"rejected"`` under ``policy``. At most :data:`MAX_TARGET_LABELS` labels
    are kept in ``targets``; ``n_targets`` is the total.

    PT-BR: Um conflito no log do RIC: o controle de ``xapp`` atingiu ``targets`` reivindicados por último por
    ``holders``; ``resolution`` vale ``"applied"`` ou ``"rejected"`` sob a política ``policy``. No máximo
    :data:`MAX_TARGET_LABELS` rótulos são guardados em ``targets``; ``n_targets`` é o total.
    """

    report_slot: int
    apply_slot: int
    xapp: str
    holders: tuple[str, ...]
    targets: tuple[str, ...]
    control: RcControl
    resolution: str
    policy: str
    n_targets: int = -1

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
            "n_targets": self.n_targets if self.n_targets >= 0 else len(self.targets),
            "control": _summary(_plain(self.control.to_dict())),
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


def _summary(x: Any, k: int = MAX_TARGET_LABELS) -> Any:
    """Bound the size of plain data: a list or dict longer than ``k`` becomes ``{"head": first k, "len": n}``.

    PT-BR: Limita o tamanho de dados simples: uma lista ou dict com mais de ``k`` entradas vira
    ``{"head": primeiras k, "len": n}``.
    """
    if isinstance(x, dict):
        items = {kk: _summary(v, k) for kk, v in list(x.items())[:k]}
        return items if len(x) <= k else {"head": items, "len": len(x)}
    if isinstance(x, list):
        head = [_summary(v, k) for v in x[:k]]
        return head if len(x) <= k else {"head": head, "len": len(x)}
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
        claim_ttl_slots: int | None = None,
        max_log: int = DEFAULT_MAX_LOG,
    ):
        if int(control_delay_slots) < 0:
            raise ValueError(f"control_delay_slots must be >= 0, got {control_delay_slots}")
        if on_invalid not in ("raise", "drop"):
            raise ValueError(f"on_invalid must be 'raise' or 'drop', got {on_invalid!r}")
        if node_scope not in NODE_SCOPES:
            raise ValueError(f"node_scope must be one of {NODE_SCOPES}, got {node_scope!r}")
        if conflict not in CONFLICT_POLICIES:
            raise ValueError(f"conflict must be one of {CONFLICT_POLICIES}, got {conflict!r}")
        if claim_ttl_slots is not None and int(claim_ttl_slots) < 1:
            raise ValueError(f"claim_ttl_slots must be >= 1 or None, got {claim_ttl_slots}")
        if int(max_log) < 0:
            raise ValueError(f"max_log must be >= 0, got {max_log}")
        self.xapps = list(xapps)
        self.control_delay_slots = int(control_delay_slots)
        self.near_rt_bounds = bool(near_rt_bounds)
        self.on_invalid = on_invalid
        self.node_scope = node_scope
        self.conflict = conflict
        self.claim_ttl_slots = None if claim_ttl_slots is None else int(claim_ttl_slots)
        self.max_log = int(max_log)
        #: Priority of every xApp (its ``priority`` parameter, default 0). / PT: Prioridade de cada xApp.
        self.priorities = [_priority(x) for x in self.xapps]
        self.sim: Any = None
        self.node: E2Node | None = None
        self.names = [f"{i}:{getattr(x, 'name', '') or type(x).__name__}" for i, x in enumerate(self.xapps)]
        self.applied: list[ControlRecord] = []
        self.rejected: list[ControlRecord] = []
        self.conflicts: list[ConflictRecord] = []
        #: UE ownerships released by a handover out of the holder's scope (at most ``max_log`` kept).
        # PT: Posses de UE liberadas por um handover para fora do escopo do detentor (no máximo ``max_log``).
        self.released: list[dict[str, Any]] = []
        self.n_conflicts = 0
        self.n_released = 0
        self.n_reports = 0
        self._pending = 0
        self._levels: set[str] = set()
        self._collectors: list[list[KpmCollector]] = []
        #: Node scope of every xApp (``None`` = the whole RAN). / PT: Escopo de nós de cada xApp.
        self.scopes: list[tuple[int, ...] | None] = []
        #: label -> (holder xApp, last slot the holder asserted it). / PT: rótulo -> (detentor, último slot).
        self._claims: dict[str, tuple[int, int]] = {}
        self._ttl: list[float] = []
        self._scope_cells: list[frozenset[int] | None] = []
        #: UE -> partial-scope xApp whose ue_weight set it. / PT: UE -> xApp de escopo parcial que o ponderou.
        self._ue_owner: dict[int, int] = {}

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
            claim_ttl_slots=getattr(cfg, "claim_ttl_slots", None),
            max_log=getattr(cfg, "max_log", DEFAULT_MAX_LOG),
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
        self.released, self.n_conflicts, self.n_released = [], 0, 0
        self._pending = 0
        self._collectors = []
        self.scopes = []
        self._claims = {}
        self._ttl = []
        self._scope_cells = []
        self._ue_owner = {}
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
            self._scope_cells.append(None if whole else frozenset(info.select(self.scopes[-1]).scope_cells))
            if self.claim_ttl_slots is not None:
                self._ttl.append(float(self.claim_ttl_slots))
            else:
                self._ttl.append(float(min(s.period_slots for s in subs)) if subs else float("inf"))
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
        if self._ue_owner:
            self._release_moved(slot)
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
            if xapp is not None:
                if not self._resolve(xapp, v, info, base, apply):
                    continue
                if isinstance(v, UeWeightControl):
                    self._own_ues(xapp, v, info)
            self.sim.events.schedule(apply, self._apply, payload=(base, apply, name, v, xapp), tag="oran")
            self._pending += 1
            out.append(v)
        return out

    def _apply(self, sim: Any, payload: tuple[Any, ...]) -> None:
        base, _, name, c = payload[:4]
        xapp = payload[4] if len(payload) > 4 else None
        assert self.node is not None
        self._pending -= 1
        try:
            if xapp is not None and isinstance(c, UeWeightControl) and self._scope_cells[xapp] is not None:
                # The UEs may have moved since validation: re-check the scope now.
                # PT: Os UEs podem ter mudado de célula desde a validação: verifica o escopo de novo agora.
                self._check_ues(c, self.view(xapp))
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
        A claim lapses when its holder has not asserted it for more than its TTL (``claim_ttl_slots``, default the
        holder's shortest report period). With a single xApp there is nothing to check.

        PT-BR: Verificação de conflito de um controle validado do xApp ``xapp``; devolve True se ele segue adiante
        (docstring do módulo). Uma reivindicação caduca quando o detentor não a reafirma por mais que o seu TTL
        (``claim_ttl_slots``; padrão: o menor período de relatório do detentor). Com um único xApp não há o que
        verificar.
        """
        if len(self.xapps) < 2:
            return True
        targets = c.claims(info)
        hit_set = []
        for k in targets:
            h = self._claims.get(k)
            if h is None or h[0] == xapp:
                continue
            if base - h[1] > self._ttl[h[0]]:
                del self._claims[k]  # lapsed / PT: caducou
                continue
            hit_set.append(k)
        holders = sorted({self._claims[k][0] for k in hit_set})
        ok = True
        if holders:
            if self.conflict == "reject":
                ok = False
            elif self.conflict == "priority":
                ok = self.priorities[xapp] > max(self.priorities[h] for h in holders)
            hit = tuple(sorted(hit_set, key=_target_key))
            self.n_conflicts += 1
            rec = ConflictRecord(
                base,
                apply,
                self.names[xapp],
                tuple(self.names[h] for h in holders),
                hit[:MAX_TARGET_LABELS],
                c,
                "applied" if ok else "rejected",
                self.conflict,
                len(hit),
            )
            if len(self.conflicts) < self.max_log:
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
                more = f" (+{len(hit) - 4} more)" if len(hit) > 4 else ""
                reason = (
                    f"conflict with {', '.join(rec.holders)} on {', '.join(hit[:4])}{more} (policy {self.conflict})"
                )
                self.rejected.append(ControlRecord(base, apply, self.names[xapp], c, reason))
                return False
        for k in targets:
            self._claims[k] = (xapp, base)
        return True

    def _own_ues(self, xapp: int, c: UeWeightControl, info: Any) -> None:
        """Record which partial-scope xApp set the weight of each UE of ``c`` (released on a handover out of it).

        PT-BR: Registra qual xApp de escopo parcial definiu o peso de cada UE de ``c`` (liberado num handover para
        fora dele).
        """
        ues = c.weights.keys() if isinstance(c.weights, dict) else range(info.n_ues)
        partial = self._scope_cells[xapp] is not None
        for u in ues:
            if partial:
                self._ue_owner[int(u)] = xapp
            else:
                self._ue_owner.pop(int(u), None)

    def _release_moved(self, slot: int) -> None:
        """UEs that left the scope of the xApp that weighted them: the claim is released and the weight is reset
        to 1 (the xApp can no longer see nor control that UE).

        PT-BR: UEs que saíram do escopo do xApp que os ponderou: a reivindicação é liberada e o peso volta a 1 (o
        xApp não pode mais ver nem controlar esse UE).
        """
        assert self.node is not None
        serving = np.asarray(self.sim.ues.serving_cell)
        moved = [(u, h) for u, h in self._ue_owner.items() if int(serving[u]) not in self._scope_cells[h]]  # type: ignore[operator]
        for u, h in moved:
            del self._ue_owner[u]
            label = f"ue_weight/ue{u}"
            if self._claims.get(label, (None,))[0] == h:
                del self._claims[label]
            w = self.node._ue_w
            if w is not None:
                w[u] = 1.0
            self.n_released += 1
            if len(self.released) < self.max_log:
                self.released.append({"slot": slot, "xapp": self.names[h], "ue": u, "cell": int(serving[u])})
            _log.info("O-RAN: UE %d left the scope of xApp %s at slot %d: weight reset to 1", u, self.names[h], slot)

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

    def log(self, max_rows: int | None = 200, tail: bool = False) -> dict[str, Any]:
        """JSON-like summary of the RIC log: counts, the policies, the node scopes of the xApps and at most
        ``max_rows`` rows of ``applied``, ``rejected``, ``conflicts`` and ``released`` (``None`` = all): the first
        ones, or with ``tail=True`` the first and the last halves. ``truncated`` tells whether rows were left out
        (here or by ``max_log``).

        PT-BR: Resumo tipo JSON do log do RIC: contagens, as políticas, os escopos de nós dos xApps e no máximo
        ``max_rows`` linhas de ``applied``, ``rejected``, ``conflicts`` e ``released`` (``None`` = todas): as
        primeiras ou, com ``tail=True``, a primeira e a última metades. ``truncated`` indica se linhas ficaram de
        fora (aqui ou por ``max_log``).
        """
        n = None if max_rows is None else max(0, int(max_rows))

        def rows(xs: list[Any]) -> list[Any]:
            if n is None or len(xs) <= n:
                keep = xs
            elif tail and n >= 2:
                keep = xs[: n - n // 2] + xs[len(xs) - n // 2 :]
            else:
                keep = xs[:n]
            return [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in keep]

        lists = (self.applied, self.rejected, self.conflicts, self.released)
        return {
            "counts": {
                "reports": self.n_reports,
                "applied": len(self.applied),
                "rejected": len(self.rejected),
                "conflicts": self.n_conflicts,
                "released": self.n_released,
                "pending": self.pending,
            },
            "node_scope": self.node_scope,
            "conflict_policy": self.conflict,
            "xapps": [
                {"name": nm, "scope": None if sc is None else list(sc), "priority": pr}
                for nm, sc, pr in zip(self.names, self.scopes, self.priorities, strict=True)
            ],
            "applied": rows(self.applied),
            "rejected": rows(self.rejected),
            "conflicts": rows(self.conflicts),
            "released": rows(self.released),
            "truncated": len(self.conflicts) < self.n_conflicts
            or len(self.released) < self.n_released
            or (n is not None and max(len(x) for x in lists) > n),
        }


def _priority(x: Any) -> float:
    """Priority of an xApp: its ``priority`` parameter (default 0).

    PT-BR: Prioridade de um xApp: o seu parâmetro ``priority`` (padrão 0).
    """
    p = getattr(getattr(x, "params", None), "priority", 0)
    return float(p or 0)
