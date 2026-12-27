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
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vektorran.oran.e2node import E2Node
from vektorran.oran.kpm import KpmCollector
from vektorran.oran.model import ControlError, RcControl, as_controls

_log = logging.getLogger(__name__)

__all__ = ["NEAR_RT_RANGE_S", "ControlRecord", "NearRtRic"]

#: Near-RT control-loop range (s). / PT: Faixa do laço de controle near-RT (s).
NEAR_RT_RANGE_S: tuple[float, float] = (0.010, 1.0)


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
    ):
        if int(control_delay_slots) < 0:
            raise ValueError(f"control_delay_slots must be >= 0, got {control_delay_slots}")
        if on_invalid not in ("raise", "drop"):
            raise ValueError(f"on_invalid must be 'raise' or 'drop', got {on_invalid!r}")
        self.xapps = list(xapps)
        self.control_delay_slots = int(control_delay_slots)
        self.near_rt_bounds = bool(near_rt_bounds)
        self.on_invalid = on_invalid
        self.sim: Any = None
        self.node: E2Node | None = None
        self.names = [f"{i}:{getattr(x, 'name', '') or type(x).__name__}" for i, x in enumerate(self.xapps)]
        self.applied: list[ControlRecord] = []
        self.rejected: list[ControlRecord] = []
        self.n_reports = 0
        self._pending = 0
        self._levels: set[str] = set()
        self._collectors: list[list[KpmCollector]] = []

    # ------------------------------------------------------------------ construction / construção
    @classmethod
    def from_config(cls, sim: Any, cfg: Any) -> NearRtRic:
        """Build the RIC of an ``oran:`` section (:class:`~vektorran.core.config.OranConfig`).

        PT-BR: Constrói o RIC de uma seção ``oran:`` (:class:`~vektorran.core.config.OranConfig`).
        """
        from vektorran.core import registry

        xapps = [registry.create("xapp", s.name, s.params) for s in cfg.xapps]
        return cls(xapps, cfg.control_delay_slots, cfg.near_rt_bounds, cfg.on_invalid)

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
        self.node = E2Node(sim)
        info = self.node.info
        self.applied, self.rejected, self.n_reports = [], [], 0
        self._pending = 0
        self._collectors = []
        levels: set[str] = set()
        lo, hi = NEAR_RT_RANGE_S
        for i, x in enumerate(self.xapps):
            x.bind(sim.layout)
            x.reset(sim.info)
            x.rng = sim.rng.get("oran", i)
            subs = list(x.start(info) or [])
            cols = []
            for j, sub in enumerate(subs):
                period_s = sub.period_slots * info.slot_duration_s
                if self.near_rt_bounds and not lo - 1e-12 <= period_s <= hi + 1e-12:
                    raise ValueError(
                        f"xApp {self.names[i]}: report period {period_s * 1e3:g} ms ({sub.period_slots} slots) is "
                        f"outside the near-RT range {lo * 1e3:g} ms to {hi * 1e3:g} ms (oran.near_rt_bounds)"
                    )
                cols.append(KpmCollector(sub, self.names[i], j, info, start_slot=sim.slot))
                levels.update(sub.levels)
            self._collectors.append(cols)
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
        out = []
        for c in as_controls(controls):
            try:
                v = c.check(self.node.info)
            except ControlError as exc:
                if self.on_invalid == "raise":
                    raise ControlError(f"xApp {name}: {exc}") from None
                self.rejected.append(ControlRecord(base, apply, name, c, str(exc)))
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

    @property
    def pending(self) -> int:
        """Controls scheduled but not yet applied.

        PT-BR: Controles agendados mas ainda não aplicados.
        """
        return self._pending
