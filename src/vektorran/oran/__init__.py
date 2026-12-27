"""O-RAN-style (E2-inspired) interface: xApps observe the simulated RAN through KPM-style reports and control it
through RC-style actions, inside an in-process near-RT RIC (``docs/specs/oran.md``).

Quick start (programmatic)::

    from vektorran.core.engine import Simulator
    from vektorran.oran import NearRtRic, SliceQuotaControl, XApp

    class Half(XApp):
        def control(self):
            return [SliceQuotaControl((0.5, 0.5))]

    sim = Simulator("drl_slicing")
    ric = NearRtRic.attach(sim, [Half({"period_ms": 20})], control_delay_slots=2)
    sim.run(400)
    print(ric.applied[:3])

From YAML: an ``oran:`` scenario section (``xapps`` of kind ``xapp``, ``control_delay_slots``). Without that
section nothing of this package is imported and the simulator runs unchanged. This is not an implementation of the
O-RAN E2AP/E2SM protocols and claims no conformance with them.

PT-BR: Interface no estilo O-RAN (inspirada na E2): xApps observam a RAN simulada por meio de relatórios no estilo
KPM e a controlam por meio de ações no estilo RC, dentro de um RIC near-RT interno ao processo
(``docs/specs/oran.md``).

Início rápido (programático): ver o exemplo acima.

A partir do YAML: uma seção de cenário ``oran:`` (``xapps`` do kind ``xapp``, ``control_delay_slots``). Sem essa
seção nada deste pacote é importado e o simulador executa sem alterações. Isto não é uma implementação dos
protocolos E2AP/E2SM da O-RAN e não declara conformidade com eles.
"""

from __future__ import annotations

from vektorran.oran.e2node import E2Node
from vektorran.oran.kpm import KpmCollector, synthetic_node, synthetic_report
from vektorran.oran.model import (
    CELL_METRICS,
    CIO_RANGE_DB,
    LEVELS,
    SLICE_METRICS,
    UE_METRICS,
    ControlError,
    E2NodeInfo,
    HandoverOffsetControl,
    KpmReport,
    KpmSubscription,
    RcControl,
    SchedulerInfo,
    SchedulerParamsControl,
    SliceQuotaControl,
    SliceWeightControl,
    UeWeightControl,
)
from vektorran.oran.ric import NEAR_RT_RANGE_S, ControlRecord, NearRtRic
from vektorran.oran.xapp import XApp

__all__ = [
    "CELL_METRICS",
    "CIO_RANGE_DB",
    "LEVELS",
    "NEAR_RT_RANGE_S",
    "SLICE_METRICS",
    "UE_METRICS",
    "ControlError",
    "ControlRecord",
    "E2Node",
    "E2NodeInfo",
    "HandoverOffsetControl",
    "KpmCollector",
    "KpmReport",
    "KpmSubscription",
    "NearRtRic",
    "RcControl",
    "SchedulerInfo",
    "SchedulerParamsControl",
    "SliceQuotaControl",
    "SliceWeightControl",
    "UeWeightControl",
    "XApp",
    "synthetic_node",
    "synthetic_report",
]
