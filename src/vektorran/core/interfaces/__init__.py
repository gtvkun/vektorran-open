"""Interfaces v1 (``typing.Protocol``) of every component kind, plus the data classes that
flow through one slot of the simulation. The authoritative, human-readable reference is
``docs/INTERFACES.md``; detailed model behaviour is in ``docs/specs/*.md``.

Conventions (binding for every component)
-----------------------------------------
* Dimensions: ``C`` cells (= sectors), ``U`` UEs, ``B`` resource blocks (RBs), ``L`` layers,
  ``R``/``T`` receive/transmit antennas, ``K`` a selected subset (e.g. scheduled UEs),
  ``S`` CSI sub-bands. Link arrays are ``[C, U]`` (cell-major).
* All arrays are ``numpy.ndarray``; floats are ``float64`` unless stated otherwise. Arrays
  handed to a component may be read-only broadcast views (e.g. frequency-flat SINR as a
  ``[U,1]`` column broadcast to ``[U,B]``) — never write into inputs.
* Units are encoded in the name suffix: ``_m`` metres, ``_s`` seconds, ``_hz`` hertz,
  ``_deg`` degrees, ``_db`` decibel, ``_dbm`` dBm, ``_lin`` linear power ratio, ``_mw``
  milliwatt, ``_bits`` bits, ``_bps`` bit/s. **Data volumes are bits inside the simulator**
  (specs written in bytes are converted at the edge: ``bytes = bits / 8``).
* Angles follow the GCS of TR 38.901 §7.1: azimuth ``phi`` from +x, counter-clockwise;
  zenith ``theta`` from +z (``theta = 90 - elevation``). Positions ``[x, y, z]`` in metres.
* Randomness: methods that need it receive a ``numpy.random.Generator`` (one stream per
  purpose, :mod:`vektorran.core.rng`); never use global ``np.random``.
* Unscheduled/invalid integers are ``-1``; unscheduled floats are ``nan``.

Versioning: :data:`INTERFACE_VERSION` follows semantic versioning; additions bump the minor
version, incompatible changes the major one. v1.5: :class:`Allocation` contract checked by the engine
(``docs/INTERFACES.md``, "Changes in v1.5"). v1.6: UL-only context fields grouped in :class:`UlInfo`
(``SlotContext.ul``); MIMO/UL paths moved to ``phy.mimo_path`` / ``uplink.path`` ("Changes in v1.6").
v1.7: component cards declare ``interface_version`` and ``capabilities``; lazy registry ("Changes in v1.7").
v1.8: kind ``ris_control`` and the optional scenario section ``ris`` (``docs/specs/ris.md``, "Changes in v1.8").
v1.9: :class:`CaInfo` (``SlotContext.ca``), kinds ``beam_scheduler`` and ``slice_allocator``,
``MetricScheduler.rb_allowed`` and the optional sections ``carriers``, ``slicing``, ``beam_management``
("Changes in v1.9").
v1.10: kind ``xapp`` (:class:`XAppProtocol`), ``Simulator.ric``, the optional section ``oran`` and the scheduler
flags ``supports_ue_weight`` / ``runtime_params`` (``docs/specs/oran.md``, "Changes in v1.10").
v1.11: O-RAN node scope and conflict policy: ``oran.node_scope`` / ``oran.conflict``, the xApp parameters ``nodes``
/ ``priority``, ``KpmSubscription.node``, ``E2NodeInfo.select`` and the new fields of ``E2NodeInfo`` / ``KpmReport``
("Changes in v1.11").

Package layout: :mod:`~vektorran.core.interfaces.static` (port layout, system info, layout),
:mod:`~vektorran.core.interfaces.phy` (channel / PHY data), :mod:`~vektorran.core.interfaces.mac` (allocation, slot
context and report), :mod:`~vektorran.core.interfaces.protocols` (one Protocol per kind) and
:mod:`~vektorran.core.interfaces.kinds` (kind tables). Import every name from ``vektorran.core.interfaces``; the
submodules are an implementation detail.

PT-BR: Interfaces v1 (``typing.Protocol``) de todo kind de componente, mais as classes de dados que fluem por um slot
da simulação. A referência legível e oficial é ``docs/INTERFACES.md``; o comportamento detalhado dos modelos
está em ``docs/specs/*.md``.

Convenções (obrigatórias para todo componente):

* Dimensões: ``C`` células (= setores), ``U`` UEs, ``B`` blocos de recurso (RBs), ``L`` camadas, ``R``/``T``
  antenas de recepção/transmissão, ``K`` um subconjunto selecionado (p.ex. UEs escalonados), ``S`` sub-bandas
  de CSI. Os arrays de enlace são ``[C, U]`` (célula primeiro).
* Todos os arrays são ``numpy.ndarray``; floats são ``float64`` salvo indicação contrária. Arrays entregues a
  um componente podem ser visões difundidas somente leitura (p.ex. SINR plana em frequência como uma coluna
  ``[U,1]`` difundida para ``[U,B]``) — nunca escreva nas entradas.
* As unidades ficam no sufixo do nome: ``_m`` metros, ``_s`` segundos, ``_hz`` hertz, ``_deg`` graus, ``_db``
  decibel, ``_dbm`` dBm, ``_lin`` razão de potência linear, ``_mw`` miliwatt, ``_bits`` bits, ``_bps`` bit/s.
  **Volumes de dados são bits dentro do simulador** (especificações escritas em bytes são convertidas na borda:
  ``bytes = bits / 8``).
* Os ângulos seguem o GCS da TR 38.901 §7.1: azimute ``phi`` a partir de +x, sentido anti-horário; zênite
  ``theta`` a partir de +z (``theta = 90 - elevation``). Posições ``[x, y, z]`` em metros.
* Aleatoriedade: métodos que precisam dela recebem um ``numpy.random.Generator`` (um stream por finalidade,
  :mod:`vektorran.core.rng`); nunca use o ``np.random`` global.
* Inteiros não escalonados/inválidos são ``-1``; floats não escalonados são ``nan``.

Versionamento: :data:`INTERFACE_VERSION` segue versionamento semântico; adições incrementam a versão minor,
mudanças incompatíveis a major. v1.5: contrato de :class:`Allocation` verificado pelo motor
(``docs/INTERFACES.md``, "Mudanças na v1.5"). v1.6: campos de contexto exclusivos do UL agrupados em :class:`UlInfo`
(``SlotContext.ul``); caminhos MIMO/UL movidos para ``phy.mimo_path`` / ``uplink.path`` ("Mudanças na v1.6").
v1.7: as fichas de componente declaram ``interface_version`` e ``capabilities``; registry preguiçoso ("Mudanças na
v1.7").
v1.8: kind ``ris_control`` e a seção opcional de cenário ``ris`` (``docs/specs/ris.md``, "Mudanças na v1.8").
v1.9: :class:`CaInfo` (``SlotContext.ca``), kinds ``beam_scheduler`` e ``slice_allocator``,
``MetricScheduler.rb_allowed`` e as seções opcionais ``carriers``, ``slicing``, ``beam_management``
("Mudanças na v1.9").
v1.10: kind ``xapp`` (:class:`XAppProtocol`), ``Simulator.ric``, a seção opcional ``oran`` e os atributos de
escalonador ``supports_ue_weight`` / ``runtime_params`` (``docs/specs/oran.md``, "Mudanças na v1.10").
v1.11: escopo de nós e política de conflito da O-RAN: ``oran.node_scope`` / ``oran.conflict``, os parâmetros de xApp
``nodes`` / ``priority``, ``KpmSubscription.node``, ``E2NodeInfo.select`` e os novos campos de ``E2NodeInfo`` /
``KpmReport`` ("Mudanças na v1.11").

Organização do pacote: :mod:`~vektorran.core.interfaces.static` (layout de portas, informação do sistema, layout),
:mod:`~vektorran.core.interfaces.phy` (dados de canal / PHY), :mod:`~vektorran.core.interfaces.mac` (alocação,
contexto e relatório do slot), :mod:`~vektorran.core.interfaces.protocols` (um Protocol por kind) e
:mod:`~vektorran.core.interfaces.kinds` (tabelas de kinds). Importe todo nome de ``vektorran.core.interfaces``; os
submódulos são um detalhe de implementação.
"""

from __future__ import annotations

from vektorran.core.interfaces.base import INTERFACE_VERSION, Array
from vektorran.core.interfaces.kinds import KIND_PROTOCOLS, KINDS, OPTIONAL_PROTOCOLS, required_methods
from vektorran.core.interfaces.mac import Allocation, AllocationError, CaInfo, SlotContext, SlotReport, UlInfo
from vektorran.core.interfaces.phy import (
    ChannelMatrix,
    CsiReport,
    FadingOutput,
    HarqEvents,
    HoEvents,
    LaDecision,
    QosArrays,
    RbEstimate,
    RetxList,
    SinrMeasurement,
)
from vektorran.core.interfaces.protocols import (
    Action,
    Antenna,
    Association,
    BeamScheduler,
    Bsr,
    Csi,
    CsiPredictor,
    Deployment,
    Duplex,
    Fading,
    FadingMatrix,
    Handover,
    Harq,
    LinkAbstraction,
    LinkAdaptation,
    Los,
    Metric,
    Mobility,
    Observation,
    Pathloss,
    Precoder,
    Reward,
    RisControl,
    Scheduler,
    Shadowing,
    SliceAllocator,
    Traffic,
    UlPowerControl,
    XAppProtocol,
)
from vektorran.core.interfaces.static import DeploymentResult, Layout, PortLayout, SystemInfo

__all__ = [
    "INTERFACE_VERSION",
    "KINDS",
    "KIND_PROTOCOLS",
    "OPTIONAL_PROTOCOLS",
    "Action",
    "Allocation",
    "AllocationError",
    "Antenna",
    "Array",
    "Association",
    "BeamScheduler",
    "Bsr",
    "CaInfo",
    "ChannelMatrix",
    "Csi",
    "CsiPredictor",
    "CsiReport",
    "Deployment",
    "DeploymentResult",
    "Duplex",
    "Fading",
    "FadingMatrix",
    "FadingOutput",
    "Handover",
    "Harq",
    "HarqEvents",
    "HoEvents",
    "LaDecision",
    "Layout",
    "LinkAbstraction",
    "LinkAdaptation",
    "Los",
    "Metric",
    "Mobility",
    "Observation",
    "Pathloss",
    "PortLayout",
    "Precoder",
    "QosArrays",
    "RbEstimate",
    "RetxList",
    "Reward",
    "RisControl",
    "Scheduler",
    "Shadowing",
    "SinrMeasurement",
    "SliceAllocator",
    "SlotContext",
    "SlotReport",
    "SystemInfo",
    "Traffic",
    "UlInfo",
    "UlPowerControl",
    "XAppProtocol",
    "required_methods",
]
