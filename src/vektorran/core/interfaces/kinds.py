"""Kind -> Protocol tables (:data:`KIND_PROTOCOLS`, :data:`KINDS`, :data:`OPTIONAL_PROTOCOLS`).

PT-BR: Tabelas kind -> Protocol (:data:`KIND_PROTOCOLS`, :data:`KINDS`, :data:`OPTIONAL_PROTOCOLS`).
"""

from __future__ import annotations

from vektorran.core._kinds import KIND_NAMES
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

# kind -> Protocol
KIND_PROTOCOLS: dict[str, type] = {
    "deployment": Deployment,
    "mobility": Mobility,
    "los": Los,
    "pathloss": Pathloss,
    "shadowing": Shadowing,
    "fading": Fading,
    "antenna": Antenna,
    "precoder": Precoder,
    "csi": Csi,
    "csi_predictor": CsiPredictor,
    "link_abstraction": LinkAbstraction,
    "link_adaptation": LinkAdaptation,
    "harq": Harq,
    "scheduler": Scheduler,
    "traffic": Traffic,
    "association": Association,
    "handover": Handover,
    "metric": Metric,
    "observation": Observation,
    "action": Action,
    "reward": Reward,
    # v1.4 uplink (docs/specs/uplink.md)
    # PT: v1.4 enlace de subida (UL, docs/specs/uplink.md)
    "ul_power_control": UlPowerControl,
    "duplex": Duplex,
    "bsr": Bsr,
    # v1.8 RIS (docs/specs/ris.md) / PT: v1.8 RIS (docs/specs/ris.md)
    "ris_control": RisControl,
    # beam management (docs/specs/beam_management.md) / PT: gerenciamento de feixes (docs/specs/beam_management.md)
    "beam_scheduler": BeamScheduler,
    # RAN slicing (docs/specs/slicing.md) / PT: fatiamento da RAN (docs/specs/slicing.md)
    "slice_allocator": SliceAllocator,
    # O-RAN-style xApps (docs/specs/oran.md) / PT: xApps no estilo O-RAN (docs/specs/oran.md)
    "xapp": XAppProtocol,
}

KINDS: tuple[str, ...] = tuple(KIND_PROTOCOLS)
if KINDS != KIND_NAMES:  # pragma: no cover - guards the light copy used by ``vektor --help``
    # PT: protege a cópia leve usada pelo ``vektor --help``
    raise RuntimeError(f"vektorran.core._kinds.KIND_NAMES is out of date: {KIND_NAMES} != {KINDS}")

#: Optional capabilities (v1.2): kind -> {method name: Protocol}. Not required by the registry;
#: the engine uses them when present and the contracts check them when implemented.
# PT: Capacidades opcionais (v1.2): kind -> {nome do método: Protocol}. Não exigidas pelo registry; o motor as usa
# quando presentes e os contratos as verificam quando implementadas.
OPTIONAL_PROTOCOLS: dict[str, dict[str, type]] = {"fading": {"matrix": FadingMatrix}}


def required_methods(kind: str) -> list[str]:
    """Public method names a class of ``kind`` must define.

    PT-BR: Nomes de métodos públicos que uma classe de ``kind`` deve definir.
    """
    proto = KIND_PROTOCOLS[kind]
    return [n for n, v in vars(proto).items() if callable(v) and not n.startswith("_")]
