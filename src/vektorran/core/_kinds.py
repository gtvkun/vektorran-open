"""Names of the component kinds, without importing the interfaces (NumPy) or the registry (pydantic).

The CLI uses it to build its help cheaply; :mod:`vektorran.core.interfaces.kinds` checks at import time that it
matches :data:`~vektorran.core.interfaces.KINDS`.

PT-BR: Nomes dos kinds de componente, sem importar as interfaces (NumPy) nem o registry (pydantic).

A CLI o usa para montar a sua ajuda de forma barata; :mod:`vektorran.core.interfaces.kinds` verifica na importação
que ele coincide com :data:`~vektorran.core.interfaces.KINDS`.
"""

from __future__ import annotations

KIND_NAMES: tuple[str, ...] = (
    "deployment",
    "mobility",
    "los",
    "pathloss",
    "shadowing",
    "fading",
    "antenna",
    "precoder",
    "csi",
    "csi_predictor",
    "link_abstraction",
    "link_adaptation",
    "harq",
    "scheduler",
    "traffic",
    "association",
    "handover",
    "metric",
    "observation",
    "action",
    "reward",
    "ul_power_control",
    "duplex",
    "bsr",
    "ris_control",  # v1.8 (docs/specs/ris.md)
    "beam_scheduler",  # beam management / PT: gerenciamento de feixes (docs/specs/beam_management.md)
    "slice_allocator",  # RAN slicing (docs/specs/slicing.md)
    "xapp",  # v1.10: O-RAN-style near-RT RIC xApps / PT: xApps do RIC near-RT (docs/specs/oran.md)
)
