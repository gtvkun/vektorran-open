"""Propagation-scenario names shared by the channel components (interfaces v1.1).

A name table, not physics: it lives in ``core`` (since interfaces v1.6) so that the config can
validate ``channel.scenario`` without importing the channel package; ``vektorran.channel.scenario``
re-exports it for the channel components.

The scenario of a run is ``SystemInfo.scenario`` (config ``channel.scenario``, or inferred from
the deployment name). A component's own ``scenario`` parameter, when set, overrides it.
Names follow TR 38.901 §7.2 (Tab. 7.2-1 / 7.2-2).

PT-BR: Nomes de cenários de propagação compartilhados pelos componentes de canal (interfaces v1.1).

Uma tabela de nomes, não física: fica no ``core`` (desde as interfaces v1.6) para que a config valide
``channel.scenario`` sem importar o pacote de canal; ``vektorran.channel.scenario`` a reexporta para os componentes
de canal.

O cenário de uma execução é ``SystemInfo.scenario`` (config ``channel.scenario``, ou inferido a partir do nome
da implantação). O parâmetro ``scenario`` próprio de um componente, quando definido, tem precedência. Os nomes
seguem a TR 38.901 §7.2 (Tab. 7.2-1 / 7.2-2).
"""

from __future__ import annotations

from typing import Any, Literal

#: Scenarios with TR 38.901 pathloss/LOS/LSP tables in VektorRAN.
# PT: Cenários com tabelas de perda de percurso/LOS/LSP da TR 38.901 no VektorRAN.
Scenario = Literal["uma", "umi", "rma", "inh_office"]
SCENARIOS: tuple[str, ...] = ("uma", "umi", "rma", "inh_office")

#: Accepted spellings → canonical name.
# PT: Grafias aceitas → nome canônico.
ALIASES: dict[str, str] = {
    "uma": "uma",
    "umi": "umi",
    "umi_street_canyon": "umi",
    "rma": "rma",
    "inh": "inh_office",
    "inh_office": "inh_office",
    "inh_mixed": "inh_office",
    "inh_open": "inh_office",
    # IMT-2020 (ITU-R M.2412) test environments built on the same channel models
    # PT: ambientes de teste IMT-2020 (ITU-R M.2412) construídos sobre os mesmos modelos de canal
    "imt2020_dense_urban": "uma",
    "imt2020_rural": "rma",
}


def canonical(name: str | None) -> str | None:
    """Canonical scenario name (``None`` if unknown/None).

    PT-BR: Nome canônico do cenário (``None`` se desconhecido/None).
    """
    if name is None:
        return None
    return ALIASES.get(str(name).lower())


def resolve(param: str | None, info: Any, default: str = "uma") -> str:
    """Scenario a component should use: its ``param`` if set, else ``info.scenario``, else
    ``default``.

    PT-BR: Cenário que um componente deve usar: o seu ``param`` se definido, senão ``info.scenario``, senão ``default``.
    """
    if param:
        return canonical(param) or param
    sc = canonical(getattr(info, "scenario", None)) if info is not None else None
    return sc or default
