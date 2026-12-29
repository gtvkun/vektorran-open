"""Base class of the xApps (kind ``xapp``, ``docs/specs/oran.md`` §4).

An xApp is a registered component: its ``Params`` give the control period (``period_ms`` or ``period_slots``),
the granularity period, the report levels, the E2 node(s) it subscribes to (``nodes``, used with
``oran.node_scope: per_gnb``) and its ``priority`` (used with ``oran.conflict: priority``). The RIC calls, in this
order:

1. ``bind(layout)`` and ``reset(info)`` (as for every component), then :meth:`XApp.start` with the
   :class:`~vektorran.oran.model.E2NodeInfo` — it returns the KPM subscriptions (by default one, from the
   parameters);
2. at the end of every report period, :meth:`XApp.on_indication` with the
   :class:`~vektorran.oran.model.KpmReport` (the default implementation stores it in ``self.report`` and calls
   :meth:`XApp.on_report`);
3. right after, :meth:`XApp.control`, which returns zero or more RC-style controls; the RIC validates them and
   applies them after the configured control delay.

Write an xApp by subclassing :class:`XApp` and overriding :meth:`on_report` and :meth:`control`; register it with
``@register("xapp", "my_xapp", summary=...)`` to use it from YAML (``oran.xapps``).

PT-BR: Classe base dos xApps (kind ``xapp``, ``docs/specs/oran.md`` §4).

Um xApp é um componente registrado: os seus ``Params`` definem o período de controle (``period_ms`` ou
``period_slots``), o período de granularidade, os níveis de relatório, o(s) nó(s) E2 que ele assina (``nodes``,
usado com ``oran.node_scope: per_gnb``) e a sua prioridade ``priority`` (usada com ``oran.conflict: priority``). O
RIC chama, nesta ordem:

1. ``bind(layout)`` e ``reset(info)`` (como para todo componente) e depois :meth:`XApp.start` com o
   :class:`~vektorran.oran.model.E2NodeInfo` — que devolve as assinaturas KPM (por padrão uma, a partir dos
   parâmetros);
2. ao fim de cada período de relatório, :meth:`XApp.on_indication` com o
   :class:`~vektorran.oran.model.KpmReport` (a implementação padrão o guarda em ``self.report`` e chama
   :meth:`XApp.on_report`);
3. logo em seguida, :meth:`XApp.control`, que devolve zero ou mais controles no estilo RC; o RIC os valida e os
   aplica após o atraso de controle configurado.

Para escrever um xApp, crie uma subclasse de :class:`XApp` e sobrescreva :meth:`on_report` e :meth:`control`;
registre-a com ``@register("xapp", "meu_xapp", summary=...)`` para usá-la a partir do YAML (``oran.xapps``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.oran.model import E2NodeInfo, KpmReport, KpmSubscription, RcControl, normalize_nodes

__all__ = ["XApp"]


ReportLevel = Literal["cell", "slice", "ue"]


def report_levels(*names: ReportLevel) -> list[ReportLevel]:
    """Typed list of KPM report levels (default factory of the ``levels`` parameter).

    PT-BR: Lista tipada de níveis de relatório KPM (fábrica padrão do parâmetro ``levels``).
    """
    return list(names)


class XApp(Component):
    """Base class of the xApps (module docstring); not registered itself.

    PT-BR: Classe base dos xApps (docstring do módulo); ela mesma não é registrada.
    """

    class Params(ParamsModel):
        period_ms: float = Field(
            100.0,
            gt=0,
            description="Control (= report) period.",
            json_schema_extra={"description_pt": "Período de controle (= de relatório).", "unit": "ms"},
        )
        period_slots: int | None = Field(
            None,
            ge=1,
            description="Control period in slots (overrides period_ms).",
            json_schema_extra={"description_pt": "Período de controle em slots (substitui period_ms)."},
        )
        granularity_slots: int | None = Field(
            None,
            ge=1,
            description="Granularity period in slots (None = the control period); must divide it.",
            json_schema_extra={
                "description_pt": "Período de granularidade em slots (None = o período de controle); deve dividi-lo."
            },
        )
        levels: list[Literal["cell", "slice", "ue"]] = Field(
            default_factory=lambda: report_levels("cell", "slice", "ue"),
            min_length=1,
            description="Report levels.",
        )
        nodes: int | list[int] | None = Field(
            None,
            description=(
                "E2 node(s) subscribed to: None = the whole RAN, an id or a list of ids "
                "(with oran.node_scope: per_gnb the id of a node is its gNB / site index)."
            ),
            json_schema_extra={
                "description_pt": (
                    "Nó(s) E2 da assinatura (subscription): None = toda a RAN, um id ou uma lista de ids (com "
                    "oran.node_scope: per_gnb, o id de um nó é o índice do seu gNB / site)."
                )
            },
        )
        priority: int = Field(
            0,
            description="Priority in conflicts with other xApps (oran.conflict: priority).",
            json_schema_extra={"description_pt": "Prioridade em conflitos com outras xApps (oran.conflict: priority)."},
        )

        @field_validator("nodes", mode="before")
        @classmethod
        def _nodes(cls, v: Any) -> Any:
            # Strict: runs before pydantic's coercion, so True, 1.0 and "1" are rejected.
            # PT: Estrito: roda antes da coerção do pydantic; True, 1.0 e "1" são rejeitados.
            ids = normalize_nodes(v)
            if ids is None:
                return None
            return ids[0] if isinstance(v, (int, np.integer)) else list(ids)

    params: Params

    #: Set by :meth:`start`. / PT: Definidos por :meth:`start`.
    node: E2NodeInfo
    period_slots: int
    report: KpmReport | None

    def start(self, node: E2NodeInfo) -> list[KpmSubscription]:
        """Store the view of the subscribed node(s) (``node.select(params.nodes)``: the whole RAN by default),
        resolve the period in slots and return the subscription of the parameters.

        PT-BR: Guarda a visão do(s) nó(s) assinado(s) (``node.select(params.nodes)``: a RAN inteira por padrão),
        converte o período em slots e devolve a assinatura dos parâmetros.
        """
        p = self.params
        nodes = getattr(p, "nodes", None)
        self.node = node.select(nodes)
        self.period_slots = int(p.period_slots or node.slots(p.period_ms))
        self.report = None
        return [KpmSubscription(self.period_slots, p.granularity_slots, tuple(p.levels), node=nodes)]

    def on_indication(self, indication: Any) -> None:
        """Store a KPM report in ``self.report`` and pass it to :meth:`on_report`.

        PT-BR: Guarda um relatório KPM em ``self.report`` e o repassa a :meth:`on_report`.
        """
        if isinstance(indication, KpmReport):
            self.report = indication
            self.on_report(indication)

    def on_report(self, report: KpmReport) -> None:
        """Hook: a new KPM report (default: nothing).

        PT-BR: Gancho: um novo relatório KPM (padrão: nada).
        """

    def control(self) -> Sequence[RcControl]:
        """Controls decided after the last report (default: none).

        PT-BR: Controles decididos após o último relatório (padrão: nenhum).
        """
        return []
