"""Base class of the xApps (kind ``xapp``, ``docs/specs/oran.md`` §4).

An xApp is a registered component: its ``Params`` give the control period (``period_ms`` or ``period_slots``),
the granularity period and the report levels. The RIC calls, in this order:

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
``period_slots``), o período de granularidade e os níveis de relatório. O RIC chama, nesta ordem:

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

from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.oran.model import E2NodeInfo, KpmReport, KpmSubscription, RcControl

__all__ = ["XApp"]


class XApp(Component):
    """Base class of the xApps (module docstring); not registered itself.

    PT-BR: Classe base dos xApps (docstring do módulo); ela mesma não é registrada.
    """

    class Params(ParamsModel):
        period_ms: float = Field(
            100.0, gt=0, description="Control (= report) period.", json_schema_extra={"unit": "ms"}
        )
        period_slots: int | None = Field(None, ge=1, description="Control period in slots (overrides period_ms).")
        granularity_slots: int | None = Field(
            None, ge=1, description="Granularity period in slots (None = the control period); must divide it."
        )
        levels: list[Literal["cell", "slice", "ue"]] = Field(
            default_factory=lambda: ["cell", "slice", "ue"], min_length=1, description="Report levels."
        )

    params: Params

    #: Set by :meth:`start`. / PT: Definidos por :meth:`start`.
    node: E2NodeInfo
    period_slots: int
    report: KpmReport | None

    def start(self, node: E2NodeInfo) -> list[KpmSubscription]:
        """Store the node, resolve the period in slots and return the subscription of the parameters.

        PT-BR: Guarda o nó, converte o período em slots e devolve a assinatura dos parâmetros.
        """
        p = self.params
        self.node = node
        self.period_slots = int(p.period_slots or node.slots(p.period_ms))
        self.report = None
        return [KpmSubscription(self.period_slots, p.granularity_slots, tuple(p.levels))]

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
