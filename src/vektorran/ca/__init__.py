"""Carrier aggregation (CA), ``docs/specs/carrier_aggregation.md``.

* :mod:`~vektorran.ca.path` — :class:`~vektorran.ca.path.CarrierAggregationPath`, the engine helper that runs
  the secondary component carriers (SCells) next to the PCell of :class:`~vektorran.core.engine.Simulator`:
  per-CC large scale (pathloss at the CC frequency), small-scale fading, CSI, link adaptation, HARQ entity,
  scheduler and TB pipeline over one shared traffic buffer per UE; the aggregated slot report;
* :mod:`~vektorran.ca.metrics` — metric ``carrier_aggregation`` (per-CC and aggregated KPIs).

Nothing here is imported unless a scenario has a ``carriers:`` section (or the metric is asked for).

PT-BR: Agregação de portadoras (CA), ``docs/specs/carrier_aggregation.md``.

* :mod:`~vektorran.ca.path` — :class:`~vektorran.ca.path.CarrierAggregationPath`, o auxiliar do motor que executa as
  portadoras componentes secundárias (SCells) ao lado da PCell do :class:`~vektorran.core.engine.Simulator`: grande
  escala por CC (perda de percurso na frequência da CC), desvanecimento de pequena escala, CSI, adaptação de
  enlace, entidade HARQ, escalonador e pipeline de TB sobre um buffer de tráfego compartilhado por UE; o relatório de
  slot agregado;
* :mod:`~vektorran.ca.metrics` — métrica ``carrier_aggregation`` (KPIs por CC e agregados).

Nada aqui é importado a menos que um cenário tenha uma seção ``carriers:`` (ou que a métrica seja pedida).
"""
