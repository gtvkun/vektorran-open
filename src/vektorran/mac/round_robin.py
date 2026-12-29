"""Time-domain round robin (reference/minimal component).

PT-BR: Round robin no domínio do tempo (componente de referência/mínimo).
"""

from __future__ import annotations

import numpy as np

from vektorran.core.interfaces import Allocation, SlotContext, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.base import RUNTIME_BASE, MetricScheduler


@register(
    "scheduler",
    "round_robin",
    aliases=["rr"],
    summary="Round robin in time: per cell, the eligible UE waiting longest gets the RBs.",
    references=["F. Capozzi et al., 'Downlink packet scheduling in LTE cellular networks', IEEE COMST 2013, §IV"],
    status="tested",
    author="VektorRAN contributors",
    summary_pt="Round robin no tempo: em cada célula, o UE elegível que espera há mais tempo recebe os RBs.",
)
class RoundRobin(MetricScheduler):
    """metric[u,b] = slots since UE u was last scheduled (buffer-aware trimming hands the
    remaining RBs to the next UEs in line).

    PT-BR: metric[u,b] = slots desde a última vez que o UE u foi escalonado (o trim com consciência de buffer passa os
    RBs restantes para os próximos UEs da fila).
    """

    runtime_params = RUNTIME_BASE  # the age metric is not a priority weight / PT: a idade não é um peso

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._age = np.zeros(info.n_ues, dtype=np.float64)

    def _ensure(self, n_u: int) -> None:
        if getattr(self, "_age", None) is None or self._age.shape[0] != n_u:
            self._age = np.zeros(n_u, dtype=np.float64)

    def metric(self, ctx: SlotContext) -> np.ndarray:
        self._ensure(ctx.n_ues)
        return self._age[:, None]

    def post_allocate(self, ctx: SlotContext, alloc: Allocation) -> None:
        self._ensure(ctx.n_ues)
        self._age += 1.0
        self._age[alloc.layers > 0] = 0.0
