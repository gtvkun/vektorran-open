"""Proportional fair (reference/minimal component).

metric[u,b] = r[u,b]^α / (R̄[u] + ε)^β with r = ``ctx.rate_rb_bps`` (CSI/LA estimate) and
R̄ = ``ctx.avg_tput_bps``, the EWMA kept by the framework
(Jalali, Padovani, Pankaj, IEEE VTC 2000; α=β=1 is classic PF; ``schedulers.md`` §3 ``gpf``).

PT-BR: Proportional fair (componente de referência/mínimo).

metric[u,b] = r[u,b]^α / (R̄[u] + ε)^β com r = ``ctx.rate_rb_bps`` (estimativa de CSI/LA) e
R̄ = ``ctx.avg_tput_bps``, a EWMA mantida pelo arcabouço (Jalali, Padovani, Pankaj, IEEE VTC 2000; α=β=1 é o
PF clássico; ``schedulers.md`` §3 ``gpf``).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext
from vektorran.core.registry import register
from vektorran.mac.base import RUNTIME_BASE, MetricScheduler


@register(
    "scheduler",
    "proportional_fair",
    aliases=["pf"],
    summary="Proportional fair: estimated rate per RB over the framework EWMA throughput.",
    references=["A. Jalali, R. Padovani, R. Pankaj, 'Data throughput of CDMA-HDR ...', IEEE VTC2000-Spring"],
    status="tested",
    author="VektorRAN contributors",
    examples=[{}, {"alpha": 1.0, "beta": 2.0}, {"buffer_aware": False}],
    summary_pt="Proportional fair: taxa estimada por RB dividida pela vazão EWMA do framework.",
)
class ProportionalFair(MetricScheduler):
    """Generalized PF with exponents α (rate) and β (average).

    PT-BR: PF generalizado com expoentes α (taxa) e β (média).
    """

    class Params(MetricScheduler.Params):
        alpha: float = Field(
            1.0,
            ge=0,
            description="Exponent of the instantaneous rate.",
            json_schema_extra={"description_pt": "Expoente da taxa instantânea."},
        )
        beta: float = Field(
            1.0,
            ge=0,
            description="Exponent of the average throughput.",
            json_schema_extra={"description_pt": "Expoente da vazão média."},
        )
        eps_bps: float = Field(
            1e-9,
            gt=0,
            description="Added to R̄ to avoid division by zero.",
            json_schema_extra={"description_pt": "Somado a R̄ para evitar divisão por zero."},
        )

    params: Params
    supports_ue_weight = True
    runtime_params = RUNTIME_BASE | {"alpha", "beta", "eps_bps"}

    def metric(self, ctx: SlotContext) -> np.ndarray:
        p = self.params
        rate = ctx.rate_rb_bps
        if p.alpha != 1.0:
            rate = rate**p.alpha
        avg = ctx.avg_tput_bps + p.eps_bps
        if p.beta != 1.0:
            avg = avg**p.beta
        return rate / avg[:, None]
