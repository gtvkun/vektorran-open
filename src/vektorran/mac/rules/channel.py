"""Channel / fairness rules (``docs/specs/schedulers.md`` §3): Max C/I, generalized PF,
α-fair gradient and Blind Equal Throughput.

Notation: r_{u,b} = estimated bits per RB per slot, R̄_u = framework EWMA throughput
(bits per slot), ε = ``eps`` (avoids division by zero).

PT-BR: Regras de canal / justiça (``docs/specs/schedulers.md`` §3): Max C/I, PF generalizado, gradiente α-fair e Blind
Equal Throughput.

Notação: r_{u,b} = bits estimados por RB por slot, R̄_u = vazão EWMA do arcabouço (bits por slot), ε = ``eps``
(evita divisão por zero).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext
from vektorran.core.registry import register
from vektorran.mac.base import RUNTIME_BASE, MetricScheduler
from vektorran.mac.proportional_fair import ProportionalFair
from vektorran.mac.rules import avg_slot, rate_slot


@register(
    "scheduler",
    "max_ci",
    aliases=["maxci", "max_c/i", "max_rate"],
    summary="Max C/I (max rate): each RB goes to the UE with the largest estimated rate.",
    description=(
        "M[u,b] = r_{u,b} (bits/RB/slot from the link adaptation). Maximizes the estimated sum "
        "rate of the slot (per RB, with one MCS per RB estimate); ignores fairness."
    ),
    references=[
        "R. Knopp, P. A. Humblet, 'Information capacity and power control in single-cell multiuser "
        "communications', IEEE ICC 1995",
        "docs/specs/schedulers.md §3 (max_ci)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"buffer_aware": False}],
    summary_pt="Max C/I (taxa máxima): cada RB vai para o UE com a maior taxa estimada.",
)
class MaxCI(MetricScheduler):
    """M[u,b] = r_{u,b}.

    PT-BR: M[u,b] = r_{u,b}.
    """

    supports_ue_weight = True
    runtime_params = RUNTIME_BASE

    def metric(self, ctx: SlotContext) -> np.ndarray:
        return rate_slot(ctx)


@register(
    "scheduler",
    "gpf",
    summary="Generalized proportional fair: r^α / R̄^β (α=β=1 → PF, β=0 → Max C/I).",
    description=(
        "M[u,b] = r_{u,b}^α / (R̄_u + ε)^β with r in bit/s and R̄ the framework EWMA (bit/s). "
        "Same implementation as `proportional_fair`, registered under the spec name `gpf`."
    ),
    references=[
        "C. Wengerter, J. Ohlhorst, A. G. E. von Elbwart, 'Fairness and throughput analysis for "
        "generalized proportional fair frequency scheduling in OFDMA', IEEE VTC 2005-Spring",
        "docs/specs/schedulers.md §3 (gpf)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"alpha": 1.0, "beta": 0.0}, {"alpha": 2.0, "beta": 1.0}],
    summary_pt="Proportional fair generalizado: r^α / R̄^β (α=β=1 → PF, β=0 → Max C/I).",
)
class GeneralizedPF(ProportionalFair):
    """r^α / (R̄+ε)^β.

    PT-BR: r^α / (R̄+ε)^β.
    """


@register(
    "scheduler",
    "alpha_fair",
    summary="α-fair gradient rule: r · R̄^(−α) (α=0 Max C/I, α=1 PF, α→∞ max-min).",
    description=(
        "M[u,b] = r_{u,b} · (R̄_u + ε)^(−α), the gradient of the α-fair utility "
        "U_α(R̄) = R̄^(1−α)/(1−α) (log for α=1), in bits per slot."
    ),
    references=[
        "J. Mo, J. Walrand, 'Fair end-to-end window-based congestion control', IEEE/ACM ToN 8(5), 2000",
        "A. L. Stolyar, 'On the asymptotic optimality of the gradient scheduling algorithm for "
        "multiuser throughput allocation', Operations Research 53(1), 2005",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"alpha": 0.0}, {"alpha": 2.0}],
    summary_pt="Regra de gradiente α-fair: r · R̄^(−α) (α=0 Max C/I, α=1 PF, α→∞ max-min).",
)
class AlphaFair(MetricScheduler):
    """r · (R̄+ε)^(−α).

    PT-BR: r · (R̄+ε)^(−α).
    """

    class Params(MetricScheduler.Params):
        alpha: float = Field(
            1.0,
            ge=0,
            le=100,
            description="Fairness exponent α of the utility.",
            json_schema_extra={"description_pt": "Expoente de justiça α da utilidade."},
        )
        eps: float = Field(
            1e-9,
            gt=0,
            description="Added to R̄ (bits/slot).",
            json_schema_extra={"description_pt": "Somado a R̄ (bits/slot).", "unit": "bit"},
        )

    params: Params
    supports_ue_weight = True
    runtime_params = RUNTIME_BASE | {"alpha", "eps"}

    def metric(self, ctx: SlotContext) -> np.ndarray:
        p = self.params
        w = (avg_slot(ctx) + p.eps) ** (-p.alpha)
        return rate_slot(ctx) * w[:, None]


@register(
    "scheduler",
    "bet",
    summary="Blind Equal Throughput: the UE with the lowest average throughput gets the RBs.",
    description="M[u,b] = 1 / (R̄_u + ε) (channel-blind; equalizes throughput, PF with constant r).",
    references=[
        "F. Capozzi, G. Piro, L. A. Grieco, G. Boggia, P. Camarda, 'Downlink packet scheduling in LTE "
        "cellular networks: key design issues and a survey', IEEE COMST 15(2), 2013, §IV-B",
    ],
    status="tested",
    author="VektorRAN contributors",
    summary_pt="Blind Equal Throughput: o UE com a menor vazão média recebe os RBs.",
)
class BlindEqualThroughput(MetricScheduler):
    """1 / (R̄+ε).

    PT-BR: 1 / (R̄+ε).
    """

    class Params(MetricScheduler.Params):
        eps: float = Field(
            1e-9,
            gt=0,
            description="Added to R̄ (bits/slot).",
            json_schema_extra={"description_pt": "Somado a R̄ (bits/slot).", "unit": "bit"},
        )

    params: Params
    supports_ue_weight = True
    runtime_params = RUNTIME_BASE | {"eps"}

    def metric(self, ctx: SlotContext) -> np.ndarray:
        return (1.0 / (avg_slot(ctx) + self.params.eps))[:, None]
