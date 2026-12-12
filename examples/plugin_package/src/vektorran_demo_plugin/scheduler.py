"""scheduler/pf_min_rate — proportional fair with a minimum-rate boost.

metric[u,b] = r[u,b] / R̄[u] · (1 + k · max(0, R_min − R̄[u]) / R_min)

UEs whose average throughput R̄ (the framework EWMA) is below ``min_rate_bps`` get their PF
metric multiplied by up to (1 + k). With k = 0 this is proportional fair exactly.

PT-BR: scheduler/pf_min_rate — proportional fair com reforço de taxa mínima.

Fórmula acima. UEs cuja vazão média R̄ (a EWMA do framework) está abaixo de ``min_rate_bps`` têm a sua métrica PF
multiplicada por até (1 + k). Com k = 0 é exatamente proportional fair.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext
from vektorran.core.registry import register
from vektorran.mac.proportional_fair import ProportionalFair


@register(
    "scheduler",
    "pf_min_rate",
    summary="PF with a boost (up to 1 + k) for UEs whose average rate is below min_rate_bps.",
    references=[
        "A. Jalali, R. Padovani, R. Pankaj, 'Data throughput of CDMA-HDR ...', IEEE VTC2000-Spring",
    ],
    author="vektorran-demo-plugin",
    status="experimental",
    examples=[{}, {"k": 0.0}, {"min_rate_bps": 2e6, "k": 10.0}],
)
class PfMinRate(ProportionalFair):
    """Proportional fair with a minimum-rate boost (example plugin).

    PT-BR: Proportional fair com reforço de taxa mínima (plugin de exemplo).
    """

    class Params(ProportionalFair.Params):
        min_rate_bps: float = Field(
            1e6, gt=0, description="Target minimum average rate R_min.", json_schema_extra={"unit": "bit/s"}
        )
        k: float = Field(4.0, ge=0, description="Maximum extra weight for a UE at zero average rate.")

    def metric(self, ctx: SlotContext) -> np.ndarray:
        p = self.params
        deficit = np.clip((p.min_rate_bps - ctx.avg_tput_bps) / p.min_rate_bps, 0.0, 1.0)  # [U]
        return super().metric(ctx) * (1.0 + p.k * deficit)[:, None]
