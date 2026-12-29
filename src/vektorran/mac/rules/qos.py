"""Delay-aware rules (``docs/specs/schedulers.md`` §3, §3.2): M-LWDF, EXP/PF, EXP rule and
LOG rule.

Notation (per UE u): r_{u,b} bits/RB/slot, R̄_u EWMA throughput (bits/slot), W_u head-of-line
delay [s] (``ctx.hol_delay_s``), τ_u packet delay budget [s] and δ_u packet error rate of the
5QI (``ctx.qos.pdb_s``, ``ctx.qos.per``), d̄_u = EWMA of mean_b r_{u,b} kept by the rule
(``rate_tc_slots``). RT/NRT split by ``ctx.qos.is_rt``. Averages over "the other flows"
(χ in EXP/PF and EXP rule) are taken per serving cell over the eligible UEs the rule applies to.

``delay_signal="queue"`` replaces W_u by the queue length Q_u [bytes] and a_u by a_u/d̄_u
(the queue-based form of Sadiq et al.; an infinite full-buffer queue is capped at
``queue_cap_bytes``).

PT-BR: Regras sensíveis a atraso (``docs/specs/schedulers.md`` §3, §3.2): M-LWDF, EXP/PF, regra EXP e regra LOG.

Notação (por UE u): r_{u,b} bits/RB/slot, R̄_u vazão EWMA (bits/slot), W_u atraso de cabeça de fila [s]
(``ctx.hol_delay_s``), τ_u orçamento de atraso de pacote [s] e δ_u taxa de erro de pacote do 5QI
(``ctx.qos.pdb_s``, ``ctx.qos.per``), d̄_u = EWMA de mean_b r_{u,b} mantida pela regra (``rate_tc_slots``).
Separação RT/NRT por ``ctx.qos.is_rt``. As médias sobre "os outros fluxos" (χ em EXP/PF e na regra EXP) são
tomadas por célula servidora sobre os UEs elegíveis aos quais a regra se aplica.

``delay_signal="queue"`` substitui W_u pelo tamanho da fila Q_u [bytes] e a_u por a_u/d̄_u (a forma baseada em
fila de Sadiq et al.; uma fila infinita de buffer cheio é limitada a ``queue_cap_bytes``).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.base import RUNTIME_BASE, MetricScheduler
from vektorran.mac.rules import avg_slot, cell_mean, finite_metric, rate_slot

_EXP_CAP = 700.0  # exp(700) ~ 1e304: keeps the metric finite / PT: exp(700) ~ 1e304: mantém a métrica finita


class DelayRule(MetricScheduler):
    """Shared state/parameters of the delay-aware rules (not registered).

    PT-BR: Estado/parâmetros compartilhados das regras sensíveis a atraso (não registrado).
    """

    class Params(MetricScheduler.Params):
        eps: float = Field(
            1e-9,
            gt=0,
            description="Added to R̄ and d̄ (bits/slot).",
            json_schema_extra={"description_pt": "Somado a R̄ e a d̄ (bits/slot).", "unit": "bit"},
        )
        delay_signal: Literal["hol", "queue"] = Field(
            "hol",
            description="W = HOL delay or queue length Q.",
            json_schema_extra={"description_pt": "W = atraso HOL ou comprimento da fila Q."},
        )
        queue_cap_bytes: float = Field(
            1e9,
            gt=0,
            description="Cap for infinite queues (delay_signal=queue).",
            json_schema_extra={"description_pt": "Teto para filas infinitas (delay_signal=queue)."},
        )
        rate_tc_slots: float = Field(
            100.0,
            ge=1,
            description="EWMA constant of d̄ (mean expected rate).",
            json_schema_extra={"description_pt": "Constante da EWMA de d̄ (taxa média esperada)."},
        )
        min_pdb_s: float = Field(
            1e-4,
            gt=0,
            description="Lower clip of τ (avoids division by zero).",
            json_schema_extra={"description_pt": "Limite inferior de τ (evita divisão por zero)."},
        )

    params: Params
    supports_ue_weight = True
    runtime_params = RUNTIME_BASE | {"eps", "delay_signal", "queue_cap_bytes", "rate_tc_slots", "min_pdb_s"}

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self._dbar: np.ndarray | None = None

    def mean_rate(self, ctx: SlotContext) -> np.ndarray:
        """d̄_u [U] (bits/slot): EWMA of mean_b r_{u,b}, initialised with the first sample.

        PT-BR: d̄_u [U] (bits/slot): EWMA de mean_b r_{u,b}, inicializada com a primeira amostra.
        """
        cur = rate_slot(ctx).mean(axis=1) if ctx.info.n_rb else np.zeros(ctx.n_ues)
        cur = np.broadcast_to(cur, (ctx.n_ues,)).astype(float)
        d = getattr(self, "_dbar", None)
        if d is None or d.shape[0] != ctx.n_ues:
            d = cur.copy()
        else:
            a = 1.0 / self.params.rate_tc_slots
            d = (1.0 - a) * d + a * cur
        self._dbar = d
        return d

    def pdb(self, ctx: SlotContext) -> np.ndarray:
        return np.maximum(np.asarray(ctx.qos.pdb_s, dtype=float), self.params.min_pdb_s)

    def delay(self, ctx: SlotContext, a: np.ndarray, dbar: np.ndarray | None) -> np.ndarray:
        """a_u·W_u (or a_u/d̄_u·Q_u for ``delay_signal="queue"``) [U].

        PT-BR: a_u·W_u (ou a_u/d̄_u·Q_u para ``delay_signal="queue"``) [U].
        """
        p = self.params
        if p.delay_signal == "hol":
            return a * np.asarray(ctx.hol_delay_s, dtype=float)
        q = np.minimum(np.asarray(ctx.buffer_bytes, dtype=float), p.queue_cap_bytes)
        d = dbar if dbar is not None else self.mean_rate(ctx)
        return a / (d + p.eps) * q

    def pf(self, ctx: SlotContext) -> np.ndarray:
        return rate_slot(ctx) / (avg_slot(ctx) + self.params.eps)[:, None]


@register(
    "scheduler",
    "mlwdf",
    aliases=["m-lwdf"],
    summary="M-LWDF: RT UEs get a_u·W_u·r/R̄ with a_u = −ln(δ_u)/τ_u; NRT UEs get PF r/R̄.",
    description=(
        "Modified Largest Weighted Delay First. RT (qos.is_rt): M = a_u W_u r_{u,b}/R̄_u, "
        "a_u = −ln(δ_u)/τ_u (δ = PER, τ = PDB of the 5QI); NRT: M = r_{u,b}/R̄_u "
        "(set rt_only=false to weight every UE)."
    ),
    references=[
        "M. Andrews, K. Kumaran, K. Ramanan, A. Stolyar, P. Whiting, R. Vijayakumar, 'Providing quality "
        "of service over a shared wireless link', IEEE Commun. Mag. 39(2), 2001",
        "docs/specs/schedulers.md §3, §3.2",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"rt_only": False}, {"delay_signal": "queue", "rt_only": False}],
    summary_pt="M-LWDF: UEs RT recebem a_u·W_u·r/R̄ com a_u = −ln(δ_u)/τ_u; UEs NRT recebem PF r/R̄.",
)
class MLWDF(DelayRule):
    """a·W·r/R̄ (RT), r/R̄ (NRT).

    PT-BR: a·W·r/R̄ (RT), r/R̄ (NRT).
    """

    class Params(DelayRule.Params):
        rt_only: bool = Field(
            True,
            description="Apply the delay weight only to RT UEs (others: PF).",
            json_schema_extra={"description_pt": "Aplica o peso de atraso apenas aos UEs RT (demais: PF)."},
        )

    params: Params
    runtime_params = DelayRule.runtime_params | {"rt_only"}

    def metric(self, ctx: SlotContext) -> np.ndarray:
        p = self.params
        a = -np.log(np.clip(np.asarray(ctx.qos.per, dtype=float), 1e-300, 1.0)) / self.pdb(ctx)
        dbar = self.mean_rate(ctx)
        w = self.delay(ctx, a, dbar)
        rt = np.asarray(ctx.qos.is_rt, dtype=bool) if p.rt_only else np.ones(ctx.n_ues, dtype=bool)
        w = np.where(rt, w, 1.0)
        return finite_metric(self.pf(ctx) * w[:, None])


@register(
    "scheduler",
    "exp_pf",
    aliases=["exp/pf"],
    summary="EXP/PF: RT UEs get exp((a_u W_u − χ)/(1+√χ))·r/R̄ (χ = cell mean of a W over RT); NRT PF.",
    description=(
        "RT: M = exp((a_u W_u − χ)/(1 + √χ)) · r_{u,b}/R̄_u, a_u = −ln(δ_u)/τ_u, χ = mean of a_j W_j "
        "over the eligible RT UEs of the cell. NRT: M = r/R̄ (documented v1 simplification of the "
        "original w(t)/M(t) weight, docs/standards_check.md item 65)."
    ),
    references=[
        "J.-H. Rhee, J. M. Holtzman, D. K. Kim, 'Scheduling of real/non-real time services: adaptive "
        "EXP/PF algorithm', IEEE VTC 2003-Spring, doi:10.1109/VETECS.2003.1207583",
        "docs/specs/schedulers.md §3 (exp_pf)",
    ],
    status="tested",
    author="VektorRAN contributors",
    summary_pt=(
        "EXP/PF: UEs RT recebem exp((a_u W_u − χ)/(1+√χ))·r/R̄ (χ = média na célula de a W sobre os RT); NRT usam PF."
    ),
)
class ExpPF(DelayRule):
    """exp((aW − χ)/(1+√χ))·r/R̄ for RT, r/R̄ for NRT.

    PT-BR: exp((aW − χ)/(1+√χ))·r/R̄ para RT, r/R̄ para NRT.
    """

    def metric(self, ctx: SlotContext) -> np.ndarray:
        a = -np.log(np.clip(np.asarray(ctx.qos.per, dtype=float), 1e-300, 1.0)) / self.pdb(ctx)
        dbar = self.mean_rate(ctx)
        aw = self.delay(ctx, a, dbar)
        rt = np.asarray(ctx.qos.is_rt, dtype=bool)
        chi = cell_mean(aw, rt & ctx.eligible(), ctx.serving_cell, ctx.info.n_cells)
        x = np.minimum((aw - chi) / (1.0 + np.sqrt(chi)), _EXP_CAP)
        w = np.where(rt, np.exp(x), 1.0)
        return finite_metric(self.pf(ctx) * w[:, None])


@register(
    "scheduler",
    "exp_rule",
    summary="EXP rule: b_u·exp(a_u W_u / (c + mean(a W)^η))·r with b_u = 1/d̄_u.",
    description=(
        "M = b_u exp(a_u W_u / (c + χ̄^η)) r_{u,b}, χ̄ = (1/N) Σ_j a_j W_j over the eligible UEs of "
        "the cell, b_u = 1/d̄_u, a_u = a_coeff/τ_u with a_coeff ∈ [5, 10] (default 6), c = 1, "
        "η = 1/2 (Sadiq, Madan, Sampath 2009 §4.2.2; Piro et al. 2011 Tab. III). "
        "rt_only=true gives NRT UEs b_u·r instead."
    ),
    references=[
        "S. Shakkottai, A. L. Stolyar, 'Scheduling for multiple flows sharing a time-varying channel: "
        "the exponential rule', AMS Translations Series 2, vol. 207, 2002",
        "B. Sadiq, S. J. Baek, G. de Veciana, 'Delay-optimal opportunistic scheduling and approximations: "
        "the Log rule', IEEE/ACM ToN 19(2), 2011",
        "B. Sadiq, R. Madan, A. Sampath, 'Downlink scheduling for multiclass traffic in LTE', "
        "EURASIP J. Wireless Commun. Netw., 2009, §4.2.2",
        "G. Piro, L. A. Grieco, G. Boggia, R. Fortuna, P. Camarda, 'Two-level downlink scheduling for "
        "real-time multimedia services in LTE networks', IEEE Trans. Multimedia 13(5), 2011, Tab. III",
        "docs/specs/schedulers.md §3, §3.2",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"a_coeff": 10.0, "rt_only": True}, {"delay_signal": "queue"}],
    summary_pt="Regra EXP: b_u·exp(a_u W_u / (c + mean(a W)^η))·r com b_u = 1/d̄_u.",
)
class ExpRule(DelayRule):
    """b·exp(aW/(c + χ̄^η))·r.

    PT-BR: b·exp(aW/(c + χ̄^η))·r.
    """

    class Params(DelayRule.Params):
        a_coeff: float = Field(
            6.0,
            ge=0,
            description="a_u = a_coeff / τ_u (range 5..10, Sadiq et al. 2009).",
            json_schema_extra={"description_pt": "a_u = a_coeff / τ_u (faixa 5..10, Sadiq et al. 2009)."},
        )
        c: float = Field(
            1.0,
            gt=0,
            description="Constant c in the denominator.",
            json_schema_extra={"description_pt": "Constante c do denominador."},
        )
        eta: float = Field(
            0.5,
            ge=0,
            description="Exponent η of the mean weighted delay.",
            json_schema_extra={"description_pt": "Expoente η do atraso ponderado médio."},
        )
        rt_only: bool = Field(
            False,
            description="Apply the exponential weight only to RT UEs.",
            json_schema_extra={"description_pt": "Aplica o peso exponencial apenas aos UEs RT."},
        )

    params: Params
    runtime_params = DelayRule.runtime_params | {"a_coeff", "c", "eta", "rt_only"}

    def metric(self, ctx: SlotContext) -> np.ndarray:
        p = self.params
        a = p.a_coeff / self.pdb(ctx)
        dbar = self.mean_rate(ctx)
        aw = self.delay(ctx, a, dbar)
        app = np.asarray(ctx.qos.is_rt, dtype=bool) if p.rt_only else np.ones(ctx.n_ues, dtype=bool)
        chi = cell_mean(aw, app & ctx.eligible(), ctx.serving_cell, ctx.info.n_cells)
        x = np.minimum(aw / (p.c + chi**p.eta), _EXP_CAP)
        w = np.where(app, np.exp(x), 1.0) / (dbar + p.eps)
        return finite_metric(rate_slot(ctx) * w[:, None])


@register(
    "scheduler",
    "log_rule",
    summary="LOG rule: b_u·ln(c + a_u W_u)·r with b_u = 1/d̄_u, a_u = 5/τ_u, c = 1.1.",
    description=(
        "M = b_u ln(c + a_u W_u) r_{u,b}, b_u = 1/d̄_u, a_u = a_coeff/τ_u (default a_coeff = 5), "
        "c = 1.1 (Sadiq, Madan, Sampath 2009 §4.2.2; Piro et al. 2011 Tab. III). "
        "rt_only=true gives NRT UEs b_u·r instead."
    ),
    references=[
        "B. Sadiq, S. J. Baek, G. de Veciana, 'Delay-optimal opportunistic scheduling and approximations: "
        "the Log rule', IEEE/ACM ToN 19(2), 2011 (INFOCOM 2009)",
        "B. Sadiq, R. Madan, A. Sampath, 'Downlink scheduling for multiclass traffic in LTE', "
        "EURASIP J. Wireless Commun. Netw., 2009, §4.2.2",
        "G. Piro et al., 'Two-level downlink scheduling for real-time multimedia services in LTE "
        "networks', IEEE Trans. Multimedia 13(5), 2011, Tab. III",
        "docs/specs/schedulers.md §3, §3.2",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"rt_only": True}, {"delay_signal": "queue"}],
    summary_pt="Regra LOG: b_u·ln(c + a_u W_u)·r com b_u = 1/d̄_u, a_u = 5/τ_u, c = 1.1.",
)
class LogRule(DelayRule):
    """b·ln(c + aW)·r.

    PT-BR: b·ln(c + aW)·r.
    """

    class Params(DelayRule.Params):
        a_coeff: float = Field(
            5.0,
            ge=0,
            description="a_u = a_coeff / τ_u (Sadiq et al. 2009).",
            json_schema_extra={"description_pt": "a_u = a_coeff / τ_u (Sadiq et al. 2009)."},
        )
        c: float = Field(
            1.1,
            gt=1.0,
            description="Constant c (> 1 keeps the log positive).",
            json_schema_extra={"description_pt": "Constante c (> 1 mantém o log positivo)."},
        )
        rt_only: bool = Field(
            False,
            description="Apply the log weight only to RT UEs.",
            json_schema_extra={"description_pt": "Aplica o peso logarítmico apenas aos UEs RT."},
        )

    params: Params
    runtime_params = DelayRule.runtime_params | {"a_coeff", "c", "rt_only"}

    def metric(self, ctx: SlotContext) -> np.ndarray:
        p = self.params
        a = p.a_coeff / self.pdb(ctx)
        dbar = self.mean_rate(ctx)
        aw = self.delay(ctx, a, dbar)
        app = np.asarray(ctx.qos.is_rt, dtype=bool) if p.rt_only else np.ones(ctx.n_ues, dtype=bool)
        w = np.where(app, np.log(p.c + aw), 1.0) / (dbar + p.eps)
        return finite_metric(rate_slot(ctx) * w[:, None])
