"""External-decision schedulers: the hooks for DRL / LLM policies (``docs/specs/rl.md`` §4.1–4.2,
``docs/specs/schedulers.md`` §3 ``score`` / ``weighted``).

Both read their action from ``ctx.extra`` (key configurable) or from an attribute set by the
caller (``set_scores`` / ``set_weights``), so an RL environment can materialize an action
through the full :class:`MetricScheduler` pipeline (eligibility, HARQ, buffer, LA). With the
**neutral action** both reproduce ``proportional_fair``:

* ``score`` with ``score_map="pf_mult"`` and a = 0 → M = PF · exp(0) = PF (bit-identical);
* ``weighted`` with w = (1, −1, 0, …) → log M = log r − log(R̄+ε), the logarithm of PF
  (identical decisions).

PT-BR: Escalonadores por decisão externa: os ganchos para políticas DRL / LLM (``docs/specs/rl.md`` §4.1–4.2,
``docs/specs/schedulers.md`` §3 ``score`` / ``weighted``).

Ambos leem a ação de ``ctx.extra`` (chave configurável) ou de um atributo definido pelo chamador
(``set_scores`` / ``set_weights``), de modo que um ambiente de RL pode materializar uma ação pelo pipeline
completo de :class:`MetricScheduler` (elegibilidade, HARQ, buffer, LA). Com a **ação neutra** ambos reproduzem
``proportional_fair``:

* ``score`` com ``score_map="pf_mult"`` e a = 0 → M = PF · exp(0) = PF (idêntico bit a bit);
* ``weighted`` com w = (1, −1, 0, …) → log M = log r − log(R̄+ε), o logaritmo do PF (decisões idênticas).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SlotContext, SystemInfo
from vektorran.core.registry import register
from vektorran.mac.proportional_fair import ProportionalFair


@register(
    "scheduler",
    "score",
    summary="External scores per UE or per (UE,RB) (DRL action), mapped to the metric; a=0 → PF exactly.",
    description=(
        "score_map='pf_mult' (default): M[u,b] = (r_{u,b}/(R̄_u+ε)) · exp(κ·a_u[,b]) — the agent modulates "
        "PF; a = 0 reproduces proportional_fair bit for bit. score_map='raw': M = a (the agent is the "
        "whole rule). Scores come from ctx.action (v1.1), else ctx.extra[score_key] (compat), else set_scores(); "
        "shape [U] or [U,B]; "
        "missing scores mean the neutral action (PF). NaN scores raise ValueError."
    ),
    references=[
        "docs/specs/rl.md §4.1 (scores action, pf_mult mapping)",
        "T. P. Lillicrap et al., 'Continuous control with deep reinforcement learning' (DDPG), ICLR 2016",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"score_map": "raw"}, {"kappa": 1.0, "clip": False}],
    summary_pt="Escores externos por UE ou por (UE,RB) (ação de DRL), mapeados na métrica; a=0 → exatamente PF.",
)
class ScoreScheduler(ProportionalFair):
    """PF modulated by external scores (or raw scores as the metric).

    PT-BR: PF modulado por pontuações externas (ou pontuações brutas como métrica).
    """

    class Params(ProportionalFair.Params):
        score_map: Literal["pf_mult", "raw"] = Field(
            "pf_mult",
            description="How scores become the metric.",
            json_schema_extra={"description_pt": "Como os escores se tornam a métrica."},
        )
        kappa: float = Field(
            3.0,
            ge=0,
            description="Gain κ of exp(κ·a) in pf_mult.",
            json_schema_extra={"description_pt": "Ganho κ de exp(κ·a) em pf_mult."},
        )
        clip: bool = Field(
            True,
            description="Clip scores to [-1, 1] (tanh actor domain).",
            json_schema_extra={"description_pt": "Limita os escores a [-1, 1] (domínio de um ator tanh)."},
        )
        score_key: str = Field(
            "scores",
            description="Key of the scores in ctx.extra.",
            json_schema_extra={"description_pt": "Chave dos escores em ctx.extra."},
        )

    params: Params
    #: ``score_map="raw"`` gives a signed metric, so a multiplicative UE weight is not a priority.
    # PT: ``score_map="raw"`` produz uma métrica com sinal; um peso multiplicativo por UE não é uma prioridade.
    supports_ue_weight = False

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.scores: np.ndarray | None = None

    def set_scores(self, scores: np.ndarray | None) -> None:
        """Scores [U] or [U,B] for the next ``allocate`` (``ctx.extra`` has precedence).

        PT-BR: Pontuações [U] ou [U,B] para o próximo ``allocate`` (``ctx.extra`` tem precedência).
        """
        self.scores = None if scores is None else np.asarray(scores, dtype=float)

    def _action(self, ctx: SlotContext) -> np.ndarray | None:
        a = getattr(ctx, "action", None)
        if a is None and ctx.extra:
            a = ctx.extra.get(self.params.score_key)
        if a is None:
            a = getattr(self, "scores", None)
        if a is None:
            return None
        a = np.asarray(a, dtype=float)
        if a.ndim == 1:
            a = a[:, None]
        if a.shape[0] != ctx.n_ues or a.shape[1] not in (1, ctx.info.n_rb):
            raise ValueError(f"scores must be [U] or [U,B] = [{ctx.n_ues},{ctx.info.n_rb}], got {a.shape}")
        if np.isnan(a).any():
            raise ValueError("scores contain NaN")
        return np.clip(a, -1.0, 1.0) if self.params.clip else a

    def metric(self, ctx: SlotContext) -> np.ndarray:
        pf = super().metric(ctx)
        a = self._action(ctx)
        if a is None:
            return pf
        if self.params.score_map == "raw":
            return np.broadcast_to(a, pf.shape)
        return pf * np.exp(self.params.kappa * a)


#: Feature order of :class:`WeightedRuleScheduler` (all positive; see ``rl.md`` §4.2).
# PT: Ordem dos atributos de :class:`WeightedRuleScheduler` (todos positivos; ver ``rl.md`` §4.2).
FEATURES: tuple[str, ...] = ("rate", "avg_tput", "hol", "buffer", "inv_pdb", "priority", "neg_log_per")


@register(
    "scheduler",
    "weighted",
    summary="Log-linear metric of features with external weights (DRL/LLM action); w=(1,−1,0,…) → PF.",
    description=(
        "log M[u,b] = Σ_k w_k log f_k(u,b) with positive features f = (r_{u,b} [bit/s], R̄_u+ε [bit/s], "
        "W_u + w0 [s], Q_u + q0 [bit], 1/τ_u [1/s], (100 − priority_u)/100 + 1e-3, −ln δ_u). "
        "Examples: (1,−1,0,…) = PF; (1,0,…) = Max C/I; (0,−1,0,…) = BET; (1,−1,1,0,0,0,1) = M-LWDF "
        "(applied to all UEs). Weights come from ctx.action (v1.1), else ctx.extra[weights_key] (compat), "
        "else set_weights(), else the `weights` parameter; shape [F] or [U,F]. The metric returned is log M."
    ),
    references=[
        "docs/specs/rl.md §4.2 (metric_weights action)",
        "I.-S. Comşa et al., 'Towards 5G: a reinforcement learning-based scheduling solution for data "
        "traffic management', IEEE TNSM 15(4):1661–1675, 2018, doi:10.1109/TNSM.2018.2863563",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"weights": [1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0]}, {"weights": [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}],
    summary_pt="Métrica log-linear de features com pesos externos (ação de DRL/LLM); w=(1,−1,0,…) → PF.",
)
class WeightedRuleScheduler(ProportionalFair):
    """log M = Σ_k w_k log f_k.

    PT-BR: log M = Σ_k w_k log f_k.
    """

    class Params(ProportionalFair.Params):
        weights: list[float] = Field(
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            description=f"Default weights over features {FEATURES}.",
            json_schema_extra={
                "description_pt": (
                    "Pesos padrão sobre as features ('rate', 'avg_tput', 'hol', 'buffer', "
                    "'inv_pdb', 'priority', 'neg_log_per')."
                )
            },
        )
        hol_offset_s: float = Field(
            1e-3,
            gt=0,
            description="w0 added to the HOL delay.",
            json_schema_extra={"description_pt": "w0 somado ao atraso HOL.", "unit": "s"},
        )
        buffer_offset_bits: float = Field(
            1.0,
            gt=0,
            description="q0 added to the queue.",
            json_schema_extra={"description_pt": "q0 somado à fila.", "unit": "bit"},
        )
        buffer_cap_bits: float = Field(
            1e12,
            gt=0,
            description="Cap of infinite (full-buffer) queues.",
            json_schema_extra={"description_pt": "Teto das filas infinitas (buffer cheio)."},
        )
        weights_key: str = Field(
            "weights",
            description="Key of the weights in ctx.extra.",
            json_schema_extra={"description_pt": "Chave dos pesos em ctx.extra."},
        )

    params: Params
    #: The log-linear metric is not a positive priority (NaN mapped to -1e100): no multiplicative UE weight.
    # PT: A métrica log-linear não é uma prioridade positiva (NaN vira -1e100): sem peso multiplicativo por UE.
    supports_ue_weight = False

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.weights: np.ndarray | None = None

    def set_weights(self, w: np.ndarray | None) -> None:
        self.weights = None if w is None else np.asarray(w, dtype=float)

    def _w(self, ctx: SlotContext) -> np.ndarray:
        w = getattr(ctx, "action", None)
        if w is None and ctx.extra:
            w = ctx.extra.get(self.params.weights_key)
        if w is None:
            w = getattr(self, "weights", None)
        if w is None:
            w = self.params.weights
        w = np.asarray(w, dtype=float)
        if w.shape[-1] != len(FEATURES) or w.ndim > 2 or (w.ndim == 2 and w.shape[0] != ctx.n_ues):
            raise ValueError(f"weights must be [F] or [U,F] with F={len(FEATURES)}, got {w.shape}")
        if np.isnan(w).any():
            raise ValueError("weights contain NaN")
        return w

    def log_features(self, ctx: SlotContext) -> list[np.ndarray]:
        """log f_k, each broadcastable to [U,B] (rate is [U,B], the others [U,1]).

        PT-BR: log f_k, cada um difundível para [U,B] (a taxa é [U,B], os outros [U,1]).
        """
        p = self.params
        with np.errstate(divide="ignore"):
            lr = np.log(np.asarray(ctx.rate_rb_bps, dtype=float))
        lr = np.where(np.isneginf(lr), -1e100, lr)  # r = 0: lowest priority, still allowed
        # PT: r = 0: prioridade mínima, ainda permitido
        q = ctx.qos
        cols = [
            np.log(ctx.avg_tput_bps + p.eps_bps),
            np.log(np.asarray(ctx.hol_delay_s, dtype=float) + p.hol_offset_s),
            np.log(np.minimum(np.asarray(ctx.buffer_bits, dtype=float), p.buffer_cap_bits) + p.buffer_offset_bits),
            -np.log(np.maximum(np.asarray(q.pdb_s, dtype=float), 1e-6)),
            np.log((100.0 - np.asarray(q.priority, dtype=float)) / 100.0 + 1e-3),
            np.log(-np.log(np.clip(np.asarray(q.per, dtype=float), 1e-300, 1.0 - 1e-12))),
        ]
        return [lr] + [c[:, None] for c in cols]

    def metric(self, ctx: SlotContext) -> np.ndarray:
        w = self._w(ctx)
        w = w[:, :, None] if w.ndim == 2 else w[None, :, None]  # [1|U, F, 1]
        feats = self.log_features(ctx)
        out = np.zeros((ctx.n_ues, ctx.info.n_rb))
        for k, f in enumerate(feats):
            wk = w[:, k]
            if np.any(wk != 0):
                out = out + wk * f
        return np.where(np.isnan(out), -1e100, out)
