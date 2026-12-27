"""Classic per-RB metric rules on :class:`vektorran.mac.base.MetricScheduler`
(``docs/specs/schedulers.md`` §3–4).

Modules:

* :mod:`.channel` — ``max_ci``, ``gpf``, ``alpha_fair``, ``bet`` (channel/fairness rules);
* :mod:`.qos` — ``mlwdf``, ``exp_pf``, ``exp_rule``, ``log_rule`` (delay-aware rules);
* :mod:`.fls` — ``fls`` (two-level frame scheduler);
* :mod:`.external` — ``score`` and ``weighted`` (external scores / weights: DRL hooks).

Unit convention inside the rules: rates and averages in **bits per slot**
(``r = ctx.bits_per_rb``, ``R̄ = ctx.avg_tput_bps · slot_duration_s``), as in the spec; every
metric only matters through its per-RB ordering, so the unit choice never changes a decision
for ratio rules and only rescales the others.

PT-BR: Regras clássicas de métrica por RB sobre :class:`vektorran.mac.base.MetricScheduler`
(``docs/specs/schedulers.md`` §3–4).

Módulos:

* :mod:`.channel` — ``max_ci``, ``gpf``, ``alpha_fair``, ``bet`` (regras de canal/justiça);
* :mod:`.qos` — ``mlwdf``, ``exp_pf``, ``exp_rule``, ``log_rule`` (regras sensíveis a atraso);
* :mod:`.fls` — ``fls`` (escalonador de quadro em dois níveis);
* :mod:`.external` — ``score`` e ``weighted`` (scores / pesos externos: hooks para DRL).

Convenção de unidades dentro das regras: taxas e médias em **bits por slot** (``r = ctx.bits_per_rb``,
``R̄ = ctx.avg_tput_bps · slot_duration_s``), como na especificação; toda métrica importa apenas pela sua ordenação por
RB, então a escolha de unidade nunca muda uma decisão nas regras de razão e reescala apenas as demais.
"""

from __future__ import annotations

import numpy as np

from vektorran.core.interfaces import SlotContext


def rate_slot(ctx: SlotContext) -> np.ndarray:
    """r_{u,b} [U,B] in bits per slot (LA estimate).

    PT-BR: r_{u,b} [U,B] em bits por slot (estimativa da LA).
    """
    return np.asarray(ctx.bits_per_rb, dtype=float)


def avg_slot(ctx: SlotContext) -> np.ndarray:
    """R̄_u [U] in bits per slot (framework EWMA).

    PT-BR: R̄_u [U] em bits por slot (EWMA do arcabouço).
    """
    return np.asarray(ctx.avg_tput_bps, dtype=float) * ctx.info.slot_duration_s


def cell_mean(values: np.ndarray, mask: np.ndarray, serving: np.ndarray, n_cells: int) -> np.ndarray:
    """[U] mean of ``values`` over the UEs of each UE's serving cell where ``mask`` holds
    (0 for cells without such UEs).

    PT-BR: [U] média de ``values`` sobre os UEs da célula servidora de cada UE onde ``mask`` vale (0 para células sem
    tais UEs).
    """
    w = np.asarray(mask, dtype=float)
    s = np.bincount(serving, weights=values * w, minlength=n_cells)
    n = np.bincount(serving, weights=w, minlength=n_cells)
    mean = np.divide(s, n, out=np.zeros(n_cells), where=n > 0)
    return mean[serving]


def finite_metric(m: np.ndarray) -> np.ndarray:
    """Replace NaN (e.g. ``0·inf``) by 0 so that a metric never contains NaN.

    PT-BR: Substitui NaN (p.ex. ``0·inf``) por 0 para que uma métrica nunca contenha NaN.
    """
    return np.where(np.isnan(m), 0.0, m)
