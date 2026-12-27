"""Public API of LLM-evolved scheduling metrics (``docs/specs/llm_design.md`` §3).

An evolved program is a plain function ``metric(v: MetricView) -> scores`` (larger wins). The loop
(:mod:`vektorran.llm.evolve`) appends a small, fixed wrapper that registers it as a scheduler::

    from vektorran.core.registry import register
    from vektorran.llm.program import CandidateScheduler

    @register("scheduler", "llm_xxxx", summary="...", status="experimental")
    class LlmCandidate(CandidateScheduler):
        def score(self, v):
            return metric(v)

This is the only module of :mod:`vektorran.llm` that generated code may import (the static check of
``vektorran.mcp.sandbox`` denies the others). :class:`CandidateScheduler` is a
:class:`~vektorran.mac.base.MetricScheduler`: HARQ retransmissions, eligibility, buffer-aware trimming
and link adaptation stay in the framework, so a program only decides *who gets which RB*.

PT-BR: API pública das métricas de escalonamento evoluídas por LLM (``docs/specs/llm_design.md`` §3).

Um programa evoluído é uma função simples ``metric(v: MetricView) -> scores`` (a maior vence). O laço
(:mod:`vektorran.llm.evolve`) acrescenta um wrapper pequeno e fixo que a registra como escalonador (exemplo
acima). Este é o único módulo de :mod:`vektorran.llm` que código gerado pode importar (a verificação estática de
``vektorran.mcp.sandbox`` nega os outros). :class:`CandidateScheduler` é um
:class:`~vektorran.mac.base.MetricScheduler`: retransmissões HARQ, elegibilidade, corte por buffer e adaptação de
enlace ficam no arcabouço, então um programa decide apenas *quem recebe qual RB*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vektorran.core.interfaces import SlotContext
from vektorran.mac.base import MetricScheduler

__all__ = ["CandidateScheduler", "MetricView", "metric_view"]


@dataclass(frozen=True)
class MetricView:
    """Read-only view of a slot given to ``metric(v)`` (arrays are copies, marked read-only).

    ``U`` = number of UEs, ``B`` = number of resource blocks. Units: bit/s, bits, seconds, dB.

    PT-BR: Visão somente leitura de um slot entregue a ``metric(v)`` (os arrays são cópias marcadas como somente
    leitura). ``U`` = número de UEs, ``B`` = número de blocos de recurso. Unidades: bit/s, bits, segundos, dB.
    """

    n_ues: int  # U
    n_rb: int  # B
    n_cells: int
    slot_s: float  # slot duration [s] / PT: duração do slot [s]
    rate_rb_bps: np.ndarray  # [U,B] estimated rate per RB (CSI/LA) / PT: taxa estimada por RB
    avg_tput_bps: np.ndarray  # [U] EWMA throughput kept by the framework / PT: vazão EWMA do arcabouço
    buffer_bits: np.ndarray  # [U] queued bits (inf = full buffer) / PT: bits na fila (inf = buffer cheio)
    hol_delay_s: np.ndarray  # [U] head-of-line delay [s] / PT: atraso de cabeça de fila [s]
    deadline_remaining_s: np.ndarray  # [U] time to the deadline (inf = none) / PT: tempo até o prazo (inf = nenhum)
    wideband_sinr_db: np.ndarray  # [U] wideband SINR [dB] / PT: SINR de banda larga [dB]
    cqi_wb: np.ndarray  # [U] wideband CQI 0..15 (0 if not reported) / PT: CQI de banda larga (0 se ausente)
    serving_cell: np.ndarray  # [U] serving cell index / PT: índice da célula servidora
    eligible: np.ndarray  # [U] bool: may receive new data this slot / PT: pode receber dados novos neste slot
    gbr_bps: np.ndarray  # [U] guaranteed bit rate (0 = non-GBR) / PT: taxa garantida (0 = não GBR)
    pdb_s: np.ndarray  # [U] packet delay budget [s] / PT: orçamento de atraso de pacote [s]
    priority: np.ndarray  # [U] 5QI priority level (lower = more important) / PT: prioridade 5QI (menor = mais
    # importante)


def _ro(x: np.ndarray, dtype: type = float) -> np.ndarray:
    a: np.ndarray = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def metric_view(ctx: SlotContext) -> MetricView:
    """Build the :class:`MetricView` of ``ctx``.

    PT-BR: Monta a :class:`MetricView` de ``ctx``.
    """
    n = ctx.n_ues
    cqi = ctx.csi.cqi_wb if ctx.csi.cqi_wb is not None else np.zeros(n)
    return MetricView(
        n_ues=n,
        n_rb=int(ctx.info.n_rb),
        n_cells=int(ctx.info.n_cells),
        slot_s=float(ctx.info.slot_duration_s),
        rate_rb_bps=_ro(ctx.rate_rb_bps),
        avg_tput_bps=_ro(ctx.avg_tput_bps),
        buffer_bits=_ro(ctx.buffer_bits),
        hol_delay_s=_ro(np.nan_to_num(np.asarray(ctx.hol_delay_s, dtype=float), nan=0.0)),
        deadline_remaining_s=_ro(ctx.deadline_remaining_s),
        wideband_sinr_db=_ro(ctx.wideband_sinr_db),
        cqi_wb=_ro(cqi),
        serving_cell=_ro(ctx.serving_cell, int),
        eligible=_ro(ctx.eligible(), bool),
        gbr_bps=_ro(ctx.qos.gbr_bps),
        pdb_s=_ro(ctx.qos.pdb_s),
        priority=_ro(ctx.qos.priority),
    )


class CandidateScheduler(MetricScheduler):
    """Metric scheduler whose priority comes from :meth:`score` (an evolved ``metric(v)``).

    The returned scores are converted to float, broadcast to ``[U, B]`` (``[U]`` and ``[U, 1]`` are
    accepted) and NaN becomes ``-inf`` (never scheduled). A wrong shape raises ``ValueError``.

    PT-BR: Escalonador por métrica cuja prioridade vem de :meth:`score` (um ``metric(v)`` evoluído). As pontuações
    retornados são convertidos para float, difundidos para ``[U, B]`` (``[U]`` e ``[U, 1]`` são aceitos) e NaN se torna
    ``-inf`` (nunca escalonado). Um formato errado levanta ``ValueError``.
    """

    def score(self, v: MetricView) -> np.ndarray:
        """Scores of the evolved program (implemented by the generated wrapper).

        PT-BR: Pontuações do programa evoluído (implementado pelo wrapper gerado).
        """
        raise NotImplementedError

    def metric(self, ctx: SlotContext) -> np.ndarray:
        v = metric_view(ctx)
        m = np.asarray(self.score(v), dtype=float)
        if m.ndim == 1:
            m = m[:, None]
        try:
            m = np.broadcast_to(m, (v.n_ues, v.n_rb))
        except ValueError:
            raise ValueError(f"metric(v) returned shape {m.shape}, expected [U,B]=({v.n_ues}, {v.n_rb})") from None
        return np.where(np.isnan(m), -np.inf, m)
