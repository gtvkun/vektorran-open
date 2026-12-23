"""RAN slicing (``docs/specs/slicing.md``): inter-slice PRB allocation (kind ``slice_allocator``), the
two-level ``scheduler/sliced``, per-slice KPIs (``metric/slicing``) and the RL building blocks
(``action/slice_shares``, ``observation/slice_features``, ``reward/slice_sla``).

Nothing here is imported by a scenario without a ``slicing:`` section (bit-exact default path).

PT-BR: Fatiamento da RAN (``docs/specs/slicing.md``): alocação de PRBs entre fatias (kind ``slice_allocator``), o
``scheduler/sliced`` de dois níveis, KPIs por fatia (``metric/slicing``) e os blocos de RL
(``action/slice_shares``, ``observation/slice_features``, ``reward/slice_sla``).

Nada aqui é importado por um cenário sem seção ``slicing:`` (caminho padrão idêntico bit a bit).
"""

from __future__ import annotations

from vektorran.slicing.model import SliceBudget, SliceSlotStats, SliceState, quota_from_shares

__all__ = ["SliceBudget", "SliceSlotStats", "SliceState", "quota_from_shares"]
