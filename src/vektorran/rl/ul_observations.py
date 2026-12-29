"""Uplink observation (kind ``observation``, ``docs/specs/uplink.md`` §9, ``rl.md`` §5).

``ul_ue_features`` = the ``ue_features`` columns computed on the UL :class:`SlotContext`
(``link: ul``: SRS-based SINR estimate, PHR-capped buffer, UL HARQ) plus two UL columns:

* ``phr``: reported power headroom of a 1-PRB PUSCH, ``(PH + 32) / 70`` (TS 38.133 range
  −32..38 dB → [0, 1]);
* ``bsr``: buffer of the last usable BSR, ``log1p(bytes) / log1p(1e8)`` (unbounded report = 1).

On a DL context (no ``phr_db`` / ``bsr_bits``) both columns are 0.

PT-BR: Observação de enlace de subida (UL, kind ``observation``, ``docs/specs/uplink.md`` §9, ``rl.md`` §5).

``ul_ue_features`` = as colunas de ``ue_features`` calculadas sobre o :class:`SlotContext` de UL (``link: ul``:
estimativa de SINR baseada em SRS, buffer limitado por PHR, HARQ de UL) mais duas colunas de UL:

* ``phr``: headroom de potência reportado de um PUSCH de 1 PRB, ``(PH + 32) / 70`` (faixa da TS 38.133
  −32..38 dB → [0, 1]);
* ``bsr``: buffer do último BSR utilizável, ``log1p(bytes) / log1p(1e8)`` (relatório sem limite = 1).

Num contexto de DL (sem ``phr_db`` / ``bsr_bits``) as duas colunas são 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core.interfaces import SlotContext, SlotReport, SystemInfo
from vektorran.core.registry import register
from vektorran.rl.observations import REL_FEATURES, UE_FEATURES, UeFeatures, relative_feature_matrix, ue_feature_matrix
from vektorran.rl.view import CellView

#: Extra UL columns appended after :data:`~vektorran.rl.observations.UE_FEATURES`.
# PT: Colunas extras de UL acrescentadas após :data:`~vektorran.rl.observations.UE_FEATURES`.
UL_FEATURES: tuple[str, ...] = ("phr", "bsr")
_LOG_BUF = np.log1p(1e8)


def ul_feature_matrix(ctx: SlotContext, view: CellView) -> np.ndarray:
    """[U_max, 2] float32 of :data:`UL_FEATURES` for ``view`` (padding rows = 0).

    PT-BR: [U_max, 2] float32 de :data:`UL_FEATURES` para ``view`` (linhas de preenchimento = 0).
    """
    u = view.safe
    n = u.size
    if ctx.phr_db is not None:
        phr = (np.asarray(ctx.phr_db, dtype=float)[u] + 32.0) / 70.0
    else:
        phr = np.zeros(n)
    if ctx.bsr_bits is not None:
        b = np.asarray(ctx.bsr_bits, dtype=float)[u] / 8.0
        bsr = np.where(np.isinf(b), 1.0, np.log1p(np.maximum(np.nan_to_num(b, nan=0.0, posinf=0.0), 0.0)) / _LOG_BUF)
    else:
        bsr = np.zeros(n)
    x = np.clip(np.nan_to_num(np.stack([phr, bsr], axis=1), nan=0.0), 0.0, 1.0)
    x[~view.valid] = 0.0
    return x.astype(np.float32)


@register(
    "observation",
    "ul_ue_features",
    summary="ue_features of the UL context plus power headroom (PHR) and reported buffer (BSR) per UE.",
    description=(
        f"Columns: {', '.join(UE_FEATURES + UL_FEATURES)} (+ {', '.join(REL_FEATURES)} with relative=True). "
        "phr = (PH+32)/70 of the reported 1-PRB headroom (TS 38.133 range -32..38 dB); bsr = log1p(bytes)/log1p(1e8) "
        "of the last usable BSR (unbounded = 1). For link: ul (docs/specs/uplink.md)."
    ),
    references=["docs/specs/uplink.md §9", "docs/specs/rl.md §5.1", "3GPP TS 38.321 §6.1.3.1, §6.1.3.8"],
    status="tested",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"flatten": True}, {"columns": ["valid", "sinr_est_db", "avg_tput", "phr", "bsr"]}],
    summary_pt="ue_features do contexto UL mais a margem de potência (PHR) e o buffer reportado (BSR) por UE.",
)
class UlUeFeatures(UeFeatures):
    """``ue_features`` + ``phr`` + ``bsr``.

    PT-BR: ``ue_features`` + ``phr`` + ``bsr``.
    """

    def _all(self) -> tuple[str, ...]:
        return UE_FEATURES + UL_FEATURES + (REL_FEATURES if self.params.relative else ())

    @property
    def features(self) -> tuple[str, ...]:
        return tuple(self.params.columns) if self.params.columns else self._all()

    def reset(self, info: SystemInfo) -> None:
        super(UeFeatures, self).reset(info)
        allf = self._all()
        unknown = set(self.params.columns or ()) - set(allf)
        if unknown:
            raise ValueError(f"ul_ue_features: unknown columns {sorted(unknown)} (available: {', '.join(allf)})")
        self._cols = [allf.index(c) for c in self.params.columns] if self.params.columns else None

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        parts = [ue_feature_matrix(ctx, v, self.params.csi_age_ref_slots), ul_feature_matrix(ctx, v)]
        if self.params.relative:
            parts.append(relative_feature_matrix(ctx, v))
        x = np.concatenate(parts, axis=1)
        if self._cols is not None:
            x = np.ascontiguousarray(x[:, self._cols])
        return x.reshape(-1) if self.params.flatten else x
