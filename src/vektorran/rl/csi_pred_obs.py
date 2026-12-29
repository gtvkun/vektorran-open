"""RL observation with predicted-vs-reported CSI features (``docs/specs/csi_prediction.md`` §8).

``observation/ue_features_csi`` = ``observation/ue_features`` plus three columns per UE taken
from the report delivered by ``csi/predictive`` (:class:`PredictedCsiReport`):

* ``cqi_reported`` — wideband CQI of the aged report / 15;
* ``cqi_pred_delta`` — (predicted − reported wideband CQI), clip(Δ/8 + 0.5, 0, 1)
  (0.5 = the predictor agrees with the report);
* ``pred_horizon`` — prediction horizon clip(h / ``csi_age_ref_slots``, 0, 2) / 2.

Without a predictive CSI model the columns are neutral (reported = current CQI, Δ = 0.5,
horizon = report age), so the same policy runs with or without prediction.

PT-BR: Observação de RL com atributos de CSI prevista vs reportada (``docs/specs/csi_prediction.md`` §8).

``observation/ue_features_csi`` = ``observation/ue_features`` mais três colunas por UE tiradas do relatório entregue
por ``csi/predictive`` (:class:`PredictedCsiReport`): ``cqi_reported`` (CQI wideband do relatório envelhecido / 15),
``cqi_pred_delta`` ((CQI wideband previsto − reportado), clip(Δ/8 + 0,5, 0, 1); 0,5 = o preditor concorda com o
relatório) e ``pred_horizon`` (horizonte de predição clip(h / ``csi_age_ref_slots``, 0, 2) / 2).

Sem um modelo de CSI preditivo as colunas são neutras (reportado = CQI atual, Δ = 0,5, horizonte = idade do relatório),
então a mesma política é executada com ou sem predição.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core.interfaces import SlotContext, SlotReport
from vektorran.core.registry import register
from vektorran.rl.observations import REL_FEATURES, UE_FEATURES, UeFeatures
from vektorran.rl.view import CellView

__all__ = ["CSI_PRED_FEATURES", "UeFeaturesCsi", "csi_prediction_columns"]

CSI_PRED_FEATURES: tuple[str, ...] = ("cqi_reported", "cqi_pred_delta", "pred_horizon")


def csi_prediction_columns(ctx: SlotContext, u: np.ndarray, age_ref_slots: float = 10.0) -> np.ndarray:
    """[len(u), 3] float32 columns of :data:`CSI_PRED_FEATURES` for UEs ``u``.

    PT-BR: Colunas [len(u), 3] float32 de :data:`CSI_PRED_FEATURES` para os UEs ``u``.
    """
    csi = ctx.csi
    rep = getattr(csi, "reported", None) or csi
    n = u.size
    cur = np.asarray(csi.cqi_wb, dtype=float)[u] if csi.cqi_wb is not None else np.zeros(n)
    old = np.asarray(rep.cqi_wb, dtype=float)[u] if rep.cqi_wb is not None else cur
    hz = getattr(csi, "horizon_slots", None)
    h = np.asarray(hz if hz is not None else csi.age_slots, dtype=float)[u]
    cols = np.stack(
        [old / 15.0, np.clip((cur - old) / 8.0 + 0.5, 0.0, 1.0), np.clip(np.maximum(h, 0.0) / age_ref_slots, 0, 2) / 2],
        axis=1,
    )
    return np.clip(cols, 0.0, 1.0).astype(np.float32)


@register(
    "observation",
    "ue_features_csi",
    summary="ue_features + predicted-vs-reported CSI columns (reported CQI, predicted−reported Δ, horizon).",
    description=(
        f"Columns of ue_features followed by {', '.join(CSI_PRED_FEATURES)} (from csi/predictive; neutral "
        "values with any other CSI model). Same parameters as ue_features."
    ),
    references=["docs/specs/csi_prediction.md §8", "docs/specs/rl.md §5.1"],
    status="experimental",
    author="VektorRAN contributors",
    requires_extra="rl",
    examples=[{"flatten": True}, {"relative": True}],
    summary_pt=(
        "ue_features + colunas de CSI prevista vs. reportada (CQI reportado, Δ previsto−reportado, horizonte)."
    ),
)
class UeFeaturesCsi(UeFeatures):
    """Per-UE features with CSI-prediction columns.

    PT-BR: Atributos por UE com colunas de predição de CSI.
    """

    @property
    def features(self) -> tuple[str, ...]:
        allf = UE_FEATURES + (REL_FEATURES if self.params.relative else ())
        base = tuple(self.params.columns) if self.params.columns else allf
        return base + CSI_PRED_FEATURES

    def shape(self) -> tuple[int, ...]:
        s = (self.u_max, len(self.features))
        return (s[0] * s[1],) if self.params.flatten else s

    # mypy: the Observation kind defines observe(ctx, last_report), not Component.observe(report)
    # PT: mypy: o kind Observation define observe(ctx, last_report), não Component.observe(report)
    def observe(  # type: ignore[override]
        self, ctx: SlotContext, last_report: SlotReport | None, *, view: CellView | None = None
    ) -> Any:
        v = self.view_of(ctx, view)
        x = np.asarray(super().observe(ctx, last_report, view=v)).reshape(self.u_max, -1)
        extra = csi_prediction_columns(ctx, v.safe, self.params.csi_age_ref_slots)
        extra[~v.valid] = 0.0
        x = np.concatenate([x, extra], axis=1).astype(np.float32)
        return x.reshape(-1) if self.params.flatten else x
