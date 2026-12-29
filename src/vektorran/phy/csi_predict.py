"""CSI with prediction at the time of use (``docs/specs/csi_prediction.md`` §3).

``csi/predictive`` wraps any CSI model (``base``, default ``csi/cqi``) and a
``csi_predictor`` (``predictor``, default ``none``). Each slot:

1. the base model delivers its (aged) report — ``age_slots`` = slot − measurement slot;
2. reports measured at a new slot are passed to ``predictor.update`` as feature rows (the
   report fields present, in this order: ``sinr_eff_db``, ``cqi_wb``, ``cqi_sb``, per-RB
   SINR in dB);
3. the valid UEs get ``predictor.predict(ue, slot + extra_horizon_slots)``; the forecast is
   written back into the same fields (CQI rounded and clipped to 0..15) and the link
   adaptation uses it unchanged.

With ``predictor: none`` the base report object is returned untouched (bit-exact with the
base model). The returned :class:`PredictedCsiReport` also carries the original report
(``reported``) and the horizon, for diagnostics and RL observations.

``track_truth`` computes, every slot, the *fresh* report the UE would send if it measured
now (same mapping as the base model: :meth:`CqiCsi.report_values`) and accumulates the
prediction error of the forecast and of the aged report (:meth:`stats`: NMSE, RMSE, CQI
accuracy). ``record`` keeps the delivered reports and the per-slot truth for datasets
(:meth:`export_record`). Both need the SISO path (per-RB SINR of every UE each slot).

PT-BR: CSI com predição no instante de uso (``docs/specs/csi_prediction.md`` §3).

``csi/predictive`` envolve qualquer modelo de CSI (``base``, padrão ``csi/cqi``) e um ``csi_predictor``
(``predictor``, padrão ``none``). A cada slot:

1. o modelo base entrega o seu relatório (envelhecido) — ``age_slots`` = slot − slot de medição;
2. relatórios medidos num slot novo são passados a ``predictor.update`` como linhas de atributos (os campos presentes
   no relatório, nesta ordem: ``sinr_eff_db``, ``cqi_wb``, ``cqi_sb``, SINR por RB em dB);
3. os UEs válidos recebem ``predictor.predict(ue, slot + extra_horizon_slots)``; a previsão é escrita de volta nos
   mesmos campos (CQI arredondado e limitado a 0..15) e a adaptação de enlace a usa sem alteração.

Com ``predictor: none`` o objeto de relatório do modelo base é retornado intacto (idêntico bit a bit ao modelo base).
O :class:`PredictedCsiReport` retornado também carrega o relatório original (``reported``) e o horizonte, para
diagnóstico e observações de RL.

``track_truth`` calcula, a cada slot, o relatório *fresco* que o UE enviaria se medisse agora (mesmo mapeamento do
modelo base: :meth:`CqiCsi.report_values`) e acumula o erro de predição da previsão e do relatório envelhecido
(:meth:`stats`: NMSE, RMSE, acerto de CQI). ``record`` guarda os relatórios entregues e a verdade por slot para
conjuntos de dados (:meth:`export_record`). Ambos precisam do caminho SISO (SINR por RB de todo UE a cada slot).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from pydantic import Field

from vektorran.core import registry
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import CsiReport, Layout, SinrMeasurement, SystemInfo
from vektorran.core.registry import register

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.interfaces import Csi, CsiPredictor

    class _CsiComponent(Component, Csi):
        """Static type of the wrapped CSI model. PT-BR: Tipo estático do modelo de CSI envolvido."""

    class _PredictorComponent(Component, CsiPredictor):
        """Static type of the predictor. PT-BR: Tipo estático do preditor."""


__all__ = ["FIELDS", "PredictedCsiReport", "PredictiveCsi"]

#: Report fields a predictor can act on (feature order).
# PT: Campos do relatório sobre os quais um preditor pode agir (ordem dos atributos).
FIELDS: tuple[str, ...] = ("sinr_eff_db", "cqi_wb", "cqi_sb", "sinr_rb_db")
_DB_FLOOR = 1e-30


@dataclass
class PredictedCsiReport(CsiReport):
    """:class:`CsiReport` with the forecast in its fields plus the original ``reported`` report
    and the prediction ``horizon_slots`` [U] (−1 = not predicted).

    PT-BR: :class:`CsiReport` com a previsão nos seus campos mais o relatório original ``reported`` e o horizonte de
    predição ``horizon_slots`` [U] (−1 = não previsto).
    """

    reported: CsiReport | None = None
    horizon_slots: np.ndarray | None = None


def _accepts_rng(fn: Any) -> bool:
    import inspect

    try:
        return "rng" in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


@register(
    "csi",
    "predictive",
    summary="Wraps a CSI model with a csi_predictor: the gNB uses the CSI predicted at the time of use.",
    summary_pt="Envolve um modelo de CSI com um csi_predictor: o gNB usa a CSI predita para o instante de uso.",
    description=(
        "Base CSI model (`base`, default cqi) + `predictor` (csi_predictor kind, default none = bit-exact "
        "pass-through). Predicts sinr_eff_db / cqi_wb / cqi_sb / per-RB SINR (dB) at slot + extra_horizon_slots; "
        "`track_truth` measures NMSE and CQI accuracy against the fresh report; `record` stores datasets."
    ),
    references=[
        "3GPP TS 38.214 V17 §5.2.2.5 (CSI reference resource, n_CSI_ref = 4·2^μ)",
        "3GPP TR 38.843 V18.0.0 §5.1, §6.2 (AI/ML for NR air interface: CSI prediction sub-use case)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"predictor": {"name": "ar", "params": {"order": 2}}},
        {"base": {"name": "ideal", "params": {"delay_slots": 4}}, "predictor": {"name": "kalman"}},
        {"predictor": {"name": "wiener"}, "track_truth": True},
    ],
)
class PredictiveCsi(Component):
    """CSI model + predictor (see module docstring).

    PT-BR: Modelo de CSI + preditor (ver a docstring do módulo).
    """

    class Params(ParamsModel):
        base: dict[str, Any] = Field(
            default_factory=lambda: {"name": "cqi", "params": {}},
            description="Base CSI model {name, params}.",
            json_schema_extra={"description_pt": "Modelo de CSI base {name, params}."},
        )
        predictor: dict[str, Any] = Field(
            default_factory=lambda: {"name": "none", "params": {}},
            description="csi_predictor {name, params}.",
            json_schema_extra={"description_pt": "csi_predictor {name, params}."},
        )
        fields: list[Literal["sinr_eff_db", "cqi_wb", "cqi_sb", "sinr_rb_db"]] | None = Field(
            None,
            description="Report fields to predict (None: every field the base model reports).",
            json_schema_extra={
                "description_pt": "Campos do relatório a predizer (None: todos os campos que o modelo base reporta)."
            },
        )
        extra_horizon_slots: int = Field(
            0, ge=0, le=64, description="Extra horizon beyond the use slot (scheduling-to-transmission delay).",
            json_schema_extra={
                "description_pt": "Horizonte adicional além do slot de uso (atraso entre escalonamento e transmissão).",
                "unit": "slot",
            },
        )  # fmt: skip
        track_truth: bool = Field(
            False,
            description="Accumulate prediction-error statistics vs the fresh report.",
            json_schema_extra={
                "description_pt": "Acumula estatísticas do erro de predição em relação ao relatório atual."
            },
        )
        record: bool = Field(
            False,
            description="Keep delivered reports and per-slot truth (dataset generation).",
            json_schema_extra={
                "description_pt": "Guarda os relatórios entregues e a verdade por slot (geração de datasets)."
            },
        )

    params: Params

    def __init__(self, params: Any = None, **overrides: Any):
        super().__init__(params, **overrides)
        b, p = self.params.base, self.params.predictor
        self.base = cast("_CsiComponent", registry.create("csi", b.get("name", "cqi"), b.get("params") or {}))
        self.predictor = cast(
            "_PredictorComponent", registry.create("csi_predictor", p.get("name", "none"), p.get("params") or {})
        )
        self.bypass = type(self.predictor).name == "none"
        self._base_rng = _accepts_rng(self.base.measure)

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def bind(self, layout: Layout) -> None:
        super().bind(layout)
        self.base.bind(layout)
        self.predictor.bind(layout)

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        self.base.reset(info)
        self.predictor.reset(info)
        n = info.n_ues
        self._t_rep = np.full(n, -1, dtype=np.int64)
        self._layout: list[tuple[str, int, int]] | None = None
        self._s_now: np.ndarray | None = None
        self._stats: dict[str, Any] | None = None
        self._events: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._truth: list[np.ndarray] = []
        self._truth_valid: list[np.ndarray] = []
        self._truth_slot: list[int] = []

    def observe(self, report: Any) -> None:
        self.base.observe(report)

    # ------------------------------------------------------------------ measurement / medição
    def measure(self, slot: int, meas: SinrMeasurement, rng: Any = None) -> None:
        if self._base_rng:
            # mypy: optional keyword, checked by _accepts_rng(); not in the Csi Protocol
            # PT: mypy: palavra-chave opcional, verificada por _accepts_rng(); fora do Protocol Csi
            self.base.measure(slot, meas, rng=rng)  # type: ignore[call-arg]
        else:
            self.base.measure(slot, meas)
        if self.params.track_truth or self.params.record:
            assert self.info is not None
            s = np.asarray(meas.sinr_rb_lin, dtype=np.float64)
            if s.ndim == 2 and s.shape[0] == self.info.n_ues:
                self._s_now = np.broadcast_to(s, (self.info.n_ues, self.info.n_rb))
            else:
                self._s_now = None

    def set_duplex(self, duplex: Any, link: str = "dl") -> None:
        """TDD hook, forwarded to the base CSI model (``csi_harq_la.md`` §4.3).

        PT-BR: Gancho de TDD, repassado ao modelo de CSI base (``csi_harq_la.md`` §4.3).
        """
        fn = getattr(self.base, "set_duplex", None)
        if callable(fn):
            fn(duplex, link=link)

    def measuring(self, slot: int) -> np.ndarray:
        fn = getattr(self.base, "measuring", None)
        if callable(fn):
            return np.asarray(fn(slot), dtype=np.int64)
        assert self.info is not None
        return np.arange(self.info.n_ues, dtype=np.int64)

    def invalidate(self, ue: np.ndarray) -> None:
        fn = getattr(self.base, "invalidate", None)
        if callable(fn):
            fn(ue)
        ue = np.asarray(ue, dtype=np.int64)
        self.predictor.forget(ue)
        self._t_rep[ue] = -1

    # ------------------------------------------------------------------ features / features
    def _init_layout(self, rep: CsiReport) -> list[tuple[str, int, int]]:
        avail = {
            "sinr_eff_db": rep.sinr_eff_db,
            "cqi_wb": rep.cqi_wb,
            "cqi_sb": rep.cqi_sb,
            "sinr_rb_db": rep.sinr_rb_lin,
        }
        want: list[str] = list(self.params.fields or FIELDS)
        lay: list[tuple[str, int, int]] = []
        c = 0
        for f in FIELDS:
            v = avail[f]
            if f in want and v is not None:
                w = 1 if np.ndim(v) == 1 else int(np.shape(v)[1])
                lay.append((f, c, c + w))
                c += w
        if not lay:
            raise ValueError("csi/predictive: the base report has none of the requested fields")
        return lay

    @property
    def feature_names(self) -> list[str]:
        """Column names of the feature matrix (``cqi_sb[3]``, ``sinr_rb_db[0]``...).

        PT-BR: Nomes das colunas da matriz de atributos (``cqi_sb[3]``, ``sinr_rb_db[0]``...).
        """
        out: list[str] = []
        for f, a, b in self._layout or []:
            out += [f] if b - a == 1 and f in ("sinr_eff_db", "cqi_wb") else [f"{f}[{i}]" for i in range(b - a)]
        return out

    def _features(self, vals: dict[str, Any], n: int) -> np.ndarray:
        assert self._layout is not None
        x = np.zeros((n, self._layout[-1][2]))
        for f, a, b in self._layout:
            v = vals[f]
            if f == "sinr_rb_db":
                v = 10.0 * np.log10(np.maximum(np.asarray(v, dtype=float), _DB_FLOOR))
            x[:, a:b] = np.asarray(v, dtype=float).reshape(n, b - a)
        return x

    def _report_features(self, rep: CsiReport) -> np.ndarray:
        n = rep.n_ues
        vals = {
            "sinr_eff_db": rep.sinr_eff_db,
            "cqi_wb": rep.cqi_wb,
            "cqi_sb": rep.cqi_sb,
            "sinr_rb_db": rep.sinr_rb_lin,
        }
        return self._features(vals, n)

    def truth_features(self) -> np.ndarray | None:
        """Features [U,F] of the fresh report from this slot's measurement (None if unknown).

        PT-BR: Atributos [U,F] do relatório fresco a partir da medição deste slot (None se desconhecida).
        """
        if self._s_now is None or self._layout is None:
            return None
        s = self._s_now
        fn = getattr(self.base, "report_values", None)
        if callable(fn):
            cqi_wb, cqi_sb, eff = fn(s)
            vals = {"sinr_eff_db": eff, "cqi_wb": cqi_wb, "cqi_sb": cqi_sb, "sinr_rb_db": s}
        else:
            vals = {"sinr_eff_db": None, "cqi_wb": None, "cqi_sb": None, "sinr_rb_db": s}
        if any(vals[f] is None for f, _, _ in self._layout):
            return None
        return self._features(vals, s.shape[0])

    def _write_back(self, rep: CsiReport, x: np.ndarray, horizon: np.ndarray) -> PredictedCsiReport:
        assert self._layout is not None
        out: dict[str, Any] = {
            "ri": rep.ri,
            "age_slots": rep.age_slots,
            "valid": rep.valid,
            "cqi_wb": rep.cqi_wb,
            "cqi_sb": rep.cqi_sb,
            "pmi": rep.pmi,
            "sinr_eff_db": rep.sinr_eff_db,
            "sinr_rb_lin": rep.sinr_rb_lin,
            "subband_size_rb": rep.subband_size_rb,
        }
        valid = np.asarray(rep.valid, dtype=bool)
        for f, a, b in self._layout:
            v = x[:, a:b]
            if f in ("cqi_wb", "cqi_sb"):
                key = f
                old = np.asarray(out[key])
                new = np.clip(np.rint(v), 0, 15).astype(old.dtype).reshape(old.shape)
            elif f == "sinr_eff_db":
                key, old = f, np.asarray(out[f], dtype=float)
                new = v.reshape(old.shape)
            else:
                key, old = "sinr_rb_lin", np.asarray(out["sinr_rb_lin"], dtype=float)
                new = (10.0 ** (v / 10.0)).reshape(old.shape)
            mask = valid.reshape((-1,) + (1,) * (old.ndim - 1))
            out[key] = np.where(mask, new, old)
        return PredictedCsiReport(**out, reported=rep, horizon_slots=horizon)

    # ------------------------------------------------------------------ delivery / entrega
    def available(self, slot: int) -> CsiReport:
        rep = self.base.available(slot)
        p = self.params
        if self.bypass and not (p.track_truth or p.record):
            return rep
        if self._layout is None:
            self._layout = self._init_layout(rep)
        valid = np.asarray(rep.valid, dtype=bool)
        t_meas = slot - np.asarray(rep.age_slots, dtype=np.int64)
        x_rep = self._report_features(rep)
        new = valid & (t_meas != self._t_rep)
        if new.any():
            ue_new = np.flatnonzero(new)
            if not self.bypass:
                self.predictor.update(ue_new, t_meas[new], x_rep[new])
            if p.record:
                self._events.append((slot, ue_new, t_meas[new], x_rep[new].astype(np.float32)))
            self._t_rep[new] = t_meas[new]
        ue_v = np.flatnonzero(valid)
        if self.bypass:
            x_hat, out = x_rep, rep
        else:
            t_target = slot + p.extra_horizon_slots
            x_hat = x_rep.copy()
            if ue_v.size:
                x_hat[ue_v] = np.real_if_close(self.predictor.predict(ue_v, t_target))
            horizon = np.where(valid, t_target - t_meas, -1)
            out = self._write_back(rep, x_hat, horizon)
            x_hat = self._report_features(out)  # as delivered (rounded CQI) / PT: como entregue (CQI arredondado)
        if p.track_truth or p.record:
            truth = self.truth_features()
            if truth is not None:
                if p.track_truth:
                    self._accumulate(truth, x_rep, x_hat, valid)
                if p.record:
                    self._truth.append(truth.astype(np.float32))
                    self._truth_valid.append(valid.copy())
                    self._truth_slot.append(slot)
        return out

    # ------------------------------------------------------------------ statistics / estatísticas
    def _accumulate(self, truth: np.ndarray, x_rep: np.ndarray, x_hat: np.ndarray, valid: np.ndarray) -> None:
        if self._stats is None:
            z = np.zeros_like(truth)
            self._stats = {k: z.copy() for k in ("n", "sx", "sxx", "se_rep", "se_pred", "bias_rep", "bias_pred")} | {
                k: 0 for k in ("cqi_n", "cqi_eq_rep", "cqi_eq_pred", "cqi_over_rep", "cqi_over_pred")
            }
        st = self._stats
        m = valid[:, None].astype(float)
        st["n"] += m
        st["sx"] += m * truth
        st["sxx"] += m * truth**2
        st["se_rep"] += m * (x_rep - truth) ** 2
        st["se_pred"] += m * (x_hat - truth) ** 2
        st["bias_rep"] += m * (x_rep - truth)
        st["bias_pred"] += m * (x_hat - truth)
        for f, a, _ in self._layout or []:
            if f == "cqi_wb":
                t = np.rint(truth[valid, a])
                st["cqi_n"] += int(t.size)
                for key, xx in (("rep", x_rep), ("pred", x_hat)):
                    q = np.clip(np.rint(xx[valid, a]), 0, 15)
                    st[f"cqi_eq_{key}"] += int((q == t).sum())
                    st[f"cqi_over_{key}"] += int((q > t).sum())

    def stats(self) -> dict[str, float]:
        """Prediction-error statistics (``track_truth``), aged report (``*_rep``) vs forecast
        (``*_pred``): per field ``nmse_*`` = Σ(x̂−x)² / Σ(x − x̄_u)² (x̄_u = per-UE mean of the
        fresh report), ``nmse_db_*``, ``rmse_*``, ``bias_*``; wideband CQI exact-match and
        over-estimation rates ``cqi_acc_*`` / ``cqi_over_*``.

        PT-BR: Estatísticas de erro de predição (``track_truth``), relatório envelhecido (``*_rep``) vs previsão
        (``*_pred``): por campo ``nmse_*`` = Σ(x̂−x)² / Σ(x − x̄_u)² (x̄_u = média por UE do relatório fresco),
        ``nmse_db_*``, ``rmse_*``, ``bias_*``; taxas de acerto exato e de superestimação do CQI de banda larga
        ``cqi_acc_*`` / ``cqi_over_*``.
        """
        st = self._stats
        if st is None or self._layout is None:
            return {}
        out: dict[str, float] = {}
        for f, a, b in self._layout:
            n = st["n"][:, a:b]
            var = st["sxx"][:, a:b] - np.where(n > 0, st["sx"][:, a:b] ** 2 / np.maximum(n, 1), 0.0)
            den = float(var.sum())
            cnt = max(float(n.sum()), 1.0)
            for key in ("rep", "pred"):
                se = float(st[f"se_{key}"][:, a:b].sum())
                out[f"nmse_{f}_{key}"] = se / den if den > 0 else float("nan")
                out[f"nmse_db_{f}_{key}"] = 10 * np.log10(max(out[f"nmse_{f}_{key}"], 1e-12))
                out[f"rmse_{f}_{key}"] = float(np.sqrt(se / cnt))
                out[f"bias_{f}_{key}"] = float(st[f"bias_{key}"][:, a:b].sum() / cnt)
        if st["cqi_n"]:
            for key in ("rep", "pred"):
                out[f"cqi_acc_{key}"] = st[f"cqi_eq_{key}"] / st["cqi_n"]
                out[f"cqi_over_{key}"] = st[f"cqi_over_{key}"] / st["cqi_n"]
        return out

    def export_record(self) -> dict[str, Any]:
        """Recorded reports and truth (``record``): ``ev_slot`` / ``ev_ue`` / ``ev_t_meas`` [E],
        ``ev_x`` [E,F], ``truth`` [T,U,F], ``truth_valid`` [T,U], ``truth_slot`` [T], ``features`` (names).

        PT-BR: Relatórios e verdade gravados (``record``): ``ev_slot`` / ``ev_ue`` / ``ev_t_meas`` [E], ``ev_x`` [E,F],
        ``truth`` [T,U,F], ``truth_valid`` [T,U], ``truth_slot`` [T], ``features`` (nomes).
        """
        ev = self._events
        n_f = self._layout[-1][2] if self._layout else 0
        return {
            "ev_slot": np.concatenate([np.full(e[1].size, e[0]) for e in ev]) if ev else np.zeros(0, np.int64),
            "ev_ue": np.concatenate([e[1] for e in ev]) if ev else np.zeros(0, np.int64),
            "ev_t_meas": np.concatenate([e[2] for e in ev]) if ev else np.zeros(0, np.int64),
            "ev_x": np.concatenate([e[3] for e in ev]) if ev else np.zeros((0, n_f), np.float32),
            "truth_slot": np.asarray(self._truth_slot, dtype=np.int64),
            "truth": np.stack(self._truth) if self._truth else np.zeros((0, 0, n_f), np.float32),
            "truth_valid": np.stack(self._truth_valid) if self._truth_valid else np.zeros((0, 0), bool),
            "features": list(self.feature_names),
        }
