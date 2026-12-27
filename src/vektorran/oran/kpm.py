"""KPM-style measurement collection (``docs/specs/oran.md`` §3).

:class:`KpmCollector` accumulates the per-slot samples of :meth:`vektorran.oran.e2node.E2Node.sample` into
granularity periods and, every report period, builds a :class:`~vektorran.oran.model.KpmReport`. The
accumulation rule of every sample field is in :data:`OPS` (``sum`` over the slots, ``max`` or ``last`` value); the
measurements are derived from the accumulated fields by :func:`finalize`:

* ``prb_used`` — mean PRBs used per slot; ``prb_util`` = ``prb_used / n_rb``; ``prb_quota`` — the guaranteed PRBs
  of the slice at the end of the period;
* ``thp_bps`` — acknowledged bits over the period duration (the ``served_bits`` of the slot reports);
* ``active_ues`` — mean number of active UEs (data queued at the end of the slot, scheduled in it, or a positive
  HOL delay at its start); ``buffer_bits`` — buffer at the end of the period;
* ``hol_delay_s`` — mean head-of-line delay over the active UE-slots; ``hol_delay_max_s`` — its maximum;
* ``cqi`` — mean wideband CQI (NaN if the CSI model reports none); ``sinr_db`` — mean wideband SINR (dB);
* ``bler`` — transport blocks in error over the transport blocks sent (NaN if none was sent).

:func:`synthetic_node` and :func:`synthetic_report` build stand-ins without a simulator (contract tests, unit tests
of xApps).

A collector with a ``scope`` (the cells of the subscribed E2 nodes, ``oran.node_scope: per_gnb``) accumulates the
same global sample and masks it when a granularity period closes: the cells outside the scope and the UEs whose
serving cell at the end of the period is outside it become NaN, with weight 0.

PT-BR: Coleta de medidas no estilo KPM (``docs/specs/oran.md`` §3).

:class:`KpmCollector` acumula as amostras por slot de :meth:`vektorran.oran.e2node.E2Node.sample` em períodos de
granularidade e, a cada período de relatório, monta um :class:`~vektorran.oran.model.KpmReport`. A regra de
acumulação de cada campo está em :data:`OPS` (``sum`` sobre os slots, ``max`` ou último valor, ``last``); as
medidas são obtidas dos campos acumulados por :func:`finalize`:

* ``prb_used`` — média de PRBs usados por slot; ``prb_util`` = ``prb_used / n_rb``; ``prb_quota`` — os PRBs
  garantidos da fatia ao fim do período;
* ``thp_bps`` — bits confirmados dividido pela duração do período (os ``served_bits`` dos relatórios de slot);
* ``active_ues`` — número médio de UEs ativos (dados em fila ao fim do slot, escalonados nele ou com atraso HOL
  positivo no início dele); ``buffer_bits`` — buffer ao fim do período;
* ``hol_delay_s`` — atraso médio de cabeça de fila (HOL) sobre os pares UE-slot ativos; ``hol_delay_max_s`` — o
  seu máximo;
* ``cqi`` — CQI wideband médio (NaN se o modelo de CSI não fornece CQI); ``sinr_db`` — SINR wideband média (dB);
* ``bler`` — blocos de transporte com erro dividido pelos blocos enviados (NaN se nenhum foi enviado).

:func:`synthetic_node` e :func:`synthetic_report` constroem substitutos sem simulador (testes de contrato, testes
unitários de xApps).

Um coletor com ``scope`` (as células dos nós E2 assinados, ``oran.node_scope: per_gnb``) acumula a mesma amostra
global e a mascara quando um período de granularidade se fecha: as células fora do escopo e os UEs cuja célula
servidora ao fim do período está fora dele passam a valer NaN, com peso 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.oran.model import (
    CELL_METRICS,
    SLICE_METRICS,
    UE_METRICS,
    E2NodeInfo,
    KpmReport,
    KpmSubscription,
    SchedulerInfo,
    normalize_nodes,
)

__all__ = ["OPS", "KpmCollector", "finalize", "ratio_weights", "synthetic_node", "synthetic_report"]

#: Accumulation rule of every per-slot sample field, per level.
# PT: Regra de acumulação de cada campo da amostra por slot, por nível.
OPS: dict[str, dict[str, str]] = {
    "cell": {
        "prb": "sum",
        "served": "sum",
        "n_active": "sum",
        "buffer": "last",
        "hol_sum": "sum",
        "hol_max": "max",
        "cqi_sum": "sum",
        "cqi_n": "sum",
        "sinr_sum": "sum",
        "n_ue": "sum",
        "tx": "sum",
        "err": "sum",
    },
    "slice": {
        "prb": "sum",
        "quota": "last",
        "served": "sum",
        "n_active": "sum",
        "buffer": "last",
        "hol_sum": "sum",
        "hol_max": "max",
        "tx": "sum",
        "err": "sum",
    },
    "ue": {
        "serving": "last",
        "slice": "last",
        "prb": "sum",
        "served": "sum",
        "buffer": "last",
        "hol_sum": "sum",
        "active": "sum",
        "cqi_sum": "sum",
        "cqi_n": "sum",
        "sinr_sum": "sum",
        "tx": "sum",
        "err": "sum",
    },
}


def _ratio(num: np.ndarray, den: np.ndarray, empty: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), empty)


def finalize(level: str, acc: dict[str, np.ndarray], n_slots: int, slot_s: float, n_rb: int) -> dict[str, np.ndarray]:
    """Measurements of one granularity period of ``n_slots`` slots from the accumulated fields ``acc``.

    PT-BR: Medidas de um período de granularidade de ``n_slots`` slots a partir dos campos acumulados ``acc``.
    """
    dur = n_slots * slot_s
    out: dict[str, np.ndarray] = {}
    if level == "ue":
        out["serving_cell"] = acc["serving"].copy()
        out["slice"] = acc["slice"].copy()
        out["hol_delay_s"] = _ratio(acc["hol_sum"], acc["active"], 0.0)
        out["sinr_db"] = acc["sinr_sum"] / n_slots
    else:
        out["active_ues"] = acc["n_active"] / n_slots
        out["hol_delay_s"] = _ratio(acc["hol_sum"], acc["n_active"], 0.0)
        out["hol_delay_max_s"] = acc["hol_max"].copy()
    out["prb_used"] = acc["prb"] / n_slots
    out["thp_bps"] = acc["served"] / dur
    out["buffer_bits"] = acc["buffer"].copy()
    out["bler"] = _ratio(acc["err"], acc["tx"], np.nan)
    if level == "cell":
        out["prb_util"] = out["prb_used"] / float(n_rb)
        out["sinr_db"] = _ratio(acc["sinr_sum"], acc["n_ue"], np.nan)
    if level == "slice":
        out["prb_quota"] = acc["quota"].copy()
    if level in ("cell", "ue"):
        out["cqi"] = _ratio(acc["cqi_sum"], acc["cqi_n"], np.nan)
    order = {"cell": CELL_METRICS, "slice": SLICE_METRICS, "ue": UE_METRICS}[level]
    return {k: out[k] for k in order}


def ratio_weights(level: str, acc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Denominators of the ratio metrics of one granularity period (pooled by :meth:`KpmReport.mean`).

    PT-BR: Denominadores das medidas que são razões em um período de granularidade (agregados por
    :meth:`KpmReport.mean`).
    """
    w = {
        "hol_delay_s": acc["active" if level == "ue" else "n_active"].copy(),
        "bler": acc["tx"].copy(),
    }
    if level in ("cell", "ue"):
        w["cqi"] = acc["cqi_n"].copy()
    if level == "cell":
        w["sinr_db"] = acc["n_ue"].copy()
    return w


class KpmCollector:
    """Accumulates the samples of one subscription and builds its reports (module docstring).

    PT-BR: Acumula as amostras de uma assinatura e monta os seus relatórios (docstring do módulo).
    """

    def __init__(
        self,
        sub: KpmSubscription,
        xapp: str,
        index: int,
        node: E2NodeInfo,
        start_slot: int = 0,
        scope: tuple[int, ...] | None = None,
    ):
        self.sub, self.xapp, self.index, self.node = sub, xapp, int(index), node
        self.window_start = int(start_slot)
        self._acc: dict[str, dict[str, np.ndarray]] | None = None
        self._n = 0
        self._bins: list[dict[str, dict[str, np.ndarray]]] = []
        self._wbins: list[dict[str, dict[str, np.ndarray]]] = []
        #: Cells in scope (``None`` = every cell: no masking). / PT: Células no escopo (``None`` = todas: sem máscara).
        self.scope = None if scope is None else tuple(int(c) for c in scope)
        self._out: np.ndarray | None = None
        if self.scope is not None:
            self._out = np.ones(node.n_cells, dtype=bool)
            self._out[list(self.scope)] = False
        self._ue_masks: list[np.ndarray] = []

    def add(self, sample: dict[str, dict[str, np.ndarray]]) -> None:
        """Accumulate one slot.

        PT-BR: Acumula um slot.
        """
        if self._acc is None:
            self._acc = {lv: {k: np.array(v, dtype=float) for k, v in sample[lv].items()} for lv in self.sub.levels}
        else:
            for lv in self.sub.levels:
                acc, ops = self._acc[lv], OPS[lv]
                for k, v in sample[lv].items():
                    op = ops[k]
                    if op == "sum":
                        acc[k] += v
                    elif op == "max":
                        np.maximum(acc[k], v, out=acc[k])
                    else:
                        acc[k] = np.array(v, dtype=float)
        self._n += 1
        if self._n == self.sub.granularity:
            node = self.node
            vals = {lv: finalize(lv, self._acc[lv], self._n, node.slot_duration_s, node.n_rb) for lv in self.sub.levels}
            wts = {lv: ratio_weights(lv, self._acc[lv]) for lv in self.sub.levels}
            if self._out is not None:
                self._mask(vals, wts)
            self._bins.append(vals)
            self._wbins.append(wts)
            self._acc, self._n = None, 0

    def _mask(self, vals: dict[str, dict[str, np.ndarray]], wts: dict[str, dict[str, np.ndarray]]) -> None:
        """Set the entries outside the scope to NaN (weights to 0) in one finalized granularity period.

        PT-BR: Define como NaN (pesos como 0) as entradas fora do escopo num período de granularidade já finalizado.
        """
        out = self._out
        assert out is not None
        for lv in ("cell", "slice"):
            if lv in vals:
                for a in vals[lv].values():
                    a[out] = np.nan
                for a in wts[lv].values():
                    a[out] = 0.0
        if "ue" in vals:
            serv = vals["ue"]["serving_cell"]
            idx = np.clip(serv.astype(np.int64), 0, len(out) - 1)
            ue_out = (serv < 0) | out[idx]
            for a in vals["ue"].values():
                a[ue_out] = np.nan
            for a in wts["ue"].values():
                a[ue_out] = 0.0
            self._ue_masks.append(~ue_out)

    @property
    def ready(self) -> bool:
        """True when the report period is complete.

        PT-BR: True quando o período de relatório está completo.
        """
        return len(self._bins) == self.sub.n_bins

    def pop_report(self, slot_end: int) -> KpmReport:
        """The report of the completed window (ending at ``slot_end``); starts the next window.

        PT-BR: O relatório da janela completa (terminada em ``slot_end``); inicia a próxima janela.
        """
        node, sub = self.node, self.sub
        rep = KpmReport(
            xapp=self.xapp,
            subscription=self.index,
            slot_start=self.window_start,
            slot_end=int(slot_end),
            t_s=(int(slot_end) + 1) * node.slot_duration_s,
            granularity_slots=sub.granularity,
            slot_duration_s=node.slot_duration_s,
            slice_names=node.slice_names,
        )
        if self.scope is not None:
            rep.node = normalize_nodes(sub.node)
            rep.cells = self.scope
            if self._ue_masks:
                rep.ue_mask = np.stack(self._ue_masks)
        elif sub.node is not None:
            rep.node = normalize_nodes(sub.node)
        for lv in sub.levels:
            names = [k for k in self._bins[0][lv] if sub.wants(lv, k)]
            setattr(rep, lv, {k: np.stack([b[lv][k] for b in self._bins]) for k in names})
            rep.weights[lv] = {k: np.stack([b[lv][k] for b in self._wbins]) for k in self._wbins[0][lv] if k in names}
        self._bins, self._wbins, self._ue_masks = [], [], []
        self.window_start = int(slot_end) + 1
        return rep


# ====================================================================== stand-ins / substitutos
def synthetic_node(
    n_cells: int = 3,
    n_ues: int = 12,
    n_rb: int = 24,
    slot_duration_s: float = 0.5e-3,
    slices: tuple[str, ...] = ("embb", "urllc"),
    delay_budget_ms: tuple[float, ...] | None = None,
) -> E2NodeInfo:
    """An :class:`E2NodeInfo` without a simulator: sliced (``external`` allocator, PF in every slice), A3 CIO
    control available, three cells per gNB.

    PT-BR: Um :class:`E2NodeInfo` sem simulador: com fatiamento (alocador ``external``, PF em todas as fatias),
    controle de CIO do A3 disponível, três células por gNB.
    """
    from vektorran.mac.proportional_fair import ProportionalFair

    pf = ProportionalFair()
    params = {k: v for k, v in pf.params.model_dump().items() if isinstance(v, (bool, int, float))}
    n_s = len(slices)
    budget = delay_budget_ms or tuple([np.inf] + [5.0] * (n_s - 1))
    return E2NodeInfo(
        n_cells=n_cells,
        n_ues=n_ues,
        n_rb=n_rb,
        slot_duration_s=slot_duration_s,
        cell_site=tuple(c // 3 for c in range(n_cells)),
        slice_names=tuple(slices),
        sliced=True,
        slice_allocator="external",
        slice_delay_budget_s=tuple(float(b) * 1e-3 for b in budget),
        slice_initial_shares=tuple([1.0 / n_s] * n_s),
        schedulers={
            s: SchedulerInfo(
                "proportional_fair",
                ProportionalFair.Params,
                params,
                ue_weights=True,
                runtime_params=ProportionalFair.runtime_params,
            )
            for s in slices
        },
        handover_cio=True,
        controls=("handover_offset", "scheduler_params", "slice_quota", "slice_weight", "ue_weight"),
    )


def synthetic_report(
    node: E2NodeInfo, sub: KpmSubscription, rng: np.random.Generator, slot_end: int | None = None, xapp: str = "test"
) -> KpmReport:
    """A random but plausible :class:`KpmReport` for ``node`` and ``sub`` (values in their physical ranges).

    PT-BR: Um :class:`KpmReport` aleatório mas plausível para ``node`` e ``sub`` (valores nas suas faixas físicas).
    """
    n_c, n_u, n_s, n_b = node.n_cells, node.n_ues, node.n_slices, node.n_rb
    end = sub.period_slots - 1 if slot_end is None else int(slot_end)
    col = KpmCollector(sub, xapp, 0, node, start_slot=end - sub.period_slots + 1)
    for _ in range(sub.period_slots):
        serv = rng.integers(0, n_c, n_u)
        sl = rng.integers(0, n_s, n_u)
        active = rng.random(n_u) < 0.7
        hol = np.where(active, rng.exponential(0.004, n_u), 0.0)
        tx = active & (rng.random(n_u) < 0.5)
        err = tx & (rng.random(n_u) < 0.1)
        served = np.where(tx & ~err, rng.uniform(1e3, 5e4, n_u), 0.0)
        buf = np.where(active, rng.uniform(1e3, 1e6, n_u), 0.0)
        cqi = rng.integers(1, 16, n_u).astype(float)
        sinr = rng.normal(10.0, 6.0, n_u)
        prb_ue = np.where(tx, rng.integers(1, max(2, n_b // 4), n_u), 0).astype(float)
        key = serv * n_s + sl

        def bc(k: np.ndarray, w: Any, n: int) -> np.ndarray:
            return np.bincount(k, weights=np.asarray(w, dtype=float), minlength=n)

        def bmax(k: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
            m = np.zeros(n)
            np.maximum.at(m, k, v)
            return m

        prb_cs = np.minimum(bc(key, prb_ue, n_c * n_s).reshape(n_c, n_s), n_b / n_s)
        sample = {
            "cell": {
                "prb": prb_cs.sum(axis=1),
                "served": bc(serv, served, n_c),
                "n_active": bc(serv, active, n_c),
                "buffer": bc(serv, buf, n_c),
                "hol_sum": bc(serv, hol, n_c),
                "hol_max": bmax(serv, hol, n_c),
                "cqi_sum": bc(serv, cqi, n_c),
                "cqi_n": bc(serv, np.ones(n_u), n_c),
                "sinr_sum": bc(serv, sinr, n_c),
                "n_ue": bc(serv, np.ones(n_u), n_c),
                "tx": bc(serv, tx, n_c),
                "err": bc(serv, err, n_c),
            },
            "slice": {
                "prb": prb_cs,
                "quota": np.full((n_c, n_s), float(n_b // n_s)),
                "served": bc(key, served, n_c * n_s).reshape(n_c, n_s),
                "n_active": bc(key, active, n_c * n_s).reshape(n_c, n_s),
                "buffer": bc(key, buf, n_c * n_s).reshape(n_c, n_s),
                "hol_sum": bc(key, hol, n_c * n_s).reshape(n_c, n_s),
                "hol_max": bmax(key, hol, n_c * n_s).reshape(n_c, n_s),
                "tx": bc(key, tx, n_c * n_s).reshape(n_c, n_s),
                "err": bc(key, err, n_c * n_s).reshape(n_c, n_s),
            },
            "ue": {
                "serving": serv.astype(float),
                "slice": sl.astype(float),
                "prb": prb_ue,
                "served": served,
                "buffer": buf,
                "hol_sum": hol,
                "active": active.astype(float),
                "cqi_sum": cqi,
                "cqi_n": np.ones(n_u),
                "sinr_sum": sinr,
                "tx": tx.astype(float),
                "err": err.astype(float),
            },
        }
        col.add(sample)
    return col.pop_report(end)
