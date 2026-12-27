"""The simulated RAN seen as one E2 node (``docs/specs/oran.md`` §2).

:class:`E2Node` wraps a :class:`~vektorran.core.engine.Simulator`: it describes the RAN
(:class:`~vektorran.oran.model.E2NodeInfo`), turns every slot into a per-slot measurement sample (from the
``SlotReport`` and the ``SlotContext`` of the slot, so no extra simulation work is done) and applies validated
RC-style controls through hooks that already exist in the engine: ``slice_allocator/external.set_shares``, the
slice weights of ``scheduler/sliced``, the ``params`` of the scheduler components, the metric of
:class:`~vektorran.mac.base.MetricScheduler` and ``A3Handover.set_cio``.

With ``node_scope="per_gnb"`` the same object serves every gNB: :attr:`E2Node.info` describes the whole RAN and
:meth:`E2NodeInfo.select` gives the view of one gNB (or of a set of them); :func:`node_table` lists the nodes.

PT-BR: A RAN simulada vista como um nó E2 (``docs/specs/oran.md`` §2).

:class:`E2Node` envolve um :class:`~vektorran.core.engine.Simulator`: descreve a RAN
(:class:`~vektorran.oran.model.E2NodeInfo`), transforma cada slot numa amostra de medidas (a partir do
``SlotReport`` e do ``SlotContext`` do slot, sem trabalho adicional de simulação) e aplica controles no estilo RC
já validados por meio de ganchos que o motor já oferece: ``slice_allocator/external.set_shares``, os pesos das
fatias do ``scheduler/sliced``, os ``params`` dos componentes de escalonamento, a métrica de
:class:`~vektorran.mac.base.MetricScheduler` e ``A3Handover.set_cio``.

Com ``node_scope="per_gnb"`` o mesmo objeto atende a todos os gNBs: :attr:`E2Node.info` descreve a RAN inteira e
:meth:`E2NodeInfo.select` fornece a visão de um gNB (ou de um conjunto deles); :func:`node_table` lista os nós.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.oran.model import (
    ControlError,
    E2NodeInfo,
    HandoverOffsetControl,
    RcControl,
    SchedulerInfo,
    SchedulerParamsControl,
    SliceQuotaControl,
    SliceWeightControl,
    UeWeightControl,
)

__all__ = ["E2Node", "node_table"]


def _scalar_params(params: Any) -> dict[str, Any]:
    """The scalar (number / bool) entries of a parameter model.

    PT-BR: As entradas escalares (número / bool) de um modelo de parâmetros.
    """
    d = params.model_dump() if hasattr(params, "model_dump") else dict(params or {})
    return {k: v for k, v in d.items() if isinstance(v, (bool, int, float))}


class E2Node:
    """E2-node view of a simulator (module docstring).

    PT-BR: Visão de nó E2 de um simulador (docstring do módulo).
    """

    def __init__(self, sim: Any, node_scope: str = "ran"):
        self.sim = sim
        self.node_scope = str(node_scope)
        self._sliced: Any = None
        if sim.config.slicing is not None or sim.config.mac.scheduler.name == "sliced":
            from vektorran.slicing.scheduler import sliced_of

            self._sliced = sliced_of(sim)
        self._ue_w: np.ndarray | None = None
        self.info: E2NodeInfo = self.describe()

    # ------------------------------------------------------------------ description / descrição
    def schedulers(self) -> dict[str, Any]:
        """Controllable scheduler instances: ``{"": scheduler}`` without slicing, ``{slice: scheduler}`` with it.

        PT-BR: Instâncias de escalonador controláveis: ``{"": escalonador}`` sem fatiamento, ``{fatia: escalonador}``
        com fatiamento.
        """
        if self._sliced is not None:
            return dict(zip(self._sliced.table.names, self._sliced.schedulers, strict=True))
        return {"": self.sim.scheduler}

    def describe(self) -> E2NodeInfo:
        """The current :class:`E2NodeInfo` of the simulator.

        PT-BR: O :class:`E2NodeInfo` atual do simulador.
        """
        sim, info = self.sim, self.sim.info
        scheds: dict[str, SchedulerInfo] = {}
        for key, s in self.schedulers().items():
            # Explicit opt-in class flags (mac/base.py), never guessed from the code.
            # PT: Flags de adesão explícita da classe (mac/base.py), nunca inferidas do código.
            params = _scalar_params(getattr(s, "params", None))
            scheds[key] = SchedulerInfo(
                name=str(getattr(s, "name", type(s).__name__)),
                params_model=type(s).Params,
                params=params,
                ue_weights=bool(getattr(type(s), "supports_ue_weight", False)),
                runtime_params=frozenset(getattr(type(s), "runtime_params", ())) & set(params),
            )
        controls = ["scheduler_params"] if any(si.runtime_params for si in scheds.values()) else []
        if scheds and all(si.ue_weights for si in scheds.values()):
            controls.append("ue_weight")
        names: tuple[str, ...] = ("default",)
        budget: tuple[float, ...] = (float("inf"),)
        init: tuple[float, ...] = (1.0,)
        alloc_name = None
        if self._sliced is not None:
            t = self._sliced.table
            names = tuple(t.names)
            budget = tuple(float(x) for x in t.delay_budget_s)
            init = tuple(float(x) for x in t.fixed_shares())
            alloc_name = str(getattr(self._sliced.allocator, "name", "") or "")
            controls.append("slice_weight")
            if callable(getattr(self._sliced.allocator, "set_shares", None)):
                controls.append("slice_quota")
        ho = sim.handover is not None and callable(getattr(sim.handover, "set_cio", None))
        if ho:
            controls.append("handover_offset")
        return E2NodeInfo(
            n_cells=int(info.n_cells),
            n_ues=int(info.n_ues),
            n_rb=int(info.n_rb),
            slot_duration_s=float(info.slot_duration_s),
            cell_site=tuple(int(x) for x in sim.cells.site),
            slice_names=names,
            sliced=self._sliced is not None,
            slice_allocator=alloc_name,
            slice_delay_budget_s=budget,
            slice_initial_shares=init,
            schedulers=scheds,
            handover_cio=ho,
            controls=tuple(sorted(controls)),
            node_scope=self.node_scope,
        )

    # ------------------------------------------------------------------ measurements / medidas
    def sample(self, report: Any, ctx: Any, levels: set[str]) -> dict[str, dict[str, np.ndarray]]:
        """Per-slot measurement sample of ``levels`` (see :data:`vektorran.oran.kpm.OPS` for the fields).

        HOL delay and CQI come from the slot context (what the scheduler saw); PRBs, served bits, HARQ outcome,
        end-of-slot buffer and SINR from the slot report. A UE is active in a slot if it has data queued at the end
        of the slot, was scheduled in it, or had a positive HOL delay at its start.

        PT-BR: Amostra de medidas por slot dos ``levels`` (ver :data:`vektorran.oran.kpm.OPS` para os campos).

        Atraso HOL e CQI vêm do contexto do slot (o que o escalonador viu); PRBs, bits servidos, resultado do HARQ,
        buffer ao fim do slot e SINR vêm do relatório do slot. Um UE está ativo num slot se tem dados em fila ao fim
        do slot, foi escalonado nele ou tinha atraso HOL positivo no seu início.
        """
        info = self.info
        n_c, n_u, n_s = info.n_cells, info.n_ues, info.n_slices
        ue = report.ue
        serv = np.asarray(ue["serving_cell"], dtype=np.int64)
        served = np.asarray(ue["served_bits"], dtype=float)
        buf_end = np.asarray(ue["buffer_bits"], dtype=float)
        hol = np.asarray(ctx.hol_delay_s, dtype=float) if ctx is not None else np.zeros(n_u)
        tx = np.asarray(ue["scheduled"], dtype=bool)
        # active = had data in the slot: queued at its end, transmitted in it, or a head-of-line packet at its
        # start (``ctx.buffer_bits`` may alias the live traffic buffer, so it is not read here)
        # PT: ativo = teve dados no slot: em fila ao fim dele, transmitidos nele ou um pacote de cabeça de fila no
        # PT: início (``ctx.buffer_bits`` pode ser um alias do buffer vivo do tráfego, por isso não é lido aqui)
        active = (buf_end > 0) | tx | (hol > 0)
        hol_a = np.where(active, hol, 0.0)
        err = tx & ~np.asarray(ue["ack"], dtype=bool)
        sinr = np.asarray(ue["wideband_sinr_db"], dtype=float)
        cqi_wb = getattr(getattr(ctx, "csi", None), "cqi_wb", None)
        cqi = np.asarray(cqi_wb, dtype=float) if cqi_wb is not None else np.full(n_u, np.nan)
        has_cqi = np.isfinite(cqi)
        stats = report.extra.get("slicing")
        out: dict[str, dict[str, np.ndarray]] = {}

        def bc(key: np.ndarray, w: Any, n: int) -> np.ndarray:
            return np.bincount(key, weights=np.asarray(w, dtype=float), minlength=n)

        def bmax(key: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
            m = np.zeros(n)
            np.maximum.at(m, key, v)
            return m

        if "cell" in levels:
            out["cell"] = {
                "prb": np.asarray(report.cell["rb_used"], dtype=float),
                "served": bc(serv, served, n_c),
                "n_active": bc(serv, active, n_c),
                "buffer": bc(serv, buf_end, n_c),
                "hol_sum": bc(serv, hol_a, n_c),
                "hol_max": bmax(serv, hol_a, n_c),
                "cqi_sum": bc(serv, np.where(has_cqi, cqi, 0.0), n_c),
                "cqi_n": bc(serv, has_cqi, n_c),
                "sinr_sum": bc(serv, sinr, n_c),
                "n_ue": bc(serv, np.ones(n_u), n_c),
                "tx": bc(serv, tx, n_c),
                "err": bc(serv, err, n_c),
            }
        sl = np.asarray(stats.ue_slice, dtype=np.int64) if stats is not None else np.zeros(n_u, dtype=np.int64)
        if "slice" in levels:
            key = serv * n_s + sl
            n = n_c * n_s

            def r(a: np.ndarray) -> np.ndarray:
                return a.reshape(n_c, n_s)

            if stats is not None:
                prb, quota = np.asarray(stats.prb, dtype=float), np.asarray(stats.quota, dtype=float)
            else:
                prb = np.asarray(report.cell["rb_used"], dtype=float)[:, None]
                quota = np.full((n_c, 1), float(info.n_rb))
            out["slice"] = {
                "prb": prb,
                "quota": quota,
                "served": r(bc(key, served, n)),
                "n_active": r(bc(key, active, n)),
                "buffer": r(bc(key, buf_end, n)),
                "hol_sum": r(bc(key, hol_a, n)),
                "hol_max": r(bmax(key, hol_a, n)),
                "tx": r(bc(key, tx, n)),
                "err": r(bc(key, err, n)),
            }
        if "ue" in levels:
            out["ue"] = {
                "serving": serv.astype(float),
                "slice": sl.astype(float),
                "prb": np.asarray(ue["n_rb"], dtype=float),
                "served": served,
                "buffer": buf_end,
                "hol_sum": hol_a,
                "active": active.astype(float),
                "cqi_sum": np.where(has_cqi, cqi, 0.0),
                "cqi_n": has_cqi.astype(float),
                "sinr_sum": sinr,
                "tx": tx.astype(float),
                "err": err.astype(float),
            }
        return out

    # ------------------------------------------------------------------ control / controle
    def apply(self, control: RcControl) -> None:
        """Apply a control already validated with :meth:`RcControl.check` (takes effect from the scheduling
        decision of the current slot when called before it).

        PT-BR: Aplica um controle já validado com :meth:`RcControl.check` (vale a partir da decisão de escalonamento
        do slot atual quando chamado antes dela).
        """
        if isinstance(control, SliceQuotaControl):
            self._sliced.allocator.set_shares(control.cell, np.asarray(control.shares, dtype=float))
        elif isinstance(control, SliceWeightControl):
            self._sliced.table.weight[...] = np.asarray(control.weights, dtype=float)
        elif isinstance(control, SchedulerParamsControl):
            scheds = self.schedulers()
            for key in control.targets(self.info):
                s = scheds[key]
                s.params = type(s).Params.model_validate({**s.params.model_dump(), **dict(control.params)})
        elif isinstance(control, UeWeightControl):
            self._set_ue_weights(control.weights)
        elif isinstance(control, HandoverOffsetControl):
            ho = self.sim.handover
            if isinstance(control.cio_db, dict):
                cio = np.asarray(ho.cio_db, dtype=float).copy()
                for c, v in control.cio_db.items():
                    cio[c] = v
            else:
                cio = np.asarray(control.cio_db, dtype=float)
            ho.set_cio(cio)
        else:
            raise ControlError(f"unsupported control {type(control).__name__}")
        self.info = self.describe()

    @property
    def ue_weights(self) -> np.ndarray | None:
        """Current per-UE scheduler weights ``[U]`` (``None`` before the first ``ue_weight`` control).

        PT-BR: Pesos atuais por UE no escalonador ``[U]`` (``None`` antes do primeiro controle ``ue_weight``).
        """
        return None if self._ue_w is None else self._ue_w.copy()

    def _set_ue_weights(self, weights: Any) -> None:
        if self._ue_w is None:
            self._ue_w = np.ones(self.info.n_ues)
            for s in self.schedulers().values():
                self._wrap_metric(s)
        if isinstance(weights, dict):
            for u, w in weights.items():
                self._ue_w[u] = w
        else:
            self._ue_w[...] = np.asarray(weights, dtype=float)

    def _wrap_metric(self, sched: Any) -> None:
        """Multiply the metric of ``sched`` by the per-UE weights (instance attribute, the class is untouched).

        PT-BR: Multiplica a métrica de ``sched`` pelos pesos por UE (atributo da instância; a classe não muda).
        """
        base = sched.metric
        node = self

        def metric(ctx: Any) -> np.ndarray:
            m = np.asarray(base(ctx))
            w = node._ue_w
            return m if w is None else m * (w[:, None] if m.ndim == 2 else w)

        sched.metric = metric


def node_table(info: E2NodeInfo) -> list[dict[str, Any]]:
    """Plain-data list of the E2 nodes of ``info`` (``id``, ``cells``, ``n_cells``, ``controls``): one entry with
    ``node_scope="ran"``, one per gNB with ``"per_gnb"``.

    PT-BR: Lista em dados simples dos nós E2 de ``info`` (``id``, ``cells``, ``n_cells``, ``controls``): uma entrada
    com ``node_scope="ran"``, uma por gNB com ``"per_gnb"``.
    """
    out = []
    for nid in info.node_ids:
        v = info.select(nid)
        out.append(
            {"id": int(nid), "cells": list(v.scope_cells), "n_cells": len(v.scope_cells), "controls": list(v.controls)}
        )
    return out
