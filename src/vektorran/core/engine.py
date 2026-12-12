"""The slot-by-slot simulation engine (interfaces v1, ``docs/INTERFACES.md``).

Order of one slot (``Simulator.step``), as fixed by ``docs/ARCHITECTURE.md``:

1. mobility (distance moved per UE is accumulated) → 2. large scale for UEs that moved more
   than ``simulation.ls_update_distance_m`` (geometry with wrap-around, LOS, pathloss,
   shadowing, antenna) + association/handover → 3. fading → 4. traffic arrivals and drops →
5. CSI: measurement of this slot's channel with the interference of the *previous* slot's
   allocations (or full load, ``phy.csi_interference``), then ``csi.available`` → per-RB
   estimates of the link adaptation → :class:`SlotContext` →
6. scheduling → 7. per-RB SINR with the interference of the *actual* allocations →
8. effective SINR → HARQ combining → BLER → decode (ACK/NACK) →
9. HARQ feedback events → traffic delivered/lost/requeued, OLLA update, EWMA throughput →
10. metrics and observers.

Steps 1–5 are :meth:`Simulator.begin_slot`, steps 7–10 :meth:`Simulator.end_slot`; an RL
agent can decide in between (``ctx.action = ...``, or ``step(action=...)`` /
``step(allocation=...)``). Downlink.

MIMO path (interfaces v1.2, :mod:`vektorran.core.mimo`): when ``phy.mimo.mode`` resolves to MIMO
(``phy.max_layers > 1`` or ``carrier.n_tx/n_rx > 1``) step 3 uses ``fading.matrix`` (or the spatial
fallback), step 5 hands the whitened serving channel to the CSI model (RI/PMI/CQI) and step 7
computes the per-RB, per-layer post-receiver SINR (MMSE/ZF/MRC) with the precoded interference
of the actual allocations (``phy.precoder``, MU groups with ``phy.mimo.mu_precoder``). The SISO
path is untouched.

Interfaces v1.1 hooks: optional keywords (``pathloss.compute(ue_idx=, cell_site=)``,
``csi.measure(rng=)``, ``harq.register_tx(modcod=)``, ``traffic.delivered(tx_slot=)``) are only
passed to components whose signature accepts them; ``link_adaptation.reset_offset(ue)`` is called
for UEs that change serving cell; sparse :class:`FadingOutput` is consumed without a dense
[C,U,B] array (:class:`RxPower`).

PT-BR: O motor de simulação slot a slot (interfaces v1, ``docs/INTERFACES.md``).

Ordem de um slot (``Simulator.step``), como fixada por ``docs/ARCHITECTURE.md``:

1. mobilidade (a distância percorrida por UE é acumulada) → 2. grande escala para os UEs que se moveram mais que
   ``simulation.ls_update_distance_m`` (geometria com wrap-around, LOS, perda de percurso, sombreamento,
   antena) + associação/handover → 3. desvanecimento → 4. chegadas e descartes de tráfego →
5. CSI: medição do canal deste slot com a interferência das alocações do slot *anterior* (ou plena carga,
   ``phy.csi_interference``), depois ``csi.available`` → estimativas por RB da adaptação de enlace →
   :class:`SlotContext` →
6. escalonamento → 7. SINR por RB com a interferência das alocações *reais* →
8. SINR efetiva → combinação HARQ → BLER → decodificação (ACK/NACK) →
9. eventos de feedback HARQ → tráfego entregue/perdido/reenfileirado, atualização do OLLA, vazão EWMA →
10. métricas e observadores.

Os passos 1–5 são :meth:`Simulator.begin_slot`, os passos 7–10 :meth:`Simulator.end_slot`; um agente de RL pode
decidir no meio (``ctx.action = ...``, ou ``step(action=...)`` / ``step(allocation=...)``). Downlink.

Caminho MIMO (interfaces v1.2, :mod:`vektorran.core.mimo`): quando ``phy.mimo.mode`` resolve para MIMO
(``phy.max_layers > 1`` ou ``carrier.n_tx/n_rx > 1``) o passo 3 usa ``fading.matrix`` (ou o fallback
espacial), o passo 5 entrega o canal servidor branqueado ao modelo de CSI (RI/PMI/CQI) e o passo 7 calcula a
SINR pós-receptor por RB e por camada (MMSE/ZF/MRC) com a interferência precodificada das alocações reais
(``phy.precoder``, grupos MU com ``phy.mimo.mu_precoder``). O caminho SISO não é alterado.

Hooks das interfaces v1.1: palavras-chave opcionais (``pathloss.compute(ue_idx=, cell_site=)``,
``csi.measure(rng=)``, ``harq.register_tx(modcod=)``, ``traffic.delivered(tx_slot=)``) só são passadas a
componentes cuja assinatura as aceita; ``link_adaptation.reset_offset(ue)`` é chamado para UEs que mudam de
célula servidora; um :class:`FadingOutput` esparso é consumido sem um array denso [C,U,B] (:class:`RxPower`).
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from vektorran.core import registry
from vektorran.core.component import Component
from vektorran.core.config import ScenarioConfig, load_scenario
from vektorran.core.events import EventQueue
from vektorran.core.interfaces import (
    Allocation,
    FadingOutput,
    HoEvents,
    Layout,
    SinrMeasurement,
    SlotContext,
    SlotReport,
    SystemInfo,
)
from vektorran.core.mimo import MimoPath, is_mimo
from vektorran.core.results import Results, ResultsRecorder, build_provenance
from vektorran.core.rng import RngStreams
from vektorran.core.state import CellState, LinkState, UeState, gcs_angles, lin2db, link_geometry

Observer = Callable[[SlotReport], Any]


def accepts(fn: Any, name: str) -> bool:
    """True if callable ``fn`` takes a parameter ``name`` (or ``**kwargs``).

    PT-BR: True se o callable ``fn`` recebe um parâmetro ``name`` (ou ``**kwargs``).
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class RxPower:
    """Received power per RB of every link with small-scale fading, in one of three forms:

    * ``flat``: ``p2`` [C,U] (frequency-flat gain);
    * ``full``: ``p3`` [C,U,B] (dense gain);
    * ``sparse``: ``rx`` [C,U] times ``background`` for every link, plus the detailed links
      ``(cells[k], ues[k])`` with gain ``gk`` [K,B'] (sparse :class:`FadingOutput`); the
      interference sum is ``bg·rxᵀa + S·(Δ ∘ a[cells])`` with the one-hot S [U,K].

    PT-BR: Potência recebida por RB de todo enlace com desvanecimento de pequena escala, numa de três formas:

    * ``flat``: ``p2`` [C,U] (ganho plano em frequência);
    * ``full``: ``p3`` [C,U,B] (ganho denso);
    * ``sparse``: ``rx`` [C,U] vezes ``background`` para todo enlace, mais os enlaces detalhados
      ``(cells[k], ues[k])`` com ganho ``gk`` [K,B'] (:class:`FadingOutput` esparso); a soma de interferência é
      ``bg·rxᵀa + S·(Δ ∘ a[cells])`` com a matriz one-hot S [U,K].
    """

    def __init__(self, rx: np.ndarray, fo: FadingOutput, info: SystemInfo, cache: dict[str, Any]):
        self.mode = "flat"
        self.n_rb = info.n_rb
        self.p2: np.ndarray | None = None
        self.p3: np.ndarray | None = None
        if fo.is_sparse and fo.gain is not None:
            self.mode = "sparse"
            cells = np.asarray(fo.cells, dtype=np.int64)
            ues = np.asarray(fo.ues, dtype=np.int64)
            key = (id(fo.cells), cells.size, cache.get("version_now"))
            if cache.get("key") != key:
                n_u = info.n_ues
                k = cells.size
                cache["key"] = key
                cache["S"] = sp.csr_matrix((np.ones(k), (ues, np.arange(k))), shape=(n_u, k))
                cache["rx_k"] = rx[cells, ues]
                cache["link_key"] = np.sort(cells * n_u + ues)
                cache["order"] = np.argsort(cells * n_u + ues, kind="stable")
            self.cells, self.ues = cells, ues
            self.rx, self.bg = rx, float(fo.background)
            self.S, self.order, self.link_key = cache["S"], cache["order"], cache["link_key"]
            g = np.asarray(fo.gain, dtype=np.float64)
            self.gk = g
            self.delta = cache["rx_k"][:, None] * (g - self.bg)  # [K,B']
            return
        g = fo.gain if fo.gain is not None else np.mean(np.abs(fo.H) ** 2, axis=(2, 3))
        g = np.asarray(g)
        if g.ndim < 3 or g.shape[-1] == 1:
            g2 = g.reshape(g.shape[:2]) if g.ndim == 3 else g
            self.p2 = rx * float(g2.flat[0]) if g2.size == 1 else rx * g2  # [C,U]
        else:
            self.mode = "full"
            self.p3 = rx[:, :, None] * np.broadcast_to(g, (info.n_cells, info.n_ues, info.n_rb))

    def _serving_gain(self, serv: np.ndarray) -> np.ndarray:
        """[U,B'] gain of the serving link (background if not detailed).

        PT-BR: [U,B'] ganho do enlace servidor (background se não detalhado).
        """
        n_u = serv.shape[0]
        key = serv.astype(np.int64) * n_u + np.arange(n_u)
        pos = np.searchsorted(self.link_key, key)
        pos_c = np.minimum(pos, max(self.link_key.size - 1, 0))
        found = (self.link_key.size > 0) & (self.link_key[pos_c] == key) if self.link_key.size else np.zeros(n_u, bool)
        out = np.full((n_u, self.gk.shape[1]), self.bg)
        if np.any(found):
            out[found] = self.gk[self.order[pos_c[found]]]
        return out

    def sinr(self, serv: np.ndarray, active: np.ndarray | None, noise_mw: float) -> np.ndarray:
        """[U,B] SINR of the serving links with interferers on ``active`` [C,B] (None = all).

        PT-BR: [U,B] SINR dos enlaces servidores com interferentes em ``active`` [C,B] (None = todos).
        """
        n_u, n_b = serv.shape[0], self.n_rb
        u = np.arange(n_u)
        if self.mode == "flat":
            p2 = self.p2
            assert p2 is not None
            s = p2[serv, u]
            if active is None:
                col = s / (p2.sum(axis=0) - s + noise_mw)
                return np.broadcast_to(col[:, None], (n_u, n_b))
        s, interf = self.signal_interference(serv, active)
        return s / (np.maximum(interf, 0.0) + noise_mw)

    def signal_interference(self, serv: np.ndarray, active: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """``(signal, interference)`` [U,B] received powers per RB of the serving links with the
        interferers on ``active`` [C,B] (None = all cells on all RBs).

        PT-BR: ``(signal, interference)`` [U,B] potências recebidas por RB dos enlaces servidores com os interferentes
        em
        ``active`` [C,B] (None = todas as células em todos os RBs).
        """
        n_u, n_b = serv.shape[0], self.n_rb
        u = np.arange(n_u)
        if self.mode == "flat":
            p2 = self.p2
            assert p2 is not None
            s = p2[serv, u]
            if active is None:
                return (
                    np.broadcast_to(s[:, None], (n_u, n_b)),
                    np.broadcast_to((p2.sum(axis=0) - s)[:, None], (n_u, n_b)),
                )
            a = active.astype(float)
            return np.broadcast_to(s[:, None], (n_u, n_b)), p2.T @ a - s[:, None] * a[serv]
        if self.mode == "full":
            p3 = self.p3
            assert p3 is not None
            s3 = p3[serv, u, :]
            if active is None:
                return s3, p3.sum(axis=0) - s3
            a = active.astype(float)
            return s3, np.einsum("cub,cb->ub", p3, a) - s3 * a[serv]
        # sparse
        # PT: esparso
        s = self.rx[serv, u][:, None] * self._serving_gain(serv)  # [U,B']
        s = np.broadcast_to(s, (n_u, n_b))
        if active is None:
            tot = self.bg * self.rx.sum(axis=0)[:, None] + self.S @ self.delta  # [U,B']
            return s, np.broadcast_to(tot, (n_u, n_b)) - s
        a = active.astype(float)
        tot = self.bg * (self.rx.T @ a) + self.S @ (self.delta * a[self.cells])
        return s, tot - s * a[serv]


class LargeScalePolicy:
    """When to refresh the large scale of each UE (``mobility.md`` §2: after
    ``distance_m`` metres moved). Override ``due`` for other policies (time-based, ...).

    PT-BR: Quando atualizar a grande escala de cada UE (``mobility.md`` §2: após ``distance_m`` metros percorridos).
    Sobrescreva ``due`` para outras políticas (baseadas em tempo, ...).
    """

    def __init__(self, distance_m: float):
        self.distance_m = float(distance_m)

    def due(self, moved_m: np.ndarray, slot: int) -> np.ndarray:
        """[U] bool — UEs whose large scale must be recomputed now.

        PT-BR: [U] bool — UEs cuja grande escala deve ser recalculada agora.
        """
        return moved_m >= self.distance_m


class Simulator:
    """Downlink system-level simulator (see module docstring).

    PT-BR: Simulador sistêmico de downlink (ver a docstring do módulo).
    """

    def __init__(
        self,
        config: ScenarioConfig | str | Path | Mapping[str, Any],
        seed: int | None = None,
        overrides: Mapping[str, Any] | None = None,
    ):
        self.config: ScenarioConfig = load_scenario(config, overrides)
        self.events = EventQueue()
        self._observers: list[Any] = []
        self.ls_policy = LargeScalePolicy(self.config.simulation.ls_update_distance_m)
        self.reset(seed)

    # ================================================================== lifecycle / ciclo de vida
    def _make(self, kind: str, spec: Any) -> Component:
        return registry.create(kind, spec.name, spec.params)

    def reset(self, seed: int | None = None) -> None:
        """(Re)build every component and the initial state. Same seed → same run.

        PT-BR: (Re)constrói todo componente e o estado inicial. Mesma semente → mesma execução.
        """
        cfg = self.config
        self.seed = cfg.simulation.seed if seed is None else int(seed)
        self.rng = RngStreams(self.seed)
        self.events.clear()

        comps: dict[str, Component] = {}
        for path, kind, spec in cfg.components():
            comps[path] = self._make(kind, spec)
        self.components = comps
        self.deployment = comps["deployment"]
        self.mobility = comps["mobility"]
        self.los_model = comps["channel.los"]
        self.pathloss = comps["channel.pathloss"]
        self.shadowing = comps["channel.shadowing"]
        self.fading = comps["channel.fading"]
        self.antenna = comps["antenna"]
        self.csi = comps["phy.csi"]
        self.link = comps["phy.link_abstraction"]
        self.la = comps["phy.link_adaptation"]
        self.harq = comps["phy.harq"]
        self.scheduler = comps["mac.scheduler"]
        self.traffic = comps["traffic"]
        self.association = comps["rrm.association"]
        self.handover = comps.get("rrm.handover")
        self.metrics = [c for p, c in comps.items() if p.startswith("metrics[")]

        layout: Layout = self.deployment.place(self.rng["deployment"])  # type: ignore[attr-defined]
        _check_layout(layout)
        self.layout = layout
        car, phy = cfg.carrier, cfg.phy
        mcfg = phy.mimo
        mimo_on = is_mimo(mcfg.mode, car.n_tx, car.n_rx, phy.max_layers)
        ports = None
        if mimo_on:
            from vektorran.antenna.codebook import port_layout

            ports = port_layout(car.n_tx, mcfg.n1, mcfg.n2, mcfg.o1, mcfg.o2)
        self.info = SystemInfo(
            n_cells=layout.n_cells,
            n_ues=layout.n_ues,
            n_rb=int(car.n_rb or 1),
            n_sites=int(np.unique(layout.cell_site).size),
            fc_hz=car.fc_ghz * 1e9,
            bandwidth_hz=car.bandwidth_mhz * 1e6,
            numerology=int(cfg.simulation.numerology or 0),
            scs_hz=float(cfg.simulation.scs_khz or 15.0) * 1e3,
            slot_duration_s=cfg.slot_duration_s,
            bs_tx_power_dbm=car.bs_tx_power_dbm,
            noise_figure_db=car.ue_noise_figure_db,
            n_tx=car.n_tx,
            n_rx=car.n_rx,
            max_layers=phy.max_layers,
            n_re_per_rb=phy.n_re_per_rb,
            scenario=cfg.propagation_scenario,
            ports=ports,
            receiver=mcfg.receiver,
            mimo=mimo_on,
        )
        info = self.info
        tx = (
            np.asarray(layout.cell_tx_power_dbm, dtype=float)
            if layout.cell_tx_power_dbm is not None
            else np.full(info.n_cells, car.bs_tx_power_dbm)
        )
        self.cells = CellState(
            pos_m=np.asarray(layout.cell_pos_m, dtype=float),
            azimuth_deg=np.asarray(layout.cell_azimuth_deg, dtype=float),
            site=np.asarray(layout.cell_site, dtype=np.int32),
            tx_power_dbm=tx,
        )
        self.cell_orientation_deg = layout.cell_orientation_deg()
        ue_pos = np.asarray(layout.ue_pos_m, dtype=float)
        if mimo_on and comps.get("phy.precoder") is None:  # v1.2: default SU precoder / PT: v1.2: precoder SU default
            comps["phy.precoder"] = registry.create("precoder", "type1", {})
        self.precoder = comps.get("phy.precoder")
        for c in comps.values():
            c.bind(layout)
        for c in comps.values():
            c.reset(info)
        self._mimo: MimoPath | None = None
        if mimo_on:
            self._mimo = MimoPath(info, mcfg, self.precoder, comps.get("phy.mimo.mu_precoder"), self.rng["mimo"])
        # optional mobility hook: initial positions (e.g. trajectories), after reset
        # PT: hook opcional de mobilidade: posições iniciais (p.ex. trajetórias), após o reset
        init_pos = getattr(self.mobility, "init_position", None)
        if init_pos is not None:
            ue_pos = np.array(init_pos(ue_pos, self.rng["mobility"]), dtype=float)
            if ue_pos.shape != (info.n_ues, 3):
                raise ValueError("mobility.init_position must return [U,3] positions")
        # v1.1: velocities are drawn after reset (mobility state may be created in reset)
        # PT: v1.1: as velocidades são sorteadas após o reset (o estado da mobilidade pode ser criado no reset)
        self.ues = UeState(
            pos_m=ue_pos,
            vel_mps=np.array(
                self.mobility.init_velocity(ue_pos, self.rng["mobility"]),  # type: ignore[attr-defined]
                dtype=float,
            ),
            indoor=np.asarray(layout.ue_indoor, dtype=bool),
            serving_cell=np.full(info.n_ues, -1, dtype=np.int32),
        )
        # optional v1.1 keywords, passed only to components that accept them
        # PT: palavras-chave opcionais da v1.1, passadas só aos componentes que as aceitam
        self._pl_kw = {k for k in ("ue_idx", "cell_site") if accepts(self.pathloss.compute, k)}  # type: ignore[attr-defined]
        self._csi_rng = accepts(self.csi.measure, "rng")  # type: ignore[attr-defined]
        self._harq_modcod = accepts(self.harq.register_tx, "modcod")  # type: ignore[attr-defined]
        self._traffic_tx_slot = accepts(self.traffic.delivered, "tx_slot")  # type: ignore[attr-defined]
        self._la_reset = getattr(self.la, "reset_offset", None)
        self._los_kw = (
            {k for k in ("ue_idx", "ue_pos_m") if accepts(self.los_model.sample, k)}  # type: ignore[attr-defined]
            if hasattr(self.los_model, "sample")
            else set()
        )
        self._ho_rng = self.handover is not None and accepts(self.handover.start, "rng")  # type: ignore[attr-defined]
        self._ho_step_rng = self.handover is not None and accepts(self.handover.step, "rng")  # type: ignore[attr-defined]
        self._harq_flush = getattr(self.harq, "flush", None)
        self._csi_invalidate = getattr(self.csi, "invalidate", None)
        self._rx_cache: dict[str, Any] = {}
        self._rxp: RxPower | None = None
        self.noise_rb_mw = float(10.0 ** (info.noise_power_rb_dbm / 10.0))
        self.cell_bias_db = np.full(info.n_cells, cfg.rrm.cell_bias_db)

        self.slot = 0
        self.t_s = 0.0
        self._ctx: SlotContext | None = None
        self._links_version = 0
        self._next_tb = 0
        self.moved_m = np.zeros(info.n_ues)
        self.eligible_base = np.ones(info.n_ues, dtype=bool)
        self.prev_active = np.ones((info.n_cells, info.n_rb), dtype=bool)  # slot 0: full load / PT: slot 0: plena carga
        self.avg_tput_bps = np.full(info.n_ues, cfg.mac.avg_init_bits_per_slot / info.slot_duration_s)
        self._ho_events = HoEvents.empty()
        self._init_links()
        rsrp = self.rsrp_dbm()
        self._set_serving(
            self.association.associate(rsrp, self.sinr_wb_matrix_db(), self.cell_bias_db, self.rng["association"])  # type: ignore[attr-defined]
        )
        if self.handover is not None:
            if self._ho_rng:
                self.handover.start(self.ues.serving_cell.copy(), rsrp, rng=self.rng["handover"])  # type: ignore[attr-defined]
            else:
                self.handover.start(self.ues.serving_cell.copy(), rsrp)  # type: ignore[attr-defined]

        self.recorder: ResultsRecorder | None = None
        if cfg.results.record:
            self.recorder = ResultsRecorder(info, cfg.results.ue_fields, cfg.results.cell_fields, cfg.results.every)
        for obs in self._observers:
            hook = getattr(obs, "on_reset", None)
            if hook is not None:
                hook(self)

    # ================================================================== observers / observadores
    def add_observer(self, observer: Observer | Any) -> None:
        """Register a callable ``f(report)`` or an object with ``on_slot(report)``
        (optional ``on_reset(sim)``), called at the end of every slot.

        PT-BR: Registra um callable ``f(report)`` ou um objeto com ``on_slot(report)`` (``on_reset(sim)`` opcional),
        chamado
        ao fim de cada slot.
        """
        self._observers.append(observer)

    def remove_observer(self, observer: Any) -> None:
        self._observers.remove(observer)

    # ================================================================== large scale / grande escala
    def _init_links(self) -> None:
        n_c, n_u = self.info.n_cells, self.info.n_ues
        z = np.zeros((n_c, n_u))
        self.links = LinkState(
            d2d_m=z.copy(),
            d3d_m=z.copy(),
            az_rel_deg=z.copy(),
            el_deg=z.copy(),
            los=np.zeros((n_c, n_u), dtype=bool),
            pathloss_db=z.copy(),
            shadowing_db=z.copy(),
            antenna_gain_db=z.copy(),
            coupling_db=z.copy(),
            rx_rb_mw=z.copy(),
            theta_deg=z.copy(),
            phi_deg=z.copy(),
            ue_vel_mps=self.ues.vel_mps,
            serving_cell=self.ues.serving_cell,
            ue_pos_m=self.ues.pos_m,
        )
        self.update_large_scale(None)

    def update_large_scale(self, ue_idx: np.ndarray | None) -> None:
        """Recompute the [C,U] large-scale columns of ``ue_idx`` (``None`` = all UEs).
        Hook for partial/periodic refresh policies (see :class:`LargeScalePolicy`).

        PT-BR: Recalcula as colunas [C,U] de grande escala de ``ue_idx`` (``None`` = todos os UEs). Hook para políticas
        de
        atualização parcial/periódica (ver :class:`LargeScalePolicy`).
        """
        cells, ues, info, lay, L = self.cells, self.ues, self.info, self.layout, self.links
        cols = np.arange(info.n_ues) if ue_idx is None else np.asarray(ue_idx)
        if cols.size == 0:
            return
        pos = ues.pos_m[cols]
        d2d, d3d, az_rel, el = link_geometry(cells.pos_m, cells.azimuth_deg, pos, lay.wrap_offsets_m)
        theta, phi = gcs_angles(az_rel, el, cells.azimuth_deg)
        indoor = ues.indoor[cols]
        d2d_in = lay.ue_d2d_in_m[cols] if lay.ue_d2d_in_m is not None else None
        d2d_out = d2d - d2d_in[None, :] if d2d_in is not None else d2d
        p_los = np.asarray(self.los_model.p_los(d2d_out, cells.height_m, pos[:, 2], indoor), dtype=float)  # type: ignore[attr-defined]
        rng_ch = self.rng["channel"]
        pl_kw: dict[str, Any] = {}
        if "ue_idx" in self._pl_kw:
            pl_kw["ue_idx"] = cols
        if "cell_site" in self._pl_kw:
            pl_kw["cell_site"] = cells.site
        if hasattr(self.los_model, "sample"):
            los_kw: dict[str, Any] = {}
            if "ue_idx" in self._los_kw:
                los_kw["ue_idx"] = cols
            if "ue_pos_m" in self._los_kw:
                los_kw["ue_pos_m"] = pos
            los = np.asarray(self.los_model.sample(p_los, rng_ch, cells.site, **los_kw), dtype=bool)  # type: ignore[attr-defined]
        else:  # one U(0,1) per (site, UE): co-sited cells share the LOS state
            # PT: um U(0,1) por (sítio, UE): células co-localizadas compartilham o estado LOS
            u = rng_ch.random((info.n_sites, cols.size))
            _, site_idx = np.unique(cells.site, return_inverse=True)
            los = u[site_idx] < p_los
        pl = np.asarray(
            self.pathloss.compute(  # type: ignore[attr-defined]
                d2d,
                d3d,
                cells.height_m,
                pos[:, 2],
                info.fc_ghz,
                los,
                rng=rng_ch,
                indoor=indoor,
                d2d_in_m=d2d_in,
                o2i_high_loss=lay.ue_o2i_high_loss[cols] if lay.ue_o2i_high_loss is not None else None,
                in_car=lay.ue_in_car[cols] if lay.ue_in_car is not None else None,
                **pl_kw,
            ),
            dtype=float,
        )
        sf = np.asarray(
            self.shadowing.sample(  # type: ignore[attr-defined]
                pos,
                los,
                self.rng["shadowing"],
                ue_idx=cols,
                indoor=indoor,
                floor=lay.ue_floor[cols] if lay.ue_floor is not None else None,
                cell_site=cells.site,
            ),
            dtype=float,
        )
        g = np.asarray(self.antenna.gain_db(theta, phi, self.cell_orientation_deg), dtype=float)  # type: ignore[attr-defined]
        coupling = g - pl + sf
        rx_dbm = (cells.tx_power_dbm - 10.0 * np.log10(info.n_rb))[:, None] + coupling
        for name, val in (
            ("d2d_m", d2d),
            ("d3d_m", d3d),
            ("az_rel_deg", az_rel),
            ("el_deg", el),
            ("theta_deg", theta),
            ("phi_deg", phi),
            ("los", los),
            ("pathloss_db", pl),
            ("shadowing_db", sf),
            ("antenna_gain_db", g),
            ("coupling_db", coupling),
            ("rx_rb_mw", 10.0 ** (rx_dbm / 10.0)),
        ):
            getattr(L, name)[:, cols] = val
        self._links_version += 1
        L.version = self._links_version

    def rsrp_dbm(self) -> np.ndarray:
        """[C,U] RSRP per RE (TS 38.215 §5.1.1): received power per RB − 10log10(12).

        PT-BR: [C,U] RSRP por RE (TS 38.215 §5.1.1): potência recebida por RB − 10log10(12).
        """
        return self.links.rx_rb_dbm() - 10.0 * np.log10(self.info.subcarriers_per_rb)

    def sinr_wb_matrix_db(self) -> np.ndarray:
        """[C,U] full-load wideband SINR if each cell were serving.

        PT-BR: [C,U] SINR wideband a plena carga se cada célula fosse a servidora.
        """
        rx = self.links.rx_rb_mw
        return lin2db(rx / (rx.sum(axis=0) - rx + self.noise_rb_mw))

    def _set_serving(self, new_serving: np.ndarray) -> None:
        """Change the serving cells (v1.1): updates ``links.serving_cell``, bumps
        ``links.version`` (fading re-selection) and resets the OLLA offset of UEs whose serving
        cell changed (``link_adaptation.reset_offset``, if provided).

        PT-BR: Muda as células servidoras (v1.1): atualiza ``links.serving_cell``, incrementa ``links.version`` (nova
        seleção
        no desvanecimento) e zera o offset do OLLA dos UEs cuja célula servidora mudou
        (``link_adaptation.reset_offset``, se fornecido).
        """
        new = np.asarray(new_serving, dtype=np.int32)
        old = self.ues.serving_cell
        changed = np.flatnonzero((old >= 0) & (new != old)) if old.shape == new.shape else np.zeros(0, np.int64)
        if old.shape == new.shape and np.array_equal(new, old):
            return
        self.ues.serving_cell = new.copy()
        self.links.serving_cell = self.ues.serving_cell
        self._links_version += 1
        self.links.version = self._links_version
        if changed.size and self._la_reset is not None:
            self._la_reset(changed)
        if changed.size:
            self._on_serving_change(changed)
        self._update_geometry_sinr()

    def _on_serving_change(self, ue: np.ndarray) -> None:
        """Handover side effects (rrm.md §7): HARQ of the source cell flushed per
        ``rrm.harq_on_ho`` (payload requeued — PDCP-like — or lost) and CSI invalid until the next
        report. Optional component hooks ``harq.flush(ue)`` / ``csi.invalidate(ue)``.

        PT-BR: Efeitos colaterais do handover (rrm.md §7): HARQ da célula de origem esvaziado conforme
        ``rrm.harq_on_ho``
        (payload reenfileirado — à la PDCP — ou perdido) e CSI inválida até o próximo report. Hooks opcionais dos
        componentes ``harq.flush(ue)`` / ``csi.invalidate(ue)``.
        """
        mode = self.config.rrm.harq_on_ho
        if mode != "keep" and self._harq_flush is not None:
            fu, ftb, fbits = self._harq_flush(ue)
            if np.size(fu):
                if mode == "drop":
                    self.traffic.requeue(fu, ftb, fbits, self.slot)  # type: ignore[attr-defined]
                else:
                    self.traffic.lost(fu, ftb, fbits, self.slot, "handover")  # type: ignore[attr-defined]
        if self._csi_invalidate is not None:
            self._csi_invalidate(ue)

    def _update_geometry_sinr(self) -> None:
        rx = self.links.rx_rb_mw
        u = np.arange(self.info.n_ues)
        s = rx[self.ues.serving_cell, u]
        self.wideband_sinr_db = lin2db(s / (rx.sum(axis=0) - s + self.noise_rb_mw))

    # ================================================================== slot
    def begin_slot(self) -> SlotContext:
        """Steps 1–5; returns the context the scheduler (or an RL agent) decides on.

        PT-BR: Passos 1–5; devolve o contexto sobre o qual o escalonador (ou um agente de RL) decide.
        """
        if self._ctx is not None:
            raise RuntimeError("begin_slot() called twice without end_slot()")
        for ev in self.events.pop_due(self.slot):
            ev.callback(self, ev.payload)
        info, ues = self.info, self.ues
        T = info.slot_duration_s
        slot = self.slot

        # 1. mobility  /  2. large scale for UEs that moved enough
        # PT: 1. mobilidade  /  2. grande escala para os UEs que se moveram o suficiente
        if slot > 0:
            new_pos, new_vel = self.mobility.update(ues.pos_m, ues.vel_mps, T, self.rng["mobility"])  # type: ignore[attr-defined]
            if new_pos is not ues.pos_m:
                new_pos = np.asarray(new_pos, dtype=float)
                self.moved_m += np.hypot(*(new_pos[:, :2] - ues.pos_m[:, :2]).T)
                ues.pos_m = new_pos
                self.links.ue_pos_m = new_pos
            ues.vel_mps[...] = new_vel
            due = self.ls_policy.due(self.moved_m, slot)
            if due.any():
                idx = np.flatnonzero(due)
                self.update_large_scale(idx)
                self.moved_m[idx] = 0.0
                mark = getattr(self.mobility, "mark_large_scale_updated", None)
                if mark is not None:
                    mark(due)
                if self.handover is None:
                    self._set_serving(
                        self.association.associate(  # type: ignore[attr-defined]
                            self.rsrp_dbm(), None, self.cell_bias_db, self.rng["association"]
                        )
                    )
                self._update_geometry_sinr()
        if self.handover is not None:
            rsrp = self.rsrp_dbm()
            if self._ho_step_rng:
                self._ho_events = self.handover.step(slot, rsrp, self.wideband_sinr_db, rng=self.rng["handover"])  # type: ignore[attr-defined]
            else:
                self._ho_events = self.handover.step(slot, rsrp, self.wideband_sinr_db)  # type: ignore[attr-defined]
            self._set_serving(self.handover.serving)  # type: ignore[attr-defined]
            self.eligible_base = ~np.asarray(self.handover.interrupted, dtype=bool)  # type: ignore[attr-defined]

        # 3. fading (MIMO path: channel matrices; the SISO-equivalent gains feed RxPower)
        # PT: 3. desvanecimento (caminho MIMO: matrizes de canal; os ganhos SISO equivalentes alimentam o RxPower)
        if self._mimo is not None:
            fo = self._mimo.update_channel(self.fading, self.links, self.t_s, self.rng["fading"])
        else:
            fo = self.fading.channel(self.links, self.t_s, self.rng["fading"])  # type: ignore[attr-defined]
        self._rx_cache["version_now"] = self.links.version
        self._rxp = RxPower(self.links.rx_rb_mw, fo, info, self._rx_cache)

        # 4. traffic
        # PT: 4. tráfego
        self.traffic.arrive(slot, self.t_s, T, self.rng["traffic"])  # type: ignore[attr-defined]

        # 5. CSI (measurement with the previous slot's load or full load) -> LA estimates
        # PT: 5. CSI (medição com a carga do slot anterior ou plena carga) -> estimativas da LA
        full = self.config.phy.csi_interference == "full_load"
        active = None if full or self.prev_active.all() else self.prev_active
        kind = "full_load" if full else "previous_slot"
        if self._mimo is not None:
            assert self._rxp is not None
            # CSI models with a report schedule (``measuring(slot)``) only read the rows of the UEs
            # that measure in this slot: the whitened channels of the others are not computed
            # PT: modelos de CSI com agenda de reports (``measuring(slot)``) só leem as linhas dos UEs que medem neste
            # slot: os
            # canais branqueados dos demais não são calculados
            meas_fn = getattr(self.csi, "measuring", None)
            only = np.asarray(meas_fn(slot), dtype=np.int64) if callable(meas_fn) else None
            m = self._mimo.measurement(slot, ues.serving_cell, self._rxp, active, self.noise_rb_mw, kind, only=only)
        else:
            m = SinrMeasurement(slot=slot, sinr_rb_lin=self._sinr_rb(active), interference=kind)
        if self._csi_rng:
            self.csi.measure(slot, m, rng=self.rng["csi"])  # type: ignore[attr-defined]
        else:
            self.csi.measure(slot, m)  # type: ignore[attr-defined]
        csi = self.csi.available(slot)  # type: ignore[attr-defined]
        ri = np.asarray(csi.ri) if csi.ri is not None else np.ones(info.n_ues)
        est = self.la.rb_estimates(csi, np.minimum(np.maximum(ri, 1), info.max_layers))  # type: ignore[attr-defined]
        bits = est.bits
        rate = bits / T

        ctx = SlotContext(
            slot=slot,
            t_s=self.t_s,
            info=info,
            serving_cell=ues.serving_cell,
            eligible_base=self.eligible_base,
            csi=csi,
            sinr_est_db=est.sinr_db,
            mcs_rb=est.mcs,
            bits_per_rb=bits,
            rate_rb_bps=rate,
            avg_tput_bps=self.avg_tput_bps,
            wideband_sinr_db=self.wideband_sinr_db,
            buffer_bits=np.asarray(self.traffic.buffer_bits()),  # type: ignore[attr-defined]
            hol_delay_s=np.asarray(self.traffic.hol_delay_s(self.t_s)),  # type: ignore[attr-defined]
            deadline_remaining_s=np.asarray(self.traffic.deadline_remaining_s(self.t_s)),  # type: ignore[attr-defined]
            qos=self.traffic.qos(),  # type: ignore[attr-defined]
            harq_free=np.asarray(self.harq.free_process(slot), dtype=bool),  # type: ignore[attr-defined]
            retx=self._retx_for(slot),
            rng=self.rng["scheduler"],
            link_adaptation=self.la,  # type: ignore[arg-type]
            link_abstraction=self.link,  # type: ignore[arg-type]
        )
        self._ctx = ctx
        return ctx

    def _retx_for(self, slot: int) -> Any:
        """Pending retransmissions, without those of interrupted UEs (handover).

        PT-BR: Retransmissões pendentes, sem as dos UEs interrompidos (handover).
        """
        r = self.harq.pending_retx(slot)  # type: ignore[attr-defined]
        if r.size == 0 or self.eligible_base.all():
            return r
        keep = self.eligible_base[np.asarray(r.ue, dtype=np.int64)]
        if keep.all():
            return r
        return type(r)(*(getattr(r, f.name)[keep] for f in dataclasses.fields(r)))

    def _sinr_rb(self, active: np.ndarray | None) -> np.ndarray:
        """[U,B] SINR on the serving link with interferers transmitting on ``active`` [C,B]
        (``None`` = every cell on every RB). Frequency-flat results are broadcast views.

        PT-BR: [U,B] SINR no enlace servidor com interferentes transmitindo em ``active`` [C,B] (``None`` = toda célula
        em
        todo RB). Resultados planos em frequência são visões difundidas.
        """
        assert self._rxp is not None
        return self._rxp.sinr(self.ues.serving_cell, active, self.noise_rb_mw)

    def end_slot(self, alloc: Allocation) -> SlotReport:
        """Steps 7–10 for the given allocation; advances time by one slot.

        PT-BR: Passos 7–10 para a alocação dada; avança o tempo em um slot.
        """
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("end_slot() called without begin_slot()")
        info, serv, slot = self.info, self.ues.serving_cell, self.slot
        n_u = info.n_ues
        _check_allocation(alloc, info, serv)
        T = info.slot_duration_s

        # 7. SINR per RB with the interference of the actual allocations
        # PT: 7. SINR por RB com a interferência das alocações reais
        mask = alloc.ue_rb_mask(serv)  # [U,B]
        active = alloc.cell_active()
        if self._mimo is None:
            sinr_rb = self._sinr_rb(active)
        else:
            _, m_sinr, m_mask, _ = self._mimo.slot_sinr(alloc, mask, serv, ctx.csi, self.noise_rb_mw)
        n_rb = mask.sum(axis=1).astype(np.int32)
        scheduled = n_rb > 0
        k = np.flatnonzero(scheduled)

        # 8. effective SINR -> HARQ combining -> BLER -> decode
        # PT: 8. SINR efetiva -> combinação HARQ -> BLER -> decodificação
        modcod = np.asarray(alloc.modcod)
        eff_db = np.full(n_u, np.nan)
        bler = np.zeros(n_u)
        tb_id = np.asarray(alloc.tb_id).copy()
        payload = np.zeros(n_u)
        if k.size:
            new = scheduled & ~alloc.is_retx
            n_new = int(new.sum())
            tb_id[new] = np.arange(self._next_tb, self._next_tb + n_new)
            self._next_tb += n_new
            payload_new = np.asarray(
                self.traffic.pull(np.where(new, alloc.tbs_bits, 0).astype(float), slot, tb_id),  # type: ignore[attr-defined]
                dtype=float,
            )
            payload = np.where(new, payload_new, 0.0)
            harq_kw = {"modcod": modcod[k]} if self._harq_modcod else {}
            procs = np.asarray(
                self.harq.register_tx(  # type: ignore[attr-defined]
                    slot,
                    k,
                    np.asarray(alloc.harq_proc)[k],
                    tb_id[k],
                    alloc.tbs_bits[k],
                    payload[k],
                    alloc.mcs[k],
                    mask[k],
                    alloc.layers[k],
                    new[k],
                    **harq_kw,
                )
            )
            if self._mimo is None:
                e = np.asarray(self.link.effective_sinr(sinr_rb[k][..., None], mask[k][..., None], modcod[k]))  # type: ignore[attr-defined]
            else:  # [K,B,L] per-layer SINR (same UE order: k == m_sched)
                # PT: [K,B,L] SINR por camada (mesma ordem de UEs: k == m_sched)
                e = np.asarray(self.link.effective_sinr(m_sinr, m_mask, modcod[k]))  # type: ignore[attr-defined]
            e = np.asarray(self.harq.combine(k, procs, e), dtype=float)  # type: ignore[attr-defined]
            eff_db[k] = e
            bler[k] = self.link.bler(  # type: ignore[attr-defined]
                e, modcod[k], n_rb[k] * info.n_re_per_rb, tbs_bits=alloc.tbs_bits[k], layers=alloc.layers[k]
            )
        else:
            procs = np.zeros(0, dtype=np.int32)
        ack = np.asarray(self.link.decode(bler, self.rng["link"]), dtype=bool) & scheduled  # type: ignore[attr-defined]

        # 9. HARQ feedback -> traffic / OLLA / EWMA
        # PT: 9. feedback HARQ -> tráfego / OLLA / EWMA
        ev = self.harq.feedback(slot, k, procs, ack[k])  # type: ignore[attr-defined]
        if ev.acked_ue.size:
            tx_slot = getattr(ev, "acked_tx_slot", None)
            if self._traffic_tx_slot and tx_slot is not None:
                self.traffic.delivered(ev.acked_ue, ev.acked_tb, ev.acked_bits, slot, tx_slot=tx_slot)  # type: ignore[attr-defined]
            else:
                self.traffic.delivered(ev.acked_ue, ev.acked_tb, ev.acked_bits, slot)  # type: ignore[attr-defined]
        if ev.failed_ue.size:
            self.traffic.lost(ev.failed_ue, ev.failed_tb, ev.failed_bits, slot, "harq")  # type: ignore[attr-defined]
        if ev.requeue_ue.size:
            self.traffic.requeue(ev.requeue_ue, ev.requeue_tb, ev.requeue_bits, slot)  # type: ignore[attr-defined]
        if ev.fb_ue.size:
            self.la.update(ev.fb_ue, ev.fb_ack, ev.fb_first_tx)  # type: ignore[attr-defined]
        served = np.bincount(ev.acked_ue, weights=ev.acked_bits, minlength=n_u) if ev.acked_ue.size else np.zeros(n_u)
        r = alloc.tbs_bits if self.config.mac.average_on == "scheduled" else served
        a = 1.0 / self.config.mac.tc_slots
        self.avg_tput_bps = (1.0 - a) * self.avg_tput_bps + a * (np.asarray(r, dtype=float) / T)
        self.prev_active = active

        # 10. report, metrics, observers
        # PT: 10. report, métricas, observadores
        report = SlotReport(
            slot=slot,
            t_s=self.t_s,
            ue={
                "serving_cell": serv,
                "n_rb": n_rb,
                "scheduled": scheduled,
                "mcs": alloc.mcs,
                "layers": alloc.layers,
                "tbs_bits": alloc.tbs_bits,
                "is_retx": alloc.is_retx,
                "ack": ack,
                "bler": bler,
                "served_bits": served,
                "buffer_bits": np.asarray(self.traffic.buffer_bits()),  # type: ignore[attr-defined]
                "sinr_eff_db": eff_db,
                "wideband_sinr_db": self.wideband_sinr_db,
                "avg_tput_bps": self.avg_tput_bps,
                "group": self._group(ctx),
                "interrupted": ~self.eligible_base,
            },
            cell={
                "rb_used": active.sum(axis=1).astype(np.int32),
                "served_bits": np.bincount(serv, weights=served, minlength=info.n_cells),
            },
            allocation=alloc,
            extra={"harq_events": ev, "ho_events": self._ho_events},
        )
        for c in self.components.values():
            c.observe(report)
        for m in self.metrics:
            m.on_slot(report)  # type: ignore[attr-defined]
        if self.recorder is not None:
            self.recorder.on_slot(report)
        for obs in self._observers:
            (obs.on_slot if hasattr(obs, "on_slot") else obs)(report)

        self._ctx = None
        self.slot += 1
        self.t_s = self.slot * T
        return report

    def _group(self, ctx: SlotContext) -> np.ndarray:
        g = getattr(ctx.qos, "group", None)
        if g is None:
            return np.zeros(self.info.n_ues, dtype=np.int32)
        return np.asarray(g, dtype=np.int32)

    def step(self, allocation: Allocation | None = None, action: Any = None) -> SlotReport:
        """Simulate one slot. ``allocation`` overrides the configured scheduler; ``action``
        (v1.1) is placed in ``ctx.action`` for action-driven schedulers (``score``,
        ``weighted``).

        PT-BR: Simula um slot. ``allocation`` substitui o escalonador configurado; ``action`` (v1.1) é colocada em
        ``ctx.action`` para escalonadores guiados por ação (``score``, ``weighted``).
        """
        ctx = self.begin_slot()
        if action is not None:
            ctx.action = action
        alloc = allocation if allocation is not None else self.scheduler.allocate(ctx)  # type: ignore[attr-defined]
        return self.end_slot(alloc)

    def run(self, n_slots: int | None = None, progress: Callable[[int], Any] | None = None) -> Results:
        """Run ``n_slots`` (default ``simulation.n_slots``) slots and return :class:`Results`.

        PT-BR: Executa ``n_slots`` (default ``simulation.n_slots``) slots e devolve :class:`Results`.
        """
        n = self.config.simulation.n_slots if n_slots is None else int(n_slots)
        for i in range(n):
            self.step()
            if progress is not None:
                progress(i)
        return self.results()

    # ================================================================== outputs / saídas
    def summary(self) -> dict[str, float]:
        out: dict[str, float] = {"n_slots": float(self.slot)}
        for m in self.metrics:
            out.update(m.summary())  # type: ignore[attr-defined]
        return out

    def provenance(self) -> dict[str, Any]:
        prov = build_provenance(self.config, self.components, self.rng.describe(), self.info)
        from vektorran.core.interfaces import INTERFACE_VERSION

        prov["interface_version"] = INTERFACE_VERSION
        return prov

    def results(self) -> Results:
        ds = None
        if self.recorder is not None:
            static = {
                "ue_x_m": ("ue", self.ues.pos_m[:, 0]),
                "ue_y_m": ("ue", self.ues.pos_m[:, 1]),
                "cell_x_m": ("cell", self.cells.pos_m[:, 0]),
                "cell_y_m": ("cell", self.cells.pos_m[:, 1]),
                "cell_azimuth_deg": ("cell", np.asarray(self.cells.azimuth_deg, dtype=float)),
            }
            ds = self.recorder.to_dataset(static)
        return Results(summary=self.summary(), provenance=self.provenance(), dataset=ds)


# ====================================================================== validation / validação
def _check_layout(layout: Layout) -> None:
    c, u = layout.n_cells, layout.n_ues
    if layout.cell_pos_m.shape != (c, 3) or layout.ue_pos_m.shape != (u, 3):
        raise ValueError("deployment: positions must be [C,3] and [U,3]")
    if layout.cell_azimuth_deg.shape != (c,) or layout.cell_site.shape != (c,):
        raise ValueError("deployment: cell_azimuth_deg/cell_site must be [C]")
    if layout.ue_indoor.shape != (u,):
        raise ValueError("deployment: ue_indoor must be [U]")
    if c == 0:
        raise ValueError("deployment produced no cells")


def _check_allocation(alloc: Allocation, info: SystemInfo, serving: np.ndarray) -> None:
    ro = alloc.rb_owner
    if ro.shape != (info.n_cells, info.n_rb):
        raise ValueError(f"allocation.rb_owner shape {ro.shape} != {(info.n_cells, info.n_rb)}")
    if alloc.mcs.shape != (info.n_ues,) or alloc.tbs_bits.shape != (info.n_ues,):
        raise ValueError("allocation.mcs/tbs_bits must be [U]")
    if ro.size and (ro.max() >= info.n_ues or ro.min() < -1):
        raise ValueError("allocation.rb_owner has invalid UE indices")
    c_idx, b_idx = np.nonzero(ro >= 0)
    if c_idx.size and np.any(serving[ro[c_idx, b_idx]] != c_idx):
        raise ValueError("allocation gives RBs of a cell to a UE it does not serve")
    if alloc.rb_users is not None:  # v1.2 MU-MIMO
        ru = np.asarray(alloc.rb_users)
        if ru.ndim != 3 or ru.shape[:2] != ro.shape:
            raise ValueError(f"allocation.rb_users must be [C,B,K], got {ru.shape}")
        if ru.size and (ru.max() >= info.n_ues or ru.min() < -1):
            raise ValueError("allocation.rb_users has invalid UE indices")
        c3, b3, k3 = np.nonzero(ru >= 0)
        if c3.size and np.any(serving[ru[c3, b3, k3]] != c3):
            raise ValueError("allocation.rb_users lists a UE not served by the cell")
        if np.any((ru >= 0).any(axis=2) & (ro < 0)):
            raise ValueError("allocation.rb_users on an RB without rb_owner")
