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
``step(allocation=...)``). Downlink by default; v1.4 ``link: ul | both`` runs the uplink
(PUSCH) path :mod:`vektorran.uplink.path` on the same channel (``docs/specs/uplink.md``): with
``ul`` the context/report of every slot are the UL ones, with ``both`` the UL context is
``Simulator.ul_ctx`` and the UL report ``report.extra["ul_report"]``. A ``uplink.duplex`` TDD
pattern blanks the link that does not own a slot. Steps 8–9 of both links are the shared
:class:`~vektorran.core.tb_pipeline.TbPipeline` (v1.6); each link only supplies its per-RB SINR.

MIMO path (interfaces v1.2, :mod:`vektorran.phy.mimo_path`): when ``phy.mimo.mode`` resolves to MIMO
(``phy.max_layers > 1`` or ``carrier.n_tx/n_rx > 1``) step 3 uses ``fading.matrix`` (or the spatial
fallback), step 5 hands the whitened serving channel to the CSI model (RI/PMI/CQI) and step 7
computes the per-RB, per-layer post-receiver SINR (MMSE/ZF/MRC) with the precoded interference
of the actual allocations (``phy.precoder``, MU groups with ``phy.mimo.mu_precoder``). The SISO
path is untouched.

Carrier aggregation (``carriers:``, ``docs/specs/carrier_aggregation.md``): the path above is the PCell; the
secondary component carriers run in :mod:`vektorran.ca.path` (pathloss at their frequency, own fading, CSI, LA,
HARQ entity, scheduler and TB pipeline over the shared traffic buffer) and the slot report is the aggregate.

Interfaces v1.1 hooks: optional keywords (``pathloss.compute(ue_idx=, cell_site=)``,
``csi.measure(rng=)``, ``harq.register_tx(modcod=)``, ``traffic.delivered(tx_slot=)``) are only
passed to components whose signature accepts them; ``link_adaptation.reset_offset(ue)`` is called
for UEs that change serving cell; sparse :class:`FadingOutput` is consumed without a dense
[C,U,B] array (:class:`RxPower`).

PT-BR: O motor de simulação slot a slot (interfaces v1, ``docs/INTERFACES.md``).

Ordem de um slot (``Simulator.step``), como fixada por ``docs/ARCHITECTURE.md``:

1. mobilidade (a distância percorrida por UE é acumulada) → 2. larga escala para os UEs que se moveram mais que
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
decidir no meio (``ctx.action = ...``, ou ``step(action=...)`` / ``step(allocation=...)``). Enlace de descida (DL) por
padrão; v1.4 ``link: ul | both`` executa o caminho de enlace de subida (UL, PUSCH) :mod:`vektorran.uplink.path` sobre
o mesmo canal (``docs/specs/uplink.md``): com ``ul`` o contexto/relatório de todo slot são os de UL, com ``both`` o
contexto UL é ``Simulator.ul_ctx`` e o relatório UL ``report.extra["ul_report"]``. Um padrão TDD em ``uplink.duplex``
apaga o enlace que não é dono de um slot. Os passos 8–9 dos dois enlaces são o
:class:`~vektorran.core.tb_pipeline.TbPipeline` compartilhado (v1.6); cada enlace fornece apenas a sua SINR por RB.

Caminho MIMO (interfaces v1.2, :mod:`vektorran.phy.mimo_path`): quando ``phy.mimo.mode`` resolve para MIMO
(``phy.max_layers > 1`` ou ``carrier.n_tx/n_rx > 1``) o passo 3 usa ``fading.matrix`` (ou a alternativa
espacial), o passo 5 entrega o canal servidor branqueado ao modelo de CSI (RI/PMI/CQI) e o passo 7 calcula a
SINR pós-receptor por RB e por camada (MMSE/ZF/MRC) com a interferência precodificada das alocações reais
(``phy.precoder``, grupos MU com ``phy.mimo.mu_precoder``). O caminho SISO não é alterado.

Agregação de portadoras (``carriers:``, ``docs/specs/carrier_aggregation.md``): o caminho acima é a PCell; as
portadoras componentes secundárias são executadas em :mod:`vektorran.ca.path` (perda de percurso na sua frequência,
desvanecimento, CSI, LA, entidade HARQ, escalonador e pipeline de TB próprios sobre o buffer de tráfego
compartilhado) e o relatório do slot é o agregado.

Ganchos das interfaces v1.1: palavras-chave opcionais (``pathloss.compute(ue_idx=, cell_site=)``,
``csi.measure(rng=)``, ``harq.register_tx(modcod=)``, ``traffic.delivered(tx_slot=)``) são passadas apenas a
componentes cuja assinatura as aceita; ``link_adaptation.reset_offset(ue)`` é chamado para UEs que mudam de
célula servidora; um :class:`FadingOutput` esparso é consumido sem um array denso [C,U,B] (:class:`RxPower`).
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.sparse as sp

from vektorran.core import registry
from vektorran.core.component import Component, accepts
from vektorran.core.config import ScenarioConfig, is_mimo, load_scenario
from vektorran.core.events import EventQueue
from vektorran.core.interfaces import (
    Allocation,
    AllocationError,
    Antenna,
    Association,
    Csi,
    Deployment,
    Duplex,
    Fading,
    FadingOutput,
    Harq,
    HoEvents,
    Layout,
    LinkAbstraction,
    LinkAdaptation,
    Los,
    Metric,
    Mobility,
    Pathloss,
    Scheduler,
    Shadowing,
    SinrMeasurement,
    SlotContext,
    SlotReport,
    SystemInfo,
    Traffic,
)
from vektorran.core.results import Results, ResultsRecorder, build_provenance
from vektorran.core.rng import RngStreams
from vektorran.core.state import CellState, LinkState, UeState, gcs_angles, lin2db, link_geometry
from vektorran.core.tb_pipeline import (
    TbPipeline,
    ewma_throughput,
    flush_on_handover,
    pending_retx,
    qos_group,
    ue_report_fields,
)

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.phy.mimo_path import MimoPath

__all__ = ["ALLOCATION_CHECKS", "LargeScalePolicy", "RxPower", "Simulator", "accepts", "validate_allocation"]

Observer = Callable[[SlotReport], Any]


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
            # cache key: the link selection (explicit ``selection_version``, else the identity of ``fo.cells``,
            # whose reference is kept so that it cannot be recycled by the GC) and the large-scale version
            # PT: chave do cache: a seleção de enlaces (``selection_version`` explícito, senão a identidade de
            # ``fo.cells``, cuja referência é guardada para que não seja reciclada pelo GC) e a versão de larga escala
            sel_v = getattr(fo, "selection_version", None)
            key = (sel_v, cells.size, cache.get("version_now"))
            same = cache.get("key") == key and (sel_v is not None or cache.get("cells_ref") is fo.cells)
            if not same:
                n_u = info.n_ues
                k = cells.size
                cache["key"] = key
                cache["cells_ref"] = fo.cells
                cache["S"] = sp.csr_matrix((np.ones(k), (ues, np.arange(k))), shape=(n_u, k))
                cache["rx_k"] = rx[cells, ues]
                cache["link_key"] = np.sort(cells * n_u + ues)
                cache["order"] = np.argsort(cells * n_u + ues, kind="stable")
            self.cells, self.ues = cells, ues
            self.rx, self.bg = rx, float(fo.background)
            self.S, self.order, self.link_key = cache["S"], cache["order"], cache["link_key"]
            # the float64 copy of the gains (``gk``) is made lazily (only serving rows are read per slot);
            # ``delta`` is computed in one buffer: subtract with a float64 loop (the same values as converting
            # first), then scale in place (IEEE products commute, so the result is bit-identical)
            # PT: a cópia float64 dos ganhos (``gk``) é feita sob demanda (apenas as linhas servidoras são lidas por
            # PT: slot);
            # PT: ``delta`` é calculado num único buffer: subtração com laço float64 (os mesmos valores de converter
            # PT: antes), depois escala in-place (produtos IEEE comutam, então o resultado é idêntico bit a bit)
            self._gain = fo.gain
            self._gk: np.ndarray | None = None
            # same read-only gains object (fading unchanged or held) on the same selection/large scale: reuse
            # ``delta``; a writable buffer may have been changed in place, so it is never reused
            # PT: mesmo objeto de ganhos somente-leitura (desvanecimento inalterado ou retido) na mesma
            # PT: seleção/larga escala: reutiliza ``delta``; um buffer gravável pode ter sido mudado in-place,
            # PT: então nunca é reutilizado
            frozen = not np.asarray(fo.gain).flags.writeable
            if frozen and same and cache.get("delta_src") is fo.gain and cache.get("delta_bg") == self.bg:
                self.delta = cache["delta"]
                return
            delta = np.subtract(fo.gain, self.bg, dtype=np.float64)
            delta *= cache["rx_k"][:, None]
            delta.flags.writeable = False
            self.delta = delta  # [K,B']
            cache["delta_src"], cache["delta_bg"], cache["delta"] = (fo.gain if frozen else None), self.bg, delta
            return
        g = fo.gain if fo.gain is not None else np.mean(np.abs(fo.H) ** 2, axis=(2, 3))
        g = np.asarray(g)
        if g.ndim < 3 or g.shape[-1] == 1:
            g2 = g.reshape(g.shape[:2]) if g.ndim == 3 else g
            self.p2 = rx * float(g2.flat[0]) if g2.size == 1 else rx * g2  # [C,U]
        else:
            self.mode = "full"
            self.p3 = rx[:, :, None] * np.broadcast_to(g, (info.n_cells, info.n_ues, info.n_rb))

    @property
    def gk(self) -> np.ndarray:
        """[K,B'] float64 fading gains of the detailed links (sparse mode; converted on first use).

        PT-BR: [K,B'] ganhos de desvanecimento float64 dos enlaces detalhados (modo esparso; convertidos no primeiro
        uso).
        """
        g = self.__dict__.get("_gk")
        if g is None:
            src = self.__dict__.get("_gain")
            if src is None:  # flat/full form (or a subclass without sparse gains): no such attribute
                # PT: forma flat/full (ou subclasse sem ganhos esparsos): o atributo não existe
                raise AttributeError("gk")
            g = np.asarray(src, dtype=np.float64)
            self._gk = g
        return g

    @gk.setter
    def gk(self, value: np.ndarray) -> None:
        self._gain = value
        self._gk = np.asarray(value, dtype=np.float64)

    def _serving_gain(self, serv: np.ndarray) -> np.ndarray:
        """[U,B'] gain of the serving link (background if not detailed).

        PT-BR: [U,B'] ganho do enlace servidor (background se não detalhado).
        """
        n_u = serv.shape[0]
        key = serv.astype(np.int64) * n_u + np.arange(n_u)
        pos = np.searchsorted(self.link_key, key)
        pos_c = np.minimum(pos, max(self.link_key.size - 1, 0))
        found = (self.link_key.size > 0) & (self.link_key[pos_c] == key) if self.link_key.size else np.zeros(n_u, bool)
        gain = self.__dict__.get("_gk")
        if gain is None:  # gather from the stored gains (float64 cast of the rows only)
            # PT: reúne a partir dos ganhos guardados (conversão float64 apenas das linhas)
            gain = self.__dict__["_gain"]
        out = np.full((n_u, np.shape(gain)[1]), self.bg)
        if np.any(found):
            out[found] = gain[self.order[pos_c[found]]]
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
        em ``active`` [C,B] (None = todas as células em todos os RBs).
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
        if active.all():  # every cell on every RB (full buffer): x·1.0 == x exactly, skip the [K,B] gather
            # PT: toda célula em todo RB (buffer cheio): x·1.0 == x exatamente, pula a reunião [K,B]
            tot = self.bg * (self.rx.T @ a) + self.S @ self.delta
            return s, tot - s
        tot = self.bg * (self.rx.T @ a) + self.S @ (self.delta * a[self.cells])
        return s, tot - s * a[serv]


class LargeScalePolicy:
    """When to refresh the large scale of each UE (``mobility.md`` §2: after
    ``distance_m`` metres moved). Override ``due`` for other policies (time-based, ...).

    PT-BR: Quando atualizar a larga escala de cada UE (``mobility.md`` §2: após ``distance_m`` metros percorridos).
    Sobrescreva ``due`` para outras políticas (baseadas em tempo, ...).
    """

    def __init__(self, distance_m: float):
        self.distance_m = float(distance_m)

    def due(self, moved_m: np.ndarray, slot: int) -> np.ndarray:
        """[U] bool — UEs whose large scale must be recomputed now.

        PT-BR: [U] bool — UEs cuja larga escala deve ser recalculada agora.
        """
        return moved_m >= self.distance_m


class Simulator:
    """Downlink system-level simulator (see module docstring).

    PT-BR: Simulador em nível de sistema para o DL (ver a docstring do módulo).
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
        #: v1.5 allocation contract policy (:func:`validate_allocation`): ``"strict"`` (default) raises
        #: :class:`AllocationError`, ``"clamp"`` corrects TBS/modcod, ``"off"`` = structural checks only.
        #: A future ``simulation.validate_allocations`` config key is honoured when present.
        # PT: política do contrato de alocação v1.5: ``"strict"`` (padrão) levanta :class:`AllocationError`,
        # ``"clamp"`` corrige TBS/modcod, ``"off"`` = apenas verificações estruturais. Uma futura chave de config
        # ``simulation.validate_allocations`` é respeitada quando existir.
        self.allocation_check: str = str(getattr(self.config.simulation, "validate_allocations", None) or "strict")
        #: O-RAN-style near-RT RIC (``docs/specs/oran.md``): built from the ``oran:`` section, or attached with
        #: ``vektorran.oran.NearRtRic.attach``; ``None`` = no RIC (default path untouched).
        # PT: RIC near-RT no estilo O-RAN (``docs/specs/oran.md``): construído a partir da seção ``oran:`` ou anexado
        # com ``vektorran.oran.NearRtRic.attach``; ``None`` = sem RIC (caminho padrão intacto).
        self.ric: Any = None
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
        if cfg.slicing is not None or cfg.mac.scheduler.name == "sliced":  # RAN slicing (docs/specs/slicing.md)
            # PT: fatiamento da RAN: envolve o escalonador de DL (docs/specs/slicing.md)
            from vektorran.slicing.hook import wrap_scheduler

            comps["mac.scheduler"] = wrap_scheduler(cfg, comps, self.rng)
        self.components = comps
        # the registry builds plain ``Component`` objects; each slot is typed by the Protocol of its kind
        # (``core.interfaces``), which the catalog contract tests check at run time
        # PT: o registro constrói objetos ``Component``; cada posição é tipada pelo Protocol do seu kind
        # (``core.interfaces``), que os testes de contrato do catálogo verificam em tempo de execução
        self.deployment = cast(Deployment, comps["deployment"])
        self.mobility = cast(Mobility, comps["mobility"])
        self.los_model = cast(Los, comps["channel.los"])
        self.pathloss = cast(Pathloss, comps["channel.pathloss"])
        self.shadowing = cast(Shadowing, comps["channel.shadowing"])
        self.fading = cast(Fading, comps["channel.fading"])
        self.antenna = cast(Antenna, comps["antenna"])
        self.csi = cast(Csi, comps["phy.csi"])
        self.link = cast(LinkAbstraction, comps["phy.link_abstraction"])
        self.la = cast(LinkAdaptation, comps["phy.link_adaptation"])
        self.harq = cast(Harq, comps["phy.harq"])
        self.scheduler = cast(Scheduler, comps["mac.scheduler"])
        self.traffic = cast(Traffic, comps["traffic"])
        self.association = cast(Association, comps["rrm.association"])
        #: optional; besides the Protocol, the engine reads ``serving`` / ``interrupted`` (``handover.md``)
        # PT: opcional; além do Protocol, o motor lê ``serving`` / ``interrupted`` (``handover.md``)
        self.handover: Any = cast(Any, comps.get("rrm.handover"))
        self.metrics = cast(list[Metric], [c for p, c in comps.items() if p.startswith("metrics[")])

        layout: Layout = self.deployment.place(self.rng["deployment"])
        _check_layout(layout)
        self.layout = layout
        car, phy = cfg.carrier, cfg.phy
        mcfg = phy.mimo
        # the MIMO path is physics (``vektorran.phy.mimo_path``), imported only when it runs
        # PT: o caminho MIMO é física (``vektorran.phy.mimo_path``), importado apenas quando necessário
        mimo_on = is_mimo(mcfg.mode, car.n_tx, car.n_rx, phy.max_layers)
        ports = None
        if mimo_on:
            from vektorran.phy.mimo_path import port_layout_for

            ports = port_layout_for(car.n_tx, mcfg)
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
        # key of the channel draws (= cell_site unless the deployment sets cell_channel_site)
        # PT: chave dos sorteios do canal (= cell_site, salvo se a implantação define cell_channel_site)
        self._chan_site = np.asarray(layout.channel_site(), dtype=np.int32)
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
            from vektorran.phy.mimo_path import MimoPath

            self._mimo = MimoPath(info, mcfg, self.precoder, comps.get("phy.mimo.mu_precoder"), self.rng["mimo"])
        # v1.4 uplink: link ul/both (UL path) and the optional duplex pattern
        # PT: v1.4 UL: link ul/both (caminho UL) e o padrão de duplexação opcional
        self.link_mode = cfg.link
        self.duplex = cast("Duplex | None", comps.get("uplink.duplex"))
        # TDD-aware DL HARQ/CSI timing (uplink.md §8.1); after reset, a no-op with FDD / no duplex
        # PT: temporização de HARQ/CSI de DL ciente do TDD (uplink.md §8.1); após o reset; nada muda com FDD
        from vektorran.uplink.duplex import attach_duplex

        attach_duplex((self.harq, self.csi), self.duplex, "dl")
        self.ul: Any = None
        self.ul_ctx: SlotContext | None = None
        #: v1.6: DL TB pipeline (steps 8–9) on the DL component instances; ``None`` with ``link: ul``
        # PT: v1.6: pipeline de TB do DL (passos 8–9) sobre as instâncias dos componentes de DL; ``None`` com
        # ``link: ul``
        self._tb: TbPipeline | None = None
        if self.link_mode != "ul":
            self._tb = TbPipeline(self.harq, self.link, self.la, self.traffic, info.n_re_per_rb)
        if self.link_mode != "dl":
            from vektorran.uplink.path import UplinkPath

            self.ul = UplinkPath(self, self.link_mode)
            if self.link_mode == "ul":  # the simulated link is the UL: public handles point to it
                # PT: o enlace simulado é o UL: os handles públicos apontam para ele
                self.scheduler, self.traffic, self.harq = self.ul.scheduler, self.ul.traffic, self.ul.harq
                self.la, self.link, self.csi = self.ul.la, self.ul.link, self.ul.csi
        # optional mobility hook: initial positions (e.g. trajectories), after reset
        # PT: gancho opcional de mobilidade: posições iniciais (p.ex. trajetórias), após o reset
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
                self.mobility.init_velocity(ue_pos, self.rng["mobility"]),
                dtype=float,
            ),
            indoor=np.asarray(layout.ue_indoor, dtype=bool),
            serving_cell=np.full(info.n_ues, -1, dtype=np.int32),
        )
        # optional v1.1 keywords, passed only to components that accept them
        # PT: palavras-chave opcionais da v1.1, passadas apenas aos componentes que as aceitam
        self._pl_kw = {k for k in ("ue_idx", "cell_site") if accepts(self.pathloss.compute, k)}
        self._csi_rng = accepts(self.csi.measure, "rng")
        tb = self.ul.tb if self.link_mode == "ul" else self._tb
        assert tb is not None, "a TB pipeline exists for every link mode"
        self._harq_modcod = tb.harq_modcod
        self._traffic_tx_slot = tb.traffic_tx_slot
        self._la_reset = getattr(self.la, "reset_offset", None)
        self._los_kw = (
            {k for k in ("ue_idx", "ue_pos_m") if accepts(self.los_model.sample, k)}
            if hasattr(self.los_model, "sample")
            else set()
        )
        self._ho_rng = self.handover is not None and accepts(self.handover.start, "rng")
        self._ho_step_rng = self.handover is not None and accepts(self.handover.step, "rng")
        self._csi_invalidate = getattr(self.csi, "invalidate", None)
        self._rx_cache: dict[str, Any] = {}
        self._rxp: RxPower | None = None
        self.noise_rb_mw = float(10.0 ** (info.noise_power_rb_dbm / 10.0))
        self.cell_bias_db = np.full(info.n_cells, cfg.rrm.cell_bias_db)
        # ---- BEGIN RIS (v1.8, docs/specs/ris.md): optional; ``None`` keeps the default path untouched
        # PT: ---- INÍCIO RIS (v1.8, docs/specs/ris.md): opcional; ``None`` mantém o caminho padrão intacto
        self.ris: Any = None
        if cfg.ris is not None:
            from vektorran.ris.path import RisPath

            self.ris = RisPath(self, cfg.ris)
        # ---- END RIS / PT: ---- FIM RIS
        # ---- BEGIN BEAM MANAGEMENT (docs/specs/beam_management.md): optional; ``None`` = default path untouched
        # PT: ---- INÍCIO GESTÃO DE FEIXES (docs/specs/beam_management.md): opcional; ``None`` = caminho padrão intacto
        self.bm: Any = None
        if cfg.beam_management is not None:
            from vektorran.beam.path import BeamPath

            self.bm = BeamPath(self, cfg.beam_management)
        # ---- END BEAM MANAGEMENT / PT: ---- FIM GESTÃO DE FEIXES
        # ---- BEGIN CA (docs/specs/carrier_aggregation.md): optional SCells; ``None`` = single carrier (bit-exact)
        # PT: ---- INÍCIO CA (docs/specs/carrier_aggregation.md): SCells opcionais; ``None`` = portadora única
        self.ca: Any = None
        if cfg.carriers is not None:
            from vektorran.ca.path import CarrierAggregationPath

            self.ca = CarrierAggregationPath(self, cfg.carriers)
        # ---- END CA / PT: ---- FIM CA

        self.slot = 0
        self.t_s = 0.0
        self._ctx: SlotContext | None = None
        self._links_version = 0
        self._los_warned = False
        self.moved_m = np.zeros(info.n_ues)
        self.eligible_base = np.ones(info.n_ues, dtype=bool)
        self.prev_active = np.ones((info.n_cells, info.n_rb), dtype=bool)  # slot 0: full load / PT: slot 0: plena carga
        self.avg_tput_bps = np.full(info.n_ues, cfg.mac.avg_init_bits_per_slot / info.slot_duration_s)
        self._ho_events = HoEvents.empty()
        self._init_links()
        rsrp = self.rsrp_dbm()
        self._set_serving(
            self.association.associate(rsrp, self.sinr_wb_matrix_db(), self.cell_bias_db, self.rng["association"])
        )
        if self.handover is not None:
            if self._ho_rng:
                self.handover.start(self.ues.serving_cell.copy(), rsrp, rng=self.rng["handover"])
            else:
                self.handover.start(self.ues.serving_cell.copy(), rsrp)

        self.recorder: ResultsRecorder | None = None
        if cfg.results.record:
            ue_f, cell_f = list(cfg.results.ue_fields), list(cfg.results.cell_fields)
            if self.ca is not None:  # CA: per-CC fields with a ``cc`` dimension / PT: CA: campos por CC (dim. ``cc``)
                from vektorran.ca.path import CA_CELL_FIELDS, CA_UE_FIELDS

                ue_f += [f for f in CA_UE_FIELDS if f not in ue_f]
                cell_f += [f for f in CA_CELL_FIELDS if f not in cell_f]
            self.recorder = ResultsRecorder(info, ue_f, cell_f, cfg.results.every)
        # ---- BEGIN O-RAN (docs/specs/oran.md): optional near-RT RIC; ``None`` = default path untouched
        # PT: ---- INÍCIO O-RAN (docs/specs/oran.md): RIC near-RT opcional; ``None`` = caminho padrão intacto
        if self.ric is None and cfg.oran is not None and cfg.oran.enabled:
            from vektorran.oran.ric import NearRtRic

            self.ric = NearRtRic.from_config(self, cfg.oran)
        if self.ric is not None:
            self.ric.on_reset(self)
        # ---- END O-RAN / PT: ---- FIM O-RAN
        for obs in self._observers:
            hook = getattr(obs, "on_reset", None)
            if hook is not None:
                hook(self)

    # ================================================================== observers / observadores
    def add_observer(self, observer: Observer | Any) -> None:
        """Register a callable ``f(report)`` or an object with ``on_slot(report)``
        (optional ``on_reset(sim)``), called at the end of every slot.

        PT-BR: Registra um callable ``f(report)`` ou um objeto com ``on_slot(report)`` (``on_reset(sim)`` opcional),
        chamado ao fim de cada slot.
        """
        self._observers.append(observer)

    def remove_observer(self, observer: Any) -> None:
        self._observers.remove(observer)

    # ================================================================== large scale / larga escala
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

        PT-BR: Recalcula as colunas [C,U] de larga escala de ``ue_idx`` (``None`` = todos os UEs). Gancho para políticas
        de atualização parcial/periódica (ver :class:`LargeScalePolicy`).
        """
        cells, ues, info, lay, L = self.cells, self.ues, self.info, self.layout, self.links
        cols = np.arange(info.n_ues) if ue_idx is None else np.asarray(ue_idx)
        if cols.size == 0:
            return
        pos = ues.pos_m[cols]
        d2d, d3d, az_rel, el = link_geometry(cells.pos_m, cells.azimuth_deg, pos, lay.wrap_offsets_m)
        theta, phi = gcs_angles(az_rel, el, cells.azimuth_deg)
        indoor = ues.indoor[cols]
        d2d_in = lay.d2d_in_m(cols)  # [U'] per UE (default) or [C,U'] per link (o2i_draw: link)
        # PT: [U'] por UE (padrão) ou [C,U'] por enlace (o2i_draw: link)
        if d2d_in is None:
            d2d_out = d2d
        else:
            d2d_out = d2d - (d2d_in if d2d_in.ndim == 2 else d2d_in[None, :])
        # LOS-probability distance of indoor UEs: d2D-out (TR 38.901 §7.4.2, default) or the full d2D (opt-in
        # indoor_plos_distance: d2d, as ns-3 ThreeGppUmaChannelConditionModel::ComputePlos does)
        # PT: distância da probabilidade de LOS de UEs indoor: d2D-out (TR 38.901 §7.4.2, padrão) ou o d2D inteiro
        # PT: (opcional indoor_plos_distance: d2d, como faz o ComputePlos do ns-3)
        if getattr(getattr(self.los_model, "params", None), "indoor_plos_distance", "d2d_out") == "d2d":
            d2d_out = d2d
        p_los = np.asarray(self.los_model.p_los(d2d_out, cells.height_m, pos[:, 2], indoor), dtype=float)
        rng_ch = self.rng["channel"]
        pl_kw: dict[str, Any] = {}
        if "ue_idx" in self._pl_kw:
            pl_kw["ue_idx"] = cols
        if "cell_site" in self._pl_kw:
            pl_kw["cell_site"] = self._chan_site
        if hasattr(self.los_model, "sample"):
            los_kw: dict[str, Any] = {}
            if "ue_idx" in self._los_kw:
                los_kw["ue_idx"] = cols
            if "ue_pos_m" in self._los_kw:
                los_kw["ue_pos_m"] = pos
            los = np.asarray(self.los_model.sample(p_los, rng_ch, self._chan_site, **los_kw), dtype=bool)
        else:  # one U(0,1) per (site, UE): co-sited cells share the LOS state
            # PT: um U(0,1) por (sítio, UE): células co-localizadas compartilham o estado LOS
            n_chan, site_idx = np.unique(self._chan_site, return_inverse=True)
            u = rng_ch.random((n_chan.size, cols.size))
            los = u[site_idx] < p_los
        if ue_idx is not None:
            self._warn_los_redraw(p_los)
        pl = np.asarray(
            self.pathloss.compute(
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
            self.shadowing.sample(
                pos,
                los,
                self.rng["shadowing"],
                ue_idx=cols,
                indoor=indoor,
                floor=lay.ue_floor[cols] if lay.ue_floor is not None else None,
                cell_site=self._chan_site,
            ),
            dtype=float,
        )
        g = np.asarray(self.antenna.gain_db(theta, phi, self.cell_orientation_deg), dtype=float)
        if self.bm is not None:  # beam management: gain of the best beam pair / PT: ganho do melhor par de feixes
            g = self.bm.large_scale(cols, theta, phi)
        coupling = g - pl + sf
        if self.ris is not None:  # v1.8 RIS: + cascaded path / PT: v1.8 RIS: + caminho em cascata
            coupling = self.ris.combine(cols, coupling)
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
        if self.ca is not None:  # CA: pathloss at every SCell frequency / PT: CA: perda de percurso em cada SCell
            self.ca.update_large_scale(cols)

    def _warn_los_redraw(self, p_los: np.ndarray) -> None:
        """COR-09: warn once when a partial (mobility) refresh re-draws a random LOS state independently
        (LOS model without ``sample``, or ``draw: rng``) — no spatial consistency (TR 38.901 §7.6.3.3).

        PT-BR: COR-09: avisa uma vez quando uma atualização parcial (mobilidade) sorteia de novo um estado LOS
        aleatório de forma independente (modelo de LOS sem ``sample``, ou ``draw: rng``) — sem consistência espacial
        (TR 38.901 §7.6.3.3).
        """
        if self._los_warned:
            return
        lm = self.los_model
        params = getattr(lm, "params", None)
        if hasattr(lm, "sample") and getattr(params, "draw", None) != "rng":
            return
        p = np.asarray(p_los, dtype=float)
        if not np.any((p > 0.0) & (p < 1.0)):  # deterministic LOS: nothing to re-draw / PT: LOS determinístico
            return
        self._los_warned = True
        warnings.warn(
            f"los/{getattr(lm, 'name', type(lm).__name__)}: the LOS state of moving UEs is re-drawn independently at "
            "every large-scale refresh (no spatial consistency, TR 38.901 §7.6.3.3); use a LOS model with "
            "draw: hash or spatial (e.g. channel.los: {name: tr38901, params: {draw: spatial}})",
            stacklevel=3,
        )

    def rsrp_dbm(self) -> np.ndarray:
        """[C,U] RSRP per RE (TS 38.215 §5.1.1): received power per RB − 10log10(12).

        PT-BR: [C,U] RSRP por RE (TS 38.215 §5.1.1): potência recebida por RB − 10log10(12).
        """
        return self.links.rx_rb_dbm() - 10.0 * np.log10(self.info.subcarriers_per_rb)

    def sinr_wb_matrix_db(self) -> np.ndarray:
        """[C,U] full-load wideband SINR if each cell were serving.

        PT-BR: [C,U] SINR de banda larga a plena carga se cada célula fosse a servidora.
        """
        rx = self.links.rx_rb_mw
        ri = rx if self.bm is None else self.bm.interference_rx(rx)  # BM: expected beams / PT: GF: feixes esperados
        return lin2db(rx / (ri.sum(axis=0) - ri + self.noise_rb_mw))

    def _set_serving(self, new_serving: np.ndarray) -> None:
        """Change the serving cells (v1.1): updates ``links.serving_cell``, bumps
        ``links.version`` (fading re-selection) and resets the OLLA offset of UEs whose serving
        cell changed (``link_adaptation.reset_offset``, if provided).

        PT-BR: Muda as células servidoras (v1.1): atualiza ``links.serving_cell``, incrementa ``links.version`` (nova
        seleção no desvanecimento) e zera o offset do OLLA dos UEs cuja célula servidora mudou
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
        ``rrm.harq_on_ho`` (carga útil reenfileirada — à la PDCP — ou perdido) e CSI inválida até o próximo relatório.
        Ganchos opcionais dos componentes ``harq.flush(ue)`` / ``csi.invalidate(ue)``.
        """
        flush_on_handover(self.harq, self.traffic, ue, self.config.rrm.harq_on_ho, self.slot)
        if self._csi_invalidate is not None:
            self._csi_invalidate(ue)
        if self.ul is not None:
            self.ul.on_serving_change(ue)
        if self.ca is not None:  # CA: the SCells follow the PCell / PT: CA: as SCells seguem a PCell
            self.ca.on_serving_change(ue)

    def _update_geometry_sinr(self) -> None:
        rx = self.links.rx_rb_mw
        u = np.arange(self.info.n_ues)
        s = rx[self.ues.serving_cell, u]
        if self.bm is not None:  # BM: interferers on their expected beams / PT: GF: interferentes nos feixes esperados
            ri = self.bm.interference_rx(rx, self.ues.serving_cell)
            self.wideband_sinr_db = lin2db(s / (ri.sum(axis=0) - ri[self.ues.serving_cell, u] + self.noise_rb_mw))
            return
        self.wideband_sinr_db = lin2db(s / (rx.sum(axis=0) - s + self.noise_rb_mw))

    # ================================================================== slot
    def begin_slot(self) -> SlotContext:
        """Steps 1–5; returns the context the scheduler (or an RL agent) decides on.

        PT-BR: Passos 1–5; retorna o contexto sobre o qual o escalonador (ou um agente de RL) decide.
        """
        if self._ctx is not None:
            raise RuntimeError("begin_slot() called twice without end_slot()")
        for ev in self.events.pop_due(self.slot):
            ev.callback(self, ev.payload)
        info, ues = self.info, self.ues
        T = info.slot_duration_s
        slot = self.slot

        # 1. mobility  /  2. large scale for UEs that moved enough
        # PT: 1. mobilidade  /  2. larga escala para os UEs que se moveram o suficiente
        if slot > 0:
            new_pos, new_vel = self.mobility.update(ues.pos_m, ues.vel_mps, T, self.rng["mobility"])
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
                        self.association.associate(self.rsrp_dbm(), None, self.cell_bias_db, self.rng["association"])
                    )
                self._update_geometry_sinr()
        if self.ris is not None:  # v1.8 RIS: phase reconfiguration / PT: v1.8 RIS: reconfiguração de fase
            self.ris.begin_slot(slot)
        if self.handover is not None:
            rsrp = self.rsrp_dbm()
            if self._ho_step_rng:
                self._ho_events = self.handover.step(slot, rsrp, self.wideband_sinr_db, rng=self.rng["handover"])
            else:
                self._ho_events = self.handover.step(slot, rsrp, self.wideband_sinr_db)
            self._set_serving(self.handover.serving)
            self.eligible_base = ~np.asarray(self.handover.interrupted, dtype=bool)

        # 3. fading (MIMO path: channel matrices; the SISO-equivalent gains feed RxPower)
        # PT: 3. desvanecimento (caminho MIMO: matrizes de canal; os ganhos SISO equivalentes alimentam o RxPower)
        if self._mimo is not None:
            fo = self._mimo.update_channel(self.fading, self.links, self.t_s, self.rng["fading"])
        else:
            fo = self.fading.channel(self.links, self.t_s, self.rng["fading"])
            if self.ris is not None:  # v1.8 RIS: small scale (SISO) / PT: v1.8 RIS: pequena escala (SISO)
                fo = self.ris.fading(fo)
        if self.link_mode == "ul":
            ctx = self.ul.begin(slot, self.t_s, fo)
            self._ctx = ctx
            return ctx
        self._rx_cache["version_now"] = self.links.version
        self._rxp = RxPower(self.links.rx_rb_mw, fo, info, self._rx_cache)

        # 4. traffic
        # PT: 4. tráfego
        self.traffic.arrive(slot, self.t_s, T, self.rng["traffic"])
        elig = self.eligible_base
        if self.bm is not None:  # beam management: beams of the slot / PT: gerenciamento de feixes: feixes do slot
            self._rxp = self.bm.begin_slot(slot, self._rxp, fo, elig)
            elig = self.bm.eligible(elig)

        # 5. CSI (measurement with the previous slot's load or full load) -> LA estimates
        # PT: 5. CSI (medição com a carga do slot anterior ou plena carga) -> estimativas da LA
        full = self.config.phy.csi_interference == "full_load"
        active = None if full or self.prev_active.all() else self.prev_active
        kind = "full_load" if full else "previous_slot"
        if self._mimo is not None:
            assert self._rxp is not None
            # CSI models with a report schedule (``measuring(slot)``) only read the rows of the UEs
            # that measure in this slot: the whitened channels of the others are not computed
            # PT: modelos de CSI com agenda de relatórios (``measuring(slot)``) leem apenas as linhas dos UEs que medem
            # PT: neste slot: os canais branqueados dos demais não são calculados
            meas_fn = getattr(self.csi, "measuring", None)
            only = np.asarray(meas_fn(slot), dtype=np.int64) if callable(meas_fn) else None
            m = self._mimo.measurement(slot, ues.serving_cell, self._rxp, active, self.noise_rb_mw, kind, only=only)
        else:
            m = SinrMeasurement(slot=slot, sinr_rb_lin=self._sinr_rb(active), interference=kind)
        if self._csi_rng:
            # mypy: optional keyword, checked by accepts(); not in the Csi Protocol
            # PT: mypy: palavra-chave opcional, verificada por accepts(); fora do Protocol Csi
            self.csi.measure(slot, m, rng=self.rng["csi"])  # type: ignore[call-arg]
        else:
            self.csi.measure(slot, m)
        csi = self.csi.available(slot)
        ri = np.asarray(csi.ri) if csi.ri is not None else np.ones(info.n_ues)
        est = self.la.rb_estimates(csi, np.minimum(np.maximum(ri, 1), info.max_layers))
        bits = est.bits
        rate = bits / T

        ctx = SlotContext(
            slot=slot,
            t_s=self.t_s,
            info=info,
            serving_cell=ues.serving_cell,
            eligible_base=elig,
            csi=csi,
            sinr_est_db=est.sinr_db,
            mcs_rb=est.mcs,
            bits_per_rb=bits,
            rate_rb_bps=rate,
            avg_tput_bps=self.avg_tput_bps,
            wideband_sinr_db=self.wideband_sinr_db,
            # snapshot: traffic models may return their live buffer, which changes during the slot
            # PT: cópia: modelos de tráfego podem retornar o buffer vivo, que muda ao longo do slot
            buffer_bits=np.array(self.traffic.buffer_bits(), copy=True),
            hol_delay_s=np.asarray(self.traffic.hol_delay_s(self.t_s)),
            deadline_remaining_s=np.asarray(self.traffic.deadline_remaining_s(self.t_s)),
            qos=self.traffic.qos(),
            harq_free=np.asarray(self.harq.free_process(slot), dtype=bool),
            retx=pending_retx(self.harq, slot, elig),
            rng=self.rng["scheduler"],
            link_adaptation=self.la,
            link_abstraction=self.link,
        )
        if self.ca is not None:  # CA: SCell fading/CSI/contexts / PT: CA: desvanecimento/CSI/contextos das SCells
            ctx = self.ca.begin(slot, ctx)
        if self.ul is not None:  # link: both
            self.ul_ctx = self.ul.begin(slot, self.t_s, fo)
        self._ctx = ctx
        return ctx

    def _sinr_rb(self, active: np.ndarray | None) -> np.ndarray:
        """[U,B] SINR on the serving link with interferers transmitting on ``active`` [C,B]
        (``None`` = every cell on every RB). Frequency-flat results are broadcast views.

        PT-BR: [U,B] SINR no enlace servidor com interferentes transmitindo em ``active`` [C,B] (``None`` = toda célula
        em todo RB). Resultados planos em frequência são visões difundidas.
        """
        assert self._rxp is not None
        return self._rxp.sinr(self.ues.serving_cell, active, self.noise_rb_mw)

    def dl_active(self, slot: int | None = None) -> bool:
        """v1.4: the DL may transmit in ``slot`` (default: current) — False only in the UL slots of a TDD pattern.

        PT-BR: v1.4: o DL pode transmitir no ``slot`` (padrão: o atual) — False apenas nos slots UL de um padrão TDD.
        """
        return self.duplex is None or bool(self.duplex.dl_active(self.slot if slot is None else slot))

    def end_slot(self, alloc: Allocation, ul_allocation: Allocation | None = None) -> SlotReport:
        """Steps 7–10 for the given allocation; advances time by one slot. v1.4: with ``link: ul``
        ``alloc`` is the UL allocation; with ``link: both`` ``ul_allocation`` (``None`` = the UL
        scheduler) is the UL one and the UL report goes to ``report.extra["ul_report"]``.

        PT-BR: Passos 7–10 para a alocação dada; avança o tempo em um slot. v1.4: com ``link: ul`` ``alloc`` é a
        alocação de UL; com ``link: both`` ``ul_allocation`` (``None`` = o escalonador de UL) é a de UL e o relatório
        de UL vai para ``report.extra["ul_report"]``.
        """
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("end_slot() called without begin_slot()")
        if self.link_mode == "ul":
            return self._finish(self.ul.end(alloc))
        info, serv, slot = self.info, self.ues.serving_cell, self.slot
        n_u = info.n_ues
        dl_on = self.duplex is None or self.dl_active(slot)
        if not dl_on:  # TDD: no DL transmission in this slot
            # PT: TDD: nenhuma transmissão de DL neste slot
            alloc = Allocation.empty(info.n_cells, n_u, info.n_rb)
        alloc, fixes = validate_allocation(
            alloc, info, serv, self.la, ctx.csi, ctx.retx if dl_on else None, self.allocation_check
        )
        # CA: the SCells are scheduled and validated before any TB of the slot is simulated
        # PT: CA: as SCells são escalonadas e validadas antes de qualquer TB do slot ser simulado
        cc_allocs = self.ca.schedule(ctx, alloc, dl_on) if self.ca is not None else None
        T = info.slot_duration_s

        # 7. SINR per RB with the interference of the actual allocations
        # PT: 7. SINR por RB com a interferência das alocações reais
        mask = alloc.ue_rb_mask(serv)  # [U,B]
        active = alloc.cell_active()
        if self.bm is not None:  # beam management: RB -> beam / PT: gerenciamento de feixes: RB -> feixe
            self.bm.on_allocation(alloc)
        if self._mimo is None:
            sinr_rb = self._sinr_rb(active)

            def layer_sinr(k: np.ndarray) -> tuple[Any, Any]:
                return sinr_rb[k][..., None], mask[k][..., None]

        else:  # [K,B,L] per-layer SINR (same UE order: k == m_sched)
            # PT: [K,B,L] SINR por camada (mesma ordem de UEs: k == m_sched)
            _, m_sinr, m_mask, _ = self._mimo.slot_sinr(alloc, mask, serv, ctx.csi, self.noise_rb_mw)

            def layer_sinr(k: np.ndarray) -> tuple[Any, Any]:
                return m_sinr, m_mask

        # 8.–9. TB pipeline: effective SINR -> HARQ combining -> BLER -> decode -> feedback -> traffic / OLLA
        # PT: 8.–9. pipeline de TB: SINR efetiva -> combinação HARQ -> BLER -> decodificação -> feedback ->
        # tráfego / OLLA
        assert self._tb is not None
        out = self._tb.run(slot, alloc, mask, layer_sinr, self.rng["link"])
        served = out.served
        if dl_on:  # EWMA throughput / PT: vazão EWMA
            self.avg_tput_bps = ewma_throughput(self.avg_tput_bps, alloc.tbs_bits, served, self.config.mac, T)
            self.prev_active = active

        # 10. report, metrics, observers
        # PT: 10. relatório, métricas, observadores
        report = SlotReport(
            slot=slot,
            t_s=self.t_s,
            ue=ue_report_fields(
                serv,
                out,
                alloc,
                np.array(self.traffic.buffer_bits(), copy=True),  # end-of-slot snapshot / PT: cópia do fim do slot
                self.wideband_sinr_db,
                self.avg_tput_bps,
                qos_group(ctx.qos, n_u),
                ~self.eligible_base,
            ),
            cell={
                "rb_used": active.sum(axis=1).astype(np.int32),
                "served_bits": np.bincount(serv, weights=served, minlength=info.n_cells),
            },
            allocation=alloc,
            extra={"harq_events": out.events, "ho_events": self._ho_events},
        )
        if fixes:  # "clamp" policy: what was corrected
            # PT: política "clamp": o que foi corrigido
            report.extra["allocation_fixes"] = fixes
        if self.ca is not None:  # CA: SCells over the shared buffer, aggregated report
            # PT: CA: SCells sobre o buffer compartilhado, relatório agregado
            report = self.ca.end(slot, ctx, report, cc_allocs, dl_on)
        if self.ul is not None:  # link: both
            report.extra["ul_report"] = self.ul.end(ul_allocation)
        if self.bm is not None:  # beam management KPIs / PT: KPIs do gerenciamento de feixes
            self.bm.end_slot(report)
        return self._finish(report)

    def _finish(self, report: SlotReport) -> SlotReport:
        """Step 10 (components, metrics, recorder, observers) and the time advance.

        PT-BR: Passo 10 (componentes, métricas, gravador, observadores) e o avanço do tempo.
        """
        T = self.info.slot_duration_s
        ul_rep = report.extra.get("ul_report")
        cc_reps = report.extra.get("cc_reports") if self.ca is not None else None
        for path, c in self.components.items():
            if ul_rep is not None and path.startswith("uplink."):
                c.observe(ul_rep)
            elif cc_reps is not None and path.startswith(("phy.", "mac.", "channel.fading")):
                # CA: the PCell components observe the PCell report / PT: CA: os componentes da PCell observam o dela
                c.observe(cc_reps[0])
            else:
                c.observe(report)
        if self.ca is not None:
            self.ca.observe(report)
        for m in self.metrics:
            m.on_slot(report)
        if self.recorder is not None:
            self.recorder.on_slot(report)
        for obs in self._observers:
            (obs.on_slot if hasattr(obs, "on_slot") else obs)(report)
        if self.ric is not None:  # O-RAN: KPM collection, xApp period / PT: O-RAN: coleta KPM, período dos xApps
            self.ric.on_slot(report, self._ctx)

        self._ctx = None
        self.slot += 1
        self.t_s = self.slot * T
        return report

    def _group(self, ctx: SlotContext) -> np.ndarray:
        return qos_group(ctx.qos, self.info.n_ues)

    def step(
        self,
        allocation: Allocation | None = None,
        action: Any = None,
        ul_allocation: Allocation | None = None,
        ul_action: Any = None,
    ) -> SlotReport:
        """Simulate one slot. ``allocation`` overrides the configured scheduler; ``action``
        (v1.1) is placed in ``ctx.action`` for action-driven schedulers (``score``,
        ``weighted``). v1.4 ``link: both``: ``ul_allocation`` / ``ul_action`` do the same for the
        UL (``ul_ctx``); with ``link: ul`` ``allocation`` / ``action`` are the UL ones.

        PT-BR: Simula um slot. ``allocation`` substitui o escalonador configurado; ``action`` (v1.1) é colocada em
        ``ctx.action`` para escalonadores guiados por ação (``score``, ``weighted``). v1.4 ``link: both``:
        ``ul_allocation`` / ``ul_action`` fazem o mesmo para o UL (``ul_ctx``); com ``link: ul`` ``allocation`` /
        ``action`` são os de UL.
        """
        ctx = self.begin_slot()
        if action is not None:
            ctx.action = action
        if allocation is not None:
            alloc = allocation
        elif self.link_mode == "ul":
            alloc = self.ul.allocate()
        elif not self.dl_active():
            alloc = Allocation.empty(self.info.n_cells, self.info.n_ues, self.info.n_rb)
        else:
            alloc = self.scheduler.allocate(ctx)
        if self.link_mode == "both":
            if ul_action is not None and self.ul_ctx is not None:
                self.ul_ctx.action = ul_action
            return self.end_slot(alloc, ul_allocation)
        return self.end_slot(alloc)

    def run(self, n_slots: int | None = None, progress: Callable[[int], Any] | None = None) -> Results:
        """Run ``n_slots`` (default ``simulation.n_slots``) slots and return :class:`Results`.

        PT-BR: Executa ``n_slots`` (padrão ``simulation.n_slots``) slots e retorna :class:`Results`.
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
            out.update(m.summary())
        if self.bm is not None:  # beam management KPIs / PT: KPIs do gerenciamento de feixes
            out.update(self.bm.summary())
        return out

    def provenance(self) -> dict[str, Any]:
        comps = self.components if self.ca is None else {**self.components, **self.ca.components()}
        prov = build_provenance(self.config, comps, self.rng.describe(), self.info)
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
            if self.ca is not None:  # CA: per-CC coordinates / PT: CA: coordenadas por CC
                static.update(self.ca.static_coords())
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
    if layout.link_d2d_in_m is not None and np.shape(layout.link_d2d_in_m) != (c, u):
        raise ValueError("deployment: link_d2d_in_m must be [C,U]")
    if c == 0:
        raise ValueError("deployment produced no cells")


ALLOCATION_CHECKS = ("strict", "clamp", "off")


def _ues(bad: np.ndarray, limit: int = 5) -> str:
    """First offending UE ids, for error messages.

    PT-BR: Primeiros ids de UE com problema, para as mensagens de erro.
    """
    idx = np.flatnonzero(bad)
    more = f" (+{idx.size - limit} more)" if idx.size > limit else ""
    return f"UE {idx[:limit].tolist()}{more}"


def _check_allocation(alloc: Allocation, info: SystemInfo, serving: np.ndarray) -> None:
    """Structural checks (shapes, index ranges, serving cell); always applied.

    PT-BR: Verificações estruturais (formas, faixas de índices, célula servidora); sempre aplicadas.
    """
    ro = alloc.rb_owner
    n_u = info.n_ues
    if ro.shape != (info.n_cells, info.n_rb):
        raise AllocationError(f"allocation.rb_owner shape {ro.shape} != {(info.n_cells, info.n_rb)}")
    if alloc.mcs.shape != (n_u,) or alloc.tbs_bits.shape != (n_u,):
        raise AllocationError("allocation.mcs/tbs_bits must be [U]")
    for name in ("layers", "is_retx", "modcod", "harq_proc", "tb_id"):
        a = getattr(alloc, name)
        if a is None or np.shape(a) != (n_u,):
            raise AllocationError(f"allocation.{name} must be [U] = ({n_u},), got {np.shape(a)}")
    if ro.size and (ro.max() >= n_u or ro.min() < -1):
        raise AllocationError("allocation.rb_owner has invalid UE indices")
    if np.any(np.asarray(alloc.mcs) < -1):
        raise AllocationError(f"allocation.mcs < -1 for {_ues(np.asarray(alloc.mcs) < -1)}")
    if np.any(np.asarray(alloc.tbs_bits) < 0):
        raise AllocationError(f"allocation.tbs_bits < 0 for {_ues(np.asarray(alloc.tbs_bits) < 0)}")
    c_idx, b_idx = np.nonzero(ro >= 0)
    if c_idx.size and np.any(serving[ro[c_idx, b_idx]] != c_idx):
        raise AllocationError("allocation gives RBs of a cell to a UE it does not serve")
    if alloc.rb_users is not None:  # v1.2 MU-MIMO
        ru = np.asarray(alloc.rb_users)
        if ru.ndim != 3 or ru.shape[:2] != ro.shape:
            raise AllocationError(f"allocation.rb_users must be [C,B,K], got {ru.shape}")
        if ru.size and (ru.max() >= n_u or ru.min() < -1):
            raise AllocationError("allocation.rb_users has invalid UE indices")
        c3, b3, k3 = np.nonzero(ru >= 0)
        if c3.size and np.any(serving[ru[c3, b3, k3]] != c3):
            raise AllocationError("allocation.rb_users lists a UE not served by the cell")
        if np.any((ru >= 0).any(axis=2) & (ro < 0)):
            raise AllocationError("allocation.rb_users on an RB without rb_owner")


def _retx_unmatched(alloc: Allocation, retx: Any, idx: np.ndarray) -> np.ndarray:
    """Subset of the retransmitting UEs ``idx`` without a pending ``RetxList`` entry with the same UE,
    ``tb_id`` (when the allocation gives one) and ``tbs_bits``.

    PT-BR: Subconjunto dos UEs ``idx`` em retransmissão sem entrada pendente na ``RetxList`` com o mesmo UE,
    ``tb_id`` (quando a alocação o dá) e ``tbs_bits``.
    """
    if retx is None or retx.size == 0:
        return idx
    r_ue = np.asarray(retx.ue, dtype=np.int64)
    r_tb = np.asarray(retx.tb_id, dtype=np.int64)
    r_tbs = np.asarray(retx.tbs_bits, dtype=np.int64)
    tb_id = np.asarray(alloc.tb_id, dtype=np.int64)
    tbs = np.asarray(alloc.tbs_bits, dtype=np.int64)
    bad = [u for u in idx if not np.any((r_ue == u) & (r_tbs == tbs[u]) & ((tb_id[u] < 0) | (r_tb == tb_id[u])))]
    return np.asarray(bad, dtype=np.int64)


def validate_allocation(
    alloc: Allocation,
    info: SystemInfo,
    serving: np.ndarray,
    la: Any,
    csi: Any,
    retx: Any = None,
    mode: str = "strict",
) -> tuple[Allocation, dict[str, int]]:
    """v1.5 allocation contract (``docs/INTERFACES.md``). Returns the allocation the engine simulates
    (the caller's object is never modified; a copy is made when something is derived or corrected) and,
    in ``"clamp"`` mode, the number of corrections per kind.

    Always: structural checks (shapes ``[C,B]``/``[U]``, index ranges, serving cell, ``mcs >= -1``,
    ``tbs_bits >= 0``), ``1 <= layers <= info.max_layers`` for scheduled UEs, and the derivation of a
    missing ``modcod`` (``-1`` with ``mcs >= 0``) as ``la.modcod(mcs)``. Except in ``"off"`` mode, for
    every new TB: the MCS is in the LA's table (``la.modcod(mcs) >= 0`` — an LA without a table maps
    every MCS to itself and is not range-checked), a given ``modcod`` equals ``la.modcod(mcs)``, and, when
    ``mcs >= 0``, ``tbs_bits <= la.tbs(mcs, rbs, layers, csi)`` (TS 38.214 §5.1.3.2; a smaller TBS is
    allowed; without an MCS the TBS is the LA's rate decision and is not bounded); an
    unscheduled UE has ``tbs_bits == 0``; a retransmission matches a pending entry of ``retx``.

    ``"strict"`` raises :class:`AllocationError` on any violation. ``"clamp"`` lowers an inflated TBS to the
    reference, replaces a wrong ``modcod`` by ``la.modcod(mcs)`` and zeroes the TBS of unscheduled UEs;
    what cannot be corrected without guessing the intent (shapes, layers, MCS outside the table,
    retransmissions) still raises.

    PT-BR: Contrato de alocação v1.5 (``docs/INTERFACES.md``). Retorna a alocação que o motor simula (o objeto
    do chamador nunca é modificado; uma cópia é feita quando algo é derivado ou corrigido) e, no modo ``"clamp"``,
    o número de correções por tipo.

    Sempre: verificações estruturais (formas ``[C,B]``/``[U]``, faixas de índices, célula servidora,
    ``mcs >= -1``, ``tbs_bits >= 0``), ``1 <= layers <= info.max_layers`` para UEs escalonados e a derivação de
    um ``modcod`` ausente (``-1`` com ``mcs >= 0``) como ``la.modcod(mcs)``. Exceto no modo ``"off"``, para todo
    TB novo: o MCS está na tabela da LA (``la.modcod(mcs) >= 0`` — uma LA sem tabela mapeia todo MCS nele mesmo
    e não tem a faixa verificada), um ``modcod`` dado é igual a ``la.modcod(mcs)`` e, quando ``mcs >= 0``,
    ``tbs_bits <= la.tbs(mcs, rbs, layers, csi)`` (TS 38.214 §5.1.3.2; um TBS menor é permitido; sem MCS o TBS
    é a decisão de taxa da LA e não é limitado); um UE não
    escalonado tem ``tbs_bits == 0``; uma retransmissão corresponde a uma entrada pendente de ``retx``.

    ``"strict"`` levanta :class:`AllocationError` em qualquer violação. ``"clamp"`` reduz um TBS inflado à
    referência, troca um ``modcod`` errado por ``la.modcod(mcs)`` e zera o TBS de UEs não escalonados; o que não
    pode ser corrigido sem adivinhar a intenção (formas, camadas, MCS fora da tabela, retransmissões) ainda
    levanta.
    """
    if mode not in ALLOCATION_CHECKS:
        raise ValueError(f"allocation_check must be one of {ALLOCATION_CHECKS}, got {mode!r}")
    _check_allocation(alloc, info, serving)
    mask = alloc.ue_rb_mask(serving)
    sched = mask.any(axis=1)
    fixes: dict[str, int] = {}
    if not sched.any() and not np.any(np.asarray(alloc.tbs_bits) != 0):
        return alloc, fixes
    mcs = np.asarray(alloc.mcs)
    layers = np.asarray(alloc.layers)
    bad = sched & ((layers < 1) | (layers > info.max_layers))
    if bad.any():
        raise AllocationError(f"allocation.layers outside [1, {info.max_layers}] for scheduled {_ues(bad)}")
    is_retx = np.asarray(alloc.is_retx, dtype=bool)
    new = sched & ~is_retx
    modcod = np.asarray(alloc.modcod)
    mc_la = np.asarray(la.modcod(mcs), dtype=np.int32)
    tbs = np.asarray(alloc.tbs_bits)
    mc_out, tbs_out = modcod, tbs
    # derive a missing modcod (COR-01) / PT: deriva um modcod ausente (COR-01)
    need = sched & (modcod < 0) & (mcs >= 0) & (mc_la >= 0)
    if need.any():
        mc_out = np.where(need, mc_la, modcod).astype(np.int32)
    if mode != "off":
        clamp = mode == "clamp"
        has_mcs = new & (mcs >= 0)
        bad = has_mcs & (mc_la < 0)
        if bad.any():
            raise AllocationError(f"allocation.mcs outside the link adaptation's MCS table for {_ues(bad)}")
        bad = has_mcs & (modcod >= 0) & (modcod != mc_la)
        if bad.any():
            if not clamp:
                raise AllocationError(
                    f"allocation.modcod != link_adaptation.modcod(mcs) for {_ues(bad)} (omit modcod to derive it)"
                )
            mc_out = np.where(bad, mc_la, mc_out).astype(np.int32)
            fixes["modcod"] = int(bad.sum())
        # TBS bound only for TBs with an MCS: without one (mcs = -1, e.g. Shannon LA) the TBS *is* the rate
        # decision (an RL ``la_offset`` may legitimately bias it) and the abstraction resolves the modcod from it
        # PT: limite de TBS apenas para TBs com MCS: sem MCS (mcs = -1, p.ex. LA Shannon) o TBS *é* a decisão de taxa
        # (um ``la_offset`` de RL pode legitimamente enviesá-lo) e a abstração resolve o modcod a partir dele
        if has_mcs.any():
            ref = np.asarray(la.tbs(mcs, mask, layers, csi), dtype=np.int64)
            bad = has_mcs & (tbs > ref)
            if bad.any():
                if not clamp:
                    u = int(np.flatnonzero(bad)[0])
                    raise AllocationError(
                        f"allocation.tbs_bits exceeds TS 38.214 TBS(mcs, n_rb, layers) for {_ues(bad)} "
                        f"(UE {u}: {int(tbs[u])} > {int(ref[u])} bits)"
                    )
                tbs_out = np.where(bad, ref, tbs_out)
                fixes["tbs_bits"] = int(bad.sum())
        bad = ~sched & (tbs != 0)
        if bad.any():
            if not clamp:
                raise AllocationError(f"allocation.tbs_bits != 0 for unscheduled {_ues(bad)}")
            tbs_out = np.where(bad, 0, tbs_out)
            fixes["tbs_unscheduled"] = int(bad.sum())
        rx = sched & is_retx
        if rx.any():
            unmatched = _retx_unmatched(alloc, retx, np.flatnonzero(rx))
            if unmatched.size:
                raise AllocationError(
                    f"allocation.is_retx without a matching pending retransmission (UE, tb_id, tbs_bits) "
                    f"for UE {unmatched[:5].tolist()}"
                )
    if mc_out is not modcod or tbs_out is not tbs:
        alloc = dataclasses.replace(alloc, modcod=mc_out, tbs_bits=np.asarray(tbs_out, dtype=np.int64))
    return alloc, fixes
