"""Engine helper of carrier aggregation (``docs/specs/carrier_aggregation.md`` §4): :class:`CarrierAggregationPath`.

The simulator builds one :class:`CarrierAggregationPath` only when the scenario has a ``carriers:`` section;
without it no code of this package runs and every scenario is bit-exact. The PCell (CC 0) is the engine's own
single-carrier path; each SCell (CC k ≥ 1) is a :class:`ComponentCarrier` with its own instances of the fading,
CSI, link-abstraction, link-adaptation, HARQ and scheduler components (one HARQ entity per serving cell,
TS 38.321 §5.3.2.1) and its own :class:`~vektorran.core.tb_pipeline.TbPipeline`. All CCs share the engine's
traffic instance: one buffer per UE (one MAC entity per UE, TS 38.300 §6), so data scheduled on any CC drains
the same queue and is counted once. The path hooks into five points of the engine:

1. **large scale** (``Simulator.update_large_scale``): :meth:`update_large_scale` recomputes the pathloss of the
   refreshed UE columns at the CC frequency; geometry, LOS state, shadowing and antenna gain are the PCell's
   (co-located CCs; TR 38.901 §7.6.5, see the spec);
2. **serving-cell change** (``Simulator._on_serving_change``): :meth:`on_serving_change` flushes the SCell HARQ
   entities, invalidates their CSI and resets their OLLA offsets (the SCells follow the PCell);
3. **begin of the slot** (``Simulator.begin_slot``): :meth:`begin` draws the SCell fading, measures their CSI
   with the previous slot's SCell interference and builds one :class:`SlotContext` per SCell; the PCell context
   gets its :class:`CaInfo` (and the aggregated EWMA with ``policy: cross_cc_pf``);
4. **end of the slot** (``Simulator.end_slot``): before any TB is simulated, :meth:`schedule` schedules the SCells
   in index order, each seeing the buffer minus the new-data bits already granted on the lower-index CCs this
   slot, and validates their allocations; after the PCell TB pipeline, :meth:`end` simulates them (same TB id
   counter as the PCell), updates the per-CC and aggregated EWMAs and returns the aggregated
   :class:`SlotReport` (per-CC reports in ``extra["cc_reports"]``);
5. **observers** (``Simulator._finish``): :meth:`observe` hands every SCell component its own CC report.

PT-BR: Auxiliar do motor para agregação de portadoras (``docs/specs/carrier_aggregation.md`` §4):
:class:`CarrierAggregationPath`.

O simulador constrói um :class:`CarrierAggregationPath` apenas quando o cenário tem uma seção ``carriers:``; sem ela
nenhum código deste pacote é executado e todo cenário é idêntico bit a bit. A PCell (CC 0) é o próprio caminho de
portadora única do motor; cada SCell (CC k ≥ 1) é um :class:`ComponentCarrier` com as suas próprias instâncias
dos componentes de desvanecimento, CSI, abstração de enlace, adaptação de enlace, HARQ e escalonador (uma entidade
HARQ por célula servidora, TS 38.321 §5.3.2.1) e o seu próprio :class:`~vektorran.core.tb_pipeline.TbPipeline`.
Todas as CCs compartilham a instância de tráfego do motor: um buffer por UE (uma entidade MAC por UE, TS 38.300
§6), então dados escalonados em qualquer CC drenam a mesma fila e são contados uma vez. O caminho se liga a cinco
pontos do motor:

1. **larga escala** (``Simulator.update_large_scale``): :meth:`update_large_scale` recalcula a perda de percurso
   das colunas de UE atualizadas na frequência da CC; geometria, estado LOS, sombreamento e ganho de antena são os
   da PCell (CCs co-localizadas; TR 38.901 §7.6.5, ver a especificação);
2. **mudança de célula servidora** (``Simulator._on_serving_change``): :meth:`on_serving_change` esvazia as
   entidades HARQ das SCells, invalida a sua CSI e zera os seus offsets de OLLA (as SCells seguem a PCell);
3. **início do slot** (``Simulator.begin_slot``): :meth:`begin` sorteia o desvanecimento das SCells, mede a sua
   CSI com a interferência de SCell do slot anterior e monta um :class:`SlotContext` por SCell; o contexto da
   PCell recebe o seu :class:`CaInfo` (e a EWMA agregada com ``policy: cross_cc_pf``);
4. **fim do slot** (``Simulator.end_slot``): antes de qualquer TB ser simulado, :meth:`schedule` escalona as SCells
   em ordem de índice, cada uma vendo o buffer menos os bits de dados novos já concedidos nas CCs de índice menor
   neste slot, e valida as suas alocações; depois do pipeline de TB da PCell, :meth:`end` as simula (mesmo
   contador de ids de TB da PCell), atualiza as EWMAs por CC e agregada e retorna o :class:`SlotReport` agregado
   (relatórios por CC em ``extra["cc_reports"]``);
5. **observadores** (``Simulator._finish``): :meth:`observe` entrega a todo componente de SCell o relatório da sua
   própria CC.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from vektorran.core import registry
from vektorran.core.component import Component, accepts
from vektorran.core.config import CC_COMPONENT_FIELDS, CarrierAggregationConfig, ComponentCarrierConfig
from vektorran.core.interfaces import (
    Allocation,
    AllocationError,
    CaInfo,
    HarqEvents,
    SinrMeasurement,
    SlotContext,
    SlotReport,
    SystemInfo,
)
from vektorran.core.state import LinkState, lin2db
from vektorran.core.tb_pipeline import (
    TbPipeline,
    ewma_throughput,
    flush_on_handover,
    pending_retx,
    qos_group,
    ue_report_fields,
)

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.engine import RxPower, Simulator

__all__ = [
    "CA_CELL_FIELDS",
    "CA_UE_FIELDS",
    "TB_FIELDS",
    "CarrierAggregationPath",
    "ComponentCarrier",
    "aggregate_reports",
    "concat_harq_events",
    "ue_cc_counts",
]

#: Per-CC ``[U,K]`` / ``[C,K]`` report fields added by CA (recorded with a ``cc`` dimension).
# PT: Campos de relatório ``[U,K]`` / ``[C,K]`` por CC adicionados pela CA (gravados com uma dimensão ``cc``).
CA_UE_FIELDS: tuple[str, ...] = ("cc_served_bits", "cc_n_rb", "cc_tbs_bits", "cc_sinr_eff_db")
CA_CELL_FIELDS: tuple[str, ...] = ("cc_rb_used", "cc_served_bits")
#: Transport-block fields of the aggregated report: taken from the lowest-index CC where the UE is scheduled.
# PT: Campos de transport block do relatório agregado: tirados da CC de menor índice em que o UE está escalonado.
TB_FIELDS: tuple[str, ...] = ("mcs", "layers", "is_retx", "ack", "bler", "sinr_eff_db")


def ue_cc_counts(n_ues: int, n_cc: int, cfg: CarrierAggregationConfig, rng: np.random.Generator) -> np.ndarray:
    """[U] number of configured serving cells per UE (UE capability, TS 38.306; static SCell activation,
    TS 38.321 §5.9): ``min(max_ccs_per_ue, n_cc)`` for the CA-capable UEs, 1 for the others.
    ``⌊capable_fraction·U + 0.5⌋`` UEs are capable (round half up), chosen by a random permutation (no draw when
    all or none are).

    PT-BR: [U] número de células servidoras configuradas por UE (capacidade do UE, TS 38.306; ativação estática de
    SCell, TS 38.321 §5.9): ``min(max_ccs_per_ue, n_cc)`` para os UEs capazes de CA, 1 para os demais.
    ``⌊capable_fraction·U + 0.5⌋`` UEs são capazes (arredondamento para cima no meio), escolhidos por uma
    permutação aleatória (sem sorteio quando todos ou nenhum são).
    """
    m = n_cc if cfg.max_ccs_per_ue is None else min(int(cfg.max_ccs_per_ue), n_cc)
    n_cap = math.floor(cfg.capable_fraction * n_ues + 0.5)
    out = np.ones(n_ues, dtype=np.int64)
    if n_cap >= n_ues:
        out[:] = m
    elif n_cap > 0:
        out[rng.permutation(n_ues)[:n_cap]] = m
    return out


class ComponentCarrier:
    """State of one SCell (CC ``index`` ≥ 1): its :class:`SystemInfo`, component instances, link state at its
    frequency, previous-slot activity, EWMA throughput and the context/report of the current slot.

    PT-BR: Estado de uma SCell (CC ``index`` ≥ 1): o seu :class:`SystemInfo`, instâncias de componentes, estado de
    enlace na sua frequência, atividade do slot anterior, vazão EWMA e o contexto/relatório do slot atual.
    """

    def __init__(
        self,
        index: int,
        name: str,
        info: SystemInfo,
        tx_power_dbm: np.ndarray,
        components: dict[str, Component],
        configured: np.ndarray,
        traffic: Any,
        avg_init_bps: float,
    ):
        self.index = index
        self.name = name
        self.info = info
        self.fc_ghz = info.fc_ghz
        self.tx_power_dbm = np.asarray(tx_power_dbm, dtype=float)
        self.components = components
        self.configured = configured
        self.fading: Any = components["fading"]
        self.csi: Any = components["csi"]
        self.link: Any = components["link_abstraction"]
        self.la: Any = components["link_adaptation"]
        self.harq: Any = components["harq"]
        self.scheduler: Any = components["scheduler"]
        self.tb = TbPipeline(self.harq, self.link, self.la, traffic, info.n_re_per_rb)
        self.noise_rb_mw = float(10.0 ** (info.noise_power_rb_dbm / 10.0))
        self.links: LinkState | None = None
        self.rx_cache: dict[str, Any] = {}
        self.rxp: RxPower | None = None
        self.prev_active = np.ones((info.n_cells, info.n_rb), dtype=bool)
        self.avg_tput_bps = np.full(info.n_ues, avg_init_bps)
        self.wideband_sinr_db = np.zeros(info.n_ues)
        self.ctx: SlotContext | None = None
        self.report: SlotReport | None = None
        measure: Any = getattr(self.csi, "measure")  # noqa: B009
        self.csi_rng = accepts(measure, "rng")
        self.la_reset = getattr(self.la, "reset_offset", None)
        self.csi_invalidate = getattr(self.csi, "invalidate", None)


class CarrierAggregationPath:
    """SCells of :class:`~vektorran.core.engine.Simulator` (see module docstring).

    PT-BR: SCells do :class:`~vektorran.core.engine.Simulator` (ver a docstring do módulo).
    """

    def __init__(self, sim: Simulator, cfg: CarrierAggregationConfig):
        if sim.link_mode != "dl":
            raise ValueError("carriers: carrier aggregation supports the downlink only (link: dl)")
        if sim.info.mimo:
            raise ValueError("carriers: carrier aggregation supports the SISO engine only (set phy.mimo.mode: siso)")
        if sim.config.ris is not None:
            raise ValueError("carriers: carrier aggregation cannot be combined with a ris: section")
        self.sim = sim
        self.cfg = cfg
        self.policy = cfg.policy
        info = sim.info
        self.n_cc = 1 + len(cfg.secondary)
        self.n_ccs_ue = ue_cc_counts(info.n_ues, self.n_cc, cfg, sim.rng.get("ca", 0))
        avg0 = sim.config.mac.avg_init_bits_per_slot / info.slot_duration_s
        #: EWMA of the throughput aggregated over all CCs (``cross_cc_pf``, report ``avg_tput_bps``).
        # PT: EWMA da vazão agregada sobre todas as CCs (``cross_cc_pf``, ``avg_tput_bps`` do relatório).
        self.avg_agg_bps = np.full(info.n_ues, avg0)
        self._override: dict[int, Allocation] = {}
        self._buf0 = np.zeros(info.n_ues)
        p_cell = sim.cells.tx_power_dbm.copy()
        #: [K] power offset of every CC [dB] (0 with ``power_split: per_cc``; −10·log10(ΣBW/BW_k) with ``shared``).
        # PT: [K] offset de potência de cada CC [dB] (0 com ``per_cc``; −10·log10(ΣBW/BW_k) com ``shared``).
        bw = np.array([info.bandwidth_hz] + [c.bandwidth_mhz * 1e6 for c in cfg.secondary])
        self.power_offset_db = -10.0 * np.log10(bw.sum() / bw) if cfg.power_split == "shared" else np.zeros(self.n_cc)
        self.carriers: list[ComponentCarrier] = []
        for i, cc_cfg in enumerate(cfg.secondary):
            self.carriers.append(self._build(i + 1, cc_cfg, avg0, p_cell))
        if cfg.power_split == "shared":
            # one power budget per cell: the PCell keeps the share BW_0/ΣBW (set before the first large-scale update)
            # PT: um orçamento de potência por célula: a PCell fica com a fração BW_0/ΣBW (antes da 1ª larga escala)
            sim.cells.tx_power_dbm = p_cell + self.power_offset_db[0]

    # ------------------------------------------------------------------ construction / construção
    def _build(self, k: int, cc: ComponentCarrierConfig, avg0: float, p_cell: np.ndarray) -> ComponentCarrier:
        sim = self.sim
        base = sim.info
        n_rb = int(cc.n_rb or 1)
        nf = base.noise_figure_db if cc.ue_noise_figure_db is None else float(cc.ue_noise_figure_db)
        p_tot = base.bs_tx_power_dbm if cc.bs_tx_power_dbm is None else float(cc.bs_tx_power_dbm)
        info = dataclasses.replace(
            base,
            n_rb=n_rb,
            fc_hz=cc.fc_ghz * 1e9,
            bandwidth_hz=cc.bandwidth_mhz * 1e6,
            bs_tx_power_dbm=p_tot,
            noise_figure_db=nf,
        )
        # per-cell powers of the deployment are kept on the SCells unless the CC sets its own total power
        # PT: as potências por célula da implantação são mantidas nas SCells, a menos que a CC defina a sua potência
        # (``power_split: shared``: the share BW_k/ΣBW of the cell power)
        # PT: (``power_split: shared``: a fração BW_k/ΣBW da potência da célula)
        tx = p_cell + self.power_offset_db[k] if cc.bs_tx_power_dbm is None else np.full(base.n_cells, p_tot)
        comps: dict[str, Component] = {}
        for field_name, pcell_path, kind in CC_COMPONENT_FIELDS:
            spec = getattr(cc, field_name) or sim.config.get_path(pcell_path)
            comps[field_name] = registry.create(kind, spec.name, spec.params)
        for c in comps.values():
            c.bind(sim.layout)
        for c in comps.values():
            c.reset(info)
        # TDD-aware HARQ/CSI timing of the SCell (same duplex pattern as the PCell)
        # PT: temporização HARQ/CSI da SCell ciente do TDD (mesmo padrão de duplexação da PCell)
        from vektorran.uplink.duplex import attach_duplex

        attach_duplex((comps["harq"], comps["csi"]), sim.duplex, "dl")
        configured = self.n_ccs_ue > k
        return ComponentCarrier(k, cc.name or f"scell{k}", info, tx, comps, configured, sim.traffic, avg0)

    # ------------------------------------------------------------------ accessors / acessores
    @property
    def configured(self) -> np.ndarray:
        """[K,U] bool — UE ``u`` has CC ``k`` as an activated serving cell (row 0 = PCell, all True).

        PT-BR: [K,U] bool — o UE ``u`` tem a CC ``k`` como célula servidora ativada (linha 0 = PCell, todos True).
        """
        rows = [np.ones(self.sim.info.n_ues, dtype=bool)] + [cc.configured for cc in self.carriers]
        return np.stack(rows)

    def infos(self) -> list[SystemInfo]:
        """Per-CC :class:`SystemInfo` (index 0 = PCell).

        PT-BR: :class:`SystemInfo` por CC (índice 0 = PCell).
        """
        return [self.sim.info] + [cc.info for cc in self.carriers]

    def contexts(self) -> list[SlotContext | None]:
        """Per-SCell contexts of the current slot (between ``begin_slot`` and ``end_slot``; ``buffer_bits`` is the
        start-of-slot buffer until the CC is scheduled in ``end_slot``).

        PT-BR: Contextos por SCell do slot atual (entre ``begin_slot`` e ``end_slot``; ``buffer_bits`` é o buffer do
        início do slot até a CC ser escalonada no ``end_slot``).
        """
        return [cc.ctx for cc in self.carriers]

    def set_allocation(self, cc: int, alloc: Allocation) -> None:
        """Use ``alloc`` instead of the scheduler of SCell ``cc`` (≥ 1) in the next ``end_slot`` (one shot).

        PT-BR: Usa ``alloc`` em vez do escalonador da SCell ``cc`` (≥ 1) no próximo ``end_slot`` (uma vez).
        """
        if not 1 <= int(cc) < self.n_cc:
            raise ValueError(f"cc must be an SCell index in [1, {self.n_cc - 1}], got {cc}")
        self._override[int(cc)] = alloc

    def clear_allocation(self, cc: int | None = None) -> None:
        """Drop the pending :meth:`set_allocation` of SCell ``cc`` (``None`` = of every SCell).

        PT-BR: Descarta o :meth:`set_allocation` pendente da SCell ``cc`` (``None`` = de toda SCell).
        """
        if cc is None:
            self._override = {}
        else:
            self._override.pop(int(cc), None)

    def components(self) -> dict[str, Component]:
        """SCell components keyed by their config path (for the provenance).

        PT-BR: Componentes das SCells indexados pelo seu caminho na config (para a proveniência).
        """
        return {f"carriers.secondary[{cc.index - 1}].{f}": c for cc in self.carriers for f, c in cc.components.items()}

    # ------------------------------------------------------------------ large scale / larga escala
    def update_large_scale(self, cols: np.ndarray) -> None:
        """Pathloss and received power of the UE columns ``cols`` on every SCell, at the CC frequency.

        PT-BR: Perda de percurso e potência recebida das colunas de UE ``cols`` em toda SCell, na frequência da CC.
        """
        sim = self.sim
        L, lay, cells, ues = sim.links, sim.layout, sim.cells, sim.ues
        cols = np.asarray(cols)
        if cols.size == 0:
            return
        pos = ues.pos_m[cols]
        d2d_in = lay.d2d_in_m(cols)  # [U'] or [C,U'] (o2i_draw: link) / PT: [U'] ou [C,U'] (o2i_draw: link)
        # The engine's pathloss instance is reused: the TR 38.901 models key their random parts (UMa h_E, O2I
        # N(0, σ_P²)) by a hash seed drawn on the PCell's first call, so every CC sees the same draws (only the
        # frequency-dependent means change); a model that draws from ``rng`` on every call draws per CC.
        # PT: A instância de perda de percurso do motor é reutilizada: os modelos da TR 38.901 indexam as suas partes
        # PT: aleatórias (h_E da UMa, O2I N(0, σ_P²)) por uma semente de hash sorteada na 1ª chamada da PCell, então
        # PT: toda CC vê os mesmos sorteios (apenas as médias dependentes da frequência mudam); um modelo que sorteia do
        # PT: ``rng`` a cada chamada sorteia por CC.
        for cc in self.carriers:
            if cc.links is None:
                z = np.zeros_like(L.pathloss_db)
                # geometry, LOS, shadowing and antenna arrays are shared with the PCell (updated in place)
                # PT: os arrays de geometria, LOS, sombreamento e antena são compartilhados com a PCell (in place)
                cc.links = dataclasses.replace(L, pathloss_db=z, coupling_db=z.copy(), rx_rb_mw=z.copy(), extra={})
            pl_kw: dict[str, Any] = {}
            if "ue_idx" in sim._pl_kw:
                pl_kw["ue_idx"] = cols
            if "cell_site" in sim._pl_kw:
                pl_kw["cell_site"] = sim._chan_site
            pl = np.asarray(
                sim.pathloss.compute(
                    L.d2d_m[:, cols],
                    L.d3d_m[:, cols],
                    cells.height_m,
                    pos[:, 2],
                    cc.fc_ghz,
                    L.los[:, cols],
                    rng=sim.rng.get("ca_channel", cc.index),
                    indoor=ues.indoor[cols],
                    d2d_in_m=d2d_in,
                    o2i_high_loss=lay.ue_o2i_high_loss[cols] if lay.ue_o2i_high_loss is not None else None,
                    in_car=lay.ue_in_car[cols] if lay.ue_in_car is not None else None,
                    **pl_kw,
                ),
                dtype=float,
            )
            coupling = L.antenna_gain_db[:, cols] - pl + L.shadowing_db[:, cols]
            rx_dbm = (cc.tx_power_dbm - 10.0 * np.log10(cc.info.n_rb))[:, None] + coupling
            cc.links.pathloss_db[:, cols] = pl
            cc.links.coupling_db[:, cols] = coupling
            cc.links.rx_rb_mw[:, cols] = 10.0**(rx_dbm / 10.0)  # fmt: skip
            cc.links.version = L.version

    def _sync_links(self, cc: ComponentCarrier) -> LinkState:
        """The SCell link state with the PCell's current positions, velocities, serving cells and version.

        PT-BR: O estado de enlace da SCell com as posições, velocidades, células servidoras e versão atuais da PCell.
        """
        L, lk = self.sim.links, cc.links
        assert lk is not None, "update_large_scale(None) runs at reset"
        lk.ue_pos_m, lk.ue_vel_mps, lk.serving_cell, lk.version = L.ue_pos_m, L.ue_vel_mps, L.serving_cell, L.version
        return lk

    def on_serving_change(self, ue: np.ndarray) -> None:
        """The SCells follow the PCell (co-located CCs): HARQ flushed per ``rrm.harq_on_ho``, CSI invalid, OLLA
        offset reset on every SCell.

        PT-BR: As SCells seguem a PCell (CCs co-localizadas): HARQ esvaziado conforme ``rrm.harq_on_ho``, CSI
        inválida, offset do OLLA zerado em toda SCell.
        """
        sim = self.sim
        for cc in self.carriers:
            flush_on_handover(cc.harq, sim.traffic, ue, sim.config.rrm.harq_on_ho, sim.slot)
            if cc.csi_invalidate is not None:
                cc.csi_invalidate(ue)
            if cc.la_reset is not None:
                cc.la_reset(ue)

    # ------------------------------------------------------------------ slot
    def _ca_info(self, k: int, configured: np.ndarray, avg_cc: np.ndarray, fc_hz: float) -> CaInfo:
        return CaInfo(
            cc=k,
            n_cc=self.n_cc,
            configured=configured,
            policy=self.policy,
            avg_tput_cc_bps=avg_cc,
            avg_tput_agg_bps=self.avg_agg_bps,
            granted_bits=np.zeros(self.sim.info.n_ues),
            fc_hz=fc_hz,
        )

    def begin(self, slot: int, ctx0: SlotContext) -> SlotContext:
        """Step 3 and 5 of every SCell (fading, CSI, LA estimates, context); returns the PCell context with its
        :class:`CaInfo` (and the aggregated EWMA as ``avg_tput_bps`` with ``cross_cc_pf``).

        PT-BR: Passos 3 e 5 de toda SCell (desvanecimento, CSI, estimativas da LA, contexto); retorna o contexto da
        PCell com o seu :class:`CaInfo` (e a EWMA agregada como ``avg_tput_bps`` com ``cross_cc_pf``).
        """
        from vektorran.core.engine import RxPower

        sim = self.sim
        serv = sim.ues.serving_cell
        n_u = sim.info.n_ues
        u = np.arange(n_u)
        joint = self.policy == "cross_cc_pf"
        full = sim.config.phy.csi_interference == "full_load"
        kind = "full_load" if full else "previous_slot"
        for cc in self.carriers:
            links = self._sync_links(cc)
            fo = cc.fading.channel(links, sim.t_s, sim.rng.get("ca_fading", cc.index))
            cc.rx_cache["version_now"] = links.version
            cc.rxp = RxPower(links.rx_rb_mw, fo, cc.info, cc.rx_cache)
            rx = links.rx_rb_mw
            s = rx[serv, u]
            cc.wideband_sinr_db = lin2db(s / (rx.sum(axis=0) - s + cc.noise_rb_mw))
            active = None if full or cc.prev_active.all() else cc.prev_active
            m = SinrMeasurement(slot=slot, sinr_rb_lin=cc.rxp.sinr(serv, active, cc.noise_rb_mw), interference=kind)
            if cc.csi_rng:
                cc.csi.measure(slot, m, rng=sim.rng.get("ca_csi", cc.index))
            else:
                cc.csi.measure(slot, m)
            csi = cc.csi.available(slot)
            ri = np.asarray(csi.ri) if csi.ri is not None else np.ones(n_u)
            est = cc.la.rb_estimates(csi, np.minimum(np.maximum(ri, 1), cc.info.max_layers))
            eligible = sim.eligible_base & cc.configured
            cc.ctx = SlotContext(
                slot=slot,
                t_s=sim.t_s,
                info=cc.info,
                serving_cell=serv,
                eligible_base=eligible,
                csi=csi,
                sinr_est_db=est.sinr_db,
                mcs_rb=est.mcs,
                bits_per_rb=est.bits,
                rate_rb_bps=est.bits / cc.info.slot_duration_s,
                avg_tput_bps=self.avg_agg_bps if joint else cc.avg_tput_bps,
                wideband_sinr_db=cc.wideband_sinr_db,
                buffer_bits=ctx0.buffer_bits,
                hol_delay_s=ctx0.hol_delay_s,
                deadline_remaining_s=ctx0.deadline_remaining_s,
                qos=ctx0.qos,
                harq_free=np.asarray(cc.harq.free_process(slot), dtype=bool),
                retx=pending_retx(cc.harq, slot, eligible),
                rng=sim.rng.get("ca_scheduler", cc.index),
                link_adaptation=cc.la,
                link_abstraction=cc.link,
                ca=self._ca_info(cc.index, cc.configured, cc.avg_tput_bps, cc.info.fc_hz),
            )
        # snapshot: the traffic model may return a view of its live buffer, which the PCell pull then drains
        # PT: cópia: o modelo de tráfego pode retornar uma visão do seu buffer vivo, que o pull da PCell drena
        self._buf0 = np.array(ctx0.buffer_bits, dtype=float, copy=True)
        ctx0.ca = self._ca_info(0, np.ones(n_u, dtype=bool), sim.avg_tput_bps, sim.info.fc_hz)
        if joint:
            ctx0.avg_tput_bps = self.avg_agg_bps
        return ctx0

    def schedule(self, ctx0: SlotContext, alloc0: Allocation, dl_on: bool) -> list[tuple[Allocation, dict[str, int]]]:
        """Step 6 of every SCell, before any TB of the slot is simulated: the SCells are scheduled in index order,
        each seeing the start-of-slot buffer minus the new-data bits granted on the lower-index CCs (``alloc0`` =
        the validated PCell allocation), and their allocations are checked (configured serving cells) and validated
        (v1.5 contract). Raising here leaves the slot open, as for the PCell: ``end_slot`` can be called again.

        PT-BR: Passo 6 de toda SCell, antes de qualquer TB do slot ser simulado: as SCells são escalonadas em ordem de
        índice, cada uma vendo o buffer do início do slot menos os bits de dados novos concedidos nas CCs de índice
        menor (``alloc0`` = a alocação validada da PCell), e as suas alocações são verificadas (células servidoras
        configuradas) e validadas (contrato da v1.5). Levantar aqui deixa o slot aberto, como para a PCell:
        ``end_slot`` pode ser chamado de novo.
        """
        from vektorran.core.engine import validate_allocation

        sim = self.sim
        info0 = sim.info
        n_u = info0.n_ues
        serv = sim.ues.serving_cell

        def new_bits(a: Allocation) -> np.ndarray:
            """[U] new-data TBS bits granted by ``a``. PT-BR: [U] bits de TBS de dados novos concedidos por ``a``."""
            new = a.ue_rb_mask(serv).any(axis=1) & ~np.asarray(a.is_retx, dtype=bool)
            return np.where(new, np.asarray(a.tbs_bits, dtype=float), 0.0)

        # the overrides are consumed by this call even when it raises (re-set them before retrying)
        # PT: as alocações externas são consumidas por esta chamada mesmo quando ela levanta (redefina antes de repetir)
        overrides, self._override = self._override, {}
        granted = new_bits(alloc0)
        out: list[tuple[Allocation, dict[str, int]]] = []
        for cc in self.carriers:
            ctx = cc.ctx
            assert ctx is not None and ctx.ca is not None, "begin_slot() builds the SCell contexts"
            # shared buffer: what the lower-index CCs already took for new data is not offered again
            # PT: buffer compartilhado: o que as CCs de índice menor já levaram para dados novos não é oferecido de novo
            ctx.buffer_bits = np.maximum(self._buf0 - granted, 0.0)
            ctx.ca = dataclasses.replace(ctx.ca, granted_bits=granted.copy())
            if not dl_on:
                alloc = Allocation.empty(info0.n_cells, n_u, cc.info.n_rb)
            elif cc.index in overrides:
                alloc = overrides[cc.index]
            else:
                alloc = cc.scheduler.allocate(ctx)
            if alloc.rb_owner.shape == (info0.n_cells, cc.info.n_rb):
                bad = alloc.ue_rb_mask(serv).any(axis=1) & ~cc.configured
                if bad.any():
                    ids = np.flatnonzero(bad)[:5].tolist()
                    raise AllocationError(
                        f"carriers: CC {cc.index} gives RBs to UEs without that serving cell: UE {ids}"
                    )
            alloc, fixes = validate_allocation(
                alloc, cc.info, serv, cc.la, ctx.csi, ctx.retx if dl_on else None, sim.allocation_check
            )
            granted = granted + new_bits(alloc)
            out.append((alloc, fixes))
        return out

    def end(
        self,
        slot: int,
        ctx0: SlotContext,
        report0: SlotReport,
        allocs: list[tuple[Allocation, dict[str, int]]],
        dl_on: bool,
    ) -> SlotReport:
        """Steps 7–9 of every SCell (allocations of :meth:`schedule`, after the PCell TB pipeline) and the
        aggregated report (see module docstring).

        PT-BR: Passos 7–9 de toda SCell (alocações de :meth:`schedule`, depois do pipeline de TB da PCell) e o relatório
        agregado (ver a docstring do módulo).
        """
        sim = self.sim
        info0 = sim.info
        n_u = info0.n_ues
        serv = sim.ues.serving_cell
        mac, T = sim.config.mac, info0.slot_duration_s
        tb0 = sim._tb
        assert tb0 is not None, "carrier aggregation runs on the downlink"
        group = qos_group(ctx0.qos, n_u)
        reports: list[SlotReport] = [report0]
        for cc, (alloc, fixes) in zip(self.carriers, allocs, strict=True):
            assert cc.rxp is not None, "begin_slot() draws the SCell channels"
            mask = alloc.ue_rb_mask(serv)
            active = alloc.cell_active()
            sinr_rb = cc.rxp.sinr(serv, active, cc.noise_rb_mw)

            def layer_sinr(k: np.ndarray, s: Any = sinr_rb, mk: Any = mask) -> tuple[Any, Any]:
                """SISO per-layer SINR/mask of UEs ``k``. PT-BR: SINR/máscara por camada (SISO) dos UEs ``k``."""
                return s[k][..., None], mk[k][..., None]

            # one TB id space for every CC (the shared traffic keys its segments by TB id)
            # PT: um espaço de ids de TB para todas as CCs (o tráfego compartilhado indexa os segmentos pelo id do TB)
            cc.tb.next_tb = tb0.next_tb
            out = cc.tb.run(slot, alloc, mask, layer_sinr, sim.rng.get("ca_link", cc.index))
            tb0.next_tb = cc.tb.next_tb
            if dl_on:
                cc.avg_tput_bps = ewma_throughput(cc.avg_tput_bps, alloc.tbs_bits, out.served, mac, T)
                cc.prev_active = active
            rep = SlotReport(
                slot=slot,
                t_s=sim.t_s,
                ue=ue_report_fields(
                    serv,
                    out,
                    alloc,
                    np.asarray(sim.traffic.buffer_bits()),
                    cc.wideband_sinr_db,
                    cc.avg_tput_bps,
                    group,
                    ~sim.eligible_base,
                ),
                cell={
                    "rb_used": active.sum(axis=1).astype(np.int32),
                    "served_bits": np.bincount(serv, weights=out.served, minlength=info0.n_cells),
                },
                allocation=alloc,
                extra={"harq_events": out.events, "cc": cc.index},
            )
            if fixes:
                rep.extra["allocation_fixes"] = fixes
            cc.report = rep
            cc.ctx = None
            reports.append(rep)
        report0.extra["cc"] = 0
        tbs_all = np.sum([np.asarray(r.ue["tbs_bits"], dtype=float) for r in reports], axis=0)
        served_all = np.sum([np.asarray(r.ue["served_bits"], dtype=float) for r in reports], axis=0)
        if dl_on:
            self.avg_agg_bps = ewma_throughput(self.avg_agg_bps, tbs_all, served_all, mac, T)
        final_buffer = np.asarray(sim.traffic.buffer_bits())
        for r in reports:
            r.ue["buffer_bits"] = final_buffer
        return aggregate_reports(reports, self.avg_agg_bps, final_buffer)

    def observe(self, report: SlotReport) -> None:
        """Step 10 of the SCell components: each observes the report of its own CC.

        PT-BR: Passo 10 dos componentes das SCells: cada um observa o relatório da sua própria CC.
        """
        for cc in self.carriers:
            if cc.report is None:
                continue
            for c in cc.components.values():
                c.observe(cc.report)

    # ------------------------------------------------------------------ results / resultados
    def static_coords(self) -> dict[str, Any]:
        """Static coordinates of the results dataset: ``cc_fc_ghz``, ``cc_bandwidth_mhz``, ``cc_n_rb`` (cc) and
        ``ue_n_cc`` (ue).

        PT-BR: Coordenadas estáticas do conjunto de dados de resultados: ``cc_fc_ghz``, ``cc_bandwidth_mhz``,
        ``cc_n_rb`` (cc) e ``ue_n_cc`` (ue).
        """
        infos = self.infos()
        return {
            "cc_fc_ghz": ("cc", np.array([i.fc_ghz for i in infos])),
            "cc_bandwidth_mhz": ("cc", np.array([i.bandwidth_hz / 1e6 for i in infos])),
            "cc_n_rb": ("cc", np.array([i.n_rb for i in infos], dtype=np.int32)),
            "ue_n_cc": ("ue", self.n_ccs_ue.astype(np.int32)),
        }


def aggregate_reports(reports: list[SlotReport], avg_agg_bps: np.ndarray, buffer_bits: np.ndarray) -> SlotReport:
    """UE-level (MAC entity) report of a CA slot from the per-CC reports (index 0 = PCell).

    Additive fields are summed over the CCs (``ue``: ``served_bits``, ``n_rb``, ``tbs_bits``; ``cell``:
    ``rb_used``, ``served_bits``), ``scheduled`` is "on any CC", ``avg_tput_bps`` is the aggregated EWMA and
    ``buffer_bits`` the shared buffer at the end of the slot. The transport-block fields (:data:`TB_FIELDS`) are
    those of the lowest-index CC where the UE is scheduled (the PCell's when it is not scheduled). Per-CC arrays:
    ``ue`` ``cc_served_bits``, ``cc_n_rb``, ``cc_tbs_bits``, ``cc_sinr_eff_db`` [U,K]; ``cell`` ``cc_rb_used``,
    ``cc_served_bits`` [C,K]; the per-CC reports are ``extra["cc_reports"]``. ``extra["harq_events"]`` concatenates
    the HARQ events of all CCs (:func:`concat_harq_events`); ``allocation`` and the other ``extra`` entries
    (``ho_events``) are the PCell's. Per-TB statistics (BLER metric and rewards, RL episode stats) iterate
    ``extra["cc_reports"]``.

    PT-BR: Relatório no nível do UE (entidade MAC) de um slot com CA a partir dos relatórios por CC (índice 0 = PCell).

    Campos aditivos são somados sobre as CCs (``ue``: ``served_bits``, ``n_rb``, ``tbs_bits``; ``cell``:
    ``rb_used``, ``served_bits``), ``scheduled`` é "em alguma CC", ``avg_tput_bps`` é a EWMA agregada e
    ``buffer_bits`` o buffer compartilhado ao fim do slot. Os campos de transport block (:data:`TB_FIELDS`) são os
    da CC de menor índice em que o UE está escalonado (os da PCell quando ele não está escalonado). Arrays por CC:
    ``ue`` ``cc_served_bits``, ``cc_n_rb``, ``cc_tbs_bits``, ``cc_sinr_eff_db`` [U,K]; ``cell`` ``cc_rb_used``,
    ``cc_served_bits`` [C,K]; os relatórios por CC são ``extra["cc_reports"]``. ``extra["harq_events"]`` concatena os
    eventos HARQ de todas as CCs (:func:`concat_harq_events`); ``allocation`` e as demais entradas de ``extra``
    (``ho_events``) são as da PCell. Estatísticas por TB (métrica e recompensa de BLER, estatísticas de episódio
    do RL) iteram ``extra["cc_reports"]``.
    """
    r0 = reports[0]
    n_u = np.asarray(r0.ue["served_bits"]).shape[0]
    u = np.arange(n_u)

    def stack(group: str, name: str, dtype: Any = None) -> np.ndarray:
        """[K, U|C] field ``name`` of ``group`` stacked over the CCs. PT-BR: [K, U|C] campo empilhado sobre as CCs."""
        return np.stack([np.asarray(getattr(r, group)[name], dtype=dtype) for r in reports])

    sched = stack("ue", "scheduled", bool)
    first = np.argmax(sched, axis=0)  # lowest-index scheduled CC (0 if none) / PT: menor CC escalonada (0 se nenhuma)
    ue = dict(r0.ue)
    for f in TB_FIELDS:
        ue[f] = stack("ue", f)[first, u]
    served, n_rb, tbs = stack("ue", "served_bits", float), stack("ue", "n_rb"), stack("ue", "tbs_bits")
    ue.update(
        scheduled=sched.any(axis=0),
        served_bits=served.sum(axis=0),
        n_rb=n_rb.sum(axis=0).astype(np.int32),
        tbs_bits=tbs.sum(axis=0),
        buffer_bits=buffer_bits,
        avg_tput_bps=avg_agg_bps,
        cc_served_bits=served.T,
        cc_n_rb=n_rb.T.astype(np.int32),
        cc_tbs_bits=tbs.T,
        cc_sinr_eff_db=stack("ue", "sinr_eff_db", float).T,
    )
    rb_used, cell_served = stack("cell", "rb_used"), stack("cell", "served_bits", float)
    cell = dict(r0.cell)
    cell.update(
        rb_used=rb_used.sum(axis=0).astype(np.int32),
        served_bits=cell_served.sum(axis=0),
        cc_rb_used=rb_used.T.astype(np.int32),
        cc_served_bits=cell_served.T,
    )
    extra = dict(r0.extra)
    extra["harq_events"] = concat_harq_events([r.extra.get("harq_events") for r in reports])
    extra["cc_reports"] = reports
    extra.pop("cc", None)
    return SlotReport(slot=r0.slot, t_s=r0.t_s, ue=ue, cell=cell, allocation=r0.allocation, extra=extra)


def concat_harq_events(events: list[HarqEvents | None]) -> HarqEvents:
    """HARQ events of all CCs of a slot in one :class:`HarqEvents` (CC order; ``None`` entries are skipped);
    ``acked_tx_slot`` is kept only when every CC provides it.

    PT-BR: Eventos HARQ de todas as CCs de um slot num único :class:`HarqEvents` (ordem das CCs; entradas ``None``
    são ignoradas); ``acked_tx_slot`` é mantido apenas quando toda CC o fornece.
    """
    evs = [e for e in events if e is not None]
    if not evs:
        return HarqEvents.empty()
    if len(evs) == 1:
        return evs[0]
    out = {
        f.name: np.concatenate([np.asarray(getattr(e, f.name)) for e in evs])
        for f in dataclasses.fields(HarqEvents)
        if f.name != "acked_tx_slot"
    }
    tx = [e.acked_tx_slot for e in evs]
    acked_tx = None if any(t is None for t in tx) else np.concatenate([np.asarray(t) for t in tx])
    return HarqEvents(**out, acked_tx_slot=acked_tx)
