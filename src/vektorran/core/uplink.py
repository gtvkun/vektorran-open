"""Uplink (PUSCH) path of the engine (interfaces v1.4, ``docs/specs/uplink.md``).

:class:`UplinkPath` runs the UL part of a slot with its own components (power control, BSR,
SRS-based CSI, link adaptation, HARQ, scheduler, UE traffic) on the large scale of the
downlink engine (``uplink.md`` §4). Small-scale fading: TDD reuses the DL realization of the
slot (reciprocity, same carrier); FDD with ``link: both`` draws an independent realization on
the UL carrier from a second instance of the fading component (stream ``ul_fading``); with
``link: ul`` the engine's fading instance already is the UL channel. HARQ and DL/UL CSI timing
follow the duplex pattern (``set_duplex``, ``uplink.md`` §8.2):

``begin`` — UE traffic arrivals → BSR (gNB knowledge of the buffers) → open-loop PSD and power
headroom from the DL pathloss estimate → SRS measurement (UL slots) with the interference each
cell measured in the previous UL slot → ``csi.available`` → LA estimates → PHR-aware buffer
cap → :class:`SlotContext` (``link = "ul"``, ``phr_db``, ``bsr_bits``).

``end`` — P_CMAX cap per allocation (MCS back-off of new TBs whose PSD fell) → per-PRB SINR at
every gNB with the inter-cell interference of the UEs *actually scheduled* in the other cells
on that PRB → effective SINR → HARQ combining → BLER → decode → HARQ feedback → UE buffer
delivered/lost/requeued, OLLA, TPC, EWMA → UL :class:`SlotReport` (``extra["link"] = "ul"``).

PT-BR: Caminho de uplink (PUSCH) do motor (interfaces v1.4, ``docs/specs/uplink.md``).

:class:`UplinkPath` roda a parte UL de um slot com os seus próprios componentes (controle de potência, BSR, CSI
baseada em SRS, adaptação de enlace, HARQ, escalonador, tráfego do UE) sobre a grande escala do motor de downlink
(``uplink.md`` §4). Desvanecimento de pequena escala: o TDD reusa a realização de DL do slot (reciprocidade, mesma
portadora); o FDD com ``link: both`` sorteia uma realização independente na portadora de UL a partir de uma segunda
instância do componente de fading (stream ``ul_fading``); com ``link: ul`` a instância de fading do motor já é o
canal de UL. A temporização do HARQ e da CSI de DL/UL segue o padrão de duplexação (``set_duplex``, ``uplink.md``
§8.2):

``begin`` — chegadas de tráfego no UE → BSR (conhecimento dos buffers no gNB) → PSD de malha aberta e headroom de
potência a partir da estimativa de perda de percurso do DL → medição de SRS (slots UL) com a interferência que
cada célula mediu no slot UL anterior → ``csi.available`` → estimativas da LA → limite do buffer por PHR →
:class:`SlotContext` (``link = "ul"``, ``phr_db``, ``bsr_bits``).

``end`` — limite P_CMAX por alocação (back-off de MCS dos TBs novos cuja PSD caiu) → SINR por PRB em todo gNB com
a interferência intercelular dos UEs *de fato escalonados* nas outras células naquele PRB → SINR efetiva →
combinação HARQ → BLER → decodificação → feedback HARQ → buffer do UE entregue/perdido/reenfileirado, OLLA, TPC,
EWMA → :class:`SlotReport` de UL (``extra["link"] = "ul"``).
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
from typing import TYPE_CHECKING, Any

import numpy as np

from vektorran.core import registry
from vektorran.core.interfaces import (
    Allocation,
    FadingOutput,
    RetxList,
    SinrMeasurement,
    SlotContext,
    SlotReport,
)
from vektorran.uplink.duplex import attach_duplex, is_fdd

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.engine import Simulator
    from vektorran.core.state import LinkState

#: Range of the reported power headroom [dB] (TS 38.133 §10.1.17, NR PH report mapping).
# PT: Faixa do headroom de potência reportado [dB] (TS 38.133 §10.1.17, mapeamento do report de PH do NR).
PHR_RANGE_DB: tuple[float, float] = (-32.0, 38.0)


def _accepts(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def quantize_phr(ph_db: np.ndarray) -> np.ndarray:
    """PH as reported to the gNB: 1 dB steps (floor) clipped to :data:`PHR_RANGE_DB`.

    PT-BR: PH como reportado ao gNB: passos de 1 dB (piso) cortados em :data:`PHR_RANGE_DB`.
    """
    return np.clip(np.floor(np.asarray(ph_db, dtype=float)), *PHR_RANGE_DB)


class UlGain:
    """Linear UL power gain ``G[c,u,b] = 10^((coupling_db[c,u] + G_UE)/10) · g_fading[c,u,b']``
    of every (gNB, UE, UL PRB) for the fading realization ``fo`` with ``n_rb_dl`` columns (the DL
    one in TDD, the UL carrier's own in FDD), the UL PRB ``b`` read from column
    ``b' = floor(b·n_rb_dl/n_rb_ul)``. A sparse ``fo`` is looked up through a dense ``[C,U]``
    map → detailed-link row (−1 = ``background``), built once per link selection.

    PT-BR: Ganho linear de potência de UL ``G[c,u,b] = 10^((coupling_db[c,u] + G_UE)/10) · g_fading[c,u,b']`` de todo
    (gNB, UE, PRB de UL) para a realização de desvanecimento ``fo`` com ``n_rb_dl`` colunas (a do DL no TDD, a da
    própria portadora de UL no FDD), com o PRB de UL ``b`` lido da coluna ``b' = floor(b·n_rb_dl/n_rb_ul)``. Um
    ``fo`` esparso é consultado por um mapa denso ``[C,U]`` → linha do enlace detalhado (−1 = ``background``),
    montado uma vez por seleção de enlaces.
    """

    def __init__(self, links: LinkState, fo: FadingOutput, n_rb_dl: int, n_rb_ul: int, ue_gain_db: float, cache: dict):
        key = (links.version, ue_gain_db)
        if cache.get("cpl_key") != key:
            cache["cpl_key"] = key
            cache["cpl"] = 10.0 ** ((links.coupling_db + ue_gain_db) / 10.0)
        self.cpl: np.ndarray = cache["cpl"]
        self.n_u = self.cpl.shape[1]
        self.rb_map = (np.arange(n_rb_ul) * n_rb_dl) // n_rb_ul
        self.rb_identity = n_rb_dl == n_rb_ul
        self.mode = "flat"
        self.g: Any = 1.0
        if fo.is_sparse and fo.gain is not None:
            self.mode = "sparse"
            cells = np.asarray(fo.cells, dtype=np.int64)
            ck = (id(fo.cells), cells.size, links.version, self.cpl.shape)
            if cache.get("sp_key") != ck:
                ues = np.asarray(fo.ues, dtype=np.int64)
                row = np.full(self.cpl.shape, -1, dtype=np.int64)
                # first detailed row of a (cell, UE) pair wins (as a stable sort + searchsorted would)
                # PT: a primeira linha detalhada de um par (célula, UE) vence (como um sort estável + searchsorted)
                row[cells[::-1], ues[::-1]] = np.arange(cells.size - 1, -1, -1)
                cache["sp_key"] = ck
                cache["row"] = row
            self.row = cache["row"]
            g = np.asarray(fo.gain, dtype=float)
            self.g = g.reshape(g.shape[0], -1)
            self.bg = float(fo.background)
            return
        g = fo.gain if fo.gain is not None else np.mean(np.abs(np.asarray(fo.H)) ** 2, axis=(2, 3))
        g = np.asarray(g, dtype=float)
        if g.ndim < 3 or g.shape[-1] == 1:
            self.g = g.reshape(g.shape[:2]) if g.ndim == 3 else g  # scalar-like or [C,U]
        else:
            self.mode = "full"
            self.g = g

    def gain(self, c: np.ndarray, u: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``G`` at broadcast index arrays ``(c, u, b)`` (``b`` = UL PRB).

        PT-BR: ``G`` nos arrays de índices difundidos ``(c, u, b)`` (``b`` = PRB de UL).
        """
        c, u, b = np.broadcast_arrays(np.asarray(c), np.asarray(u), np.asarray(b))
        base = self.cpl[c, u]
        if self.mode == "flat":
            g = np.asarray(self.g)
            return base * (float(g.flat[0]) if g.size == 1 else np.broadcast_to(g, self.cpl.shape)[c, u])
        bd = self.rb_map[b]
        if self.mode == "full":
            g = self.g
            gb = np.broadcast_to(g, (self.cpl.shape[0], self.n_u, g.shape[-1]))
            return base * gb[c, u, bd]
        row = self.row[c, u]
        found = row >= 0
        f = np.full(row.shape, self.bg)
        if found.any():
            col = bd[found] if self.g.shape[1] > 1 else 0
            f[found] = self.g[row[found], col]
        return base * f

    def serving(self, serv: np.ndarray, n_rb: int) -> np.ndarray:
        """[U,B] gain of every UE towards its serving gNB.

        PT-BR: [U,B] ganho de todo UE em direção ao seu gNB servidor.
        """
        u = np.arange(serv.shape[0])
        return self.gain(serv[:, None], u[:, None], np.arange(n_rb)[None, :])


class UplinkPath:
    """UL part of :class:`~vektorran.core.engine.Simulator` (see module docstring). ``mode`` is
    ``"ul"`` (the simulated link is the UL: the DL component instances are reused) or ``"both"``.

    PT-BR: Parte UL do :class:`~vektorran.core.engine.Simulator` (ver a docstring do módulo). ``mode`` é ``"ul"`` (o
    enlace simulado é o UL: as instâncias dos componentes de DL são reusadas) ou ``"both"``.
    """

    #: (UL path, DL path, kind) of the components that default to the downlink choice.
    # PT: (caminho UL, caminho DL, kind) dos componentes cujo default é a escolha do downlink.
    SHARED: tuple[tuple[str, str, str], ...] = (
        ("uplink.link_adaptation", "phy.link_adaptation", "link_adaptation"),
        ("uplink.link_abstraction", "phy.link_abstraction", "link_abstraction"),
        ("uplink.harq", "phy.harq", "harq"),
        ("uplink.scheduler", "mac.scheduler", "scheduler"),
        ("uplink.traffic", "traffic", "traffic"),
    )

    def __init__(self, sim: Simulator, mode: str):
        from vektorran.core.config import max_n_rb

        cfg = sim.config
        ucfg = cfg.uplink
        assert ucfg is not None
        if sim.info.mimo:
            raise ValueError("the uplink path supports the SISO engine only (set phy.mimo.mode: siso)")
        self.sim = sim
        self.mode = mode
        self.cfg = ucfg
        comps = sim.components
        self.duplex = comps.get("uplink.duplex")
        self.pc = comps["uplink.power_control"]
        self.bsr = comps["uplink.bsr"]
        self.csi = comps["uplink.csi"]
        made: dict[str, Any] = {}
        for up, dl, kind in self.SHARED:
            c = comps.get(up)
            if c is None:
                if mode == "ul":
                    c = comps[dl]
                else:
                    spec = cfg.get_path(dl)
                    c = registry.create(kind, spec.name, spec.params)
                    c.bind(sim.layout)
                    comps[up] = c
            made[up] = c
        self.la = made["uplink.link_adaptation"]
        self.link = made["uplink.link_abstraction"]
        self.harq = made["uplink.harq"]
        self.scheduler = made["uplink.scheduler"]
        self.traffic = made["uplink.traffic"]

        info = sim.info
        n_rb, bw = info.n_rb, info.bandwidth_hz
        self.fdd = fdd = is_fdd(self.duplex)
        if mode == "both" and fdd and ucfg.bandwidth_mhz is not None:
            n_rb = max_n_rb(ucfg.bandwidth_mhz, info.scs_hz / 1e3, info.fc_ghz)
            bw = ucfg.bandwidth_mhz * 1e6
        self.info = dataclasses.replace(
            info,
            n_rb=int(n_rb),
            bandwidth_hz=float(bw),
            noise_figure_db=ucfg.gnb_noise_figure_db,
            n_tx=1,
            n_rx=1,
            max_layers=1,
            ports=None,
            mimo=False,
        )
        for c in {
            id(x): x for x in (self.duplex, self.pc, self.bsr, self.csi, *made.values()) if x is not None
        }.values():
            c.reset(self.info)
        # FDD with link: both: independent small-scale fading on the UL carrier (TR 38.901 §7.6:
        # only the large scale is common to the paired carriers); TDD: reciprocal DL realization
        # PT: FDD com link: both: desvanecimento de pequena escala independente na portadora de UL (TR 38.901 §7.6: só a
        # grande escala é comum às portadoras pareadas); TDD: realização recíproca do DL
        self.fading: Any = None
        if mode == "both" and fdd and not info.mimo:
            spec = cfg.get_path("channel.fading")
            self.fading = registry.create("fading", spec.name, spec.params)
            self.fading.bind(sim.layout)
            self.fading.reset(self.info)
        # TDD-aware HARQ / CSI timing (uplink.md §8.2): UL instances with the PUSCH semantics; with
        # link: both the DL instances (separate) with the PDSCH ones
        # PT: temporização de HARQ / CSI ciente do TDD (uplink.md §8.2): instâncias de UL com a semântica do PUSCH;
        # com link: both, as instâncias de DL (separadas) com a do PDSCH
        attach_duplex((self.harq, self.csi), self.duplex, link="ul")
        if mode == "both":
            attach_duplex((comps.get("phy.harq"), comps.get("phy.csi")), self.duplex, link="dl")
        n_u, n_c, n_b = self.info.n_ues, self.info.n_cells, self.info.n_rb
        self.noise_rb_mw = float(10.0 ** (self.info.noise_power_rb_dbm / 10.0))
        self.i_meas_mw = np.zeros((n_c, n_b))
        self.i_mean_mw = np.zeros(n_c)
        self.avg_tput_bps = np.full(n_u, cfg.mac.avg_init_bits_per_slot / self.info.slot_duration_s)
        self._next_tb = 0
        self._cache: dict[str, Any] = {}
        self.ctx: SlotContext | None = None
        self.active = True
        self._csi_rng = _accepts(self.csi.measure, "rng")  # type: ignore[attr-defined]
        self._harq_modcod = _accepts(self.harq.register_tx, "modcod")  # type: ignore[attr-defined]
        self._traffic_tx_slot = _accepts(self.traffic.delivered, "tx_slot")  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ helpers / auxiliares
    def ul_active(self, slot: int) -> bool:
        return True if self.duplex is None else bool(self.duplex.ul_active(slot))  # type: ignore[attr-defined]

    def on_serving_change(self, ue: np.ndarray) -> None:
        """Handover side effects on the UL (``link: both`` only flushes the separate UL HARQ;
        with ``link: ul`` the engine's own hooks act on the shared instances). TPC accumulation
        restarts in the new cell.

        PT-BR: Efeitos colaterais do handover no UL (``link: both`` só esvazia o HARQ de UL separado; com
        ``link: ul`` os próprios hooks do motor agem sobre as instâncias compartilhadas). A acumulação de TPC
        recomeça na nova célula.
        """
        reset_cl = getattr(self.pc, "reset_closed_loop", None)
        if reset_cl is not None:
            reset_cl(ue)
        if self.mode != "both":
            return
        flush = getattr(self.harq, "flush", None)
        if flush is not None and self.sim.config.rrm.harq_on_ho != "keep":
            fu, ftb, fbits = flush(ue)
            if np.size(fu):
                if self.sim.config.rrm.harq_on_ho == "drop":
                    self.traffic.requeue(fu, ftb, fbits, self.sim.slot)  # type: ignore[attr-defined]
                else:
                    self.traffic.lost(fu, ftb, fbits, self.sim.slot, "handover")  # type: ignore[attr-defined]
        inv = getattr(self.csi, "invalidate", None)
        if inv is not None:
            inv(ue)
        la_reset = getattr(self.la, "reset_offset", None)
        if la_reset is not None:
            la_reset(ue)

    def pathloss_db(self) -> np.ndarray:
        """[U] DL pathloss estimate of every UE towards its serving cell (referenceSignalPower −
        filtered RSRP, TS 38.213 §7.1.1), i.e. ``−(coupling + G_UE)``.

        PT-BR: [U] estimativa de perda de percurso de DL de todo UE para a sua célula servidora (referenceSignalPower
        − RSRP filtrada, TS 38.213 §7.1.1), i.e. ``−(coupling + G_UE)``.
        """
        sim = self.sim
        u = np.arange(self.info.n_ues)
        return -(sim.links.coupling_db[sim.ues.serving_cell, u] + self.cfg.ue_antenna_gain_db)

    # ------------------------------------------------------------------ begin
    def begin(self, slot: int, t_s: float, fo: FadingOutput) -> SlotContext:
        sim, info, ucfg = self.sim, self.info, self.cfg
        n_u, n_b = info.n_ues, info.n_rb
        T = info.slot_duration_s
        serv = sim.ues.serving_cell
        self.active = active = self.ul_active(slot)
        if self.fading is not None:
            fo = self.fading.channel(sim.links, t_s, sim.rng["ul_fading"])
            self.gain = UlGain(sim.links, fo, n_b, n_b, ucfg.ue_antenna_gain_db, self._cache)
        else:
            self.gain = UlGain(sim.links, fo, sim.info.n_rb, n_b, ucfg.ue_antenna_gain_db, self._cache)

        # UE buffers and what the gNB knows of them
        # PT: buffers dos UEs e o que o gNB sabe deles
        self.traffic.arrive(slot, t_s, T, sim.rng["ul_traffic"])  # type: ignore[attr-defined]
        ue_buf = np.asarray(self.traffic.buffer_bits(), dtype=float)  # type: ignore[attr-defined]
        self.bsr.update(slot, ue_buf)  # type: ignore[attr-defined]
        known = np.array(self.bsr.known_bits(slot), dtype=float)  # type: ignore[attr-defined]

        # power control: open-loop PSD and the per-PRB headroom (PH of a 1-PRB PUSCH)
        # PT: controle de potência: PSD de malha aberta e o headroom por PRB (PH de um PUSCH de 1 PRB)
        pl = self.pathloss_db()
        ones = np.ones(n_u)
        psd = np.asarray(self.pc.psd_dbm(pl), dtype=float)  # type: ignore[attr-defined]
        ph1 = np.asarray(self.pc.headroom_db(pl, ones), dtype=float)  # type: ignore[attr-defined]
        self.pl_db, self.psd_req_dbm, self.ph1_db = pl, psd, ph1
        self.psd_ref_dbm = psd + np.minimum(ph1, 0.0)  # a 1-PRB transmission is capped at P_CMAX too
        # PT: uma transmissão de 1 PRB também é limitada a P_CMAX

        # SRS measurement (UL slots): interference = what each gNB measured in the last UL slot
        # PT: medição de SRS (slots UL): interferência = o que cada gNB mediu no último slot UL
        if active:
            g = self.gain.serving(serv, n_b)
            s = (10.0 ** (self.psd_ref_dbm / 10.0))[:, None] * g
            sinr = s / (self.i_meas_mw[serv] + self.noise_rb_mw)
            m = SinrMeasurement(slot=slot, sinr_rb_lin=sinr, interference="previous_slot")
            if self._csi_rng:
                self.csi.measure(slot, m, rng=sim.rng["ul_csi"])  # type: ignore[attr-defined]
            else:
                self.csi.measure(slot, m)  # type: ignore[attr-defined]
        csi = self.csi.available(slot)  # type: ignore[attr-defined]
        est = self.la.rb_estimates(csi, np.ones(n_u, dtype=np.int64))  # type: ignore[attr-defined]
        bits = np.broadcast_to(np.asarray(est.bits, dtype=float), (n_u, n_b))

        # PHR-aware cap: a power-limited UE can fill only m_max PRBs at its full PSD
        # PT: limite por PHR: um UE limitado em potência só preenche m_max PRBs com a PSD cheia
        need = known
        if ucfg.phr_aware:
            m_max = np.clip(np.floor(10.0 ** (ph1 / 10.0)), 1, n_b).astype(np.int64)
            lim = m_max < n_b
            if lim.any():
                top = -np.sort(-bits[lim], axis=1)
                cap = np.cumsum(top, axis=1)[np.arange(top.shape[0]), m_max[lim] - 1]
                need = known.copy()
                need[lim] = np.where(cap > 0, np.minimum(known[lim], cap), known[lim])
        self.known_bits = known

        # geometry SINR of the UL: reference PSD, large scale only, mean measured interference
        # PT: SINR de geometria do UL: PSD de referência, só grande escala, interferência média medida
        u = np.arange(n_u)
        rx_ls = self.psd_ref_dbm + sim.links.coupling_db[serv, u] + ucfg.ue_antenna_gain_db
        self.wb_sinr_db = rx_ls - 10.0 * np.log10(self.i_mean_mw[serv] + self.noise_rb_mw)

        elig = np.asarray(sim.eligible_base, dtype=bool) & active
        retx = self._retx_for(slot, elig) if active else RetxList.empty(n_b)
        ctx = SlotContext(
            slot=slot,
            t_s=t_s,
            info=info,
            serving_cell=serv,
            eligible_base=elig,
            csi=csi,
            sinr_est_db=est.sinr_db,
            mcs_rb=est.mcs,
            bits_per_rb=est.bits,
            rate_rb_bps=est.bits / T,
            avg_tput_bps=self.avg_tput_bps,
            wideband_sinr_db=self.wb_sinr_db,
            buffer_bits=need,
            hol_delay_s=np.asarray(self.traffic.hol_delay_s(t_s)),  # type: ignore[attr-defined]
            deadline_remaining_s=np.asarray(self.traffic.deadline_remaining_s(t_s)),  # type: ignore[attr-defined]
            qos=self.traffic.qos(),  # type: ignore[attr-defined]
            harq_free=np.asarray(self.harq.free_process(slot), dtype=bool),  # type: ignore[attr-defined]
            retx=retx,
            rng=sim.rng["ul_scheduler"],
            link_adaptation=self.la,  # type: ignore[arg-type]
            link_abstraction=self.link,  # type: ignore[arg-type]
            link="ul",
            phr_db=quantize_phr(ph1),
            bsr_bits=known,
        )
        self.ctx = ctx
        return ctx

    def _retx_for(self, slot: int, elig: np.ndarray) -> Any:
        r = self.harq.pending_retx(slot)  # type: ignore[attr-defined]
        if r.size == 0 or elig.all():
            return r
        keep = elig[np.asarray(r.ue, dtype=np.int64)]
        if keep.all():
            return r
        return type(r)(*(getattr(r, f.name)[keep] for f in dataclasses.fields(r)))

    def allocate(self) -> Allocation:
        """UL scheduler decision on the current UL context (empty in non-UL slots).

        PT-BR: Decisão do escalonador de UL sobre o contexto UL atual (vazia em slots que não são de UL).
        """
        assert self.ctx is not None
        if not self.active:
            return Allocation.empty(self.info.n_cells, self.info.n_ues, self.info.n_rb)
        return self.scheduler.allocate(self.ctx)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ end
    def _power(self, n_rb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_tx = np.asarray(self.pc.tx_power_dbm(self.pl_db, n_rb), dtype=float)  # type: ignore[attr-defined]
        psd = p_tx - 10.0 * np.log10(np.maximum(n_rb, 1))
        return p_tx, psd

    def _backoff(self, alloc: Allocation, mask: np.ndarray, psd: np.ndarray) -> tuple[Allocation, bool]:
        """MCS back-off of new TBs transmitted below the PSD their CSI estimate assumed. Returns
        the allocation actually transmitted (a copy when changed: the caller's object is never
        mutated) and True if RBs were released (TBS 0 after the back-off).

        PT-BR: Back-off de MCS dos TBs novos transmitidos abaixo da PSD suposta pela sua estimativa de CSI. Devolve a
        alocação de fato transmitida (uma cópia quando alterada: o objeto do chamador nunca é mutado) e True se RBs
        foram liberados (TBS 0 após o back-off).
        """
        ctx = self.ctx
        assert ctx is not None
        csi = ctx.csi
        if csi.sinr_rb_lin is None:
            return alloc, False
        new = mask.any(axis=1) & ~np.asarray(alloc.is_retx, dtype=bool)
        drop_db = np.where(new, self.psd_ref_dbm - psd, 0.0)
        sel = new & (drop_db > 1e-6)
        if not sel.any():
            return alloc, False
        alloc = copy.copy(alloc)
        alloc.rb_owner = np.array(alloc.rb_owner, copy=True)
        alloc.layers = np.array(alloc.layers, copy=True)
        scale = np.where(sel, 10.0 ** (-drop_db / 10.0), 1.0)
        csi2 = dataclasses.replace(csi, sinr_rb_lin=np.asarray(csi.sinr_rb_lin, dtype=float) * scale[:, None])
        dec = self.la.decide(csi2, mask & sel[:, None], sel.astype(np.int8))  # type: ignore[attr-defined]
        alloc.mcs = np.where(sel, dec.mcs, alloc.mcs).astype(np.int16)
        alloc.tbs_bits = np.where(sel, dec.tbs_bits, alloc.tbs_bits).astype(np.int64)
        alloc.modcod = np.where(sel, dec.modcod, alloc.modcod).astype(np.int32)
        zero = sel & (np.asarray(dec.tbs_bits) <= 0)
        if zero.any():
            alloc.rb_owner[np.isin(alloc.rb_owner, np.flatnonzero(zero))] = -1
            alloc.mcs[zero], alloc.tbs_bits[zero], alloc.modcod[zero], alloc.layers[zero] = -1, 0, -1, 0
            return alloc, True
        return alloc, False

    def end(self, alloc: Allocation | None) -> SlotReport:
        from vektorran.core.engine import _check_allocation

        sim, info, ucfg = self.sim, self.info, self.cfg
        ctx = self.ctx
        assert ctx is not None, "UplinkPath.end() without begin()"
        slot, t_s = ctx.slot, ctx.t_s
        n_u, n_c, n_b = info.n_ues, info.n_cells, info.n_rb
        T = info.slot_duration_s
        serv = sim.ues.serving_cell
        if alloc is None:
            alloc = self.allocate()
        if not self.active:
            alloc = Allocation.empty(n_c, n_u, n_b)
        _check_allocation(alloc, info, serv)
        if alloc.rb_users is not None:
            raise ValueError("uplink: MU-MIMO allocations (rb_users) are not supported")

        # power per allocation (P_CMAX cap) and MCS back-off
        # PT: potência por alocação (limite P_CMAX) e back-off de MCS
        mask = alloc.ue_rb_mask(serv)
        n_rb = mask.sum(axis=1).astype(np.int32)
        p_tx, psd = self._power(n_rb)
        if ucfg.mcs_backoff:
            alloc, released = self._backoff(alloc, mask, psd)
            if released:
                mask = alloc.ue_rb_mask(serv)
                n_rb = mask.sum(axis=1).astype(np.int32)
                p_tx, psd = self._power(n_rb)
        scheduled = n_rb > 0
        k = np.flatnonzero(scheduled)

        # per-PRB SINR at every gNB with the actual UL interference
        # PT: SINR por PRB em todo gNB com a interferência de UL real
        owner = alloc.rb_owner
        c_k, b_k = np.nonzero(owner >= 0)
        u_k = owner[c_k, b_k].astype(np.int64)
        sinr_rb = np.zeros((n_u, n_b))
        if u_k.size:
            p_k = 10.0 ** (psd[u_k] / 10.0)
            r = self.gain.gain(np.arange(n_c)[:, None], u_k[None, :], b_k[None, :]) * p_k[None, :]  # [C,K]
            flat = (np.arange(n_c)[:, None] * n_b + b_k[None, :]).ravel()
            tot = np.bincount(flat, weights=r.ravel(), minlength=n_c * n_b).reshape(n_c, n_b)
            s_k = r[c_k, np.arange(u_k.size)]
            own = np.zeros((n_c, n_b))
            own[c_k, b_k] = s_k
            i_meas = np.maximum(tot - own, 0.0)
            sinr_rb[u_k, b_k] = s_k / (i_meas[c_k, b_k] + self.noise_rb_mw)
        else:
            i_meas = np.zeros((n_c, n_b))
        self.sinr_rb_lin = sinr_rb  # last slot's per-PRB PUSCH SINR [U,B] (inspection/tests)
        # PT: SINR do PUSCH por PRB do último slot [U,B] (inspeção/testes)
        if self.active:
            self.i_meas_mw = i_meas
            a = 1.0 / sim.config.mac.tc_slots
            self.i_mean_mw = (1.0 - a) * self.i_mean_mw + a * i_meas.mean(axis=1)

        # effective SINR -> HARQ combining -> BLER -> decode (as the DL, UL components)
        # PT: SINR efetiva -> combinação HARQ -> BLER -> decodificação (como no DL, componentes de UL)
        modcod = np.asarray(alloc.modcod)
        eff_db = np.full(n_u, np.nan)
        bler = np.zeros(n_u)
        tb_id = np.asarray(alloc.tb_id).copy()
        payload = np.zeros(n_u)
        new = scheduled & ~np.asarray(alloc.is_retx, dtype=bool)
        if new.any():
            self.bsr.granted(np.flatnonzero(new), alloc.tbs_bits[new])  # type: ignore[attr-defined]
        if k.size:
            n_new = int(new.sum())
            tb_id[new] = np.arange(self._next_tb, self._next_tb + n_new)
            self._next_tb += n_new
            pulled = np.asarray(
                self.traffic.pull(np.where(new, alloc.tbs_bits, 0).astype(float), slot, tb_id),  # type: ignore[attr-defined]
                dtype=float,
            )
            payload = np.where(new, pulled, 0.0)
            harq_kw = {"modcod": modcod[k]} if self._harq_modcod else {}
            procs = np.asarray(
                self.harq.register_tx(  # type: ignore[attr-defined]
                    slot, k, np.asarray(alloc.harq_proc)[k], tb_id[k], alloc.tbs_bits[k], payload[k],
                    alloc.mcs[k], mask[k], alloc.layers[k], new[k], **harq_kw,
                )
            )  # fmt: skip
            e = np.asarray(self.link.effective_sinr(sinr_rb[k][..., None], mask[k][..., None], modcod[k]))  # type: ignore[attr-defined]
            self.pc.tpc(k, e)  # type: ignore[attr-defined]
            e = np.asarray(self.harq.combine(k, procs, e), dtype=float)  # type: ignore[attr-defined]
            eff_db[k] = e
            bler[k] = self.link.bler(  # type: ignore[attr-defined]
                e, modcod[k], n_rb[k] * info.n_re_per_rb, tbs_bits=alloc.tbs_bits[k], layers=alloc.layers[k]
            )
        else:
            procs = np.zeros(0, dtype=np.int32)
        ack = np.asarray(self.link.decode(bler, sim.rng["ul_link"]), dtype=bool) & scheduled  # type: ignore[attr-defined]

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
        if self.active:
            r_in = alloc.tbs_bits if sim.config.mac.average_on == "scheduled" else served
            a = 1.0 / sim.config.mac.tc_slots
            self.avg_tput_bps = (1.0 - a) * self.avg_tput_bps + a * (np.asarray(r_in, dtype=float) / T)

        phr = np.asarray(self.pc.headroom_db(self.pl_db, n_rb), dtype=float)  # type: ignore[attr-defined]
        g = getattr(ctx.qos, "group", None)
        i_cell = i_meas.mean(axis=1)
        report = SlotReport(
            slot=slot,
            t_s=t_s,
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
                "wideband_sinr_db": self.wb_sinr_db,
                "avg_tput_bps": self.avg_tput_bps,
                "group": np.zeros(n_u, dtype=np.int32) if g is None else np.asarray(g, dtype=np.int32),
                "interrupted": ~np.asarray(sim.eligible_base, dtype=bool),
                "tx_power_dbm": p_tx,
                "psd_dbm": np.where(scheduled, psd, np.nan),
                "phr_db": phr,
                "pathloss_db": self.pl_db,
                "bsr_bits": self.known_bits,
            },
            cell={
                "rb_used": (owner >= 0).sum(axis=1).astype(np.int32),
                "served_bits": np.bincount(serv, weights=served, minlength=n_c),
                "iot_db": 10.0 * np.log10((i_cell + self.noise_rb_mw) / self.noise_rb_mw),
            },
            allocation=alloc,
            extra={"link": "ul", "ul_active": self.active, "harq_events": ev, "ho_events": sim._ho_events},
        )
        self.ctx = None
        return report

    def components(self) -> list[Any]:
        """Distinct UL component instances (for observers).

        PT-BR: Instâncias distintas dos componentes de UL (para observadores).
        """
        xs = (self.duplex, self.pc, self.bsr, self.csi, self.la, self.link, self.harq, self.scheduler, self.traffic)
        return list({id(x): x for x in xs if x is not None}.values())
