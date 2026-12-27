"""Engine helper of the beam management (``docs/specs/beam_management.md`` §7): :class:`BeamPath`.

The simulator builds one :class:`BeamPath` only when the scenario has a ``beam_management:`` section; without it no
code of this package runs and every scenario is bit-exact. The path hooks into five points:

1. **large scale** (``Simulator.update_large_scale``): :meth:`BeamPath.large_scale` computes the gain of every BS
   beam (and UE beam) towards every refreshed link and returns the gain of the *best* beam pair as the antenna gain
   of the link, so ``links.coupling_db`` / ``links.rx_rb_mw`` hold the ideally beamformed coupling: association,
   handover and SS-RSRP see the best beam (cell quality from the best SSB, TS 38.215 §5.1.1);
2. **start of the slot** (``Simulator.begin_slot``, after the traffic arrivals, before the CSI):
   :meth:`BeamPath.begin_slot` runs the beam procedures (blockage, SSB measurement P1, refinement P2/P3, L1-RSRP
   reports, beam failure detection and recovery), asks the ``beam_scheduler`` for the beams of every cell and
   returns a :class:`BeamRxPower` that applies the gains of the actual beams to the signal and the interference;
3. **eligibility** (``SlotContext.eligible_base``): :meth:`BeamPath.eligible` keeps only the UEs whose serving beam
   is pointed in the slot and that are not recovering from a beam failure;
4. **allocation** (``Simulator.end_slot``, before the SINR): :meth:`BeamPath.on_allocation` maps every RB to the
   beam of its owner;
5. **report** (``Simulator.end_slot``): :meth:`BeamPath.end_slot` adds the beam KPIs to the report.

Every per-slot gain is the ratio of the actual beam gain to the best one (``≤ 1``): with analog beams the
received power of link (c, u) on RB b is ``P_cu,b · G_bs(c, b_c(b), u)/G*_bs(c, u) · G_ue(c, u, w_u)/G*_ue(c, u) ·
B_cu``, with ``b_c(b)`` the beam cell ``c`` points on RB ``b``, ``w_u`` the UE receive beam and ``B_cu`` the
blockage factor.

PT-BR: Auxiliar do motor para o gerenciamento de feixes (``docs/specs/beam_management.md`` §7): :class:`BeamPath`.

O simulador constrói um :class:`BeamPath` apenas quando o cenário tem uma seção ``beam_management:``; sem ela nenhum
código deste pacote é executado e todo cenário é idêntico bit a bit. O caminho se liga a cinco pontos:

1. **larga escala** (``Simulator.update_large_scale``): :meth:`BeamPath.large_scale` calcula o ganho de todo feixe
   da BS (e do UE) na direção de todo enlace atualizado e retorna o ganho do *melhor* par de feixes como ganho de
   antena do enlace, então ``links.coupling_db`` / ``links.rx_rb_mw`` guardam o acoplamento com conformação de feixe
   ideal: associação, handover e SS-RSRP veem o melhor feixe (qualidade da célula pelo melhor SSB, TS 38.215 §5.1.1);
2. **início do slot** (``Simulator.begin_slot``, após as chegadas de tráfego, antes da CSI):
   :meth:`BeamPath.begin_slot` executa os procedimentos de feixe (bloqueio, medição de SSB P1, refinamento P2/P3,
   relatórios de L1-RSRP, detecção e recuperação de falha de feixe), pede ao ``beam_scheduler`` os feixes de toda célula
   e retorna um :class:`BeamRxPower` que aplica os ganhos dos feixes reais ao sinal e à interferência;
3. **elegibilidade** (``SlotContext.eligible_base``): :meth:`BeamPath.eligible` mantém apenas os UEs cujo feixe
   servidor é apontado no slot e que não estão se recuperando de uma falha de feixe;
4. **alocação** (``Simulator.end_slot``, antes da SINR): :meth:`BeamPath.on_allocation` associa todo RB ao feixe do
   seu dono;
5. **relatório** (``Simulator.end_slot``): :meth:`BeamPath.end_slot` acrescenta os KPIs de feixe ao relatório.

Todo ganho por slot é a razão entre o ganho do feixe real e o do melhor (``≤ 1``): com feixes analógicos a potência
recebida do enlace (c, u) no RB b é ``P_cu,b · G_bs(c, b_c(b), u)/G*_bs(c, u) · G_ue(c, u, w_u)/G*_ue(c, u) · B_cu``,
com ``b_c(b)`` o feixe que a célula ``c`` aponta no RB ``b``, ``w_u`` o feixe de recepção do UE e ``B_cu`` o fator de
bloqueio.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from vektorran.antenna.tr38901 import Tr38901Panel
from vektorran.beam.codebook import (
    MarkovBlockage,
    beam_grid,
    beam_weights,
    bs_beam_gains_db,
    quantize_l1_rsrp,
    ue_beam_gains_db,
)
from vektorran.beam.scheduler import BeamView
from vektorran.core import registry
from vektorran.core.engine import RxPower
from vektorran.core.interfaces import Allocation, FadingOutput, SlotReport

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.config import BeamManagementConfig

Array = np.ndarray

#: Minimum period of the beam failure instance indication (TS 38.213 V17 §6: max(shortest BFD-RS period, 2 ms)).
# PT: Período mínimo da indicação de instância de falha de feixe (TS 38.213 V17 §6: max(menor período do BFD-RS,
# PT: 2 ms)).
BFD_MIN_PERIOD_S = 2e-3
#: Upper edge of FR1 and lower edge of FR2 (TS 38.104 V17 §5.1, GHz).
# PT: Borda superior da FR1 e borda inferior da FR2 (TS 38.104 V17 §5.1, GHz).
FR1_MAX_GHZ = 7.125
FR2_MIN_GHZ = 24.25
_TINY = 1e-12


def ssb_limits(fc_ghz: float, scs_khz: int | None) -> tuple[int, int]:
    """``(L_max, SSB SCS kHz)`` of a carrier (TS 38.213 V17 §4.1): ``L_max`` = 4 up to 3 GHz, 8 in the rest of FR1,
    64 in FR2; SSB SCS 15/30 kHz in FR1 and 120/240 kHz in FR2 (``None`` = 30 / 120). Between FR1 and FR2 the FR2
    limits are assumed with a warning (no NR band; to be confirmed). The 1.88 GHz threshold of case C in unpaired
    spectrum is not applied (``beam_management.md`` §2.1).

    PT-BR: ``(L_max, SCS do SSB em kHz)`` de uma portadora (TS 38.213 V17 §4.1): ``L_max`` = 4 até 3 GHz, 8 no resto
    da FR1, 64 na FR2; SCS do SSB 15/30 kHz na FR1 e 120/240 kHz na FR2 (``None`` = 30 / 120). Entre a FR1 e a FR2
    os limites da FR2 são supostos com um aviso (sem banda NR; a confirmar). O limiar de 1,88 GHz do caso C em
    espectro não pareado não é aplicado (``beam_management.md`` §2.1).
    """
    if fc_ghz <= 3.0:
        l_max, allowed = 4, (15, 30)
    elif fc_ghz <= FR1_MAX_GHZ:
        l_max, allowed = 8, (15, 30)
    else:
        if fc_ghz < FR2_MIN_GHZ:
            warnings.warn(
                f"beam_management: fc = {fc_ghz} GHz is neither FR1 nor FR2; the FR2 SSB limits (L_max = 64, "
                "120/240 kHz) are assumed",
                stacklevel=3,
            )
        l_max, allowed = 64, (120, 240)
    scs = (30 if l_max < 64 else 120) if scs_khz is None else scs_khz
    if scs not in allowed:
        raise ValueError(
            f"beam_management.ssb_scs_khz = {scs} kHz is not allowed at {fc_ghz} GHz (TS 38.213 §4.1: {allowed})"
        )
    return l_max, int(scs)


def _signal(p: RxPower, serv: Array) -> Array:
    """[U,B'] received power of the serving links only (no interference sum).

    PT-BR: [U,B'] potência recebida apenas dos enlaces servidores (sem a soma de interferência).
    """
    u = np.arange(serv.shape[0])
    if p.mode == "sparse":
        return np.asarray(p.rx[serv, u][:, None] * p._serving_gain(serv))
    if p.mode == "full":
        assert p.p3 is not None
        return np.asarray(p.p3[serv, u, :])
    assert p.p2 is not None
    return np.asarray(p.p2[serv, u])[:, None]


def _scaled(base: RxPower, f: Array) -> RxPower:
    """Copy of ``base`` with the large-scale power of every link multiplied by ``f`` [C,U]: the link selection
    (sparse ``S``, ``order``, ``link_key``) and the fading gains are shared, only ``rx``/``delta`` (sparse), ``p3``
    (full) or ``p2`` (flat) are scaled, so no cache is rebuilt when the beams change.

    PT-BR: Cópia de ``base`` com a potência de larga escala de todo enlace multiplicada por ``f`` [C,U]: a seleção
    de enlaces (``S``, ``order``, ``link_key`` esparsos) e os ganhos de desvanecimento são compartilhados, apenas
    ``rx``/``delta`` (esparso), ``p3`` (denso) ou ``p2`` (plano) são escalados, então nenhum cache é reconstruído
    quando os feixes mudam.
    """
    out = object.__new__(RxPower)
    out.__dict__.update(base.__dict__)
    if base.mode == "sparse":
        out.rx = base.rx * f
        out.delta = base.delta * f[base.cells, base.ues][:, None]
    elif base.mode == "full":
        assert base.p3 is not None
        out.p3 = base.p3 * f[:, :, None]
    else:
        assert base.p2 is not None
        out.p2 = base.p2 * f
    return out


def _slots(t_s: float, slot_s: float) -> int:
    """Duration in whole slots (at least 1), rounded up.

    PT-BR: Duração em slots inteiros (no mínimo 1), arredondada para cima.
    """
    return max(1, math.ceil(t_s / slot_s - 1e-9))


class BeamRxPower(RxPower):
    """:class:`~vektorran.core.engine.RxPower` with analog beams: the cells' active beams are split into ``K``
    "beam slots" (one per RF chain); slot ``k`` is a plain :class:`RxPower` whose large-scale power is
    ``rx[c,u]·F_k[c,u]`` (``F_k`` = beam/UE-beam/blockage factor of the beam that cell ``c`` points on chain
    ``k``). RB ``b`` of cell ``c`` is radiated by beam slot ``rb_slot[c,b]``. The interference is
    ``Σ_k I_k`` (each ``I_k`` already excludes the serving cell); the signal of an allocated RB is that of the
    beam slot of the RB (allocation mode, after :meth:`BeamPath.on_allocation`); before the allocation (CSI) the
    signal is that of the UE's serving beam.

    PT-BR: :class:`~vektorran.core.engine.RxPower` com feixes analógicos: os feixes ativos das células são divididos
    em ``K`` "posições de feixe" (uma por cadeia de RF); a posição ``k`` é um :class:`RxPower` comum cuja potência
    de larga escala é ``rx[c,u]·F_k[c,u]`` (``F_k`` = fator de feixe/feixe do UE/bloqueio do feixe que a célula ``c``
    aponta na cadeia ``k``). O RB ``b`` da célula ``c`` é irradiado pela posição de feixe ``rb_slot[c,b]``. A
    interferência é ``Σ_k I_k`` (cada ``I_k`` já exclui a célula servidora); o sinal de um RB alocado é o da posição
    de feixe do RB (modo de alocação, após :meth:`BeamPath.on_allocation`); antes da alocação (CSI) o sinal é o do
    feixe servidor do UE.
    """

    def __init__(self, base: RxPower, parts: list[RxPower | None], default_slot: Array, rel_serving: Array):
        # the base attributes are those of the beam-less power (same form flat/full/sparse)
        # PT: os atributos de base são os da potência sem feixes (mesma forma flat/full/sparse)
        self.mode = base.mode
        self.n_rb = base.n_rb
        self.p2, self.p3 = base.p2, base.p3
        self.base = base
        self.parts = parts
        self.default_slot = default_slot
        self.rel_serving = rel_serving
        self.rb_slot: Array | None = None
        self._s0: tuple[Array, Array] | None = None

    def sinr(self, serv: Array, active: Array | None, noise_mw: float) -> Array:
        s, interf = self.signal_interference(serv, active)
        return s / (np.maximum(interf, 0.0) + noise_mw)

    def signal_interference(self, serv: Array, active: Array | None) -> tuple[Array, Array]:
        n_u, n_b = serv.shape[0], self.n_rb
        slot_map = self.default_slot if self.rb_slot is None else self.rb_slot
        act = np.ones(slot_map.shape, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        interf = np.zeros((n_u, n_b))
        alloc_mode = self.rb_slot is not None
        s = np.zeros((n_u, n_b)) if alloc_mode else None
        own = slot_map[serv]  # [U,B] beam slot of the serving cell per RB / PT: posição de feixe da servidora por RB
        for k, part in enumerate(self.parts):
            if part is None:
                continue
            s_k, i_k = part.signal_interference(serv, act & (slot_map == k))
            interf += i_k
            if s is not None:
                s += np.where(own == k, s_k, 0.0)
        if s is None:
            if self._s0 is None or self._s0[0] is not serv:
                self._s0 = (serv, _signal(self.base, serv) * self.rel_serving[:, None])
            s = np.broadcast_to(self._s0[1], (n_u, n_b))
        return s, interf


class BeamPath:
    """Beam-management state and hooks of one :class:`~vektorran.core.engine.Simulator` (module docstring).

    Main attributes: ``theta_lcs`` / ``phi_lcs`` [NB] (codebook), ``gain_db`` [C,U,NB] BS beam gains (dBi),
    ``best_db`` / ``best_beam`` [C,U], ``ue_gain_db`` [C,U,NB_ue] (UE beams, optional), ``serving_beam`` [U] (beam
    the gNB uses), ``ue_beam`` [U] (UE receive beam), ``active`` [C,K] (beams of the slot), ``in_recovery`` [U],
    ``meas_dbm`` [U,NB] (last L1-RSRP measurement), ``report_beams`` / ``report_rsrp_dbm`` [U,N] (last report).

    PT-BR: Estado e ganchos do gerenciamento de feixes de um :class:`~vektorran.core.engine.Simulator` (docstring do
    módulo). Atributos principais: ``theta_lcs`` / ``phi_lcs`` [NB] (codebook), ``gain_db`` [C,U,NB] ganhos dos feixes
    da BS (dBi), ``best_db`` / ``best_beam`` [C,U], ``ue_gain_db`` [C,U,NB_ue] (feixes do UE, opcional),
    ``serving_beam`` [U] (feixe que o gNB usa), ``ue_beam`` [U] (feixe de recepção do UE), ``active`` [C,K] (feixes do
    slot), ``in_recovery`` [U], ``meas_dbm`` [U,NB] (última medição de L1-RSRP), ``report_beams`` / ``report_rsrp_dbm``
    [U,N] (último relatório).
    """

    def __init__(self, sim: Any, cfg: BeamManagementConfig):
        if sim.link_mode != "dl":
            raise ValueError("beam_management supports the downlink only (link: dl)")
        if sim.info.mimo:
            raise ValueError("beam_management needs the SISO path (one analog beam per RF chain): set phy.mimo.mode")
        if sim.ris is not None:
            raise ValueError("beam_management cannot be combined with a ris: section")
        if getattr(sim.config, "carriers", None) is not None:
            raise ValueError("beam_management cannot be combined with carrier aggregation (carriers: section)")
        if not isinstance(sim.antenna, Tr38901Panel):
            raise ValueError("beam_management needs antenna: tr38901_panel (the panel the beams are formed on)")
        self.sim = sim
        self.cfg = cfg
        info = sim.info
        self.n_cells, self.n_ues, self.n_rb = int(info.n_cells), int(info.n_ues), int(info.n_rb)
        self.slot_s = float(info.slot_duration_s)
        self.panel: Any = sim.antenna
        cb = cfg.codebook
        self.theta_lcs, self.phi_lcs = beam_grid(
            cb.n_az, cb.n_zen, cb.az_min_deg, cb.az_max_deg, cb.zen_min_deg, cb.zen_max_deg
        )
        self.n_beams = int(self.theta_lcs.size)
        self.n_rf = int(cfg.n_rf_chains)
        self.l_max, self.ssb_scs_khz = ssb_limits(float(sim.config.carrier.fc_ghz), cfg.ssb_scs_khz)
        if cfg.enforce_ssb_l_max and self.n_beams > self.l_max:
            raise ValueError(
                f"beam_management.codebook: {self.n_beams} beams > L_max = {self.l_max} SSBs at "
                f"{sim.config.carrier.fc_ghz} GHz (TS 38.213 §4.1)"
            )
        self.w, self.sel = beam_weights(self.panel, self.theta_lcs, self.phi_lcs)
        self.rng: np.random.Generator = sim.rng["beam"]
        self.scheduler: Any = sim.components["beam_management.scheduler"]
        # UE side (optional)
        # PT: lado do UE (opcional)
        self.ue_panel: Any = None
        self.n_ue_beams = 1
        ub = cfg.ue_beams
        if ub is not None:
            self.ue_panel = registry.create(
                "antenna",
                "tr38901_panel",
                {
                    "element": ub.element,
                    "m": ub.m,
                    "n": ub.n,
                    "p": 1,
                    "d_h": ub.d_h,
                    "d_v": ub.d_v,
                    "weighting": "element",
                },
            )
            th, ph = beam_grid(ub.n_az, ub.n_zen, ub.az_min_deg, ub.az_max_deg, ub.zen_min_deg, ub.zen_max_deg)
            self.ue_w, self.ue_sel = beam_weights(self.ue_panel, th, ph)
            self.n_ue_beams = int(th.size)
            az = self.rng.uniform(0.0, 360.0, self.n_ues) if ub.orientation != "fixed" else np.zeros(self.n_ues)
            self.ue_orientation = np.column_stack([az, np.zeros(self.n_ues), np.zeros(self.n_ues)])
        # timing (slots)
        # PT: temporização (slots)
        f = cfg.failure
        self.ssb_period = _slots(cfg.ssb_period_ms * 1e-3, self.slot_s)
        rs_ms = f.rs_period_ms if f.rs_period_ms is not None else cfg.ssb_period_ms
        self.bfd_period = _slots(max(rs_ms * 1e-3, BFD_MIN_PERIOD_S), self.slot_s)
        self.bfd_timer = f.detection_timer * self.bfd_period
        self.recovery_delay = _slots(f.recovery_delay_ms * 1e-3, self.slot_s) if f.recovery_delay_ms > 0 else 0
        self.recovery_timer = _slots(f.recovery_timer_ms * 1e-3, self.slot_s)
        # gains (filled by large_scale)
        # PT: ganhos (preenchidos por large_scale)
        c, u = self.n_cells, self.n_ues
        self.gain_db = np.zeros((c, u, self.n_beams))
        self.rel_lin = np.ones((c, u, self.n_beams))
        self.mean_rel = np.ones((c, u))
        self.best_db = np.zeros((c, u))
        self.best_beam = np.zeros((c, u), dtype=np.int64)
        self.ue_gain_db = np.zeros((c, u, self.n_ue_beams))
        self.ue_rel_lin = np.ones((c, u, self.n_ue_beams))
        self.ue_best_db = np.zeros((c, u))
        self.ue_best_beam = np.zeros((c, u), dtype=np.int64)
        self.blockage: MarkovBlockage | None = None
        if cfg.blockage is not None:
            b = cfg.blockage
            self.blockage = MarkovBlockage((c, u), b.mean_blocked_ms * 1e-3, b.mean_unblocked_ms * 1e-3, b.loss_db)
        # procedures
        # PT: procedimentos
        self.serving_beam = np.full(u, -1, dtype=np.int64)
        self.ue_beam = np.zeros(u, dtype=np.int64)
        self._serving_seen = np.full(u, -1, dtype=np.int64)
        self.in_recovery = np.zeros(u, dtype=bool)
        self.candidate = np.full(u, -1, dtype=np.int64)
        self.recovery_end = np.full(u, -1, dtype=np.int64)
        self.recovery_deadline = np.full(u, -1, dtype=np.int64)
        self.bfi_count = np.zeros(u, dtype=np.int64)
        self.bfd_timer_end = np.full(u, -1, dtype=np.int64)
        self.meas_dbm = np.full((u, self.n_beams), -np.inf)
        self.n_report = int(cfg.report.n_reported)
        self.report_beams = np.full((u, self.n_report), -1, dtype=np.int64)
        self.report_rsrp_dbm = np.full((u, self.n_report), np.nan)
        self._reports: list[tuple[int, Array, Array, Array]] = []
        self._rlf = np.zeros(u, dtype=bool)
        self.active = np.full((c, self.n_rf), -1, dtype=np.int64)
        self.ok = np.ones(u, dtype=bool)
        self.link_quality_db = np.full(u, np.nan)
        self._fver = 0
        self._fkey: tuple[int, ...] | None = None
        self._factors: list[Array | None] = []
        self._rxp: BeamRxPower | None = None
        self._last_fo: FadingOutput | None = None
        self.violations = 0
        # KPI accumulators
        # PT: acumuladores de KPI
        self.kpi = {
            "slots": 0,
            "switches": 0,
            "failures": 0,
            "recoveries": 0,
            "recovery_failures": 0,
            "coverage_failures": 0,
            "ue_slots": 0,
            "outage_ue_slots": 0,
            "blocked_ue_slots": 0,
            "mis_sum_db": 0.0,
            "mis_n": 0,
            "mis_sched_sum_db": 0.0,
            "mis_sched_n": 0,
        }

    # ------------------------------------------------------------------ large scale / larga escala
    def large_scale(self, cols: Array, theta_deg: Array, phi_deg: Array) -> Array:
        """Large-scale hook: [C, len(cols)] antenna gain (dBi) of the best BS beam (+ best UE beam) of every link,
        storing the gains of every beam for the per-slot path.

        PT-BR: Gancho de larga escala: [C, len(cols)] ganho de antena (dBi) do melhor feixe da BS (+ melhor feixe do
        UE) de todo enlace, guardando os ganhos de todo feixe para o caminho por slot.
        """
        cols = np.asarray(cols, dtype=np.int64)
        g = bs_beam_gains_db(self.panel, theta_deg, phi_deg, self.sim.cell_orientation_deg, self.w, self.sel)
        best = g.max(axis=2)
        self.gain_db[:, cols] = g
        self.best_db[:, cols] = best
        self.best_beam[:, cols] = np.argmax(g, axis=2)
        rel = 10.0 ** ((g - best[..., None]) / 10.0)
        self.rel_lin[:, cols] = rel
        self.mean_rel[:, cols] = rel.mean(axis=2)
        out = best
        if self.ue_panel is not None:
            if self.cfg.ue_beams is not None and self.cfg.ue_beams.orientation == "motion":
                v = np.asarray(self.sim.ues.vel_mps, dtype=float)[cols]
                mv = np.hypot(v[:, 0], v[:, 1]) > 1e-9
                self.ue_orientation[cols[mv], 0] = np.degrees(np.arctan2(v[mv, 1], v[mv, 0]))
            gu = ue_beam_gains_db(self.ue_panel, theta_deg, phi_deg, self.ue_orientation[cols], self.ue_w, self.ue_sel)
            bu = gu.max(axis=2)
            self.ue_gain_db[:, cols] = gu
            self.ue_best_db[:, cols] = bu
            self.ue_best_beam[:, cols] = np.argmax(gu, axis=2)
            self.ue_rel_lin[:, cols] = 10.0 ** ((gu - bu[..., None]) / 10.0)
            out = best + bu
        self._fver += 1
        return out

    def interference_rx(self, rx: Array, serv: Array | None = None) -> Array:
        """[C,U] expected interfering power per RB for the geometry (wideband) SINR and the association: ``rx``
        (best beam pair) times the mean relative gain of the codebook beams of the cell (every beam used equally
        often) and, with UE beams and ``serv`` given, the gain of the UE beam pointed at the serving cell.

        PT-BR: [C,U] potência interferente esperada por RB para a SINR de geometria (de banda larga) e a associação:
        ``rx`` (melhor par de feixes) vezes o ganho relativo médio dos feixes do codebook da célula (todo feixe usado
        com a mesma frequência) e, com feixes no UE e ``serv`` dado, o ganho do feixe do UE apontado para a servidora.
        """
        out = rx * self.mean_rel
        if self.ue_panel is not None and serv is not None:
            u = np.arange(self.n_ues)
            w = self.ue_best_beam[np.asarray(serv, dtype=np.int64), u]
            out = (
                out
                * np.take_along_axis(
                    self.ue_rel_lin, np.broadcast_to(w[None, :, None], (self.n_cells, self.n_ues, 1)), 2
                )[..., 0]
            )
        return out

    # ------------------------------------------------------------------ per-slot factors / fatores por slot
    def _ue_factor(self) -> Array:
        """[C,U] UE receive-beam factor ``G_ue(c,u,w_u)/G*_ue(c,u)`` (1 without UE beams).

        PT-BR: [C,U] fator do feixe de recepção do UE ``G_ue(c,u,w_u)/G*_ue(c,u)`` (1 sem feixes no UE).
        """
        if self.ue_panel is None:
            return np.ones((self.n_cells, self.n_ues))
        return np.take_along_axis(
            self.ue_rel_lin, np.broadcast_to(self.ue_beam[None, :, None], (self.n_cells, self.n_ues, 1)), 2
        )[..., 0]

    def _blk(self) -> Array:
        return np.ones((self.n_cells, self.n_ues)) if self.blockage is None else self.blockage.factor_lin()

    def _factors_now(self) -> list[Array | None]:
        """``F_k`` [C,U] of every beam slot (``None`` when no cell uses chain ``k``), cached by version.

        PT-BR: ``F_k`` [C,U] de toda posição de feixe (``None`` quando nenhuma célula usa a cadeia ``k``), em cache
        por versão.
        """
        key = (int(self.sim.links.version), self._fver)
        if key == self._fkey:
            return self._factors
        common = self._ue_factor() * self._blk()
        out: list[Array | None] = []
        cells = np.arange(self.n_cells)
        for k in range(self.n_rf):
            b = self.active[:, k]
            if not (b >= 0).any():
                out.append(None)
                continue
            g = self.rel_lin[cells, :, np.maximum(b, 0)]  # [C,U] / PT: [C,U]
            out.append(np.where((b >= 0)[:, None], g * common, 0.0))
        self._fkey, self._factors = key, out
        return out

    def _serving_factor(self) -> Array:
        """[U] factor of the serving beam pair on the serving link (CSI signal, link quality).

        PT-BR: [U] fator do par de feixes servidor no enlace servidor (sinal da CSI, qualidade do enlace).
        """
        serv = np.asarray(self.sim.ues.serving_cell, dtype=np.int64)
        u = np.arange(self.n_ues)
        sb = self.serving_beam
        g = np.where(sb >= 0, self.rel_lin[serv, u, np.maximum(sb, 0)], _TINY)
        return g * self._ue_factor()[serv, u] * self._blk()[serv, u]

    def _default_slots(self) -> Array:
        """[C,B] beam slot of every RB before the allocation: RBs split in contiguous blocks among the active chains.

        PT-BR: [C,B] posição de feixe de todo RB antes da alocação: RBs divididos em blocos contíguos entre as
        cadeias ativas.
        """
        act = self.active >= 0
        n_on = act.sum(axis=1)  # [C] / PT: [C]
        ks = np.argsort(~act, axis=1, kind="stable")  # active chains first / PT: cadeias ativas primeiro
        idx = (np.arange(self.n_rb)[None, :] * n_on[:, None]) // self.n_rb  # [C,B] / PT: [C,B]
        out = np.take_along_axis(ks, np.minimum(idx, self.n_rf - 1), axis=1)
        return np.where(n_on[:, None] > 0, out, 0).astype(np.int64)

    def _build(self, fo: FadingOutput, base: RxPower) -> BeamRxPower:
        parts: list[RxPower | None] = [None if fk is None else _scaled(base, fk) for fk in self._factors_now()]
        return BeamRxPower(base, parts, self._default_slots(), self._serving_factor())

    # ------------------------------------------------------------------ procedures / procedimentos
    def _measure(
        self, slot: int, beams: Array | None = None, ues: Array | None = None, p3: bool = True
    ) -> Array | None:
        """L1-RSRP of the serving cell's beams of ``ues`` (None = every UE). A full SSB sweep (P1, ``beams=None``) is
        stored in ``meas_dbm`` (used by the periodic reports and the candidate search) and is joint with the UE
        beams: the UE measures with, and points, its best receive beam. A CSI-RS refinement (P2, the [U, n] subset
        ``beams``) is returned [U, n] and not stored (it is reported at once); it measures with the current UE beam
        and re-points it only with ``p3``.

        PT-BR: L1-RSRP dos feixes da célula servidora dos ``ues`` (None = todo UE). Uma varredura completa de SSB (P1,
        ``beams=None``) é guardada em ``meas_dbm`` (usada pelos relatórios periódicos e pela busca de candidato) e é
        conjunta com os feixes do UE: o UE mede com o seu melhor feixe de recepção e o aponta. Um refinamento por
        CSI-RS (P2, o subconjunto [U, n] ``beams``) é retornado [U, n] e não guardado (é reportado na hora); ele mede
        com o feixe atual do UE e apenas o reaponta com ``p3``.
        """
        sim = self.sim
        serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
        u = np.arange(self.n_ues)
        rsrp = np.asarray(sim.rsrp_dbm())[serv, u]  # best beam pair / PT: melhor par de feixes
        blk_db = np.zeros(self.n_ues)
        if self.blockage is not None:
            blk_db = np.where(self.blockage.state[serv, u], -self.blockage.loss_db, 0.0)
        joint = beams is None or p3
        ue_db = np.zeros(self.n_ues)
        if self.ue_panel is not None and not joint:  # current UE beam / PT: feixe atual do UE
            ue_db = 10.0 * np.log10(np.maximum(self.ue_rel_lin[serv, u, self.ue_beam], 1e-30))
        rel = self.gain_db[serv, u, :] - self.best_db[serv, u][:, None]  # [U,NB] / PT: [U,NB]
        m = (rsrp + blk_db + ue_db)[:, None] + rel
        sig = self.cfg.report.meas_error_db
        if sig > 0:
            m = m + self.rng.normal(0.0, sig, m.shape)
        rows = u if ues is None else np.asarray(ues, dtype=np.int64)
        out: Array | None = None
        if beams is None:
            self.meas_dbm[rows] = m[rows]
        else:
            out = np.take_along_axis(m, np.asarray(beams, dtype=np.int64), 1)
        if self.ue_panel is not None and joint:  # the UE points its best beam / PT: o UE aponta o melhor feixe
            new = self.ue_beam.copy()
            new[rows] = self.ue_best_beam[serv[rows], rows]
            if not np.array_equal(new, self.ue_beam):
                self.ue_beam = new
                self._fver += 1
        return out

    def _neighbours(self) -> Array:
        """[U, 9] codebook neighbours (±1 azimuth/zenith, clipped) of the serving beam, for P2.

        PT-BR: [U, 9] vizinhos no codebook (±1 azimute/zênite, limitados) do feixe servidor, para o P2.
        """
        n_az, n_zen = self.cfg.codebook.n_az, self.cfg.codebook.n_zen
        sb = np.maximum(self.serving_beam, 0)
        iz, ia = sb // n_az, sb % n_az
        out = []
        for dz in (-1, 0, 1):
            for da in (-1, 0, 1):
                out.append(np.clip(iz + dz, 0, n_zen - 1) * n_az + np.clip(ia + da, 0, n_az - 1))
        return np.stack(out, axis=1)

    def _report(self, slot: int, ues: Array, candidates: Array | None = None, values: Array | None = None) -> None:
        """L1-RSRP report of ``ues``: the ``n_reported`` best beams of the last SSB measurement (periodic report), or
        of the P2 measurement ``values`` [U, n] of the ``candidates`` [U, n]; quantized; the gNB applies the best one
        ``delay_slots`` later.

        PT-BR: Relatório de L1-RSRP dos ``ues``: os ``n_reported`` melhores feixes da última medição de SSB (relatório
        periódico), ou da medição do P2 ``values`` [U, n] dos ``candidates`` [U, n]; quantizado; o gNB aplica o
        melhor ``delay_slots`` depois.
        """
        if ues.size == 0:
            return
        meas = self.meas_dbm[ues]
        if candidates is not None and values is not None:
            cand = candidates[ues]
            vals = values[ues]
        else:
            cand = np.broadcast_to(np.arange(self.n_beams), meas.shape)
            vals = meas
        order = np.argsort(-vals, axis=1, kind="stable")[:, : self.n_report]
        beams = np.take_along_axis(cand, order, 1)
        rsrp = np.take_along_axis(vals, order, 1)
        if self.cfg.report.quantize:
            rsrp = quantize_l1_rsrp(rsrp)
        n = beams.shape[1]
        self.report_beams[ues, :n] = beams
        self.report_rsrp_dbm[ues, :n] = rsrp
        serv = np.asarray(self.sim.ues.serving_cell, dtype=np.int64)[ues]
        self._reports.append((slot + int(self.cfg.report.delay_slots), ues.copy(), beams[:, 0].copy(), serv.copy()))

    def _apply_reports(self, slot: int) -> None:
        serv = np.asarray(self.sim.ues.serving_cell, dtype=np.int64)
        keep = []
        for item in self._reports:
            due, ues, beams, cells = item
            if due > slot:
                keep.append(item)
                continue
            ok = (serv[ues] == cells) & ~self.in_recovery[ues]
            u, b = ues[ok], beams[ok]
            self.kpi["switches"] += int(np.count_nonzero(self.serving_beam[u] != b))
            self.serving_beam[u] = b
        self._reports = keep

    def _drop_reports(self, ues: Array) -> None:
        """Discard the pending reports of ``ues`` (serving-cell change: they describe the old cell's beams).

        PT-BR: Descarta os relatórios pendentes dos ``ues`` (mudança de servidora: descrevem os feixes da célula
        antiga).
        """
        keep = []
        for due, u, b, c in self._reports:
            k = ~np.isin(u, ues)
            if k.any():
                keep.append((due, u[k], b[k], c[k]))
        self._reports = keep

    def _candidate(self, ues: Array) -> Array:
        """[n] best measured beam of ``ues`` above ``candidate_rsrp_dbm`` (``-1`` = none).

        PT-BR: [n] melhor feixe medido dos ``ues`` acima de ``candidate_rsrp_dbm`` (``-1`` = nenhum).
        """
        m = self.meas_dbm[ues]
        best = np.argmax(m, axis=1)
        okv = m[np.arange(ues.size), best] >= self.cfg.failure.candidate_rsrp_dbm
        return np.where(okv, best, -1)

    def _start_search(self, slot: int, ues: Array) -> None:
        cand = self._candidate(ues)
        self.candidate[ues] = cand
        self.recovery_end[ues] = np.where(cand >= 0, slot + self.recovery_delay, -1)

    def _link_quality_db(self) -> Array:
        """[U] wideband SINR (dB) of the serving beam pair with the interference of the active beams of the other
        cells (every chain loaded equally): the hypothetical-PDCCH quality of TS 38.213 §6.

        PT-BR: [U] SINR de banda larga (dB) do par de feixes servidor com a interferência dos feixes ativos das outras
        células (toda cadeia com carga igual): a qualidade do PDCCH hipotético da TS 38.213 §6.
        """
        sim = self.sim
        rx = sim.links.rx_rb_mw
        serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
        u = np.arange(self.n_ues)
        n_act = np.maximum((self.active >= 0).sum(axis=1), 1).astype(float)  # [C] / PT: [C]
        tot = np.zeros((self.n_cells, self.n_ues))
        for fk in self._factors_now():
            if fk is not None:
                tot += fk
        p = rx * tot / n_act[:, None]
        interf = p.sum(axis=0) - p[serv, u]
        s = rx[serv, u] * self._serving_factor()
        return 10.0 * np.log10(np.maximum(s, 1e-300) / (interf + sim.noise_rb_mw))

    def _bfd(self, slot: int) -> None:
        """Beam failure detection (TS 38.213 §6, TS 38.321 §5.17) at a BFD indication occasion.

        PT-BR: Detecção de falha de feixe (TS 38.213 §6, TS 38.321 §5.17) numa ocasião de indicação de BFD.
        """
        f = self.cfg.failure
        q = self._link_quality_db()
        self.link_quality_db = q
        live = ~self.in_recovery
        bfi = live & (q < f.q_out_db)
        # beamFailureDetectionTimer expired without a new indication: BFI_COUNTER = 0
        # PT: beamFailureDetectionTimer expirou sem nova indicação: BFI_COUNTER = 0
        exp = live & ~bfi & (self.bfd_timer_end >= 0) & (slot >= self.bfd_timer_end)
        self.bfi_count[exp] = 0
        self.bfd_timer_end[exp] = -1
        self.bfi_count[bfi] += 1
        self.bfd_timer_end[bfi] = slot + self.bfd_timer
        fail = np.flatnonzero(bfi & (self.bfi_count >= f.max_count))
        if fail.size:
            # no beam of the cell is better than the serving one: a coverage (radio-link) problem, not a beam
            # failure; left to radio link monitoring / handover (beam_management.md §5)
            # PT: nenhum feixe da célula é melhor que o servidor: problema de cobertura (enlace de rádio), não falha
            # PT: de feixe; deixado ao monitoramento do enlace de rádio / handover (beam_management.md §5)
            m = self.meas_dbm[fail]
            same = np.isfinite(m).any(axis=1) & (np.argmax(m, axis=1) == self.serving_beam[fail])
            cov = fail[same]
            self.kpi["coverage_failures"] += int(cov.size)
            self.bfi_count[cov] = 0
            self.bfd_timer_end[cov] = -1
            fail = fail[~same]
        if fail.size:
            self.kpi["failures"] += int(fail.size)
            self.in_recovery[fail] = True
            self.bfi_count[fail] = 0
            self.bfd_timer_end[fail] = -1
            self.recovery_deadline[fail] = slot + self.recovery_timer
            self._start_search(slot, fail)

    def _recovery(self, slot: int) -> None:
        rec = self.in_recovery
        done = np.flatnonzero(rec & (self.recovery_end >= 0) & (self.recovery_end <= slot))
        if done.size:
            self.serving_beam[done] = self.candidate[done]
            self.in_recovery[done] = False
            self.recovery_end[done] = -1
            self.recovery_deadline[done] = -1
            self.kpi["recoveries"] += int(done.size)
        # no candidate before beamFailureRecoveryTimer: radio link failure, re-establishment at the end of the slot
        # PT: sem candidato antes do beamFailureRecoveryTimer: falha de enlace de rádio, restabelecimento no fim do
        # PT: slot
        late = np.flatnonzero(
            self.in_recovery & (self.recovery_end < 0) & (slot >= self.recovery_deadline) & ~self._rlf
        )
        if late.size:
            self.kpi["recovery_failures"] += int(late.size)
            self._rlf[late] = True

    def _on_new_serving(self, slot: int, new: Array, serv: Array) -> None:
        """New serving cell (association, handover, re-establishment): the UE measures the SSBs of the target and
        accesses on the best one (its beam = serving beam, UE beam = best), BFD/BFR state reset, pending reports of
        the old cell dropped.

        PT-BR: Nova célula servidora (associação, handover, restabelecimento): o UE mede os SSBs do alvo e acessa no
        melhor (o seu feixe = feixe servidor, feixe do UE = o melhor), estado de BFD/BFR zerado, relatórios pendentes
        da célula antiga descartados.
        """
        self._measure(slot, ues=new)
        self.serving_beam[new] = np.argmax(self.meas_dbm[new], axis=1)
        for arr, val in (
            (self.bfi_count, 0),
            (self.bfd_timer_end, -1),
            (self.recovery_end, -1),
            (self.recovery_deadline, -1),
            (self.candidate, -1),
            (self.report_beams, -1),
        ):
            arr[new] = val
        self.report_rsrp_dbm[new] = np.nan
        self.in_recovery[new] = False
        self._rlf[new] = False
        self._drop_reports(new)
        self._serving_seen[new] = serv[new]
        self._fver += 1

    def _reestablish(self) -> None:
        """Radio link failure after ``beamFailureRecoveryTimer``: re-establishment on the strongest cell (blockage
        included; the serving cell when a handover component owns the cell choice), applied at the next slot.

        PT-BR: Falha de enlace de rádio após o ``beamFailureRecoveryTimer``: restabelecimento na célula mais forte
        (bloqueio incluído; a servidora quando um componente de handover é dono da escolha da célula), aplicado no
        próximo slot.
        """
        ues = np.flatnonzero(self._rlf)
        if ues.size == 0:
            return
        sim = self.sim
        if getattr(sim, "handover", None) is None:
            r = np.asarray(sim.rsrp_dbm(), dtype=float)[:, ues]
            if self.blockage is not None:
                r = r - np.where(self.blockage.state[:, ues], self.blockage.loss_db, 0.0)
            new = np.asarray(sim.ues.serving_cell).copy()
            new[ues] = np.argmax(r, axis=0)
            sim._set_serving(new)
        self._serving_seen[ues] = -1

    # ------------------------------------------------------------------ engine hooks / ganchos do motor
    def begin_slot(self, slot: int, base: RxPower, fo: FadingOutput, eligible: Array | None = None) -> BeamRxPower:
        """Start-of-slot hook (module docstring, item 2); returns the beam-aware received power of the slot.
        Order: serving-cell changes, blockage, recovery, P1 / P2-P3 measurements, reports (a report of this slot
        with ``delay_slots = 0`` is used in this slot), beam failure detection, beam scheduling (demand of the
        ``eligible`` UEs that are not recovering).

        PT-BR: Gancho do início do slot (docstring do módulo, item 2); retorna a potência recebida do slot com feixes.
        Ordem: mudanças de célula servidora, bloqueio, recuperação, medições P1 / P2-P3, relatórios (um relatório deste
        slot com ``delay_slots = 0`` é usado neste slot), detecção de falha de feixe, escalonamento de feixes
        (demanda dos UEs ``eligible`` que não estão em recuperação).
        """
        sim = self.sim
        serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
        u_all = np.arange(self.n_ues)
        new = np.flatnonzero(serv != self._serving_seen)
        if new.size:
            self._on_new_serving(slot, new, serv)
        if self.blockage is not None:
            mask = np.ones((self.n_cells, self.n_ues), dtype=bool)
            if self.cfg.blockage is not None and self.cfg.blockage.links == "los":
                mask = np.asarray(sim.links.los, dtype=bool)
            if self.blockage.step(self.slot_s, sim.rng["blockage"], mask):
                self._fver += 1
        self._recovery(slot)
        if slot % self.ssb_period == 0:  # P1: SSB burst / PT: P1: rajada de SSB
            self._measure(slot)
            waiting = np.flatnonzero(self.in_recovery & (self.recovery_end < 0) & ~self._rlf)
            if waiting.size:
                self._start_search(slot, waiting)
        # periodic SSB-based report, then the fresher P2 report of the same slot (applied last)
        # PT: relatório periódico baseado no SSB, depois o relatório do P2 do mesmo slot, mais recente (aplicado por
        # PT: último)
        if slot % self.cfg.report.period_slots == 0:
            self._report(slot, u_all[~self.in_recovery & np.isfinite(self.meas_dbm).any(axis=1)])
        if (
            slot % self.ssb_period != 0
            and self.cfg.p2_period_slots is not None
            and slot % self.cfg.p2_period_slots == 0
        ):
            nb = self._neighbours()
            self._report(slot, u_all[~self.in_recovery], nb, self._measure(slot, nb, p3=self.cfg.p3))
        self._apply_reports(slot)
        if slot % self.bfd_period == 0 and self.cfg.failure.enabled:
            self._bfd(slot)
        # beam scheduling
        # PT: escalonamento de feixes
        harq = sim.harq
        retx = np.zeros(self.n_ues, dtype=bool)
        r = harq.pending_retx(slot)
        if r.size:
            retx[np.asarray(r.ue, dtype=np.int64)] = True
        buf = np.array(sim.traffic.buffer_bits(), dtype=float, copy=True)
        elig = np.ones(self.n_ues, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
        view = BeamView(
            slot=slot,
            n_cells=self.n_cells,
            n_beams=self.n_beams,
            n_rf=self.n_rf,
            serving_cell=serv,
            serving_beam=np.where(self.in_recovery, -1, self.serving_beam),
            demand=((buf > 0) | retx) & elig & ~self.in_recovery,
            retx=retx & elig,
            buffer_bits=buf,
            avg_tput_bps=np.asarray(sim.avg_tput_bps, dtype=float),
        )
        act = np.asarray(self.scheduler.select(slot, view, sim.rng["beam_scheduler"]), dtype=np.int64)
        self._set_active(act)
        in_beam = (self.active[serv] == self.serving_beam[:, None]).any(axis=1) & (self.serving_beam >= 0)
        self.ok = in_beam & ~self.in_recovery
        self._last_fo = fo
        self._rxp = self._build(fo, base)
        return self._rxp

    def _set_active(self, act: Array) -> None:
        if act.shape != (self.n_cells, self.n_rf):
            raise ValueError(f"beam_scheduler.select must return [C,K] = {(self.n_cells, self.n_rf)}, got {act.shape}")
        if np.any((act < -1) | (act >= self.n_beams)):
            raise ValueError(f"beam_scheduler.select: beam indices outside [-1, {self.n_beams})")
        for c in range(self.n_cells):
            b = act[c][act[c] >= 0]
            if np.unique(b).size != b.size:
                raise ValueError(f"beam_scheduler.select: cell {c} points the same beam twice")
        if not np.array_equal(act, self.active):
            self.active = act.copy()
            self._fver += 1

    def eligible(self, base: Array) -> Array:
        """[U] eligibility of the slot: ``base`` and the UE's serving beam is pointed and no recovery is running.

        PT-BR: [U] elegibilidade do slot: ``base`` e o feixe servidor do UE está apontado e nenhuma recuperação está
        em curso.
        """
        return np.asarray(base, dtype=bool) & self.ok

    def on_allocation(self, alloc: Allocation) -> None:
        """Allocation hook: RB → beam slot of its owner's serving beam. An owner whose beam is not pointed is served
        through the first active beam of the cell (misaligned); a cell without any active beam that transmits gets
        its owner's beam implicitly (both counted in ``violations``).

        PT-BR: Gancho de alocação: RB → posição de feixe do feixe servidor do seu dono. Um dono cujo feixe não está
        apontado é servido pelo primeiro feixe ativo da célula (desalinhado); uma célula sem feixe ativo que transmite
        recebe implicitamente o feixe do seu dono (ambos contados em ``violations``).
        """
        rxp = self._rxp
        if rxp is None:
            return
        owner = np.asarray(alloc.rb_owner, dtype=np.int64)
        slot_map = np.zeros((self.n_cells, self.n_rb), dtype=np.int64)
        changed = False
        for c in np.flatnonzero((owner >= 0).any(axis=1)):
            row = owner[c]
            on = row >= 0
            beams = self.serving_beam[row[on]]
            if not (self.active[c] >= 0).any():
                b0 = beams[0] if beams[0] >= 0 else int(self.best_beam[c, row[on][0]])
                self.active[c, 0] = b0
                self.violations += 1
                changed = True
            pos = np.full(beams.shape, -1, dtype=np.int64)
            for k, b in enumerate(self.active[c]):
                if b >= 0:
                    pos[beams == b] = k
            miss = pos < 0
            if miss.any():
                self.violations += int(np.unique(row[on][miss]).size)
                pos[miss] = int(np.flatnonzero(self.active[c] >= 0)[0])
            slot_map[c, on] = pos
        if changed:
            self._fver += 1
            rxp = self._build_like(rxp)
        rxp.rb_slot = slot_map

    def _build_like(self, rxp: BeamRxPower) -> BeamRxPower:
        fo = self._last_fo
        assert fo is not None, "begin_slot runs before on_allocation"
        new = self._build(fo, rxp.base)
        self._rxp = new
        self.sim._rxp = new
        return new

    def end_slot(self, report: SlotReport) -> None:
        """Report hook: per-UE beam fields and the KPI accumulators (module docstring, item 5).

        PT-BR: Gancho do relatório: campos de feixe por UE e os acumuladores de KPI (docstring do módulo, item 5).
        """
        serv = np.asarray(self.sim.ues.serving_cell, dtype=np.int64)
        u = np.arange(self.n_ues)
        sb = np.maximum(self.serving_beam, 0)
        mis = self.best_db[serv, u] - self.gain_db[serv, u, sb]
        if self.ue_panel is not None:
            mis = mis + self.ue_best_db[serv, u] - self.ue_gain_db[serv, u, self.ue_beam]
        live = ~self.in_recovery
        sched = np.asarray(report.ue.get("scheduled", np.zeros(self.n_ues, dtype=bool)), dtype=bool) & live
        k = self.kpi
        k["slots"] += 1
        k["ue_slots"] += self.n_ues
        k["outage_ue_slots"] += int(self.in_recovery.sum())
        if self.blockage is not None:
            k["blocked_ue_slots"] += int(self.blockage.state[serv, u].sum())
        k["mis_sum_db"] += float(mis[live].sum())
        k["mis_n"] += int(live.sum())
        k["mis_sched_sum_db"] += float(mis[sched].sum())
        k["mis_sched_n"] += int(sched.sum())
        report.ue["serving_beam"] = np.where(self.in_recovery, -1, self.serving_beam)
        report.ue["beam_misalignment_db"] = np.where(live, mis, np.nan)
        report.ue["beam_recovery"] = self.in_recovery.copy()
        report.extra["beam"] = {
            "active": self.active.copy(),
            "report_beams": self.report_beams.copy(),
            "report_rsrp_dbm": self.report_rsrp_dbm.copy(),
            "best_beam": self.best_beam[serv, u].copy(),
            "link_quality_db": self.link_quality_db.copy(),
            "violations": self.violations,
        }
        self._reestablish()

    def summary(self) -> dict[str, float]:
        """Beam KPIs of the run so far (``beam_management.md`` §7.2).

        PT-BR: KPIs de feixe da execução até agora (``beam_management.md`` §7.2).
        """
        k = self.kpi
        t_ue = max(k["ue_slots"], 1) * self.slot_s
        return {
            "beam_switch_rate_hz": k["switches"] / t_ue,
            "beam_failure_rate_hz": k["failures"] / t_ue,
            "beam_recoveries": float(k["recoveries"]),
            "beam_recovery_failures": float(k["recovery_failures"]),
            "beam_coverage_failure_rate_hz": k["coverage_failures"] / t_ue,
            "beam_outage_frac": k["outage_ue_slots"] / max(k["ue_slots"], 1),
            "beam_blocked_frac": k["blocked_ue_slots"] / max(k["ue_slots"], 1),
            "beam_misalignment_db": k["mis_sum_db"] / max(k["mis_n"], 1),
            "beam_misalignment_sched_db": k["mis_sched_sum_db"] / max(k["mis_sched_n"], 1),
        }
