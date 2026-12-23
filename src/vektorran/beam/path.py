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

PT-BR: Auxiliar do motor para a gestão de feixes (``docs/specs/beam_management.md`` §7): :class:`BeamPath`.

O simulador constrói um :class:`BeamPath` só quando o cenário tem uma seção ``beam_management:``; sem ela nenhum
código deste pacote roda e todo cenário é idêntico bit a bit. O caminho se liga a cinco pontos:

1. **grande escala** (``Simulator.update_large_scale``): :meth:`BeamPath.large_scale` calcula o ganho de todo feixe
   da BS (e do UE) na direção de todo enlace atualizado e devolve o ganho do *melhor* par de feixes como ganho de
   antena do enlace, então ``links.coupling_db`` / ``links.rx_rb_mw`` guardam o acoplamento com beamforming ideal:
   associação, handover e SS-RSRP veem o melhor feixe (qualidade da célula pelo melhor SSB, TS 38.215 §5.1.1);
2. **início do slot** (``Simulator.begin_slot``, após as chegadas de tráfego, antes da CSI):
   :meth:`BeamPath.begin_slot` roda os procedimentos de feixe (bloqueio, medição de SSB P1, refinamento P2/P3,
   reports de L1-RSRP, detecção e recuperação de falha de feixe), pede ao ``beam_scheduler`` os feixes de toda célula
   e devolve um :class:`BeamRxPower` que aplica os ganhos dos feixes reais ao sinal e à interferência;
3. **elegibilidade** (``SlotContext.eligible_base``): :meth:`BeamPath.eligible` mantém só os UEs cujo feixe
   servidor é apontado no slot e que não estão se recuperando de uma falha de feixe;
4. **alocação** (``Simulator.end_slot``, antes da SINR): :meth:`BeamPath.on_allocation` associa todo RB ao feixe do
   seu dono;
5. **report** (``Simulator.end_slot``): :meth:`BeamPath.end_slot` acrescenta os KPIs de feixe ao report.

Todo ganho por slot é a razão entre o ganho do feixe real e o do melhor (``≤ 1``): com feixes analógicos a potência
recebida do enlace (c, u) no RB b é ``P_cu,b · G_bs(c, b_c(b), u)/G*_bs(c, u) · G_ue(c, u, w_u)/G*_ue(c, u) · B_cu``,
com ``b_c(b)`` o feixe que a célula ``c`` aponta no RB ``b``, ``w_u`` o feixe de recepção do UE e ``B_cu`` o fator de
bloqueio.
"""

from __future__ import annotations

import math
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
_TINY = 1e-12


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
    de grande escala é ``rx[c,u]·F_k[c,u]`` (``F_k`` = fator de feixe/feixe do UE/bloqueio do feixe que a célula ``c``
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
                s0 = self.base.signal_interference(serv, np.zeros_like(act))[0]
                self._s0 = (serv, np.asarray(s0) * self.rel_serving[:, None])
            s = np.broadcast_to(self._s0[1], (n_u, n_b))
        return s, interf


class BeamPath:
    """Beam-management state and hooks of one :class:`~vektorran.core.engine.Simulator` (module docstring).

    Main attributes: ``theta_lcs`` / ``phi_lcs`` [NB] (codebook), ``gain_db`` [C,U,NB] BS beam gains (dBi),
    ``best_db`` / ``best_beam`` [C,U], ``ue_gain_db`` [C,U,NB_ue] (UE beams, optional), ``serving_beam`` [U] (beam
    the gNB uses), ``ue_beam`` [U] (UE receive beam), ``active`` [C,K] (beams of the slot), ``in_recovery`` [U],
    ``meas_dbm`` [U,NB] (last L1-RSRP measurement), ``report_beams`` / ``report_rsrp_dbm`` [U,N] (last report).

    PT-BR: Estado e ganchos da gestão de feixes de um :class:`~vektorran.core.engine.Simulator` (docstring do módulo).
    Atributos principais: ``theta_lcs`` / ``phi_lcs`` [NB] (codebook), ``gain_db`` [C,U,NB] ganhos dos feixes da BS
    (dBi), ``best_db`` / ``best_beam`` [C,U], ``ue_gain_db`` [C,U,NB_ue] (feixes do UE, opcional), ``serving_beam``
    [U] (feixe que o gNB usa), ``ue_beam`` [U] (feixe de recepção do UE), ``active`` [C,K] (feixes do slot),
    ``in_recovery`` [U], ``meas_dbm`` [U,NB] (última medição de L1-RSRP), ``report_beams`` / ``report_rsrp_dbm``
    [U,N] (último report).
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
        self.w, self.sel = beam_weights(self.panel, self.theta_lcs, self.phi_lcs)
        self.rng: np.random.Generator = sim.rng["beam"]
        self.scheduler: Any = sim.components["beam_management.scheduler"]
        # UE side (optional) / PT: lado do UE (opcional)
        self.ue_panel: Any = None
        self.n_ue_beams = 1
        ub = cfg.ue_beams
        if ub is not None:
            self.ue_panel = registry.create(
                "antenna",
                "tr38901_panel",
                {
                    "element": "isotropic",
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
            az = self.rng.uniform(0.0, 360.0, self.n_ues) if ub.orientation == "random" else np.zeros(self.n_ues)
            self.ue_orientation = np.column_stack([az, np.zeros(self.n_ues), np.zeros(self.n_ues)])
        # timing (slots) / PT: temporização (slots)
        f = cfg.failure
        self.ssb_period = _slots(cfg.ssb_period_ms * 1e-3, self.slot_s)
        rs_ms = f.rs_period_ms if f.rs_period_ms is not None else cfg.ssb_period_ms
        self.bfd_period = _slots(max(rs_ms * 1e-3, BFD_MIN_PERIOD_S), self.slot_s)
        self.bfd_timer = f.detection_timer * self.bfd_period
        self.recovery_delay = _slots(f.recovery_delay_ms * 1e-3, self.slot_s) if f.recovery_delay_ms > 0 else 0
        self.recovery_timer = _slots(f.recovery_timer_ms * 1e-3, self.slot_s)
        # gains (filled by large_scale) / PT: ganhos (preenchidos por large_scale)
        c, u = self.n_cells, self.n_ues
        self.gain_db = np.zeros((c, u, self.n_beams))
        self.rel_lin = np.ones((c, u, self.n_beams))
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
        # procedures / PT: procedimentos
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
        self.active = np.full((c, self.n_rf), -1, dtype=np.int64)
        self.ok = np.ones(u, dtype=bool)
        self.link_quality_db = np.full(u, np.nan)
        self._fver = 0
        self._fkey: tuple[int, ...] | None = None
        self._factors: list[Array | None] = []
        self._caches: list[dict[str, Any]] = [{} for _ in range(self.n_rf)]
        self._rxp: BeamRxPower | None = None
        self._last_fo: FadingOutput | None = None
        self.violations = 0
        # KPI accumulators / PT: acumuladores de KPI
        self.kpi = {
            "slots": 0,
            "switches": 0,
            "failures": 0,
            "recoveries": 0,
            "recovery_failures": 0,
            "ue_slots": 0,
            "outage_ue_slots": 0,
            "blocked_ue_slots": 0,
            "mis_sum_db": 0.0,
            "mis_n": 0,
            "mis_sched_sum_db": 0.0,
            "mis_sched_n": 0,
        }

    # ------------------------------------------------------------------ large scale / grande escala
    def large_scale(self, cols: Array, theta_deg: Array, phi_deg: Array) -> Array:
        """Large-scale hook: [C, len(cols)] antenna gain (dBi) of the best BS beam (+ best UE beam) of every link,
        storing the gains of every beam for the per-slot path.

        PT-BR: Gancho de grande escala: [C, len(cols)] ganho de antena (dBi) do melhor feixe da BS (+ melhor feixe do
        UE) de todo enlace, guardando os ganhos de todo feixe para o caminho por slot.
        """
        cols = np.asarray(cols, dtype=np.int64)
        g = bs_beam_gains_db(self.panel, theta_deg, phi_deg, self.sim.cell_orientation_deg, self.w, self.sel)
        best = g.max(axis=2)
        self.gain_db[:, cols] = g
        self.best_db[:, cols] = best
        self.best_beam[:, cols] = np.argmax(g, axis=2)
        self.rel_lin[:, cols] = 10.0 ** ((g - best[..., None]) / 10.0)
        out = best
        if self.ue_panel is not None:
            gu = ue_beam_gains_db(self.ue_panel, theta_deg, phi_deg, self.ue_orientation[cols], self.ue_w, self.ue_sel)
            bu = gu.max(axis=2)
            self.ue_gain_db[:, cols] = gu
            self.ue_best_db[:, cols] = bu
            self.ue_best_beam[:, cols] = np.argmax(gu, axis=2)
            self.ue_rel_lin[:, cols] = 10.0 ** ((gu - bu[..., None]) / 10.0)
            out = best + bu
        self._fver += 1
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
            g = self.rel_lin[cells, :, np.maximum(b, 0)]  # [C,U]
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
        out = np.zeros((self.n_cells, self.n_rb), dtype=np.int64)
        rb = np.arange(self.n_rb)
        for c in range(self.n_cells):
            ks = np.flatnonzero(self.active[c] >= 0)
            if ks.size > 1:
                out[c] = ks[(rb * ks.size) // self.n_rb]
            elif ks.size == 1:
                out[c] = ks[0]
        return out

    def _build(self, fo: FadingOutput, base: RxPower) -> BeamRxPower:
        sim = self.sim
        factors = self._factors_now()
        parts: list[RxPower | None] = []
        for k, fk in enumerate(factors):
            if fk is None:
                parts.append(None)
                continue
            cache = self._caches[k]
            cache["version_now"] = (int(sim.links.version), self._fver, k)
            parts.append(RxPower(sim.links.rx_rb_mw * fk, fo, sim.info, cache))
        return BeamRxPower(base, parts, self._default_slots(), self._serving_factor())

    # ------------------------------------------------------------------ procedures / procedimentos
    def _measure(self, slot: int, beams: Array | None = None) -> None:
        """L1-RSRP of the serving cell's beams (all, or the [U, n] subset ``beams``) with the best UE beam (P1/P3).

        PT-BR: L1-RSRP dos feixes da célula servidora (todos, ou o subconjunto [U, n] ``beams``) com o melhor feixe do
        UE (P1/P3).
        """
        sim = self.sim
        serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
        u = np.arange(self.n_ues)
        rsrp = np.asarray(sim.rsrp_dbm())[serv, u]  # best beam pair / PT: melhor par de feixes
        blk_db = np.zeros(self.n_ues)
        if self.blockage is not None:
            blk_db = np.where(self.blockage.state[serv, u], -self.blockage.loss_db, 0.0)
        rel = self.gain_db[serv, u, :] - self.best_db[serv, u][:, None]  # [U,NB]
        m = (rsrp + blk_db)[:, None] + rel
        sig = self.cfg.report.meas_error_db
        if sig > 0:
            m = m + self.rng.normal(0.0, sig, m.shape)
        if beams is None:
            self.meas_dbm = m
        else:
            rows = np.arange(self.n_ues)[:, None]
            self.meas_dbm[rows, beams] = m[rows, beams]
        if self.ue_panel is not None:  # P3: the UE points its best receive beam / PT: P3: o UE aponta o melhor feixe
            new = self.ue_best_beam[serv, u]
            if not np.array_equal(new, self.ue_beam):
                self.ue_beam = new
                self._fver += 1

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

    def _report(self, slot: int, ues: Array, candidates: Array | None = None) -> None:
        """Periodic (or P2) L1-RSRP report of ``ues``: the ``n_reported`` best measured beams (among ``candidates``
        [U, n] if given), quantized; the gNB applies the best one ``delay_slots`` later.

        PT-BR: Report de L1-RSRP periódico (ou P2) dos ``ues``: os ``n_reported`` melhores feixes medidos (entre os
        ``candidates`` [U, n] se dados), quantizados; o gNB aplica o melhor ``delay_slots`` depois.
        """
        if ues.size == 0:
            return
        meas = self.meas_dbm[ues]
        if candidates is not None:
            cand = candidates[ues]
            vals = np.take_along_axis(meas, cand, 1)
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

        PT-BR: [U] SINR wideband (dB) do par de feixes servidor com a interferência dos feixes ativos das outras
        células (toda cadeia com carga igual): a qualidade do PDCCH hipotético da TS 38.213 §6.
        """
        sim = self.sim
        rx = sim.links.rx_rb_mw
        serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
        u = np.arange(self.n_ues)
        n_act = np.maximum((self.active >= 0).sum(axis=1), 1).astype(float)  # [C]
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
        # no candidate before beamFailureRecoveryTimer: the recovery failed (the UE keeps searching)
        # PT: sem candidato antes do beamFailureRecoveryTimer: a recuperação falhou (o UE continua procurando)
        late = np.flatnonzero(self.in_recovery & (self.recovery_end < 0) & (slot >= self.recovery_deadline))
        if late.size:
            self.kpi["recovery_failures"] += int(late.size)
            self.recovery_deadline[late] = slot + self.recovery_timer

    # ------------------------------------------------------------------ engine hooks / ganchos do motor
    def begin_slot(self, slot: int, base: RxPower, fo: FadingOutput) -> BeamRxPower:
        """Start-of-slot hook (module docstring, item 2); returns the beam-aware received power of the slot.

        PT-BR: Gancho do início do slot (docstring do módulo, item 2); devolve a potência recebida do slot com feixes.
        """
        sim = self.sim
        serv = np.asarray(sim.ues.serving_cell, dtype=np.int64)
        u_all = np.arange(self.n_ues)
        # new serving cell (association, handover): beam of the RACH = best SSB of the target, BFD state reset
        # PT: nova célula servidora (associação, handover): feixe do RACH = melhor SSB do alvo, estado de BFD zerado
        new = np.flatnonzero(serv != self._serving_seen)
        if new.size:
            self.serving_beam[new] = self.best_beam[serv[new], new]
            self.ue_beam[new] = self.ue_best_beam[serv[new], new]
            for arr, val in ((self.bfi_count, 0), (self.bfd_timer_end, -1), (self.recovery_end, -1)):
                arr[new] = val
            self.in_recovery[new] = False
            self._serving_seen = serv.copy()
            self._fver += 1
        if self.blockage is not None:
            mask = np.ones((self.n_cells, self.n_ues), dtype=bool)
            if self.cfg.blockage is not None and self.cfg.blockage.links == "los":
                mask = np.asarray(sim.links.los, dtype=bool)
            if self.blockage.step(self.slot_s, sim.rng["blockage"], mask):
                self._fver += 1
        self._apply_reports(slot)
        self._recovery(slot)
        if slot % self.ssb_period == 0:  # P1: SSB burst / PT: P1: rajada de SSB
            self._measure(slot)
            waiting = np.flatnonzero(self.in_recovery & (self.recovery_end < 0))
            if waiting.size:
                self._start_search(slot, waiting)
        elif self.cfg.p2_period_slots is not None and slot % self.cfg.p2_period_slots == 0:
            nb = self._neighbours()
            self._measure(slot, nb)
            self._report(slot, u_all[~self.in_recovery], nb)
        if slot % self.cfg.report.period_slots == 0:
            self._report(slot, u_all[~self.in_recovery & np.isfinite(self.meas_dbm).any(axis=1)])
        # beam scheduling / PT: escalonamento de feixes
        harq = sim.harq
        retx = np.zeros(self.n_ues, dtype=bool)
        r = harq.pending_retx(slot)
        if r.size:
            retx[np.asarray(r.ue, dtype=np.int64)] = True
        buf = np.asarray(sim.traffic.buffer_bits(), dtype=float)
        view = BeamView(
            slot=slot,
            n_cells=self.n_cells,
            n_beams=self.n_beams,
            n_rf=self.n_rf,
            serving_cell=serv,
            serving_beam=np.where(self.in_recovery, -1, self.serving_beam),
            demand=(buf > 0) | retx,
            retx=retx,
            buffer_bits=buf,
            avg_tput_bps=np.asarray(sim.avg_tput_bps, dtype=float),
        )
        act = np.asarray(self.scheduler.select(slot, view, sim.rng["beam_scheduler"]), dtype=np.int64)
        self._set_active(act)
        if slot % self.bfd_period == 0 and self.cfg.failure.enabled:
            self._bfd(slot)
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

        PT-BR: Gancho do report: campos de feixe por UE e os acumuladores de KPI (docstring do módulo, item 5).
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
            "best_beam": self.best_beam[serv, u].copy(),
            "link_quality_db": self.link_quality_db.copy(),
            "violations": self.violations,
        }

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
            "beam_outage_frac": k["outage_ue_slots"] / max(k["ue_slots"], 1),
            "beam_blocked_frac": k["blocked_ue_slots"] / max(k["ue_slots"], 1),
            "beam_misalignment_db": k["mis_sum_db"] / max(k["mis_n"], 1),
            "beam_misalignment_sched_db": k["mis_sched_sum_db"] / max(k["mis_sched_n"], 1),
        }
