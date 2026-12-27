"""Engine helper of the RIS (interfaces v1.8, ``docs/specs/ris.md`` §5): :class:`RisPath`.

The simulator builds one :class:`RisPath` only when the scenario has a ``ris:`` section; without it no code of
this package runs and every scenario is bit-exact with v1.7. The path hooks into three points of a slot:

1. **large scale** (``Simulator.update_large_scale``): :meth:`RisPath.combine` adds the cascaded power of every
   panel to the direct coupling of the refreshed UE columns, ``G_tot = G_dir + Σ_p G_ris,p`` (power sum,
   ``ris.md`` §3.3); every consumer of ``links.coupling_db`` / ``links.rx_rb_mw`` (association, handover, CSI,
   SINR, interference, uplink) sees the RIS without any change;
2. **start of the slot** (``Simulator.begin_slot``, before handover and fading): :meth:`RisPath.begin_slot` asks
   the ``ris_control`` policy for new phases and recomputes only the UE columns whose configuration changed
   (``links.version`` is bumped, so the fading/link caches refresh);
3. **small scale** (SISO path): :meth:`RisPath.fading` mixes the per-RB gains of the direct link with the
   (Rician) gain of the RIS path, ``g' = (1−s)·g + s`` with ``s = η·K/(K+1)`` and ``η`` the RIS power share of
   the link (mean power preserved, ``ris.md`` §3.4).

Cost: ``O(P·C·U·N)`` multiply-adds (one BLAS product per panel) when a configuration changes, ``O(P·U·N)`` memory
for per-UE configurations; nothing per slot when nothing changes.

PT-BR: Auxiliar do motor para a RIS (interfaces v1.8, ``docs/specs/ris.md`` §5): :class:`RisPath`.

O simulador constrói um :class:`RisPath` apenas quando o cenário tem uma seção ``ris:``; sem ela nenhum código deste
pacote é executado e todo cenário é idêntico bit a bit à v1.7. O caminho se liga a três pontos de um slot:

1. **grande escala** (``Simulator.update_large_scale``): :meth:`RisPath.combine` soma a potência em cascata de
   todo painel ao acoplamento direto das colunas de UE atualizadas, ``G_tot = G_dir + Σ_p G_ris,p`` (soma de
   potências, ``ris.md`` §3.3); todo consumidor de ``links.coupling_db`` / ``links.rx_rb_mw`` (associação,
   handover, CSI, SINR, interferência, enlace de subida, UL) vê a RIS sem nenhuma mudança;
2. **início do slot** (``Simulator.begin_slot``, antes do handover e do desvanecimento):
   :meth:`RisPath.begin_slot` pede novas fases à política ``ris_control`` e recalcula apenas as colunas de UE cuja
   configuração mudou (``links.version`` é incrementado, então os caches de desvanecimento/enlace se atualizam);
3. **pequena escala** (caminho SISO): :meth:`RisPath.fading` mistura os ganhos por RB do enlace direto com o ganho
   (Rice) do caminho RIS, ``g' = (1−s)·g + s`` com ``s = η·K/(K+1)`` e ``η`` a fração de potência RIS do enlace
   (potência média preservada, ``ris.md`` §3.4).

Custo: ``O(P·C·U·N)`` multiplicações-somas (um produto BLAS por painel) quando uma configuração muda, memória
``O(P·U·N)`` para configurações por UE; nada por slot quando nada muda.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from vektorran.core.interfaces import FadingOutput
from vektorran.core.state import gcs_angles, link_geometry
from vektorran.ris.geometry import (
    C_LIGHT_MPS,
    PanelGeometry,
    RisView,
    directions,
    make_panel,
    quantize_phases,
)
from vektorran.ris.model import element_gain_lin, element_pattern, fraunhofer_m, hop_excess_db

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.core.config import RisConfig

Array = np.ndarray


def build_panels(cfg: RisConfig, cell_pos_m: Array, cell_azimuth_deg: Array, lam_m: float) -> list[PanelGeometry]:
    """Panels of ``cfg``: the explicit ones, then one per ``cfg.auto.cells`` (``ris.md`` §2.2).

    PT-BR: Painéis de ``cfg``: os explícitos, depois um por ``cfg.auto.cells`` (``ris.md`` §2.2).
    """
    n_c = int(cell_pos_m.shape[0])
    out = []
    for pc in cfg.panels:
        if pc.cell is not None and pc.cell >= n_c:
            raise ValueError(f"ris.panels: controller cell {pc.cell} out of range [0, {n_c})")
        out.append(
            make_panel(
                np.asarray(pc.position_m, dtype=float),
                pc.azimuth_deg,
                pc.tilt_deg,
                pc.n_h,
                pc.n_v,
                pc.spacing_h_wl * lam_m,
                pc.spacing_v_wl * lam_m,
                pc.cell,
            )
        )
    au = cfg.auto
    if au is not None:
        cells = range(n_c) if au.cells == "all" else [int(c) for c in au.cells]
        for c in cells:
            if not 0 <= c < n_c:
                raise ValueError(f"ris.auto.cells: cell {c} out of range [0, {n_c})")
            bs = np.asarray(cell_pos_m[c, :2], dtype=float)
            az = np.radians(float(cell_azimuth_deg[c]))
            a = az + np.radians(au.angle_deg)
            xy = bs + au.distance_m * np.array([np.cos(a), np.sin(a)])
            face = bs + au.face_distance_m * np.array([np.cos(az), np.sin(az)])
            # normal = bisector of the directions to the BS and to the boresight point: both in front
            # PT: normal = bissetriz das direções até a BS e até o ponto da direção de apontamento: ambos na frente
            to_bs, to_face = bs - xy, face - xy
            v = to_bs / max(float(np.linalg.norm(to_bs)), 1e-9)
            if float(np.linalg.norm(to_face)) > 1e-9:
                v = v + to_face / float(np.linalg.norm(to_face))
            if float(np.linalg.norm(v)) < 1e-9:
                v = to_bs
            normal_az = float(np.degrees(np.arctan2(v[1], v[0])))
            out.append(
                make_panel(
                    np.array([xy[0], xy[1], au.height_m]),
                    normal_az,
                    0.0,
                    au.n_h,
                    au.n_v,
                    au.spacing_h_wl * lam_m,
                    au.spacing_v_wl * lam_m,
                    c,
                )
            )
    return out


class RisPath:
    """RIS state and hooks of one :class:`~vektorran.core.engine.Simulator` (module docstring).

    Attributes: ``panels`` [P] (:class:`~vektorran.ris.geometry.PanelGeometry`, ``cell`` = controller),
    ``control`` (the ``ris_control`` component), ``direct_lin`` / ``ris_lin`` [C,U] (direct and RIS coupling,
    linear), ``phases`` [P] (current phases, ``[N]`` or ``[U,N]``, quantized).

    PT-BR: Estado e ganchos da RIS de um :class:`~vektorran.core.engine.Simulator` (docstring do módulo).
    Atributos: ``panels`` [P] (:class:`~vektorran.ris.geometry.PanelGeometry`, ``cell`` = controladora),
    ``control`` (o componente ``ris_control``), ``direct_lin`` / ``ris_lin`` [C,U] (acoplamento direto e RIS,
    linear), ``phases`` [P] (fases atuais, ``[N]`` ou ``[U,N]``, quantizadas).
    """

    def __init__(self, sim: Any, cfg: RisConfig):
        self.sim = sim
        self.cfg = cfg
        info = sim.info
        self.n_cells, self.n_ues = int(info.n_cells), int(info.n_ues)
        self.fc_ghz = float(info.fc_ghz)
        self.lam_m = C_LIGHT_MPS / float(info.fc_hz)
        self.k = 2.0 * np.pi / self.lam_m
        self.control: Any = sim.components["ris.control"]
        self.rng: np.random.Generator = sim.rng["ris"]
        cells = sim.cells
        self.panels = build_panels(cfg, cells.pos_m, cells.azimuth_deg, self.lam_m)
        if not self.panels:
            raise ValueError("ris: no panel")
        n_p = len(self.panels)
        centers = np.stack([pn.center_m for pn in self.panels])
        # BS → RIS hop: BS antenna gain towards each panel (scenario antenna component), distances, angles
        # PT: salto BS → RIS: ganho da antena da BS na direção de cada painel (componente antenna do cenário),
        # PT: distâncias, ângulos
        d2d, _d3d, az_rel, el = link_geometry(cells.pos_m, cells.azimuth_deg, centers, None)  # [C,P] / PT: [C,P]
        theta, phi = gcs_angles(az_rel, el, cells.azimuth_deg)
        g_db = np.asarray(sim.antenna.gain_db(theta, phi, sim.cell_orientation_deg), dtype=float).reshape(
            self.n_cells, n_p
        )
        q = cfg.element_pattern_q
        self.cell_dir: list[Array] = []
        self.d1_m = np.empty((self.n_cells, n_p))
        self._tx = np.empty((self.n_cells, n_p))  # K0·A²·G_t·F(θ_in)/d1² · excess / PT: idem
        self._g_e = np.empty(n_p)
        for p, pn in enumerate(self.panels):
            dirs, d1 = directions(pn.center_m, cells.pos_m)
            self.cell_dir.append(dirs)
            self.d1_m[:, p] = d1
            cos_in = dirs @ pn.normal
            exc = hop_excess_db(
                d2d[:, p], d1, cells.height_m, np.full(self.n_cells, pn.center_m[2]), self.fc_ghz, cfg.hop_excess
            )
            g_e = element_gain_lin(pn.dx_m, pn.dy_m, self.lam_m, cfg.element_gain_db)
            self._g_e[p] = g_e
            k0 = g_e * pn.dx_m * pn.dy_m * self.lam_m**2 / (64.0 * np.pi**3) * cfg.reflection_amplitude**2
            self._tx[:, p] = k0 * 10.0 ** ((g_db[:, p] - exc) / 10.0) * element_pattern(cos_in, q) / d1**2
            if pn.cell < 0:  # controller = strongest BS→RIS hop / PT: controladora = salto BS→RIS mais forte
                pn.cell = int(np.argmax(self._tx[:, p]))
        self.controller = np.array([pn.cell for pn in self.panels], dtype=np.int64)
        # RIS → UE hop (filled per UE column by combine) / PT: salto RIS → UE (preenchido por coluna em combine)
        self.ue_dir = [np.zeros((self.n_ues, 3)) for _ in self.panels]
        self.d2_m = np.zeros((n_p, self.n_ues))
        self._rx = np.zeros((n_p, self.n_ues))  # F(θ_out)/d2² · excess · indoor / PT: idem
        self.visible = [np.zeros(self.n_ues, dtype=bool) for _ in self.panels]
        self.direct_db = np.zeros((self.n_cells, self.n_ues))
        self.direct_lin = np.zeros((self.n_cells, self.n_ues))
        self.ris_lin = np.zeros((self.n_cells, self.n_ues))
        self.phases: list[Array] | None = None
        self._w: list[Array] = []
        self._incident: dict[int, Array] = {}
        self.version = 0
        self._serving_seen: Array | None = None
        self._share_cache: tuple[int, Array] | None = None
        self._warned_near = False
        self.reconfigurations = 0

    # ------------------------------------------------------------------ view / visão
    def view(self) -> RisView:
        """The :class:`RisView` of the current state (serving cell = strongest direct link before association).

        PT-BR: A :class:`RisView` do estado atual (célula servidora = enlace direto mais forte antes da associação).
        """
        serving = np.asarray(self.sim.ues.serving_cell, dtype=np.int64).copy()
        bad = serving < 0
        if bad.any():
            serving[bad] = np.argmax(self.direct_lin[:, bad], axis=0)
        return RisView(
            panels=self.panels,
            k=self.k,
            cell_dir=self.cell_dir,
            ue_dir=self.ue_dir,
            controller=self.controller,
            serving=serving,
            visible=self.visible,
            version=self.version,
            _incident=self._incident,
        )

    # ------------------------------------------------------------------ geometry / geometria
    def _ue_geometry(self, cols: Array) -> None:
        cfg, ues = self.cfg, self.sim.ues
        pos = ues.pos_m[cols]
        indoor = np.asarray(ues.indoor, dtype=bool)[cols]
        if cfg.indoor_loss_db is None:
            in_fac, allowed = np.ones(cols.size), ~indoor
        else:
            in_fac = np.where(indoor, 10.0 ** (-cfg.indoor_loss_db / 10.0), 1.0)
            allowed = np.ones(cols.size, dtype=bool)
        for p, pn in enumerate(self.panels):
            dirs, d2 = directions(pn.center_m, pos)
            cos_out = dirs @ pn.normal
            d2h = np.hypot(pos[:, 0] - pn.center_m[0], pos[:, 1] - pn.center_m[1])
            exc = hop_excess_db(d2h, d2, np.full(cols.size, pn.center_m[2]), pos[:, 2], self.fc_ghz, cfg.hop_excess)
            vis = (cos_out > 0.0) & allowed
            self.ue_dir[p][cols] = dirs
            self.d2_m[p, cols] = d2
            self._rx[p, cols] = np.where(
                vis, element_pattern(cos_out, cfg.element_pattern_q) / d2**2 * 10.0 ** (-exc / 10.0) * in_fac, 0.0
            )
            self.visible[p][cols] = vis
        self.version += 1
        self._check_far_field()

    def _check_far_field(self) -> None:
        if self._warned_near:
            return
        for p, pn in enumerate(self.panels):
            r_ff = fraunhofer_m(pn.aperture_m, self.lam_m)
            near_ue = self.visible[p] & (self.d2_m[p] < r_ff) & (self.d2_m[p] > 0)
            if self.d1_m[pn.cell, p] < r_ff or near_ue.mean() > 0.1:
                self._warned_near = True
                warnings.warn(
                    f"ris: panel {p} ({pn.n_h}x{pn.n_v}) has a Fraunhofer distance of {r_ff:.0f} m; "
                    f"{100 * near_ue.mean():.0f} % of the UEs (or its controller BS) are closer — the far-field "
                    "model (docs/specs/ris.md §3.5) overestimates the coherent gain there",
                    stacklevel=4,
                )
                return

    # ------------------------------------------------------------------ phases / fases
    def _apply(self, new: list[Array]) -> Array:
        """Store a new configuration (quantized) and return the [U] mask of UE columns it changes.

        PT-BR: Guarda uma nova configuração (quantizada) e retorna a máscara [U] das colunas de UE que ela muda.
        """
        if len(new) != len(self.panels):
            raise ValueError(f"ris_control returned {len(new)} phase arrays for {len(self.panels)} panels")
        changed = np.zeros(self.n_ues, dtype=bool)
        phases, weights = [], []
        for p, (pn, th) in enumerate(zip(self.panels, new, strict=True)):
            th = np.asarray(th, dtype=float)
            ok = th.shape in ((pn.n_elements,), (self.n_ues, pn.n_elements))
            if not ok or not np.all(np.isfinite(th)):
                raise ValueError(
                    f"ris_control: panel {p} phases must be finite [N] or [U,N] (N={pn.n_elements}), got {th.shape}"
                )
            th = quantize_phases(th, self.cfg.phase_bits)
            if self.phases is None:
                changed[:] = True
            else:
                old = self.phases[p]
                if old.shape != th.shape or th.ndim == 1:
                    if not np.array_equal(old, th):
                        changed[:] = True
                else:
                    changed |= np.any(old != th, axis=1)
            phases.append(th)
            weights.append(np.exp(1j * th))
        self.phases, self._w = phases, weights
        return changed

    def _power(self, cols: Array) -> None:
        """Recompute ``ris_lin[:, cols]`` (sum of the panels, ``|AF|²`` by one BLAS product per panel).

        PT-BR: Recalcula ``ris_lin[:, cols]`` (soma dos painéis, ``|AF|²`` por um produto BLAS por painel).
        """
        view = self.view()
        tot = np.zeros((self.n_cells, cols.size))
        for p in range(len(self.panels)):
            rx = self._rx[p, cols]
            live = np.flatnonzero(rx > 0.0)
            if live.size == 0:
                continue
            u = cols[live]
            w = self._w[p]
            bw = view.outgoing(p, u) * (w[None, :] if w.ndim == 1 else w[u])
            af = view.incident(p) @ bw.T
            tot[:, live] += self._tx[:, p][:, None] * rx[live][None, :] * (af.real**2 + af.imag**2)
        self.ris_lin[:, cols] = tot

    def _configure(self, slot: int) -> Array | None:
        new = self.control.configure(slot, self.view(), self.rng)
        if new is None:
            if self.phases is None:
                raise ValueError("ris_control.configure returned None before any configuration")
            return None
        self.reconfigurations += 1
        return self._apply(list(new))

    # ------------------------------------------------------------------ engine hooks / ganchos do motor
    def combine(self, cols: Array, coupling_db: Array) -> Array:
        """Large-scale hook: direct coupling [C,len(cols)] (dB) → direct + RIS coupling (dB).

        PT-BR: Gancho de grande escala: acoplamento direto [C,len(cols)] (dB) → acoplamento direto + RIS (dB).
        """
        cols = np.asarray(cols, dtype=np.int64)
        coupling_db = np.asarray(coupling_db, dtype=float)
        self.direct_db[:, cols] = coupling_db
        self.direct_lin[:, cols] = 10.0 ** (coupling_db / 10.0)
        self._ue_geometry(cols)
        if self.phases is None:
            self._configure(0)
        self._power(cols)
        ris = self.ris_lin[:, cols]
        return np.where(ris > 0.0, 10.0 * np.log10(self.direct_lin[:, cols] + ris), coupling_db)

    def begin_slot(self, slot: int) -> None:
        """Start-of-slot hook: new phases from the policy → recompute the changed UE columns.

        PT-BR: Gancho do início do slot: novas fases da política → recalcula as colunas de UE alteradas.
        """
        serving = np.asarray(self.sim.ues.serving_cell)
        if self._serving_seen is None or not np.array_equal(serving, self._serving_seen):
            self._serving_seen = serving.copy()
            self.version += 1
        changed = self._configure(slot)
        if changed is None or not changed.any():
            return
        cols = np.flatnonzero(changed)
        self._power(cols)
        self._write_links(cols)

    def _write_links(self, cols: Array) -> None:
        sim = self.sim
        L, info = sim.links, sim.info
        d = self.direct_lin[:, cols]
        ris = self.ris_lin[:, cols]
        # links without RIS power keep the direct coupling bit for bit / PT: enlaces sem potência RIS mantêm o
        # PT: acoplamento direto bit a bit
        coupling = np.where(ris > 0.0, 10.0 * np.log10(d + ris), self.direct_db[:, cols])
        rx_dbm = (sim.cells.tx_power_dbm - 10.0 * np.log10(info.n_rb))[:, None] + coupling
        L.coupling_db[:, cols] = coupling
        L.rx_rb_mw[:, cols] = 10.0 ** (rx_dbm / 10.0)
        sim._links_version += 1
        L.version = sim._links_version
        sim._update_geometry_sinr()

    def fading(self, fo: FadingOutput) -> FadingOutput:
        """Small-scale hook (SISO): ``g' = (1−s)·g + s``, ``s = η K/(K+1)`` (``ris.md`` §3.4).

        PT-BR: Gancho de pequena escala (SISO): ``g' = (1−s)·g + s``, ``s = η K/(K+1)`` (``ris.md`` §3.4).
        """
        if self.cfg.small_scale == "shared" or fo.gain is None:
            return fo
        s = self._share()
        if not s.any():
            return fo
        g = np.asarray(fo.gain, dtype=float)
        if fo.is_sparse:
            assert fo.cells is not None and fo.ues is not None
            sk = s[np.asarray(fo.cells), np.asarray(fo.ues)][:, None]
            return dataclasses.replace(fo, gain=g * (1.0 - sk) + sk)
        s3 = s[:, :, None]
        return dataclasses.replace(fo, gain=g * (1.0 - s3) + s3)

    def _share(self) -> Array:
        ver = int(self.sim.links.version)
        if self._share_cache is not None and self._share_cache[0] == ver:
            return self._share_cache[1]
        tot = self.direct_lin + self.ris_lin
        eta = np.divide(self.ris_lin, tot, out=np.zeros_like(tot), where=tot > 0)
        k_db = self.cfg.rician_k_db
        los_frac = 1.0 if k_db is None else 10.0 ** (k_db / 10.0) / (1.0 + 10.0 ** (k_db / 10.0))
        s = eta * los_frac
        self._share_cache = (ver, s)
        return s

    # ------------------------------------------------------------------ results / resultados
    def serving_gain_db(self) -> Array:
        """[U] RIS gain on the serving link, ``10 log10((G_dir + G_ris) / G_dir)`` (dB).

        PT-BR: [U] ganho da RIS no enlace servidor, ``10 log10((G_dir + G_ris) / G_dir)`` (dB).
        """
        s = np.asarray(self.sim.ues.serving_cell)
        u = np.arange(self.n_ues)
        d = self.direct_lin[s, u]
        return 10.0 * np.log10((d + self.ris_lin[s, u]) / np.maximum(d, 1e-300))
