"""Interfaces v1 (``typing.Protocol``) of every component kind, plus the data classes that
flow through one slot of the simulation. The authoritative, human-readable reference is
``docs/INTERFACES.md``; detailed model behaviour is in ``docs/specs/*.md``.

Conventions (binding for every component)
-----------------------------------------
* Dimensions: ``C`` cells (= sectors), ``U`` UEs, ``B`` resource blocks (RBs), ``L`` layers,
  ``R``/``T`` receive/transmit antennas, ``K`` a selected subset (e.g. scheduled UEs),
  ``S`` CSI sub-bands. Link arrays are ``[C, U]`` (cell-major).
* All arrays are ``numpy.ndarray``; floats are ``float64`` unless stated otherwise. Arrays
  handed to a component may be read-only broadcast views (e.g. frequency-flat SINR as a
  ``[U,1]`` column broadcast to ``[U,B]``) — never write into inputs.
* Units are encoded in the name suffix: ``_m`` metres, ``_s`` seconds, ``_hz`` hertz,
  ``_deg`` degrees, ``_db`` decibel, ``_dbm`` dBm, ``_lin`` linear power ratio, ``_mw``
  milliwatt, ``_bits`` bits, ``_bps`` bit/s. **Data volumes are bits inside the simulator**
  (specs written in bytes are converted at the edge: ``bytes = bits / 8``).
* Angles follow the GCS of TR 38.901 §7.1: azimuth ``phi`` from +x, counter-clockwise;
  zenith ``theta`` from +z (``theta = 90 - elevation``). Positions ``[x, y, z]`` in metres.
* Randomness: methods that need it receive a ``numpy.random.Generator`` (one stream per
  purpose, :mod:`vektorran.core.rng`); never use global ``np.random``.
* Unscheduled/invalid integers are ``-1``; unscheduled floats are ``nan``.

Versioning: :data:`INTERFACE_VERSION` follows semantic versioning; additions bump the minor
version, incompatible changes the major one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from numpy.random import Generator

    from vektorran.core.state import LinkState

Array = np.ndarray

INTERFACE_VERSION = "1.3"


# ============================================================================ static info
@dataclass(frozen=True)
class PortLayout:
    """BS CSI-RS antenna-port layout of the Type I codebook (v1.2; TS 38.214 §5.2.2.2.1,
    Tab. 5.2.2.2.1-2). ``n1`` horizontal and ``n2`` vertical ports per polarization, ``o1``/``o2``
    DFT oversampling, ``n_pol`` polarizations (2 = cross-polarized ±45°).

    **Port order** (binding for ``H[...,R,T,...]`` of every fading component and for every
    precoder): ``t = pol·(n1·n2) + i1·n2 + i2`` (polarization slowest, vertical index fastest),
    i.e. the first half of the ports is the +45° slant. ``n_ports = n_pol·n1·n2 = SystemInfo.n_tx``.
    The 2-port codebook (Tab. 5.2.2.2.1-1) is ``PortLayout(1, 1, 1, 1, 2)``.
    """

    n1: int
    n2: int
    o1: int
    o2: int
    n_pol: int = 2

    @property
    def n_ports(self) -> int:
        return self.n_pol * self.n1 * self.n2


@dataclass(frozen=True)
class SystemInfo:
    """Static dimensions/parameters of one run (known after deployment)."""

    n_cells: int
    n_ues: int
    n_rb: int
    n_sites: int
    fc_hz: float
    bandwidth_hz: float
    numerology: int
    scs_hz: float
    slot_duration_s: float
    bs_tx_power_dbm: float
    noise_figure_db: float
    n_tx: int = 1
    n_rx: int = 1
    max_layers: int = 1
    symbols_per_slot: int = 14
    subcarriers_per_rb: int = 12
    #: N'_RE per PRB available to PDSCH (TS 38.214 §5.1.3.2; default 12·12 − 12 DMRS = 132).
    n_re_per_rb: int = 132
    #: Propagation scenario of TR 38.901 (``"uma"``, ``"umi"``, ``"rma"``, ``"inh_office"``, ...)
    #: or ``None``. Channel components use it when their own ``scenario`` parameter is unset (v1.1).
    scenario: str | None = None
    #: v1.2: port layout of the ``n_tx`` BS ports (``None`` for ``n_tx = 1``), see :class:`PortLayout`.
    ports: PortLayout | None = None
    #: v1.2: UE MIMO receiver assumed by the engine and by CSI models: ``"mmse"``, ``"zf"`` or ``"mrc"``.
    receiver: str = "mmse"
    #: v1.2: True when the engine runs the MIMO path (``phy.mimo.mode``; ``max_layers>1`` or ``n_tx/n_rx>1``).
    mimo: bool = False

    @property
    def rb_bandwidth_hz(self) -> float:
        """Bandwidth of one RB (12 subcarriers, TS 38.211 §4.4.4.1)."""
        return self.subcarriers_per_rb * self.scs_hz

    @property
    def fc_ghz(self) -> float:
        return self.fc_hz / 1e9

    @property
    def noise_power_rb_dbm(self) -> float:
        """Thermal noise per RB: -174 dBm/Hz + 10log10(B_RB) + NF."""
        return -174.0 + 10.0 * np.log10(self.rb_bandwidth_hz) + self.noise_figure_db


@dataclass
class Layout:
    """Output of a ``deployment`` component (``DeploymentResult`` in ``deployment.md``).

    Required: ``cell_pos_m`` [C,3], ``cell_azimuth_deg`` [C] (bearing α of the boresight),
    ``cell_site`` [C] int (cell c = site·n_sectors + sector), ``ue_pos_m`` [U,3],
    ``ue_indoor`` [U] bool. Optional (``None`` = not modelled): ``cell_downtilt_deg`` [C]
    (mechanical β, positive down), ``site_pos_m`` [S,3], ``ue_in_car`` [U] bool, ``ue_floor``
    [U] int (1 = ground), ``ue_d2d_in_m`` [U], ``ue_o2i_high_loss`` [U] bool,
    ``wrap_offsets_m`` [W,2] (row 0 = (0,0); W>1 enables wrap-around geometry),
    ``area_polygon_m`` [V,2], ``ue_cell_hint`` [U], ``cell_tx_power_dbm`` [C].
    """

    cell_pos_m: Array
    cell_azimuth_deg: Array
    cell_site: Array
    ue_pos_m: Array
    ue_indoor: Array
    ue_cell_hint: Array | None = None
    cell_tx_power_dbm: Array | None = None
    cell_downtilt_deg: Array | None = None
    site_pos_m: Array | None = None
    ue_in_car: Array | None = None
    ue_floor: Array | None = None
    ue_d2d_in_m: Array | None = None
    ue_o2i_high_loss: Array | None = None
    wrap_offsets_m: Array | None = None
    area_polygon_m: Array | None = None

    @property
    def n_cells(self) -> int:
        return int(self.cell_pos_m.shape[0])

    @property
    def n_ues(self) -> int:
        return int(self.ue_pos_m.shape[0])

    def cell_orientation_deg(self) -> Array:
        """[C,3] orientation (α, β, γ) of TR 38.901 §7.1.3 (γ = 0)."""
        beta = self.cell_downtilt_deg if self.cell_downtilt_deg is not None else np.zeros(self.n_cells)
        return np.column_stack([self.cell_azimuth_deg, beta, np.zeros(self.n_cells)])


DeploymentResult = Layout


# ============================================================================ channel / phy data
@dataclass
class FadingOutput:
    """Output of ``fading.channel``. Exactly one of ``gain`` (linear power gain broadcastable
    to [C,U,B], mean 1) or ``H`` (complex [C,U,R,T,B], E‖H‖²_F = R·T) is set.

    Sparse form (v1.1): with ``cells`` and ``ues`` ([K] int) set, ``gain`` is [K,B] (or [K,1])
    for the links ``(cells[k], ues[k])`` and every other link has gain ``background`` (default
    1 = mean power). Pairs must be unique. The engine consumes it without building a dense
    [C,U,B] array; :meth:`dense` converts it (tests, plugins).
    """

    gain: Array | None = None
    H: Array | None = None
    includes_antenna_gain: bool = False
    normalized: bool = True
    cells: Array | None = None
    ues: Array | None = None
    background: float = 1.0

    @property
    def is_sparse(self) -> bool:
        return self.cells is not None

    def dense(self, n_cells: int, n_ues: int, n_rb: int) -> Array:
        """Gain as a dense [C,U,B'] array (B' = B, or 1 if frequency-flat)."""
        if self.gain is None:
            assert self.H is not None
            return np.mean(np.abs(self.H) ** 2, axis=(2, 3))
        g = np.asarray(self.gain)
        if not self.is_sparse:
            return g
        nb = g.shape[-1] if g.ndim == 2 else 1
        out = np.full((n_cells, n_ues, nb), self.background, dtype=g.dtype)
        out[np.asarray(self.cells), np.asarray(self.ues)] = g.reshape(-1, nb)
        return out


@dataclass
class ChannelMatrix:
    """Output of the optional v1.2 method ``fading.matrix`` (MIMO channel of the detailed links).

    ``cells``/``ues`` [K] int: the detailed links ``(cells[k], ues[k])`` (unique pairs; must contain
    the serving link of every UE, ``links.serving_cell``). ``H`` [K,R,T,B'] complex (B' = B, or 1 if
    frequency-flat): small-scale channel from the T = ``info.n_tx`` BS ports (order of
    :class:`PortLayout`) to the R = ``info.n_rx`` UE antennas, normalized ``E‖H_b‖²_F = R·T``;
    large scale (pathloss, shadowing, per-port antenna gain ``links.antenna_gain_db``) is **not**
    included unless ``includes_antenna_gain`` (then only pathloss/shadowing are applied by the engine
    — not supported in v1.2, must be False). Every other link is spatially white with mean power gain
    ``background`` per antenna pair. ``gain`` [K,B'] optional = ``‖H_b‖²_F/(R·T)`` (SISO-equivalent
    power; the engine computes it when ``None``). Arrays may be read-only; do not write.
    """

    cells: Array
    ues: Array
    H: Array
    gain: Array | None = None
    background: float = 1.0
    includes_antenna_gain: bool = False

    @property
    def n_links(self) -> int:
        return int(self.cells.shape[0])

    def siso_gain(self) -> Array:
        """[K,B'] SISO-equivalent power gain ``‖H_b‖²_F/(R·T)``."""
        if self.gain is not None:
            return np.asarray(self.gain)
        h = np.asarray(self.H)
        return np.mean(np.abs(h) ** 2, axis=(1, 2))


@dataclass
class SinrMeasurement:
    """Input of ``csi.measure``: per-RB post-receiver SINR of the serving link (linear).

    ``sinr_rb_lin`` [U,B] rank-1 SINR; ``sinr_layer_lin`` optional [U,B,L,...] per rank/PMI
    hypothesis (MIMO models); ``interference`` = ``"previous_slot"`` or ``"full_load"``;
    ``measured`` [U] bool — UEs that measure in this slot (all, unless the CSI model filters).

    v1.2 (MIMO path): ``h_white`` [U,B,R,T] complex = serving channel *whitened* by the
    noise-plus-interference of the measurement (spatially white, per RB): a precoder ``W`` [T,ν] with
    unit-norm columns and equal power per layer gives the per-layer MMSE SINR
    ``γ_l = 1/[(I + A^H A)^{-1}]_ll − 1`` with ``A = h_white·W/√ν``. ``sinr_rb_lin`` is then the
    single-port SISO-equivalent SINR ``‖h_white‖²_F / T`` (MRC over the R antennas, no precoding gain),
    so rank-1 CSI models keep working unchanged.
    """

    slot: int
    sinr_rb_lin: Array
    interference: str = "previous_slot"
    sinr_layer_lin: Array | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    h_white: Array | None = None
    measured: Array | None = None


@dataclass
class CsiReport:
    """CSI known at the gNB in a slot (``csi.available``), see ``csi_harq_la.md`` §3.

    ``cqi_wb`` [U] 0..15, ``cqi_sb`` [U,S], ``ri`` [U] ≥1, ``pmi`` [U] or [U,S] (-1 none),
    ``sinr_eff_db`` [U] (mode ``ideal_sinr``), ``sinr_rb_lin`` [U,B] (ideal per-RB SINR;
    research/Shannon modes), ``age_slots`` [U], ``valid`` [U] bool. Fields a model does not
    produce are ``None``.
    """

    ri: Array
    age_slots: Array
    valid: Array
    cqi_wb: Array | None = None
    cqi_sb: Array | None = None
    pmi: Array | None = None
    sinr_eff_db: Array | None = None
    sinr_rb_lin: Array | None = None
    subband_size_rb: int | None = None

    @property
    def n_ues(self) -> int:
        return int(self.ri.shape[0])


class RbEstimate(NamedTuple):
    """Per-RB view of the link adaptation (``la.rb_estimates``): ``sinr_db`` [U,B] (γ_adj =
    CSI estimate + OLLA offset), ``mcs`` [U,B] provisional MCS (-1 if not applicable),
    ``bits`` [U,B] bits per RB per slot (``bits_per_rb``)."""

    sinr_db: Array
    mcs: Array
    bits: Array


class LaDecision(NamedTuple):
    """Final per-UE choice: ``mcs`` [U] int16, ``tbs_bits`` [U] int64, ``modcod`` [U] int."""

    mcs: Array
    tbs_bits: Array
    modcod: Array


@dataclass
class RetxList:
    """Transport blocks waiting for retransmission (``harq.pending_retx``), [K] each;
    ``rbs`` [K,B] bool = RBs of the first transmission (for non-adaptive retx)."""

    ue: Array
    proc: Array
    tb_id: Array
    tbs_bits: Array
    mcs: Array
    modcod: Array
    layers: Array
    n_rb: Array
    rbs: Array
    rv: Array
    n_tx: Array
    t_first_tx: Array

    @classmethod
    def empty(cls, n_rb: int) -> RetxList:
        z = np.zeros(0, dtype=np.int64)
        return cls(z, z, z, z, z, z, z, z, np.zeros((0, n_rb), dtype=bool), z, z, z)

    @property
    def size(self) -> int:
        return int(self.ue.shape[0])


@dataclass
class HarqEvents:
    """Outcome of ``harq.feedback`` in a slot (all [K] arrays; bits are *payload* bits).

    ``acked_*``: TBs whose ACK reached the gNB → delivered to the traffic queue.
    ``failed_*``: TBs dropped after ``max_tx`` → lost (reason ``"harq"``).
    ``requeue_*``: TBs whose data must return to the head of the queue.
    ``fb_ue``, ``fb_ack``, ``fb_first_tx``: feedback delivered this slot (for OLLA).
    """

    acked_ue: Array
    acked_tb: Array
    acked_bits: Array
    failed_ue: Array
    failed_tb: Array
    failed_bits: Array
    requeue_ue: Array
    requeue_tb: Array
    requeue_bits: Array
    fb_ue: Array
    fb_ack: Array
    fb_first_tx: Array
    #: Optional [K] slot of the (last, successful) transmission of each ACKed TB (v1.1); the
    #: engine passes it to ``traffic.delivered(..., tx_slot=...)`` (delay without K1 latency).
    acked_tx_slot: Array | None = None

    @classmethod
    def empty(cls) -> HarqEvents:
        i, f, b = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
        return cls(i, i, f, i, i, f, i, i, f, i, b, b)


@dataclass
class QosArrays:
    """Per-UE QoS (TS 23.501 Table 5.7.4-1): ``five_qi``, ``priority``, ``pdb_s``, ``per``,
    ``gbr_bps``, ``is_gbr``, ``is_rt`` — all [U]. Optional (v1.1): ``pdb_slots`` [U] int (RAN
    PDB in slots, ``ceil``) and ``group`` [U] int (traffic group of a mixture, 0 otherwise)."""

    five_qi: Array
    priority: Array
    pdb_s: Array
    per: Array
    gbr_bps: Array
    is_gbr: Array
    is_rt: Array
    pdb_slots: Array | None = None
    group: Array | None = None

    @classmethod
    def default(cls, n_ues: int) -> QosArrays:
        """5QI 9 (non-GBR, priority 90, PDB 300 ms, PER 1e-6) for everybody."""
        return cls(
            five_qi=np.full(n_ues, 9, dtype=np.int16),
            priority=np.full(n_ues, 90, dtype=np.int16),
            pdb_s=np.full(n_ues, 0.3),
            per=np.full(n_ues, 1e-6),
            gbr_bps=np.zeros(n_ues),
            is_gbr=np.zeros(n_ues, dtype=bool),
            is_rt=np.zeros(n_ues, dtype=bool),
            group=np.zeros(n_ues, dtype=np.int32),
        )


@dataclass
class HoEvents:
    """Handover events of a slot ([K] arrays + ``kind`` list: ho|pingpong|rlf|reestablish)."""

    ue: Array
    source: Array
    target: Array
    t_trigger: Array
    t_exec: Array
    kind: list[str] = field(default_factory=list)

    @classmethod
    def empty(cls) -> HoEvents:
        z = np.zeros(0, dtype=np.int64)
        return cls(z, z, z, z, z, [])


# ============================================================================ MAC data
@dataclass
class Allocation:
    """Output of a ``scheduler`` for one slot (downlink).

    rb_owner [C,B] int32: UE owning RB b in cell c, or -1. The owner must be served by c.
    mcs [U] int16 (-1 unscheduled / not applicable), modcod [U] (link-abstraction curve id,
    -1), layers [U] int8 (0 unscheduled), tbs_bits [U] int64, is_retx [U] bool,
    harq_proc [U] (-1 = let HARQ pick), tb_id [U] (-1 = new TB; retx carry their id).
    Optional: ``rb_users`` [C,B,K] (MU-MIMO/NOMA), ``power_frac`` [C,B,K], ``precoder``,
    ``debug`` dict.

    v1.2 MU-MIMO: ``rb_users`` [C,B,K] int32 lists every UE co-scheduled on RB b of cell c (-1 =
    empty slot, ``rb_users[...,0] == rb_owner``); each listed UE is served by c and transmits
    ``layers[u]`` layers there. ``ue_rb_mask``/``n_rb`` take it into account. The RB power is split
    equally over all layers of all co-scheduled UEs.
    """

    rb_owner: Array
    mcs: Array
    layers: Array
    tbs_bits: Array
    is_retx: Array
    modcod: Array | None = None
    harq_proc: Array | None = None
    tb_id: Array | None = None
    rb_users: Array | None = None
    power_frac: Array | None = None
    precoder: Any = None
    debug: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n_u = self.mcs.shape[0]
        if self.modcod is None:
            self.modcod = np.asarray(self.mcs, dtype=np.int32).copy()
        if self.harq_proc is None:
            self.harq_proc = np.full(n_u, -1, dtype=np.int32)
        if self.tb_id is None:
            self.tb_id = np.full(n_u, -1, dtype=np.int64)

    @classmethod
    def empty(cls, n_cells: int, n_ues: int, n_rb: int) -> Allocation:
        return cls(
            rb_owner=np.full((n_cells, n_rb), -1, dtype=np.int32),
            mcs=np.full(n_ues, -1, dtype=np.int16),
            layers=np.zeros(n_ues, dtype=np.int8),
            tbs_bits=np.zeros(n_ues, dtype=np.int64),
            is_retx=np.zeros(n_ues, dtype=bool),
        )

    @property
    def n_ues(self) -> int:
        return int(self.mcs.shape[0])

    def n_rb(self) -> Array:
        """[U] number of RBs per UE (MU-MIMO co-scheduled RBs included, v1.2)."""
        if self.rb_users is not None:
            ru = np.asarray(self.rb_users)
            owners = ru[ru >= 0]
        else:
            owners = self.rb_owner[self.rb_owner >= 0]
        return np.bincount(owners, minlength=self.n_ues).astype(np.int32)

    def ue_rb_mask(self, serving_cell: Array) -> Array:
        """[U,B] bool — RB ``b`` is allocated to UE ``u`` (in its serving cell; v1.2: also as a
        co-scheduled MU-MIMO user in ``rb_users``)."""
        u = np.arange(serving_cell.shape[0], dtype=np.int32)
        if self.rb_users is None:
            return self.rb_owner[serving_cell] == u[:, None]
        ru = np.asarray(self.rb_users)[serving_cell]  # [U,B,K]
        return np.any(ru == u[:, None, None], axis=2) | (self.rb_owner[serving_cell] == u[:, None])

    def cell_active(self) -> Array:
        """[C,B] bool — the cell transmits on RB ``b``."""
        return self.rb_owner >= 0


@dataclass
class SlotContext:
    """Everything a scheduler (or RL agent) may look at in slot ``slot`` (read-only).

    First-class fields (``schedulers.md`` §1, internal units bits):
    serving_cell [U]; eligible_base [U] (attached, not in HO interruption); csi
    (:class:`CsiReport`); sinr_est_db [U,B] (γ_adj from the LA); mcs_rb [U,B] provisional
    MCS; bits_per_rb [U,B] bits/RB/slot; rate_rb_bps [U,B] = bits_per_rb / slot;
    avg_tput_bps [U] EWMA kept by the framework; wideband_sinr_db [U]; buffer_bits [U]
    (``inf`` = full buffer); hol_delay_s [U]; deadline_remaining_s [U] (``inf`` = none);
    qos (:class:`QosArrays`); harq_free [U]; retx (:class:`RetxList`); rng (scheduler
    stream); link_adaptation / link_abstraction (configured components).
    ``action`` (v1.1) is the first-class slot for an external decision (RL agent / LLM): e.g.
    scores [U] or [U,B] for ``score``, weights [F] or [U,F] for ``weighted``; ``None`` = none.
    ``extra`` is reserved for plugins.
    """

    slot: int
    t_s: float
    info: SystemInfo
    serving_cell: Array
    eligible_base: Array
    csi: CsiReport
    sinr_est_db: Array
    mcs_rb: Array
    bits_per_rb: Array
    rate_rb_bps: Array
    avg_tput_bps: Array
    wideband_sinr_db: Array
    buffer_bits: Array
    hol_delay_s: Array
    deadline_remaining_s: Array
    qos: QosArrays
    harq_free: Array
    retx: RetxList
    rng: Generator
    link_adaptation: LinkAdaptation
    link_abstraction: LinkAbstraction
    extra: dict[str, Any] = field(default_factory=dict)
    action: Any = None

    @property
    def n_ues(self) -> int:
        return int(self.serving_cell.shape[0])

    @property
    def buffer_bytes(self) -> Array:
        """Buffer in bytes (edge conversion for byte-based specs)."""
        return self.buffer_bits / 8.0

    @property
    def csi_sinr_lin(self) -> Array | None:
        return self.csi.sinr_rb_lin

    def eligible(self) -> Array:
        """[U] bool — may receive a *new* TB: base-eligible, data queued, HARQ process free."""
        return self.eligible_base & (self.buffer_bits > 0) & self.harq_free

    def cell_ues(self) -> list[Array]:
        """UE indices per cell (computed on demand)."""
        order = np.argsort(self.serving_cell, kind="stable")
        counts = np.bincount(self.serving_cell, minlength=self.info.n_cells)
        return np.split(order, np.cumsum(counts)[:-1])

    def est_rate_rb_bps(self) -> Array:
        """Compatibility alias of :attr:`rate_rb_bps`."""
        return self.rate_rb_bps


@dataclass
class SlotReport:
    """Result of ``Simulator.step()``.

    ``ue`` dict of [U] arrays, always: ``serving_cell``, ``n_rb``, ``scheduled``, ``mcs``,
    ``layers``, ``tbs_bits``, ``is_retx``, ``ack`` (decoded this slot), ``bler``,
    ``served_bits`` (payload bits whose ACK reached the gNB this slot), ``buffer_bits``,
    ``sinr_eff_db`` (nan if unscheduled), ``wideband_sinr_db``, ``avg_tput_bps``, ``group``
    (traffic group, v1.1).
    ``cell`` dict of [C] arrays: ``rb_used``, ``served_bits``. ``extra``: e.g.
    ``"harq_events"``, ``"ho_events"``.
    """

    slot: int
    t_s: float
    ue: dict[str, Array]
    cell: dict[str, Array]
    allocation: Allocation
    extra: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Array:
        if key in self.ue:
            return self.ue[key]
        return self.cell[key]


# ============================================================================ protocols
@runtime_checkable
class Deployment(Protocol):
    """kind ``deployment`` (``deployment.md``)."""

    def place(self, rng: Generator) -> Layout:
        """Return the :class:`Layout`; deterministic given ``rng``."""
        ...


@runtime_checkable
class Mobility(Protocol):
    """kind ``mobility`` (``mobility.md``). Horizontal movement only (vel[:,2] = 0). The
    engine accumulates the distance moved per UE and refreshes the large scale of a UE once
    it exceeds ``simulation.ls_update_distance_m``. ``self.layout`` (bound by the engine)
    gives the area/wrap offsets."""

    def init_velocity(self, ue_pos_m: Array, rng: Generator) -> Array:
        """Initial velocities [U,3] in m/s (may be non-zero for static UEs: virtual Doppler)."""
        ...

    def update(self, ue_pos_m: Array, ue_vel_mps: Array, dt_s: float, rng: Generator) -> tuple[Array, Array]:
        """Advance ``dt_s``; return ``(ue_pos_m [U,3], ue_vel_mps [U,3])``. Return the input
        position array object itself when nothing moved (fast path)."""
        ...


@runtime_checkable
class Los(Protocol):
    """kind ``los`` (``pathloss_los.md`` §2.1). Optional ``sample(prob, rng, cell_site) -> bool[C,U]``;
    by default the engine draws one U(0,1) per (site, UE) so co-sited cells share LOS."""

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        """d2d_m [C,U] (outdoor part), h_bs_m [C], h_ut_m [U], indoor [U] -> prob [C,U]."""
        ...


@runtime_checkable
class Pathloss(Protocol):
    """kind ``pathloss`` (``pathloss_los.md`` §2.2). Optional ``sigma_sf_db(d2d, los, indoor)``."""

    def compute(
        self,
        d2d_m: Array,
        d3d_m: Array,
        h_bs_m: Array,
        h_ut_m: Array,
        fc_ghz: float,
        los: Array,
        *,
        rng: Generator | None = None,
        indoor: Array | None = None,
        d2d_in_m: Array | None = None,
        o2i_high_loss: Array | None = None,
        in_car: Array | None = None,
        ue_idx: Array | None = None,
        cell_site: Array | None = None,
    ) -> Array:
        """[C,U] inputs (h_bs [C], h_ut and UE flags [U]) -> pl_db [C,U] (>0, includes O2I).

        v1.1: ``ue_idx`` [U] global UE indices of the columns and ``cell_site`` [C] let a model
        keep per-UE / per-(site, UE) random parts (h_E, O2I) fixed across partial updates
        (stateless hash RNG keyed by them). The engine only passes keywords a model accepts."""
        ...


@runtime_checkable
class Shadowing(Protocol):
    """kind ``shadowing`` (``shadowing.md``). Sign convention of TR 38.901: **positive sf_db =
    more received power** (the engine applies ``PL - SF``). Cell positions/sites come from
    ``self.layout``; ``ue_idx`` are the UE columns being (re)computed."""

    def sample(
        self,
        ue_pos_m: Array,
        los: Array,
        rng: Generator,
        *,
        ue_idx: Array | None = None,
        indoor: Array | None = None,
        floor: Array | None = None,
        cell_site: Array | None = None,
    ) -> Array:
        """ue_pos_m [U',3], los [C,U'] -> sf_db [C,U']."""
        ...


@runtime_checkable
class Fading(Protocol):
    """kind ``fading`` (``fading.md``)."""

    def channel(self, links: LinkState, t_s: float, rng: Generator) -> FadingOutput:
        """Small-scale channel at time ``t_s`` (``gain`` broadcastable to [C,U,B] or ``H``)."""
        ...


@runtime_checkable
class FadingMatrix(Protocol):
    """Optional v1.2 capability of kind ``fading`` (MIMO path of the engine).

    ``matrix(links, t_s, rng) -> ChannelMatrix`` with ``H`` [K,R,T,B'] for the detailed links
    (sparse, like :class:`FadingOutput`), R = ``info.n_rx``, T = ``info.n_tx`` in the port order of
    :class:`PortLayout` (``info.ports``). Called once per slot *instead of* ``channel`` when the
    engine runs the MIMO path; same time/rng semantics as ``channel`` (the ``"fading"`` stream).
    Components without it get the engine fallback (:class:`vektorran.core.mimo.SpatialFallback`):
    ``channel`` per-RB gains × a Kronecker-correlated spatial signature.
    """

    def matrix(self, links: LinkState, t_s: float, rng: Generator) -> ChannelMatrix: ...


@runtime_checkable
class Antenna(Protocol):
    """kind ``antenna`` (``antenna.md``)."""

    def gain_db(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array) -> Array:
        """GCS zenith/azimuth of the UE seen from each cell [C,U], cell orientation (α,β,γ)
        [C,3] -> directional gain in dBi [C,U]."""
        ...


@runtime_checkable
class Precoder(Protocol):
    """kind ``precoder`` (TS 38.214 §5.2.2.2)."""

    def weights(self, H: Array, csi: Any) -> Array:
        """H [...,R,T] complex -> W [...,T,L] with ‖W‖²_F = L.

        v1.2 (engine MIMO path): single-user precoders (``phy.precoder``) are called as
        ``weights(H, csi, ues=ues, layers=layers)`` (keywords passed when accepted) with ``H``
        [K,B,R,T] the slot's serving channel of the scheduled UEs ``ues`` [K] and ``layers`` [K];
        they return W [K,B',T,L_max] (B' = B or 1) with unit-norm columns for ``l < layers[k]`` and
        zero columns beyond. MU precoders (``phy.mimo.mu_precoder``) get ``H`` [G,N,T] = stacked
        effective channels (one row per stream of a co-scheduled group) and return [G,T,N] with
        unit-norm columns."""
        ...


@runtime_checkable
class Csi(Protocol):
    """kind ``csi`` (``csi_harq_la.md`` §3). Each slot the engine calls ``measure`` (step 5,
    with interference of the *previous* slot's allocations or full load) and then
    ``available``."""

    def measure(self, slot: int, meas: SinrMeasurement) -> None:
        """v1.1: models may accept ``rng=`` (keyword) to receive the ``"csi"`` stream."""
        ...

    def available(self, slot: int) -> CsiReport: ...


@runtime_checkable
class LinkAbstraction(Protocol):
    """kind ``link_abstraction`` (``link_abstraction.md`` §5)."""

    def effective_sinr(self, sinr_layer_lin: Array, mask: Array, modcod: Array) -> Array:
        """[U,B,L] linear SINR, [U,B,L] bool mask, modcod [U] -> sinr_eff_db [U] (nan if none).
        Must lie between min and max of the masked SINRs."""
        ...

    def bler(
        self,
        sinr_eff_db: Array,
        modcod: Array,
        n_re: Array,
        harq_state: Any = None,
        *,
        tbs_bits: Array | None = None,
        layers: Array | None = None,
    ) -> Array:
        """[K] -> BLER in [0,1], non-increasing in SINR. ``n_re`` = N_RE of the TB (one layer)."""
        ...

    def decode(self, p: Array, rng: Generator) -> Array:
        """ACK = ``rng.random(p.shape) >= p`` (always draw for every entry: common random numbers)."""
        ...


@runtime_checkable
class LinkAdaptation(Protocol):
    """kind ``link_adaptation`` (``csi_harq_la.md`` §5). Subclass
    :class:`vektorran.phy.la_base.LinkAdaptationBase` to get ``decide`` and ``offset_db``.
    Optional (v1.1): ``reset_offset(ue)`` — the engine calls it for UEs that changed serving
    cell (handover/re-association)."""

    def rb_estimates(self, csi: CsiReport, layers: Array) -> RbEstimate:
        """Per-RB γ_adj, provisional MCS and bits/RB/slot for the scheduler metrics."""
        ...

    def select(self, csi: CsiReport, rbs: Array, layers: Array) -> Array:
        """rbs [U,B] bool -> MCS [U] (-1 where no RB)."""
        ...

    def sinr_estimate_db(self, csi: CsiReport, rbs: Array) -> Array:
        """γ_est + Δ_OLLA [U] over the allocated RBs (nan where none)."""
        ...

    def tbs(self, mcs: Array, rbs: Array, layers: Array, csi: CsiReport) -> Array:
        """TBS in bits [U] (0 where no RB), non-decreasing in SINR."""
        ...

    def modcod(self, mcs: Array) -> Array:
        """MCS [U] -> modcod id [U] of the link abstraction curves (-1 passthrough)."""
        ...

    def update(self, ue: Array, ack: Array, first_tx: Array) -> None:
        """OLLA update with feedback [K] (only first transmissions move the offset)."""
        ...

    def decide(self, csi: CsiReport, rbs: Array, layers: Array) -> LaDecision:
        """select → tbs → modcod (provided by ``LinkAdaptationBase``)."""
        ...


@runtime_checkable
class Harq(Protocol):
    """kind ``harq`` (``csi_harq_la.md`` §4). Per-UE processes, K1 feedback delay, RV."""

    def free_process(self, slot: int) -> Array:
        """[U] bool — UE has a free process for a new TB."""
        ...

    def pending_retx(self, slot: int) -> RetxList: ...

    def register_tx(
        self,
        slot: int,
        ue: Array,
        proc: Array,
        tb_id: Array,
        tbs_bits: Array,
        payload_bits: Array,
        mcs: Array,
        rbs: Array,
        layers: Array,
        is_new: Array,
        modcod: Array | None = None,
    ) -> Array:
        """Register the [K] transmissions of the slot (proc -1 = pick); return procs [K].
        v1.1: ``modcod`` [K] link-abstraction curve ids (keyword; passed when accepted)."""
        ...

    def combine(self, ue: Array, proc: Array, sinr_eff_db: Array) -> Array:
        """Soft combining: effective SINR [K] (dB) after combining with earlier attempts."""
        ...

    def feedback(self, slot: int, ue: Array, proc: Array, ack: Array) -> HarqEvents:
        """Record decode results [K]; return the events that mature in this slot."""
        ...


@runtime_checkable
class Scheduler(Protocol):
    """kind ``scheduler`` (``schedulers.md``). ``observe(report)`` (from ``Component``) is
    the spec's ``on_slot_end``. Most schedulers subclass
    :class:`vektorran.mac.base.MetricScheduler` and implement only ``metric(ctx)``."""

    def allocate(self, ctx: SlotContext) -> Allocation: ...


@runtime_checkable
class Traffic(Protocol):
    """kind ``traffic`` (``traffic_qos.md``): generator + per-UE FIFO queue. Data in flight
    (pulled for a TB, not yet ACKed) is *not* in ``buffer_bits``."""

    def arrive(self, slot: int, t_s: float, dt_s: float, rng: Generator) -> None:
        """Arrivals of the slot and deadline/overflow drops."""
        ...

    def buffer_bits(self) -> Array: ...

    def hol_delay_s(self, t_s: float) -> Array: ...

    def deadline_remaining_s(self, t_s: float) -> Array:
        """[U] time to the deadline of the head packet (``inf`` = none)."""
        ...

    def qos(self) -> QosArrays: ...

    def pull(self, bits: Array, slot: int, tb_id: Array) -> Array:
        """Take up to ``bits`` [U] from the head of each queue into TB ``tb_id`` [U]; return the
        payload bits [U] actually taken (≤ bits, ≤ buffer)."""
        ...

    def delivered(self, ue: Array, tb_id: Array, bits: Array, slot: int, tx_slot: Array | None = None) -> None:
        """ACKed TBs. v1.1: ``tx_slot`` [K] slot of the successful transmission (keyword,
        passed when the HARQ model provides it and the traffic model accepts it)."""
        ...

    def lost(self, ue: Array, tb_id: Array, bits: Array, slot: int, reason: str) -> None: ...

    def requeue(self, ue: Array, tb_id: Array, bits: Array, slot: int) -> None: ...

    def stats(self) -> dict[str, Array]:
        """Cumulative [U] stats: at least ``arrived_bits``, ``delivered_bits``, ``dropped_bits``,
        ``in_flight_bits``."""
        ...


@runtime_checkable
class Association(Protocol):
    """kind ``association`` (``rrm.md`` §2)."""

    def associate(self, rsrp_dbm: Array, sinr_wb_db: Array | None, cell_bias_db: Array, rng: Generator) -> Array:
        """RSRP [C,U] (per RE), full-load wideband SINR [C,U], CRE bias [C] -> serving [U]."""
        ...


@runtime_checkable
class Handover(Protocol):
    """kind ``handover`` (``rrm.md`` §2; the spec's ``reset(serving, rsrp)`` is ``start``
    because ``reset(info)`` is the common component lifecycle). Attributes ``serving`` [U]
    and ``interrupted`` [U] bool are read by the engine after every ``step``."""

    def start(self, serving: Array, rsrp_dbm: Array) -> None: ...

    def step(self, slot: int, rsrp_dbm: Array, sinr_serv_db: Array) -> HoEvents: ...


@runtime_checkable
class Metric(Protocol):
    """kind ``metric`` — observer accumulating statistics."""

    def on_slot(self, report: SlotReport) -> None: ...

    def summary(self) -> dict[str, float]:
        """Scalar results (``snake_case`` with unit suffix)."""
        ...


@runtime_checkable
class Observation(Protocol):
    """kind ``observation`` (``rl.md`` §5; extra ``[rl]``)."""

    def space(self, info: SystemInfo) -> Any: ...

    def observe(self, ctx: SlotContext, last_report: SlotReport | None) -> Any: ...


@runtime_checkable
class Action(Protocol):
    """kind ``action`` (``rl.md`` §4)."""

    def space(self, info: SystemInfo) -> Any: ...

    def mask(self, ctx: SlotContext) -> Array | None: ...

    def to_scheduler(self, action: Any, ctx: SlotContext) -> Any: ...


@runtime_checkable
class Reward(Protocol):
    """kind ``reward`` (``rl.md`` §6)."""

    def reward(self, report: SlotReport, prev: SlotReport | None, ctx: SlotContext | None) -> float: ...


# kind -> Protocol
KIND_PROTOCOLS: dict[str, type] = {
    "deployment": Deployment,
    "mobility": Mobility,
    "los": Los,
    "pathloss": Pathloss,
    "shadowing": Shadowing,
    "fading": Fading,
    "antenna": Antenna,
    "precoder": Precoder,
    "csi": Csi,
    "link_abstraction": LinkAbstraction,
    "link_adaptation": LinkAdaptation,
    "harq": Harq,
    "scheduler": Scheduler,
    "traffic": Traffic,
    "association": Association,
    "handover": Handover,
    "metric": Metric,
    "observation": Observation,
    "action": Action,
    "reward": Reward,
}

KINDS: tuple[str, ...] = tuple(KIND_PROTOCOLS)

#: Optional capabilities (v1.2): kind -> {method name: Protocol}. Not required by the registry;
#: the engine uses them when present and the contracts check them when implemented.
OPTIONAL_PROTOCOLS: dict[str, dict[str, type]] = {"fading": {"matrix": FadingMatrix}}


def required_methods(kind: str) -> list[str]:
    """Public method names a class of ``kind`` must define."""
    proto = KIND_PROTOCOLS[kind]
    return [n for n, v in vars(proto).items() if callable(v) and not n.startswith("_")]
