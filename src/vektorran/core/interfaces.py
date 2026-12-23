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
version, incompatible changes the major one. v1.5: :class:`Allocation` contract checked by the engine
(``docs/INTERFACES.md``, "Changes in v1.5"). v1.6: UL-only context fields grouped in :class:`UlInfo`
(``SlotContext.ul``); MIMO/UL paths moved to ``phy.mimo_path`` / ``uplink.path`` ("Changes in v1.6").
v1.7: component cards declare ``interface_version`` and ``capabilities``; lazy registry ("Changes in v1.7").

PT-BR: Interfaces v1 (``typing.Protocol``) de todo kind de componente, mais as classes de dados que fluem por um slot
da simulação. A referência legível e oficial é ``docs/INTERFACES.md``; o comportamento detalhado dos modelos
está em ``docs/specs/*.md``.

Convenções (obrigatórias para todo componente):

* Dimensões: ``C`` células (= setores), ``U`` UEs, ``B`` blocos de recurso (RBs), ``L`` camadas, ``R``/``T``
  antenas de recepção/transmissão, ``K`` um subconjunto selecionado (p.ex. UEs escalonados), ``S`` sub-bandas
  de CSI. Os arrays de enlace são ``[C, U]`` (célula primeiro).
* Todos os arrays são ``numpy.ndarray``; floats são ``float64`` salvo indicação contrária. Arrays entregues a
  um componente podem ser visões difundidas somente leitura (p.ex. SINR plana em frequência como uma coluna
  ``[U,1]`` difundida para ``[U,B]``) — nunca escreva nas entradas.
* As unidades ficam no sufixo do nome: ``_m`` metros, ``_s`` segundos, ``_hz`` hertz, ``_deg`` graus, ``_db``
  decibel, ``_dbm`` dBm, ``_lin`` razão de potência linear, ``_mw`` miliwatt, ``_bits`` bits, ``_bps`` bit/s.
  **Volumes de dados são bits dentro do simulador** (specs escritas em bytes são convertidas na borda:
  ``bytes = bits / 8``).
* Os ângulos seguem o GCS da TR 38.901 §7.1: azimute ``phi`` a partir de +x, sentido anti-horário; zênite
  ``theta`` a partir de +z (``theta = 90 - elevation``). Posições ``[x, y, z]`` em metros.
* Aleatoriedade: métodos que precisam dela recebem um ``numpy.random.Generator`` (um stream por finalidade,
  :mod:`vektorran.core.rng`); nunca use o ``np.random`` global.
* Inteiros não escalonados/inválidos são ``-1``; floats não escalonados são ``nan``.

Versionamento: :data:`INTERFACE_VERSION` segue versionamento semântico; adições incrementam a versão minor,
mudanças incompatíveis a major. v1.5: contrato de :class:`Allocation` verificado pelo motor
(``docs/INTERFACES.md``, "Mudanças na v1.5"). v1.6: campos de contexto só de UL agrupados em :class:`UlInfo`
(``SlotContext.ul``); caminhos MIMO/UL movidos para ``phy.mimo_path`` / ``uplink.path`` ("Mudanças na v1.6").
v1.7: as fichas de componente declaram ``interface_version`` e ``capabilities``; registry preguiçoso ("Mudanças na
v1.7").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from numpy.random import Generator

    from vektorran.core.state import LinkState

Array = np.ndarray

INTERFACE_VERSION = "1.7"


# ============================================================================ static info / informação estática
@dataclass(frozen=True)
class PortLayout:
    """BS CSI-RS antenna-port layout of the Type I codebook (v1.2; TS 38.214 §5.2.2.2.1,
    Tab. 5.2.2.2.1-2). ``n1`` horizontal and ``n2`` vertical ports per polarization, ``o1``/``o2``
    DFT oversampling, ``n_pol`` polarizations (2 = cross-polarized ±45°).

    **Port order** (binding for ``H[...,R,T,...]`` of every fading component and for every
    precoder): ``t = pol·(n1·n2) + i1·n2 + i2`` (polarization slowest, vertical index fastest),
    i.e. the first half of the ports is the +45° slant. ``n_ports = n_pol·n1·n2 = SystemInfo.n_tx``.
    The 2-port codebook (Tab. 5.2.2.2.1-1) is ``PortLayout(1, 1, 1, 1, 2)``.

    PT-BR: Layout de portas de antena CSI-RS da BS do codebook Type I (v1.2; TS 38.214 §5.2.2.2.1, Tab. 5.2.2.2.1-2).
    ``n1`` portas horizontais e ``n2`` verticais por polarização, ``o1``/``o2`` sobreamostragem DFT, ``n_pol``
    polarizações (2 = polarização cruzada ±45°).

    **Ordem das portas** (obrigatória para o ``H[...,R,T,...]`` de todo componente de desvanecimento e para todo
    precoder): ``t = pol·(n1·n2) + i1·n2 + i2`` (polarização varia mais devagar, índice vertical mais rápido), isto
    é, a primeira metade das portas é a polarização inclinada de +45°. ``n_ports = n_pol·n1·n2 = SystemInfo.n_tx``.
    O codebook de 2 portas (Tab. 5.2.2.2.1-1) é ``PortLayout(1, 1, 1, 1, 2)``.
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
    """Static dimensions/parameters of one run (known after deployment).

    PT-BR: Dimensões/parâmetros estáticos de uma execução (conhecidos após a implantação).
    """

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
    # PT: N'_RE por PRB disponível ao PDSCH (TS 38.214 §5.1.3.2; default 12·12 − 12 DMRS = 132).
    n_re_per_rb: int = 132
    #: Propagation scenario of TR 38.901 (``"uma"``, ``"umi"``, ``"rma"``, ``"inh_office"``, ...)
    #: or ``None``. Channel components use it when their own ``scenario`` parameter is unset (v1.1).
    # PT: Cenário de propagação da TR 38.901 (``"uma"``, ``"umi"``, ``"rma"``, ``"inh_office"``, ...) ou ``None``. Os
    # componentes de canal o usam quando o seu próprio parâmetro ``scenario`` não está definido (v1.1).
    scenario: str | None = None
    #: v1.2: port layout of the ``n_tx`` BS ports (``None`` for ``n_tx = 1``), see :class:`PortLayout`.
    # PT: v1.2: layout das ``n_tx`` portas da BS (``None`` para ``n_tx = 1``), ver :class:`PortLayout`.
    ports: PortLayout | None = None
    #: v1.2: UE MIMO receiver assumed by the engine and by CSI models: ``"mmse"``, ``"zf"`` or ``"mrc"``.
    # PT: v1.2: receptor MIMO do UE suposto pelo motor e pelos modelos de CSI: ``"mmse"``, ``"zf"`` ou ``"mrc"``.
    receiver: str = "mmse"
    #: v1.2: True when the engine runs the MIMO path (``phy.mimo.mode``; ``max_layers>1`` or ``n_tx/n_rx>1``).
    # PT: v1.2: True quando o motor roda o caminho MIMO (``phy.mimo.mode``; ``max_layers>1`` ou ``n_tx/n_rx>1``).
    mimo: bool = False

    @property
    def rb_bandwidth_hz(self) -> float:
        """Bandwidth of one RB (12 subcarriers, TS 38.211 §4.4.4.1).

        PT-BR: Largura de banda de um RB (12 subportadoras, TS 38.211 §4.4.4.1).
        """
        return self.subcarriers_per_rb * self.scs_hz

    @property
    def fc_ghz(self) -> float:
        return self.fc_hz / 1e9

    @property
    def noise_power_rb_dbm(self) -> float:
        """Thermal noise per RB: -174 dBm/Hz + 10log10(B_RB) + NF.

        PT-BR: Ruído térmico por RB: -174 dBm/Hz + 10log10(B_RB) + NF.
        """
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

    PT-BR: Saída de um componente ``deployment`` (``DeploymentResult`` em ``deployment.md``).

    Obrigatórios: ``cell_pos_m`` [C,3], ``cell_azimuth_deg`` [C] (orientação α do apontamento), ``cell_site`` [C]
    int (célula c = sítio·n_sectors + setor), ``ue_pos_m`` [U,3], ``ue_indoor`` [U] bool. Opcionais (``None`` = não
    modelado): ``cell_downtilt_deg`` [C] (β mecânico, positivo para baixo), ``site_pos_m`` [S,3], ``ue_in_car``
    [U] bool, ``ue_floor`` [U] int (1 = térreo), ``ue_d2d_in_m`` [U], ``ue_o2i_high_loss`` [U] bool,
    ``wrap_offsets_m`` [W,2] (linha 0 = (0,0); W>1 habilita a geometria com wrap-around), ``area_polygon_m`` [V,2],
    ``ue_cell_hint`` [U], ``cell_tx_power_dbm`` [C].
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
        """[C,3] orientation (α, β, γ) of TR 38.901 §7.1.3 (γ = 0).

        PT-BR: [C,3] orientação (α, β, γ) da TR 38.901 §7.1.3 (γ = 0).
        """
        beta = self.cell_downtilt_deg if self.cell_downtilt_deg is not None else np.zeros(self.n_cells)
        return np.column_stack([self.cell_azimuth_deg, beta, np.zeros(self.n_cells)])


DeploymentResult = Layout


# ============================================================================ channel / phy data / dados de canal / phy
@dataclass
class FadingOutput:
    """Output of ``fading.channel``. Exactly one of ``gain`` (linear power gain broadcastable
    to [C,U,B], mean 1) or ``H`` (complex [C,U,R,T,B], E‖H‖²_F = R·T) is set.

    Sparse form (v1.1): with ``cells`` and ``ues`` ([K] int) set, ``gain`` is [K,B] (or [K,1])
    for the links ``(cells[k], ues[k])`` and every other link has gain ``background`` (default
    1 = mean power). Pairs must be unique. The engine consumes it without building a dense
    [C,U,B] array; :meth:`dense` converts it (tests, plugins).

    PT-BR: Saída de ``fading.channel``. Exatamente um entre ``gain`` (ganho de potência linear difundível para [C,U,B],
    média 1) ou ``H`` (complexo [C,U,R,T,B], E‖H‖²_F = R·T) é definido.

    Forma esparsa (v1.1): com ``cells`` e ``ues`` ([K] int) definidos, ``gain`` é [K,B] (ou [K,1]) para os enlaces
    ``(cells[k], ues[k])`` e todo outro enlace tem ganho ``background`` (default 1 = potência média). Os pares devem
    ser únicos. O motor a consome sem montar um array denso [C,U,B]; :meth:`dense` a converte (testes, plugins).

    v1.5: ``selection_version`` (optional int) identifies the set of detailed links ``(cells, ues)``;
    a component that re-selects links in place must change it. With ``None`` the engine keys its
    sparse-link cache on the identity of the ``cells`` array (it keeps a reference, so the key cannot
    be recycled by the garbage collector): return a new array whenever the selection changes.

    PT-BR (v1.5): ``selection_version`` (int opcional) identifica o conjunto de enlaces detalhados
    ``(cells, ues)``; um componente que reseleciona enlaces no lugar deve alterá-lo. Com ``None`` o motor
    indexa o cache de enlaces esparsos pela identidade do array ``cells`` (guardando uma referência, de modo
    que a chave não pode ser reciclada pelo coletor de lixo): devolva um array novo sempre que a seleção
    mudar.
    """

    gain: Array | None = None
    H: Array | None = None
    includes_antenna_gain: bool = False
    normalized: bool = True
    cells: Array | None = None
    ues: Array | None = None
    background: float = 1.0
    selection_version: int | None = None

    @property
    def is_sparse(self) -> bool:
        return self.cells is not None

    def dense(self, n_cells: int, n_ues: int, n_rb: int) -> Array:
        """Gain as a dense [C,U,B'] array (B' = B, or 1 if frequency-flat).

        PT-BR: Ganho como array denso [C,U,B'] (B' = B, ou 1 se plano em frequência).
        """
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

    PT-BR: Saída do método opcional v1.2 ``fading.matrix`` (canal MIMO dos enlaces detalhados).

    ``cells``/``ues`` [K] int: os enlaces detalhados ``(cells[k], ues[k])`` (pares únicos; devem conter o enlace
    servidor de todo UE, ``links.serving_cell``). ``H`` [K,R,T,B'] complexo (B' = B, ou 1 se plano em frequência):
    canal de pequena escala das T = ``info.n_tx`` portas da BS (ordem de :class:`PortLayout`) para as R =
    ``info.n_rx`` antenas do UE, normalizado ``E‖H_b‖²_F = R·T``; a grande escala (perda de percurso, sombreamento,
    ganho de antena por porta ``links.antenna_gain_db``) **não** está incluída, a menos que
    ``includes_antenna_gain`` (então só perda de percurso/sombreamento são aplicados pelo motor — não suportado na
    v1.2, deve ser False). Todo outro enlace é espacialmente branco com ganho de potência médio ``background`` por
    par de antenas. ``gain`` [K,B'] opcional = ``‖H_b‖²_F/(R·T)`` (potência SISO equivalente; o motor a calcula
    quando ``None``). Os arrays podem ser somente leitura; não escreva.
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
        """[K,B'] SISO-equivalent power gain ``‖H_b‖²_F/(R·T)``.

        PT-BR: [K,B'] ganho de potência SISO equivalente ``‖H_b‖²_F/(R·T)``.
        """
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

    PT-BR: Entrada de ``csi.measure``: SINR pós-receptor por RB do enlace servidor (linear).

    ``sinr_rb_lin`` [U,B] SINR de rank 1; ``sinr_layer_lin`` opcional [U,B,L,...] por hipótese de rank/PMI (modelos
    MIMO); ``interference`` = ``"previous_slot"`` ou ``"full_load"``; ``measured`` [U] bool — UEs que medem neste
    slot (todos, a menos que o modelo de CSI filtre).

    v1.2 (caminho MIMO): ``h_white`` [U,B,R,T] complexo = canal servidor *branqueado* pelo ruído mais interferência
    da medição (espacialmente branco, por RB): um precoder ``W`` [T,ν] com colunas de norma unitária e potência
    igual por camada dá a SINR MMSE por camada ``γ_l = 1/[(I + A^H A)^{-1}]_ll − 1`` com ``A = h_white·W/√ν``.
    ``sinr_rb_lin`` é então a SINR SISO equivalente de porta única ``‖h_white‖²_F / T`` (MRC sobre as R antenas,
    sem ganho de precodificação), de modo que modelos de CSI de rank 1 continuam funcionando sem alteração.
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

    PT-BR: CSI conhecida no gNB num slot (``csi.available``), ver ``csi_harq_la.md`` §3.

    ``cqi_wb`` [U] 0..15, ``cqi_sb`` [U,S], ``ri`` [U] ≥1, ``pmi`` [U] ou [U,S] (-1 nenhum), ``sinr_eff_db`` [U]
    (modo ``ideal_sinr``), ``sinr_rb_lin`` [U,B] (SINR ideal por RB; modos de pesquisa/Shannon), ``age_slots``
    [U], ``valid`` [U] bool. Campos que um modelo não produz são ``None``.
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
    ``bits`` [U,B] bits per RB per slot (``bits_per_rb``).

    PT-BR: Visão por RB da adaptação de enlace (``la.rb_estimates``): ``sinr_db`` [U,B] (γ_adj = estimativa da CSI +
    offset do OLLA), ``mcs`` [U,B] MCS provisório (-1 se não se aplica), ``bits`` [U,B] bits por RB por slot
    (``bits_per_rb``).
    """

    sinr_db: Array
    mcs: Array
    bits: Array


class LaDecision(NamedTuple):
    """Final per-UE choice: ``mcs`` [U] int16, ``tbs_bits`` [U] int64, ``modcod`` [U] int.

    PT-BR: Escolha final por UE: ``mcs`` [U] int16, ``tbs_bits`` [U] int64, ``modcod`` [U] int.
    """

    mcs: Array
    tbs_bits: Array
    modcod: Array


@dataclass
class RetxList:
    """Transport blocks waiting for retransmission (``harq.pending_retx``), [K] each;
    ``rbs`` [K,B] bool = RBs of the first transmission (for non-adaptive retx).

    PT-BR: Transport blocks aguardando retransmissão (``harq.pending_retx``), [K] cada; ``rbs`` [K,B] bool = RBs da
    primeira transmissão (para retx não adaptativa).
    """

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

    PT-BR: Resultado de ``harq.feedback`` num slot (todos arrays [K]; os bits são bits de *payload*).

    ``acked_*``: TBs cujo ACK chegou ao gNB → entregues à fila de tráfego. ``failed_*``: TBs descartados após
    ``max_tx`` → perdidos (motivo ``"harq"``). ``requeue_*``: TBs cujos dados devem voltar ao início da fila.
    ``fb_ue``, ``fb_ack``, ``fb_first_tx``: feedback entregue neste slot (para o OLLA).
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
    # PT: [K] opcional, slot da (última, bem-sucedida) transmissão de cada TB com ACK (v1.1); o motor o passa a
    # ``traffic.delivered(..., tx_slot=...)`` (atraso sem a latência K1).
    acked_tx_slot: Array | None = None

    @classmethod
    def empty(cls) -> HarqEvents:
        i, f, b = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
        return cls(i, i, f, i, i, f, i, i, f, i, b, b)


@dataclass
class QosArrays:
    """Per-UE QoS (TS 23.501 Table 5.7.4-1): ``five_qi``, ``priority``, ``pdb_s``, ``per``,
    ``gbr_bps``, ``is_gbr``, ``is_rt`` — all [U]. Optional (v1.1): ``pdb_slots`` [U] int (RAN
    PDB in slots, ``ceil``) and ``group`` [U] int (traffic group of a mixture, 0 otherwise).

    PT-BR: QoS por UE (TS 23.501 Tabela 5.7.4-1): ``five_qi``, ``priority``, ``pdb_s``, ``per``, ``gbr_bps``,
    ``is_gbr``,
    ``is_rt`` — todos [U]. Opcionais (v1.1): ``pdb_slots`` [U] int (PDB da RAN em slots, ``ceil``) e ``group`` [U]
    int (grupo de tráfego de uma mistura, 0 caso contrário).
    """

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
        """5QI 9 (non-GBR, priority 90, PDB 300 ms, PER 1e-6) for everybody.

        PT-BR: 5QI 9 (non-GBR, prioridade 90, PDB 300 ms, PER 1e-6) para todos.
        """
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
    """Handover events of a slot ([K] arrays + ``kind`` list: ho|pingpong|rlf|reestablish).

    PT-BR: Eventos de handover de um slot (arrays [K] + lista ``kind``: ho|pingpong|rlf|reestablish).
    """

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


# ============================================================================ MAC data / dados de MAC
class AllocationError(ValueError):
    """v1.5: an :class:`Allocation` violates the contract checked by the engine (shapes, ranges,
    MCS, layers, TBS, retransmissions). Subclass of ``ValueError``, so v1.4 ``except ValueError``
    handlers keep working.

    PT-BR: v1.5: uma :class:`Allocation` viola o contrato verificado pelo motor (formas, faixas, MCS,
    camadas, TBS, retransmissões). Subclasse de ``ValueError``, então os tratadores ``except ValueError``
    da v1.4 continuam valendo.
    """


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

    v1.5 contract (checked by the engine in ``end_slot``, see
    :func:`vektorran.core.engine.validate_allocation`): ``modcod`` is optional — when omitted it is ``-1``
    and the engine derives it as ``link_adaptation.modcod(mcs)`` for every scheduled UE with ``mcs >= 0``
    (up to v1.4 it silently became a copy of ``mcs``, which is the wrong curve for every MCS table). For
    a new TB, ``mcs`` must be in the LA's MCS table, ``modcod`` (if given) must equal ``modcod(mcs)``
    and, when ``mcs >= 0``, ``tbs_bits`` may not exceed ``link_adaptation.tbs(mcs, rbs, layers, csi)`` (TS 38.214
    §5.1.3.2). A scheduled UE has ``1 <= layers <= max_layers``; an unscheduled one has
    ``tbs_bits == 0``; a retransmission must match a pending ``RetxList`` entry (same UE, ``tb_id`` if
    given, and ``tbs_bits``). Violations raise :class:`AllocationError` (``Simulator.allocation_check =
    "strict"``, the default) or have the TBS/modcod corrected (``"clamp"``).

    PT-BR: Saída de um ``scheduler`` para um slot (downlink).

    rb_owner [C,B] int32: UE dono do RB b na célula c, ou -1. O dono deve ser servido por c. mcs [U] int16 (-1 não
    escalonado / não se aplica), modcod [U] (id de curva da abstração de enlace, -1), layers [U] int8 (0 não
    escalonado), tbs_bits [U] int64, is_retx [U] bool, harq_proc [U] (-1 = o HARQ escolhe), tb_id [U] (-1 = TB
    novo; retx levam o seu id). Opcionais: ``rb_users`` [C,B,K] (MU-MIMO/NOMA), ``power_frac`` [C,B,K],
    ``precoder``, dict ``debug``.

    MU-MIMO v1.2: ``rb_users`` [C,B,K] int32 lista todo UE co-escalonado no RB b da célula c (-1 = posição vazia,
    ``rb_users[...,0] == rb_owner``); cada UE listado é servido por c e transmite ``layers[u]`` camadas ali.
    ``ue_rb_mask``/``n_rb`` levam isso em conta. A potência do RB é dividida igualmente entre todas as camadas de
    todos os UEs co-escalonados.

    Contrato v1.5 (verificado pelo motor em ``end_slot``, ver
    :func:`vektorran.core.engine.validate_allocation`): ``modcod`` é opcional — quando omitido vale ``-1`` e
    o motor o deriva como ``link_adaptation.modcod(mcs)`` para todo UE escalonado com ``mcs >= 0`` (até a
    v1.4 ele virava em silêncio uma cópia de ``mcs``, que é a curva errada para toda tabela MCS). Para um TB
    novo, ``mcs`` deve estar na tabela MCS da LA, ``modcod`` (se dado) deve ser igual a ``modcod(mcs)`` e,
    quando ``mcs >= 0``, ``tbs_bits`` não pode passar de ``link_adaptation.tbs(mcs, rbs, layers, csi)``
    (TS 38.214 §5.1.3.2).
    Um UE escalonado tem ``1 <= layers <= max_layers``; um não escalonado tem ``tbs_bits == 0``; uma
    retransmissão deve casar com uma entrada pendente da ``RetxList`` (mesmo UE, ``tb_id`` se dado, e
    ``tbs_bits``). Violações levantam :class:`AllocationError` (``Simulator.allocation_check = "strict"``,
    o padrão) ou têm o TBS/modcod corrigido (``"clamp"``).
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
            # v1.5: "unknown" (-1), resolved by the engine from mcs + the LA's MCS table; never a copy of mcs
            # PT: v1.5: "desconhecido" (-1), resolvido pelo motor a partir do mcs e da tabela MCS da LA; nunca
            # uma cópia do mcs
            self.modcod = np.full(n_u, -1, dtype=np.int32)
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
        """[U] number of RBs per UE (MU-MIMO co-scheduled RBs included, v1.2).

        PT-BR: [U] número de RBs por UE (RBs co-escalonados em MU-MIMO incluídos, v1.2).
        """
        if self.rb_users is not None:
            ru = np.asarray(self.rb_users)
            owners = ru[ru >= 0]
        else:
            owners = self.rb_owner[self.rb_owner >= 0]
        return np.bincount(owners, minlength=self.n_ues).astype(np.int32)

    def ue_rb_mask(self, serving_cell: Array) -> Array:
        """[U,B] bool — RB ``b`` is allocated to UE ``u`` (in its serving cell; v1.2: also as a
        co-scheduled MU-MIMO user in ``rb_users``).

        PT-BR: [U,B] bool — o RB ``b`` está alocado ao UE ``u`` (na sua célula servidora; v1.2: também como usuário
        MU-MIMO
        co-escalonado em ``rb_users``).
        """
        u = np.arange(serving_cell.shape[0], dtype=np.int32)
        if self.rb_users is None:
            return self.rb_owner[serving_cell] == u[:, None]
        ru = np.asarray(self.rb_users)[serving_cell]  # [U,B,K]
        return np.any(ru == u[:, None, None], axis=2) | (self.rb_owner[serving_cell] == u[:, None])

    def cell_active(self) -> Array:
        """[C,B] bool — the cell transmits on RB ``b``.

        PT-BR: [C,B] bool — a célula transmite no RB ``b``.
        """
        return self.rb_owner >= 0


@dataclass(frozen=True)
class UlInfo:
    """v1.6: uplink-only part of a :class:`SlotContext` (``ctx.ul``; ``None`` in a DL context).

    ``phr_db`` [U] power headroom known at the gNB (TS 38.213 §7.7, TS 38.321 §6.1.3.8);
    ``bsr_bits`` [U] buffer reported by the last usable BSR, before the PHR cap of ``buffer_bits``.

    PT-BR: v1.6: parte só de uplink de um :class:`SlotContext` (``ctx.ul``; ``None`` num contexto de DL).

    ``phr_db`` [U] headroom de potência conhecido no gNB (TS 38.213 §7.7, TS 38.321 §6.1.3.8); ``bsr_bits`` [U]
    buffer informado pelo último BSR utilizável, antes do limite por PHR de ``buffer_bits``.
    """

    phr_db: Array | None = None
    bsr_bits: Array | None = None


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

    PT-BR: Tudo o que um escalonador (ou agente de RL) pode olhar no slot ``slot`` (somente leitura).

    Campos de primeira classe (``schedulers.md`` §1, unidades internas em bits): serving_cell [U]; eligible_base
    [U] (conectado, fora de interrupção de HO); csi (:class:`CsiReport`); sinr_est_db [U,B] (γ_adj da LA); mcs_rb
    [U,B] MCS provisório; bits_per_rb [U,B] bits/RB/slot; rate_rb_bps [U,B] = bits_per_rb / slot; avg_tput_bps [U]
    EWMA mantida pelo framework; wideband_sinr_db [U]; buffer_bits [U] (``inf`` = full buffer); hol_delay_s [U];
    deadline_remaining_s [U] (``inf`` = nenhum); qos (:class:`QosArrays`); harq_free [U]; retx (:class:`RetxList`);
    rng (stream do escalonador); link_adaptation / link_abstraction (componentes configurados). ``action`` (v1.1) é
    a posição de primeira classe para uma decisão externa (agente de RL / LLM): p.ex. scores [U] ou [U,B] para
    ``score``, pesos [F] ou [U,F] para ``weighted``; ``None`` = nenhuma. ``extra`` é reservado para plugins.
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
    #: v1.4: link of this context, ``"dl"`` (PDSCH) or ``"ul"`` (PUSCH, ``docs/specs/uplink.md``).
    # PT: v1.4: enlace deste contexto, ``"dl"`` (PDSCH) ou ``"ul"`` (PUSCH, ``docs/specs/uplink.md``).
    link: str = "dl"
    #: v1.4 (UL only): power headroom [U] dB known at the gNB (TS 38.213 §7.7, TS 38.321 §6.1.3.8); ``None`` in DL.
    # PT: v1.4 (só UL): headroom de potência [U] dB conhecido no gNB (TS 38.213 §7.7, TS 38.321 §6.1.3.8); ``None``
    # no DL.
    phr_db: Array | None = None
    #: v1.4 (UL only): buffer [U] bits reported by the last usable BSR, before the PHR cap of ``buffer_bits``.
    # PT: v1.4 (só UL): buffer [U] bits informado pelo último BSR utilizável, antes do limite por PHR de
    # ``buffer_bits``.
    bsr_bits: Array | None = None
    #: v1.6: UL-only fields grouped (:class:`UlInfo`); ``None`` in DL. The flat ``phr_db`` / ``bsr_bits``
    #: above stay as aliases: either form given at construction fills the other.
    # PT: v1.6: campos só de UL agrupados (:class:`UlInfo`); ``None`` no DL. Os campos planos ``phr_db`` /
    # ``bsr_bits`` acima continuam como aliases: qualquer das formas dada na construção preenche a outra.
    ul: UlInfo | None = None

    def __post_init__(self) -> None:
        if self.ul is not None:
            if self.phr_db is None:
                self.phr_db = self.ul.phr_db
            if self.bsr_bits is None:
                self.bsr_bits = self.ul.bsr_bits
        elif self.phr_db is not None or self.bsr_bits is not None:
            self.ul = UlInfo(phr_db=self.phr_db, bsr_bits=self.bsr_bits)

    @property
    def n_ues(self) -> int:
        return int(self.serving_cell.shape[0])

    @property
    def buffer_bytes(self) -> Array:
        """Buffer in bytes (edge conversion for byte-based specs).

        PT-BR: Buffer em bytes (conversão na borda para specs baseadas em bytes).
        """
        return self.buffer_bits / 8.0

    @property
    def csi_sinr_lin(self) -> Array | None:
        return self.csi.sinr_rb_lin

    def eligible(self) -> Array:
        """[U] bool — may receive a *new* TB: base-eligible, data queued, HARQ process free.

        PT-BR: [U] bool — pode receber um TB *novo*: elegível na base, com dados na fila, processo HARQ livre.
        """
        return self.eligible_base & (self.buffer_bits > 0) & self.harq_free

    def cell_ues(self) -> list[Array]:
        """UE indices per cell (computed on demand).

        PT-BR: Índices de UE por célula (calculados sob demanda).
        """
        order = np.argsort(self.serving_cell, kind="stable")
        counts = np.bincount(self.serving_cell, minlength=self.info.n_cells)
        return np.split(order, np.cumsum(counts)[:-1])

    def est_rate_rb_bps(self) -> Array:
        """Compatibility alias of :attr:`rate_rb_bps`.

        PT-BR: Alias de compatibilidade de :attr:`rate_rb_bps`.
        """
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

    PT-BR: Resultado de ``Simulator.step()``.

    ``ue``: dict de arrays [U], sempre: ``serving_cell``, ``n_rb``, ``scheduled``, ``mcs``, ``layers``,
    ``tbs_bits``, ``is_retx``, ``ack`` (decodificado neste slot), ``bler``, ``served_bits`` (bits de payload cujo
    ACK chegou ao gNB neste slot), ``buffer_bits``, ``sinr_eff_db`` (nan se não escalonado), ``wideband_sinr_db``,
    ``avg_tput_bps``, ``group`` (grupo de tráfego, v1.1). ``cell``: dict de arrays [C]: ``rb_used``,
    ``served_bits``. ``extra``: p.ex. ``"harq_events"``, ``"ho_events"``.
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


# ============================================================================ protocols / protocolos
@runtime_checkable
class Deployment(Protocol):
    """kind ``deployment`` (``deployment.md``).

    PT-BR: kind ``deployment`` (``deployment.md``).
    """

    def place(self, rng: Generator) -> Layout:
        """Return the :class:`Layout`; deterministic given ``rng``.

        PT-BR: Devolve o :class:`Layout`; determinístico dado ``rng``.
        """
        ...


@runtime_checkable
class Mobility(Protocol):
    """kind ``mobility`` (``mobility.md``). Horizontal movement only (vel[:,2] = 0). The
    engine accumulates the distance moved per UE and refreshes the large scale of a UE once
    it exceeds ``simulation.ls_update_distance_m``. ``self.layout`` (bound by the engine)
    gives the area/wrap offsets.

    PT-BR: kind ``mobility`` (``mobility.md``). Só movimento horizontal (vel[:,2] = 0). O motor acumula a distância
    percorrida por UE e atualiza a grande escala de um UE quando ela excede ``simulation.ls_update_distance_m``.
    ``self.layout`` (vinculado pelo motor) dá a área/deslocamentos de wrap.
    """

    def init_velocity(self, ue_pos_m: Array, rng: Generator) -> Array:
        """Initial velocities [U,3] in m/s (may be non-zero for static UEs: virtual Doppler).

        PT-BR: Velocidades iniciais [U,3] em m/s (podem ser não nulas para UEs estáticos: Doppler virtual).
        """
        ...

    def update(self, ue_pos_m: Array, ue_vel_mps: Array, dt_s: float, rng: Generator) -> tuple[Array, Array]:
        """Advance ``dt_s``; return ``(ue_pos_m [U,3], ue_vel_mps [U,3])``. Return the input
        position array object itself when nothing moved (fast path).

        PT-BR: Avança ``dt_s``; devolve ``(ue_pos_m [U,3], ue_vel_mps [U,3])``. Devolva o próprio objeto de array de
        posição
        de entrada quando nada se moveu (caminho rápido).
        """
        ...


@runtime_checkable
class Los(Protocol):
    """kind ``los`` (``pathloss_los.md`` §2.1). Optional ``sample(prob, rng, cell_site) -> bool[C,U]``;
    by default the engine draws one U(0,1) per (site, UE) so co-sited cells share LOS.

    PT-BR: kind ``los`` (``pathloss_los.md`` §2.1). ``sample(prob, rng, cell_site) -> bool[C,U]`` opcional; por default
    o
    motor sorteia um U(0,1) por (sítio, UE), então células co-localizadas compartilham o LOS.
    """

    def p_los(self, d2d_m: Array, h_bs_m: Array, h_ut_m: Array, indoor: Array) -> Array:
        """d2d_m [C,U] (outdoor part), h_bs_m [C], h_ut_m [U], indoor [U] -> prob [C,U].

        PT-BR: d2d_m [C,U] (parte externa), h_bs_m [C], h_ut_m [U], indoor [U] -> prob [C,U].
        """
        ...


@runtime_checkable
class Pathloss(Protocol):
    """kind ``pathloss`` (``pathloss_los.md`` §2.2). Optional ``sigma_sf_db(d2d, los, indoor)``.

    PT-BR: kind ``pathloss`` (``pathloss_los.md`` §2.2). ``sigma_sf_db(d2d, los, indoor)`` opcional.
    """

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
        (stateless hash RNG keyed by them). The engine only passes keywords a model accepts.

        PT-BR: Entradas [C,U] (h_bs [C], h_ut e flags de UE [U]) -> pl_db [C,U] (>0, inclui O2I).

        v1.1: ``ue_idx`` [U] índices globais de UE das colunas e ``cell_site`` [C] permitem que um modelo mantenha
        partes
        aleatórias por UE / por (sítio, UE) (h_E, O2I) fixas entre atualizações parciais (RNG por hash sem estado
        indexado por eles). O motor só passa as palavras-chave que um modelo aceita.
        """
        ...


@runtime_checkable
class Shadowing(Protocol):
    """kind ``shadowing`` (``shadowing.md``). Sign convention of TR 38.901: **positive sf_db =
    more received power** (the engine applies ``PL - SF``). Cell positions/sites come from
    ``self.layout``; ``ue_idx`` are the UE columns being (re)computed.

    PT-BR: kind ``shadowing`` (``shadowing.md``). Convenção de sinal da TR 38.901: **sf_db positivo = mais potência
    recebida** (o motor aplica ``PL - SF``). Posições/sítios das células vêm de ``self.layout``; ``ue_idx`` são as
    colunas de UE sendo (re)calculadas.
    """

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
        """ue_pos_m [U',3], los [C,U'] -> sf_db [C,U'].

        PT-BR: ue_pos_m [U',3], los [C,U'] -> sf_db [C,U'].
        """
        ...


@runtime_checkable
class Fading(Protocol):
    """kind ``fading`` (``fading.md``).

    PT-BR: kind ``fading`` (``fading.md``).
    """

    def channel(self, links: LinkState, t_s: float, rng: Generator) -> FadingOutput:
        """Small-scale channel at time ``t_s`` (``gain`` broadcastable to [C,U,B] or ``H``).

        PT-BR: Canal de pequena escala no instante ``t_s`` (``gain`` difundível para [C,U,B] ou ``H``).
        """
        ...


@runtime_checkable
class FadingMatrix(Protocol):
    """Optional v1.2 capability of kind ``fading`` (MIMO path of the engine).

    ``matrix(links, t_s, rng) -> ChannelMatrix`` with ``H`` [K,R,T,B'] for the detailed links
    (sparse, like :class:`FadingOutput`), R = ``info.n_rx``, T = ``info.n_tx`` in the port order of
    :class:`PortLayout` (``info.ports``). Called once per slot *instead of* ``channel`` when the
    engine runs the MIMO path; same time/rng semantics as ``channel`` (the ``"fading"`` stream).
    Components without it get the engine fallback (:class:`vektorran.phy.mimo_path.SpatialFallback`):
    ``channel`` per-RB gains × a Kronecker-correlated spatial signature.

    PT-BR: Capacidade opcional v1.2 do kind ``fading`` (caminho MIMO do motor).

    ``matrix(links, t_s, rng) -> ChannelMatrix`` com ``H`` [K,R,T,B'] para os enlaces detalhados (esparso, como
    :class:`FadingOutput`), R = ``info.n_rx``, T = ``info.n_tx`` na ordem de portas de :class:`PortLayout`
    (``info.ports``). Chamado uma vez por slot *em vez de* ``channel`` quando o motor roda o caminho MIMO; mesma
    semântica de tempo/rng que ``channel`` (o stream ``"fading"``). Componentes sem ele recebem o fallback do motor
    (:class:`vektorran.phy.mimo_path.SpatialFallback`): ganhos por RB de ``channel`` × uma assinatura espacial com
    correlação de Kronecker.
    """

    def matrix(self, links: LinkState, t_s: float, rng: Generator) -> ChannelMatrix: ...


@runtime_checkable
class Antenna(Protocol):
    """kind ``antenna`` (``antenna.md``).

    PT-BR: kind ``antenna`` (``antenna.md``).
    """

    def gain_db(self, theta_deg: Array, phi_deg: Array, orientation_deg: Array) -> Array:
        """GCS zenith/azimuth of the UE seen from each cell [C,U], cell orientation (α,β,γ)
        [C,3] -> directional gain in dBi [C,U].

        PT-BR: Zênite/azimute GCS do UE visto de cada célula [C,U], orientação da célula (α,β,γ) [C,3] -> ganho
        direcional em
        dBi [C,U].
        """
        ...


@runtime_checkable
class Precoder(Protocol):
    """kind ``precoder`` (TS 38.214 §5.2.2.2).

    PT-BR: kind ``precoder`` (TS 38.214 §5.2.2.2).
    """

    def weights(self, H: Array, csi: Any) -> Array:
        """H [...,R,T] complex -> W [...,T,L] with ‖W‖²_F = L.

        v1.2 (engine MIMO path): single-user precoders (``phy.precoder``) are called as
        ``weights(H, csi, ues=ues, layers=layers)`` (keywords passed when accepted) with ``H``
        [K,B,R,T] the slot's serving channel of the scheduled UEs ``ues`` [K] and ``layers`` [K];
        they return W [K,B',T,L_max] (B' = B or 1) with unit-norm columns for ``l < layers[k]`` and
        zero columns beyond. MU precoders (``phy.mimo.mu_precoder``) get ``H`` [G,N,T] = stacked
        effective channels (one row per stream of a co-scheduled group) and return [G,T,N] with
        unit-norm columns.

        PT-BR: H [...,R,T] complexo -> W [...,T,L] com ‖W‖²_F = L.

        v1.2 (caminho MIMO do motor): precoders monousuário (``phy.precoder``) são chamados como
        ``weights(H, csi, ues=ues, layers=layers)`` (palavras-chave passadas quando aceitas) com ``H`` [K,B,R,T] o canal
        servidor do slot dos UEs escalonados ``ues`` [K] e ``layers`` [K]; eles devolvem W [K,B',T,L_max] (B' = B ou 1)
        com colunas de norma unitária para ``l < layers[k]`` e colunas zero além disso. Precoders MU
        (``phy.mimo.mu_precoder``) recebem ``H`` [G,N,T] = canais efetivos empilhados (uma linha por fluxo de um grupo
        co-escalonado) e devolvem [G,T,N] com colunas de norma unitária.
        """
        ...


@runtime_checkable
class Csi(Protocol):
    """kind ``csi`` (``csi_harq_la.md`` §3). Each slot the engine calls ``measure`` (step 5,
    with interference of the *previous* slot's allocations or full load) and then
    ``available``.

    PT-BR: kind ``csi`` (``csi_harq_la.md`` §3). A cada slot o motor chama ``measure`` (passo 5, com a interferência das
    alocações do slot *anterior* ou plena carga) e depois ``available``.
    """

    def measure(self, slot: int, meas: SinrMeasurement) -> None:
        """v1.1: models may accept ``rng=`` (keyword) to receive the ``"csi"`` stream.

        PT-BR: v1.1: os modelos podem aceitar ``rng=`` (palavra-chave) para receber o stream ``"csi"``.
        """
        ...

    def available(self, slot: int) -> CsiReport: ...


@runtime_checkable
class CsiPredictor(Protocol):
    """kind ``csi_predictor`` (``csi_prediction.md`` §4): forecasts the CSI at the time of use
    from the reports delivered so far. Used by ``csi/predictive`` between ``csi.available`` and
    the link adaptation. ``x`` is a real (dB / CQI) or complex (channel coefficient) feature
    matrix [K,F]; the predictor keeps its own per-UE history.

    PT-BR: kind ``csi_predictor`` (``csi_prediction.md`` §4): prevê a CSI no instante de uso a partir dos reports
    entregues até agora. Usado por ``csi/predictive`` entre ``csi.available`` e a adaptação de enlace. ``x`` é uma
    matriz de features [K,F] real (dB / CQI) ou complexa (coeficientes de canal); o preditor mantém o seu próprio
    histórico por UE.
    """

    def update(self, ue: Array, t_meas: Array, x: Array) -> None: ...

    def predict(self, ue: Array, t_target: Array | int) -> Array: ...

    def forget(self, ue: Array) -> None: ...


@runtime_checkable
class LinkAbstraction(Protocol):
    """kind ``link_abstraction`` (``link_abstraction.md`` §5).

    PT-BR: kind ``link_abstraction`` (``link_abstraction.md`` §5).
    """

    def effective_sinr(self, sinr_layer_lin: Array, mask: Array, modcod: Array) -> Array:
        """[U,B,L] linear SINR, [U,B,L] bool mask, modcod [U] -> sinr_eff_db [U] (nan if none).
        Must lie between min and max of the masked SINRs.

        PT-BR: SINR linear [U,B,L], máscara bool [U,B,L], modcod [U] -> sinr_eff_db [U] (nan se nenhuma). Deve ficar
        entre o
        mínimo e o máximo das SINRs mascaradas.
        """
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
        """[K] -> BLER in [0,1], non-increasing in SINR. ``n_re`` = N_RE of the TB (one layer).

        PT-BR: [K] -> BLER em [0,1], não crescente em SINR. ``n_re`` = N_RE do TB (uma camada).
        """
        ...

    def decode(self, p: Array, rng: Generator) -> Array:
        """ACK = ``rng.random(p.shape) >= p`` (always draw for every entry: common random numbers).

        PT-BR: ACK = ``rng.random(p.shape) >= p`` (sempre sorteie para toda entrada: números aleatórios comuns).
        """
        ...


@runtime_checkable
class LinkAdaptation(Protocol):
    """kind ``link_adaptation`` (``csi_harq_la.md`` §5). Subclass
    :class:`vektorran.phy.la_base.LinkAdaptationBase` to get ``decide`` and ``offset_db``.
    Optional (v1.1): ``reset_offset(ue)`` — the engine calls it for UEs that changed serving
    cell (handover/re-association).

    PT-BR: kind ``link_adaptation`` (``csi_harq_la.md`` §5). Herde de :class:`vektorran.phy.la_base.LinkAdaptationBase`
    para ganhar ``decide`` e ``offset_db``. Opcional (v1.1): ``reset_offset(ue)`` — o motor o chama para UEs que
    mudaram de célula servidora (handover/reassociação).
    """

    def rb_estimates(self, csi: CsiReport, layers: Array) -> RbEstimate:
        """Per-RB γ_adj, provisional MCS and bits/RB/slot for the scheduler metrics.

        PT-BR: γ_adj por RB, MCS provisório e bits/RB/slot para as métricas do escalonador.
        """
        ...

    def select(self, csi: CsiReport, rbs: Array, layers: Array) -> Array:
        """rbs [U,B] bool -> MCS [U] (-1 where no RB).

        PT-BR: rbs [U,B] bool -> MCS [U] (-1 onde não há RB).
        """
        ...

    def sinr_estimate_db(self, csi: CsiReport, rbs: Array) -> Array:
        """γ_est + Δ_OLLA [U] over the allocated RBs (nan where none).

        PT-BR: γ_est + Δ_OLLA [U] sobre os RBs alocados (nan onde não há).
        """
        ...

    def tbs(self, mcs: Array, rbs: Array, layers: Array, csi: CsiReport) -> Array:
        """TBS in bits [U] (0 where no RB), non-decreasing in SINR.

        PT-BR: TBS em bits [U] (0 onde não há RB), não decrescente em SINR.
        """
        ...

    def modcod(self, mcs: Array) -> Array:
        """MCS [U] -> modcod id [U] of the link abstraction curves (-1 passthrough).

        PT-BR: MCS [U] -> id de modcod [U] das curvas da abstração de enlace (-1 passa direto).
        """
        ...

    def update(self, ue: Array, ack: Array, first_tx: Array) -> None:
        """OLLA update with feedback [K] (only first transmissions move the offset).

        PT-BR: Atualização do OLLA com feedback [K] (só as primeiras transmissões movem o offset).
        """
        ...

    def decide(self, csi: CsiReport, rbs: Array, layers: Array) -> LaDecision:
        """select → tbs → modcod (provided by ``LinkAdaptationBase``).

        PT-BR: select → tbs → modcod (fornecido por ``LinkAdaptationBase``).
        """
        ...


@runtime_checkable
class Harq(Protocol):
    """kind ``harq`` (``csi_harq_la.md`` §4). Per-UE processes, K1 feedback delay, RV.

    PT-BR: kind ``harq`` (``csi_harq_la.md`` §4). Processos por UE, atraso de feedback K1, RV.
    """

    def free_process(self, slot: int) -> Array:
        """[U] bool — UE has a free process for a new TB.

        PT-BR: [U] bool — o UE tem um processo livre para um TB novo.
        """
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
        v1.1: ``modcod`` [K] link-abstraction curve ids (keyword; passed when accepted).

        PT-BR: Registra as [K] transmissões do slot (proc -1 = escolher); devolve os procs [K]. v1.1: ``modcod`` [K] ids
        de
        curva da abstração de enlace (palavra-chave; passada quando aceita).
        """
        ...

    def combine(self, ue: Array, proc: Array, sinr_eff_db: Array) -> Array:
        """Soft combining: effective SINR [K] (dB) after combining with earlier attempts.

        PT-BR: Combinação suave: SINR efetiva [K] (dB) após combinar com as tentativas anteriores.
        """
        ...

    def feedback(self, slot: int, ue: Array, proc: Array, ack: Array) -> HarqEvents:
        """Record decode results [K]; return the events that mature in this slot.

        PT-BR: Registra os resultados de decodificação [K]; devolve os eventos que amadurecem neste slot.
        """
        ...


@runtime_checkable
class Scheduler(Protocol):
    """kind ``scheduler`` (``schedulers.md``). ``observe(report)`` (from ``Component``) is
    the spec's ``on_slot_end``. Most schedulers subclass
    :class:`vektorran.mac.base.MetricScheduler` and implement only ``metric(ctx)``.

    PT-BR: kind ``scheduler`` (``schedulers.md``). ``observe(report)`` (de ``Component``) é o ``on_slot_end`` da spec. A
    maioria dos escalonadores herda de :class:`vektorran.mac.base.MetricScheduler` e implementa só
    ``metric(ctx)``.
    """

    def allocate(self, ctx: SlotContext) -> Allocation: ...


@runtime_checkable
class Traffic(Protocol):
    """kind ``traffic`` (``traffic_qos.md``): generator + per-UE FIFO queue. Data in flight
    (pulled for a TB, not yet ACKed) is *not* in ``buffer_bits``.

    PT-BR: kind ``traffic`` (``traffic_qos.md``): gerador + fila FIFO por UE. Dados em trânsito (puxados para um TB,
    ainda
    sem ACK) *não* estão em ``buffer_bits``.
    """

    def arrive(self, slot: int, t_s: float, dt_s: float, rng: Generator) -> None:
        """Arrivals of the slot and deadline/overflow drops.

        PT-BR: Chegadas do slot e descartes por prazo/overflow.
        """
        ...

    def buffer_bits(self) -> Array: ...

    def hol_delay_s(self, t_s: float) -> Array: ...

    def deadline_remaining_s(self, t_s: float) -> Array:
        """[U] time to the deadline of the head packet (``inf`` = none).

        PT-BR: [U] tempo até o prazo do pacote de cabeça (``inf`` = nenhum).
        """
        ...

    def qos(self) -> QosArrays: ...

    def pull(self, bits: Array, slot: int, tb_id: Array) -> Array:
        """Take up to ``bits`` [U] from the head of each queue into TB ``tb_id`` [U]; return the
        payload bits [U] actually taken (≤ bits, ≤ buffer).

        PT-BR: Leva até ``bits`` [U] da cabeça de cada fila para o TB ``tb_id`` [U]; devolve os bits de payload [U]
        efetivamente levados (≤ bits, ≤ buffer).
        """
        ...

    def delivered(self, ue: Array, tb_id: Array, bits: Array, slot: int, tx_slot: Array | None = None) -> None:
        """ACKed TBs. v1.1: ``tx_slot`` [K] slot of the successful transmission (keyword,
        passed when the HARQ model provides it and the traffic model accepts it).

        PT-BR: TBs com ACK. v1.1: ``tx_slot`` [K] slot da transmissão bem-sucedida (palavra-chave, passada quando o
        modelo de
        HARQ a fornece e o modelo de tráfego a aceita).
        """
        ...

    def lost(self, ue: Array, tb_id: Array, bits: Array, slot: int, reason: str) -> None: ...

    def requeue(self, ue: Array, tb_id: Array, bits: Array, slot: int) -> None: ...

    def stats(self) -> dict[str, Array]:
        """Cumulative [U] stats: at least ``arrived_bits``, ``delivered_bits``, ``dropped_bits``,
        ``in_flight_bits``.

        PT-BR: Estatísticas acumuladas [U]: pelo menos ``arrived_bits``, ``delivered_bits``, ``dropped_bits``,
        ``in_flight_bits``.
        """
        ...


@runtime_checkable
class Association(Protocol):
    """kind ``association`` (``rrm.md`` §2).

    PT-BR: kind ``association`` (``rrm.md`` §2).
    """

    def associate(self, rsrp_dbm: Array, sinr_wb_db: Array | None, cell_bias_db: Array, rng: Generator) -> Array:
        """RSRP [C,U] (per RE), full-load wideband SINR [C,U], CRE bias [C] -> serving [U].

        PT-BR: RSRP [C,U] (por RE), SINR wideband a plena carga [C,U], bias CRE [C] -> servidora [U].
        """
        ...


@runtime_checkable
class Handover(Protocol):
    """kind ``handover`` (``rrm.md`` §2; the spec's ``reset(serving, rsrp)`` is ``start``
    because ``reset(info)`` is the common component lifecycle). Attributes ``serving`` [U]
    and ``interrupted`` [U] bool are read by the engine after every ``step``.

    PT-BR: kind ``handover`` (``rrm.md`` §2; o ``reset(serving, rsrp)`` da spec é ``start`` porque ``reset(info)`` é o
    ciclo de vida comum dos componentes). Os atributos ``serving`` [U] e ``interrupted`` [U] bool são lidos pelo
    motor após todo ``step``.
    """

    def start(self, serving: Array, rsrp_dbm: Array) -> None: ...

    def step(self, slot: int, rsrp_dbm: Array, sinr_serv_db: Array) -> HoEvents: ...


@runtime_checkable
class Metric(Protocol):
    """kind ``metric`` — observer accumulating statistics.

    PT-BR: kind ``metric`` — observador que acumula estatísticas.
    """

    def on_slot(self, report: SlotReport) -> None: ...

    def summary(self) -> dict[str, float]:
        """Scalar results (``snake_case`` with unit suffix).

        PT-BR: Resultados escalares (``snake_case`` com sufixo de unidade).
        """
        ...


@runtime_checkable
class Observation(Protocol):
    """kind ``observation`` (``rl.md`` §5; extra ``[rl]``).

    PT-BR: kind ``observation`` (``rl.md`` §5; extra ``[rl]``).
    """

    def space(self, info: SystemInfo) -> Any: ...

    def observe(self, ctx: SlotContext, last_report: SlotReport | None) -> Any: ...


@runtime_checkable
class Action(Protocol):
    """kind ``action`` (``rl.md`` §4).

    PT-BR: kind ``action`` (``rl.md`` §4).
    """

    def space(self, info: SystemInfo) -> Any: ...

    def mask(self, ctx: SlotContext) -> Array | None: ...

    def to_scheduler(self, action: Any, ctx: SlotContext) -> Any: ...


@runtime_checkable
class Reward(Protocol):
    """kind ``reward`` (``rl.md`` §6).

    PT-BR: kind ``reward`` (``rl.md`` §6).
    """

    def reward(self, report: SlotReport, prev: SlotReport | None, ctx: SlotContext | None) -> float: ...


@runtime_checkable
class UlPowerControl(Protocol):
    """kind ``ul_power_control`` (v1.4, ``uplink.md`` §3): PUSCH power control of every UE,
    TS 38.213 §7.1.1. ``pl_db`` [U] is the downlink pathloss estimate of the UE (dB, > 0).

    PT-BR: kind ``ul_power_control`` (v1.4, ``uplink.md`` §3): controle de potência do PUSCH de todo UE, TS 38.213
    §7.1.1. ``pl_db`` [U] é a estimativa de perda de percurso de downlink do UE (dB, > 0).
    """

    def psd_dbm(self, pl_db: Array) -> Array:
        """[U] requested power per PRB (open + closed loop), before the P_CMAX cap.

        PT-BR: [U] potência pedida por PRB (malha aberta + fechada), antes do limite P_CMAX.
        """
        ...

    def tx_power_dbm(self, pl_db: Array, n_rb: Array) -> Array:
        """[U] PUSCH power for ``n_rb`` [U] PRBs, capped at P_CMAX (``nan`` where ``n_rb = 0``).

        PT-BR: [U] potência do PUSCH para ``n_rb`` [U] PRBs, limitada a P_CMAX (``nan`` onde ``n_rb = 0``).
        """
        ...

    def headroom_db(self, pl_db: Array, n_rb: Array) -> Array:
        """[U] type-1 power headroom; ``n_rb = 0`` gives the virtual (reference-format) PH.

        PT-BR: [U] headroom de potência tipo 1; ``n_rb = 0`` dá o PH virtual (formato de referência).
        """
        ...

    def tpc(self, ue: Array, sinr_db: Array) -> None:
        """Closed loop: gNB TPC decision from the measured PUSCH SINR [K] of ``ue`` [K] (accumulated).

        PT-BR: Malha fechada: decisão de TPC do gNB a partir da SINR medida do PUSCH [K] de ``ue`` [K] (acumulada).
        """
        ...


@runtime_checkable
class Duplex(Protocol):
    """kind ``duplex`` (v1.4, ``uplink.md`` §8): which link may transmit in each slot.

    PT-BR: kind ``duplex`` (v1.4, ``uplink.md`` §8): qual enlace pode transmitir em cada slot.
    """

    def slot_type(self, slot: int) -> str:
        """``"D"``, ``"U"`` or ``"S"`` (FDD: ``"F"``, both links).

        PT-BR: ``"D"``, ``"U"`` ou ``"S"`` (FDD: ``"F"``, os dois enlaces).
        """
        ...

    def dl_active(self, slot: int) -> bool: ...

    def ul_active(self, slot: int) -> bool: ...


@runtime_checkable
class Bsr(Protocol):
    """kind ``bsr`` (v1.4, ``uplink.md`` §7): what the gNB knows of every UE buffer.

    PT-BR: kind ``bsr`` (v1.4, ``uplink.md`` §7): o que o gNB sabe do buffer de todo UE.
    """

    def update(self, slot: int, buffer_bits: Array) -> None:
        """UE side: actual buffers [U] at the start of ``slot`` (triggers, SR, report delivery).

        PT-BR: Lado do UE: buffers reais [U] no início do ``slot`` (gatilhos, SR, entrega dos reports).
        """
        ...

    def known_bits(self, slot: int) -> Array:
        """[U] buffer the gNB believes each UE has (``inf`` = unbounded report).

        PT-BR: [U] buffer que o gNB acredita que cada UE tem (``inf`` = report sem limite).
        """
        ...

    def granted(self, ue: Array, bits: Array) -> None:
        """gNB side: new-data grants of the slot (decrement of the known buffer).

        PT-BR: Lado do gNB: grants de dados novos do slot (decremento do buffer conhecido).
        """
        ...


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
    "csi_predictor": CsiPredictor,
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
    # v1.4 uplink (docs/specs/uplink.md)
    # PT: v1.4 uplink (docs/specs/uplink.md)
    "ul_power_control": UlPowerControl,
    "duplex": Duplex,
    "bsr": Bsr,
}

KINDS: tuple[str, ...] = tuple(KIND_PROTOCOLS)

#: Optional capabilities (v1.2): kind -> {method name: Protocol}. Not required by the registry;
#: the engine uses them when present and the contracts check them when implemented.
# PT: Capacidades opcionais (v1.2): kind -> {nome do método: Protocol}. Não exigidas pelo registry; o motor as usa
# quando presentes e os contratos as verificam quando implementadas.
OPTIONAL_PROTOCOLS: dict[str, dict[str, type]] = {"fading": {"matrix": FadingMatrix}}


def required_methods(kind: str) -> list[str]:
    """Public method names a class of ``kind`` must define.

    PT-BR: Nomes de métodos públicos que uma classe de ``kind`` deve definir.
    """
    proto = KIND_PROTOCOLS[kind]
    return [n for n, v in vars(proto).items() if callable(v) and not n.startswith("_")]
