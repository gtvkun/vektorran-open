"""Static information of a run: port layout, system info and the deployment layout.

PT-BR: Informação estática de uma execução: layout de portas, informação do sistema e layout da implantação.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vektorran.core.interfaces.base import Array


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
    pré-codificador): ``t = pol·(n1·n2) + i1·n2 + i2`` (polarização varia mais devagar, índice vertical mais rápido),
    isto é, a primeira metade das portas é a polarização inclinada de +45°. ``n_ports = n_pol·n1·n2 = SystemInfo.n_tx``.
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
    # PT: N'_RE por PRB disponível ao PDSCH (TS 38.214 §5.1.3.2; padrão 12·12 − 12 DMRS = 132).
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
    # PT: v1.2: True quando o motor executa o caminho MIMO (``phy.mimo.mode``; ``max_layers>1`` ou ``n_tx/n_rx>1``).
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
    ``area_polygon_m`` [V,2], ``ue_cell_hint`` [U], ``cell_tx_power_dbm`` [C],
    ``cell_channel_site`` [C] int (key of the channel draws, see :meth:`channel_site`; ``None`` = ``cell_site``),
    ``link_d2d_in_m`` [C,U] (O2I depth per link, opt-in ``o2i_draw: link``; ``None`` = ``ue_d2d_in_m`` per UE, see
    :meth:`d2d_in_m`).

    PT-BR: Saída de um componente ``deployment`` (``DeploymentResult`` em ``deployment.md``).

    Obrigatórios: ``cell_pos_m`` [C,3], ``cell_azimuth_deg`` [C] (orientação α do apontamento), ``cell_site`` [C]
    int (célula c = sítio·n_sectors + setor), ``ue_pos_m`` [U,3], ``ue_indoor`` [U] bool. Opcionais (``None`` = não
    modelado): ``cell_downtilt_deg`` [C] (β mecânico, positivo para baixo), ``site_pos_m`` [S,3], ``ue_in_car``
    [U] bool, ``ue_floor`` [U] int (1 = térreo), ``ue_d2d_in_m`` [U], ``ue_o2i_high_loss`` [U] bool,
    ``wrap_offsets_m`` [W,2] (linha 0 = (0,0); W>1 habilita a geometria com wrap-around), ``area_polygon_m`` [V,2],
    ``ue_cell_hint`` [U], ``cell_tx_power_dbm`` [C], ``cell_channel_site`` [C] int (chave dos sorteios do canal, ver
    :meth:`channel_site`; ``None`` = ``cell_site``), ``link_d2d_in_m`` [C,U] (profundidade O2I por enlace, opcional
    ``o2i_draw: link``; ``None`` = ``ue_d2d_in_m`` por UE, ver :meth:`d2d_in_m`).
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
    cell_channel_site: Array | None = None
    link_d2d_in_m: Array | None = None

    @property
    def n_cells(self) -> int:
        return int(self.cell_pos_m.shape[0])

    @property
    def n_ues(self) -> int:
        return int(self.ue_pos_m.shape[0])

    def channel_site(self) -> Array:
        """[C] key of the channel draws (LOS state, pathloss O2I/h_E keys, shadowing / LSPs, fading clusters and
        TDL delay spread): ``cell_channel_site`` if set, else the physical ``cell_site``. ``cell_site`` itself
        always stays the physical site (gNB).

        PT-BR: [C] chave dos sorteios do canal (estado LOS, chaves O2I/h_E da perda de percurso, sombreamento /
        LSPs, clusters do desvanecimento e espalhamento de atraso do TDL): ``cell_channel_site`` se definido; senão,
        o ``cell_site`` físico. O próprio ``cell_site`` continua sempre sendo o sítio físico (gNB).
        """
        return self.cell_site if self.cell_channel_site is None else self.cell_channel_site

    def d2d_in_m(self, cols: Array | None = None) -> Array | None:
        """O2I depth d2D-in of the UE columns ``cols`` (``None`` = all UEs): [C, len(cols)] when the deployment
        draws it per link (``link_d2d_in_m``, opt-in), else the per-UE [len(cols)] ``ue_d2d_in_m`` (TR 38.901
        §7.4.3, the default), or ``None`` when not modelled.

        PT-BR: Profundidade O2I d2D-in das colunas de UE ``cols`` (``None`` = todos os UEs): [C, len(cols)] quando
        a implantação a sorteia por enlace (``link_d2d_in_m``, opcional); senão o ``ue_d2d_in_m`` por UE
        [len(cols)] (TR 38.901 §7.4.3, o padrão), ou ``None`` quando não é modelada.
        """
        if self.link_d2d_in_m is not None:
            d = np.asarray(self.link_d2d_in_m, dtype=float)
            return d if cols is None else d[:, cols]
        if self.ue_d2d_in_m is None:
            return None
        return self.ue_d2d_in_m if cols is None else self.ue_d2d_in_m[cols]

    def cell_orientation_deg(self) -> Array:
        """[C,3] orientation (α, β, γ) of TR 38.901 §7.1.3 (γ = 0).

        PT-BR: [C,3] orientação (α, β, γ) da TR 38.901 §7.1.3 (γ = 0).
        """
        beta = self.cell_downtilt_deg if self.cell_downtilt_deg is not None else np.zeros(self.n_cells)
        return np.column_stack([self.cell_azimuth_deg, beta, np.zeros(self.n_cells)])


DeploymentResult = Layout
