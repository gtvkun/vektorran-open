"""MAC data of a slot: the allocation (and its contract), the UL info, the slot context and report.

PT-BR: Dados de MAC de um slot: a alocação (e o seu contrato), a informação de UL, o contexto e o relatório do
slot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vektorran.core.interfaces.base import Array
from vektorran.core.interfaces.phy import CsiReport, QosArrays, RetxList
from vektorran.core.interfaces.static import SystemInfo

if TYPE_CHECKING:  # pragma: no cover
    from numpy.random import Generator

    from vektorran.core.interfaces.protocols import LinkAbstraction, LinkAdaptation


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

    PT-BR: Saída de um ``scheduler`` para um slot (enlace de descida, DL).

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
    retransmissão deve corresponder a uma entrada pendente da ``RetxList`` (mesmo UE, ``tb_id`` se dado, e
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
        MU-MIMO co-escalonado em ``rb_users``).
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

    PT-BR: v1.6: parte exclusiva do enlace de subida (UL) de um :class:`SlotContext` (``ctx.ul``; ``None`` num contexto
    de DL).

    ``phr_db`` [U] headroom de potência conhecido no gNB (TS 38.213 §7.7, TS 38.321 §6.1.3.8); ``bsr_bits`` [U]
    buffer informado pelo último BSR utilizável, antes do limite por PHR de ``buffer_bits``.
    """

    phr_db: Array | None = None
    bsr_bits: Array | None = None


@dataclass(frozen=True)
class CaInfo:
    """Carrier-aggregation part of a :class:`SlotContext` (``ctx.ca``; ``None`` without a ``carriers:``
    section, ``docs/specs/carrier_aggregation.md`` §5).

    ``cc`` index of the component carrier of this context (0 = PCell); ``n_cc`` configured CCs;
    ``configured`` [U] bool, the UE has this CC as an activated serving cell; ``policy`` cross-CC policy
    (``independent`` / ``cross_cc_pf``); ``avg_tput_cc_bps`` [U] EWMA on this CC; ``avg_tput_agg_bps`` [U]
    EWMA of the throughput aggregated over all CCs; ``granted_bits`` [U] new-data bits already granted to
    the UE on the lower-index CCs in this slot (zeros on the PCell; filled just before this CC is
    scheduled); ``fc_hz`` carrier frequency of the CC.

    PT-BR: Parte de agregação de portadoras de um :class:`SlotContext` (``ctx.ca``; ``None`` sem uma seção
    ``carriers:``, ``docs/specs/carrier_aggregation.md`` §5).

    ``cc`` índice da portadora componente deste contexto (0 = PCell); ``n_cc`` CCs configuradas; ``configured``
    [U] bool, o UE tem esta CC como célula servidora ativada; ``policy`` política entre CCs (``independent`` /
    ``cross_cc_pf``); ``avg_tput_cc_bps`` [U] EWMA nesta CC; ``avg_tput_agg_bps`` [U] EWMA da vazão agregada
    sobre todas as CCs; ``granted_bits`` [U] bits de dados novos já concedidos ao UE nas CCs de índice menor neste
    slot (zeros na PCell; preenchido logo antes de esta CC ser escalonada); ``fc_hz`` frequência da portadora da
    CC.
    """

    cc: int
    n_cc: int
    configured: Array
    policy: str
    avg_tput_cc_bps: Array
    avg_tput_agg_bps: Array
    granted_bits: Array
    fc_hz: float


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
    EWMA mantida pelo arcabouço; wideband_sinr_db [U]; buffer_bits [U] (``inf`` = buffer cheio); hol_delay_s [U];
    deadline_remaining_s [U] (``inf`` = nenhum); qos (:class:`QosArrays`); harq_free [U]; retx (:class:`RetxList`);
    rng (stream do escalonador); link_adaptation / link_abstraction (componentes configurados). ``action`` (v1.1) é
    a posição de primeira classe para uma decisão externa (agente de RL / LLM): p.ex. pontuações [U] ou [U,B] para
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
    # PT: v1.4 (apenas UL): headroom de potência [U] dB conhecido no gNB (TS 38.213 §7.7, TS 38.321 §6.1.3.8); ``None``
    # no DL.
    phr_db: Array | None = None
    #: v1.4 (UL only): buffer [U] bits reported by the last usable BSR, before the PHR cap of ``buffer_bits``.
    # PT: v1.4 (apenas UL): buffer [U] bits informado pelo último BSR utilizável, antes do limite por PHR de
    # ``buffer_bits``.
    bsr_bits: Array | None = None
    #: v1.6: UL-only fields grouped (:class:`UlInfo`); ``None`` in DL. The flat ``phr_db`` / ``bsr_bits``
    #: above stay as aliases: either form given at construction fills the other.
    # PT: v1.6: campos exclusivos do UL agrupados (:class:`UlInfo`); ``None`` no DL. Os campos planos ``phr_db`` /
    # ``bsr_bits`` acima continuam como aliases: qualquer das formas dada na construção preenche a outra.
    ul: UlInfo | None = None
    #: Carrier aggregation (:class:`CaInfo`, ``docs/specs/carrier_aggregation.md``); ``None`` with one carrier.
    # PT: Agregação de portadoras (:class:`CaInfo`, ``docs/specs/carrier_aggregation.md``); ``None`` com uma
    # portadora.
    ca: CaInfo | None = None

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

        PT-BR: Buffer em bytes (conversão na borda para especificações baseadas em bytes).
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
    ``tbs_bits``, ``is_retx``, ``ack`` (decodificado neste slot), ``bler``, ``served_bits`` (bits de carga útil cujo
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
