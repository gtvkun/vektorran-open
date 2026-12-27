"""Channel / PHY data of a slot: fading, SINR, CSI, link adaptation, HARQ, QoS, handover events.

PT-BR: Dados de canal / PHY de um slot: desvanecimento, SINR, CSI, adaptação de enlace, HARQ, QoS, eventos de
handover.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from vektorran.core.interfaces.base import Array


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
    ``(cells[k], ues[k])`` e todo outro enlace tem ganho ``background`` (padrão 1 = potência média). Os pares devem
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
    ``includes_antenna_gain`` (então apenas perda de percurso/sombreamento são aplicados pelo motor — não suportado na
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
    da medição (espacialmente branco, por RB): um pré-codificador ``W`` [T,ν] com colunas de norma unitária e potência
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

    PT-BR: Resultado de ``harq.feedback`` num slot (todos arrays [K]; os bits são bits de *carga útil*).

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
    ``is_gbr``, ``is_rt`` — todos [U]. Opcionais (v1.1): ``pdb_slots`` [U] int (PDB da RAN em slots, ``ceil``) e
    ``group`` [U] int (grupo de tráfego de uma mistura, 0 caso contrário).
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
