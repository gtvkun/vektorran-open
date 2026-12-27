"""The ``typing.Protocol`` of every component kind.

PT-BR: O ``typing.Protocol`` de todo kind de componente.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from vektorran.core.interfaces.base import Array
from vektorran.core.interfaces.mac import Allocation, SlotContext, SlotReport
from vektorran.core.interfaces.phy import (
    ChannelMatrix,
    CsiReport,
    FadingOutput,
    HarqEvents,
    HoEvents,
    LaDecision,
    QosArrays,
    RbEstimate,
    RetxList,
    SinrMeasurement,
)
from vektorran.core.interfaces.static import Layout, SystemInfo

if TYPE_CHECKING:  # pragma: no cover
    from numpy.random import Generator

    from vektorran.core.state import LinkState


# ============================================================================ protocols / protocolos
@runtime_checkable
class Deployment(Protocol):
    """kind ``deployment`` (``deployment.md``).

    PT-BR: kind ``deployment`` (``deployment.md``).
    """

    def place(self, rng: Generator) -> Layout:
        """Return the :class:`Layout`; deterministic given ``rng``.

        PT-BR: Retorna o :class:`Layout`; determinístico dado ``rng``.
        """
        ...


@runtime_checkable
class Mobility(Protocol):
    """kind ``mobility`` (``mobility.md``). Horizontal movement only (vel[:,2] = 0). The
    engine accumulates the distance moved per UE and refreshes the large scale of a UE once
    it exceeds ``simulation.ls_update_distance_m``. ``self.layout`` (bound by the engine)
    gives the area/wrap offsets.

    PT-BR: kind ``mobility`` (``mobility.md``). Apenas movimento horizontal (vel[:,2] = 0). O motor acumula a distância
    percorrida por UE e atualiza a larga escala de um UE quando ela excede ``simulation.ls_update_distance_m``.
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

        PT-BR: Avança ``dt_s``; retorna ``(ue_pos_m [U,3], ue_vel_mps [U,3])``. Retorne o próprio objeto de array de
        posição de entrada quando nada se moveu (caminho rápido).
        """
        ...


@runtime_checkable
class Los(Protocol):
    """kind ``los`` (``pathloss_los.md`` §2.1). Optional ``sample(prob, rng, cell_site) -> bool[C,U]``;
    by default the engine draws one U(0,1) per (site, UE) so co-sited cells share LOS.

    PT-BR: kind ``los`` (``pathloss_los.md`` §2.1). ``sample(prob, rng, cell_site) -> bool[C,U]`` opcional; por padrão
    o motor sorteia um U(0,1) por (sítio, UE), então células co-localizadas compartilham o LOS.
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
        (stateless hash RNG keyed by them). The engine only passes keywords a model accepts. ``d2d_in_m`` is [U],
        or [C,U] when the deployment draws the O2I depth per link (opt-in ``o2i_draw: link``).

        PT-BR: Entradas [C,U] (h_bs [C], h_ut e flags de UE [U]) -> pl_db [C,U] (>0, inclui O2I).

        v1.1: ``ue_idx`` [U] índices globais de UE das colunas e ``cell_site`` [C] permitem que um modelo mantenha
        partes aleatórias por UE / por (sítio, UE) (h_E, O2I) fixas entre atualizações parciais (RNG por hash sem estado
        indexado por eles). O motor apenas passa as palavras-chave que um modelo aceita. ``d2d_in_m`` é [U], ou [C,U]
        quando a implantação sorteia a profundidade O2I por enlace (opcional ``o2i_draw: link``).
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
    (``info.ports``). Chamado uma vez por slot *em vez de* ``channel`` quando o motor executa o caminho MIMO; mesma
    semântica de tempo/rng que ``channel`` (o stream ``"fading"``). Componentes sem ele recebem a alternativa do motor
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
        direcional em dBi [C,U].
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

        v1.2 (caminho MIMO do motor): pré-codificadores monousuário (``phy.precoder``) são chamados como
        ``weights(H, csi, ues=ues, layers=layers)`` (palavras-chave passadas quando aceitas) com ``H`` [K,B,R,T] o canal
        servidor do slot dos UEs escalonados ``ues`` [K] e ``layers`` [K]; eles retornam W [K,B',T,L_max] (B' = B ou 1)
        com colunas de norma unitária para ``l < layers[k]`` e colunas zero além disso. Pré-codificadores MU
        (``phy.mimo.mu_precoder``) recebem ``H`` [G,N,T] = canais efetivos empilhados (uma linha por fluxo de um grupo
        co-escalonado) e retornam [G,T,N] com colunas de norma unitária.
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

    PT-BR: kind ``csi_predictor`` (``csi_prediction.md`` §4): prevê a CSI no instante de uso a partir dos relatórios
    entregues até agora. Usado por ``csi/predictive`` entre ``csi.available`` e a adaptação de enlace. ``x`` é uma
    matriz de atributos [K,F] real (dB / CQI) ou complexa (coeficientes de canal); o preditor mantém o seu próprio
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
        entre o mínimo e o máximo das SINRs mascaradas.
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

        PT-BR: Atualização do OLLA com feedback [K] (apenas as primeiras transmissões movem o offset).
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

        PT-BR: Registra as [K] transmissões do slot (proc -1 = escolher); retorna os procs [K]. v1.1: ``modcod`` [K] ids
        de curva da abstração de enlace (palavra-chave; passada quando aceita).
        """
        ...

    def combine(self, ue: Array, proc: Array, sinr_eff_db: Array) -> Array:
        """Soft combining: effective SINR [K] (dB) after combining with earlier attempts.

        PT-BR: Combinação suave: SINR efetiva [K] (dB) após combinar com as tentativas anteriores.
        """
        ...

    def feedback(self, slot: int, ue: Array, proc: Array, ack: Array) -> HarqEvents:
        """Record decode results [K]; return the events that mature in this slot.

        PT-BR: Registra os resultados de decodificação [K]; retorna os eventos que amadurecem neste slot.
        """
        ...


@runtime_checkable
class Scheduler(Protocol):
    """kind ``scheduler`` (``schedulers.md``). ``observe(report)`` (from ``Component``) is
    the spec's ``on_slot_end``. Most schedulers subclass
    :class:`vektorran.mac.base.MetricScheduler` and implement only ``metric(ctx)``.

    PT-BR: kind ``scheduler`` (``schedulers.md``). ``observe(report)`` (de ``Component``) é o ``on_slot_end`` da
    especificação. A maioria dos escalonadores herda de :class:`vektorran.mac.base.MetricScheduler` e implementa apenas
    ``metric(ctx)``.
    """

    def allocate(self, ctx: SlotContext) -> Allocation: ...


@runtime_checkable
class Traffic(Protocol):
    """kind ``traffic`` (``traffic_qos.md``): generator + per-UE FIFO queue. Data in flight
    (pulled for a TB, not yet ACKed) is *not* in ``buffer_bits``.

    PT-BR: kind ``traffic`` (``traffic_qos.md``): gerador + fila FIFO por UE. Dados em trânsito (puxados para um TB,
    ainda sem ACK) *não* estão em ``buffer_bits``.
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

        PT-BR: Leva até ``bits`` [U] da cabeça de cada fila para o TB ``tb_id`` [U]; retorna os bits de carga útil [U]
        efetivamente levados (≤ bits, ≤ buffer).
        """
        ...

    def delivered(self, ue: Array, tb_id: Array, bits: Array, slot: int, tx_slot: Array | None = None) -> None:
        """ACKed TBs. v1.1: ``tx_slot`` [K] slot of the successful transmission (keyword,
        passed when the HARQ model provides it and the traffic model accepts it).

        PT-BR: TBs com ACK. v1.1: ``tx_slot`` [K] slot da transmissão bem-sucedida (palavra-chave, passada quando o
        modelo de HARQ a fornece e o modelo de tráfego a aceita).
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

        PT-BR: RSRP [C,U] (por RE), SINR de banda larga a plena carga [C,U], bias CRE [C] -> servidora [U].
        """
        ...


@runtime_checkable
class Handover(Protocol):
    """kind ``handover`` (``rrm.md`` §2; the spec's ``reset(serving, rsrp)`` is ``start``
    because ``reset(info)`` is the common component lifecycle). Attributes ``serving`` [U]
    and ``interrupted`` [U] bool are read by the engine after every ``step``.

    PT-BR: kind ``handover`` (``rrm.md`` §2; o ``reset(serving, rsrp)`` da especificação é ``start`` porque
    ``reset(info)`` é o ciclo de vida comum dos componentes). Os atributos ``serving`` [U] e ``interrupted`` [U] bool
    são lidos pelo motor após todo ``step``.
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
    §7.1.1. ``pl_db`` [U] é a estimativa de perda de percurso de enlace de descida (DL) do UE (dB, > 0).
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

        PT-BR: Lado do UE: buffers reais [U] no início do ``slot`` (gatilhos, SR, entrega dos relatórios).
        """
        ...

    def known_bits(self, slot: int) -> Array:
        """[U] buffer the gNB believes each UE has (``inf`` = unbounded report).

        PT-BR: [U] buffer que o gNB acredita que cada UE tem (``inf`` = relatório sem limite).
        """
        ...

    def granted(self, ue: Array, bits: Array) -> None:
        """gNB side: new-data grants of the slot (decrement of the known buffer).

        PT-BR: Lado do gNB: grants de dados novos do slot (decremento do buffer conhecido).
        """
        ...


# ---------------------------------------------------------------- BEGIN RIS (v1.8, docs/specs/ris.md)
# PT: ---------------------------------------------------------- INÍCIO RIS (v1.8, docs/specs/ris.md)
@runtime_checkable
class RisControl(Protocol):
    """kind ``ris_control`` (v1.8, ``ris.md`` §4): phase configuration of the RIS panels.

    PT-BR: kind ``ris_control`` (v1.8, ``ris.md`` §4): configuração de fase dos painéis RIS.
    """

    def configure(self, slot: int, view: Any, rng: Generator) -> list[Array] | None:
        """Phases of every panel for ``slot`` given a ``vektorran.ris.geometry.RisView``: one array per
        panel, ``[N_p]`` (one configuration seen by every UE) or ``[U, N_p]`` (per-UE configuration,
        ideal time sharing), in radians; ``None`` = keep the current phases.

        PT-BR: Fases de todo painel para o ``slot`` dada uma ``vektorran.ris.geometry.RisView``: um array por
        painel, ``[N_p]`` (uma configuração vista por todo UE) ou ``[U, N_p]`` (configuração por UE, compartilhamento
        de tempo ideal), em radianos; ``None`` = mantém as fases atuais.
        """
        ...


# ---------------------------------------------------------------- END RIS
# PT: ---------------------------------------------------------- FIM RIS


# ---------------------------------------------------------------- BEGIN BEAM MANAGEMENT (docs/specs/beam_management.md)
# PT: ---------------------------------------------------------- INÍCIO GESTÃO DE FEIXES (docs/specs/beam_management.md)
@runtime_checkable
class BeamScheduler(Protocol):
    """kind ``beam_scheduler`` (``beam_management.md`` §6): the analog beams every cell points in a slot.

    PT-BR: kind ``beam_scheduler`` (``beam_management.md`` §6): os feixes analógicos que toda célula aponta num slot.
    """

    def select(self, slot: int, view: Any, rng: Generator) -> Array:
        """``[C, K]`` beam indices of every cell for ``slot`` given a ``vektorran.beam.scheduler.BeamView``
        (``K`` = RF chains, ``-1`` = unused chain, no index repeated within a cell).

        PT-BR: ``[C, K]`` índices de feixe de toda célula para o ``slot`` dada uma
        ``vektorran.beam.scheduler.BeamView`` (``K`` = cadeias de RF, ``-1`` = cadeia sem uso, nenhum índice repetido
        dentro de uma célula).
        """
        ...


# ---------------------------------------------------------------- END BEAM MANAGEMENT
# PT: ---------------------------------------------------------- FIM GESTÃO DE FEIXES


# ---------------------------------------------------------------- BEGIN SLICING (docs/specs/slicing.md)
# PT: ---------------------------------------------------------- INÍCIO FATIAMENTO (docs/specs/slicing.md)
@runtime_checkable
class SliceAllocator(Protocol):
    """kind ``slice_allocator`` (``slicing.md`` §4): PRB budget of every slice in every cell.

    PT-BR: kind ``slice_allocator`` (``slicing.md`` §4): orçamento de PRBs de toda fatia em toda célula.
    """

    def budgets(self, slot: int, state: Any, rng: Generator) -> Any:
        """``vektorran.slicing.model.SliceBudget`` (integer ``quota``, ``cap``, ``dedicated`` [C,S] in PRBs,
        ``0 <= dedicated <= quota <= cap <= n_rb``, ``sum_s quota <= n_rb`` per cell) for the decision period
        that starts at ``slot``, given a ``vektorran.slicing.model.SliceState``.

        PT-BR: ``vektorran.slicing.model.SliceBudget`` (``quota``, ``cap``, ``dedicated`` inteiros [C,S] em PRBs,
        ``0 <= dedicated <= quota <= cap <= n_rb``, ``sum_s quota <= n_rb`` por célula) para o período de decisão
        que começa em ``slot``, dado um ``vektorran.slicing.model.SliceState``.
        """
        ...


# ---------------------------------------------------------------- END SLICING
# PT: ---------------------------------------------------------- FIM FATIAMENTO


# ---------------------------------------------------------------- BEGIN O-RAN (docs/specs/oran.md)
# PT: ---------------------------------------------------------- INÍCIO O-RAN (docs/specs/oran.md)
@runtime_checkable
class XAppProtocol(Protocol):
    """kind ``xapp`` (``oran.md`` §4): a near-RT RIC application that observes KPM-style reports and returns
    RC-style controls (base class: ``vektorran.oran.XApp``).

    PT-BR: kind ``xapp`` (``oran.md`` §4): uma aplicação do RIC near-RT que observa relatórios no estilo KPM e
    devolve controles no estilo RC (classe base: ``vektorran.oran.XApp``).
    """

    def start(self, node: Any) -> list[Any]:
        """Called once per run with the ``vektorran.oran.E2NodeInfo`` of the simulated RAN; returns the
        ``vektorran.oran.KpmSubscription`` list of the xApp.

        PT-BR: Chamado uma vez por execução com o ``vektorran.oran.E2NodeInfo`` da RAN simulada; devolve a lista de
        ``vektorran.oran.KpmSubscription`` do xApp.
        """
        ...

    def on_indication(self, indication: Any) -> None:
        """Receive an indication (a ``vektorran.oran.KpmReport``).

        PT-BR: Recebe uma indicação (um ``vektorran.oran.KpmReport``).
        """
        ...

    def control(self) -> Sequence[Any]:
        """RC-style controls (``vektorran.oran.RcControl``) decided after the last indication; may be empty.

        PT-BR: Controles no estilo RC (``vektorran.oran.RcControl``) decididos após a última indicação; pode ser vazio.
        """
        ...


# ---------------------------------------------------------------- END O-RAN
# PT: ---------------------------------------------------------- FIM O-RAN
