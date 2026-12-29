"""Connected-mode mobility: L3 filter → event A3 → handover execution, RLM/RLF and MRO counters.

Implements ``docs/specs/rrm.md`` §5–§9 as one ``handover`` component (``a3``):

1. **Measurements** — every ``l1_period_ms`` (staggered per UE) the L1 RSRP sample of every
   cell (TS 38.215 §5.1.1; the engine passes the large-scale RSRP per RE, optional Gaussian
   measurement error) is L3-filtered (TS 38.331 §5.5.3.2, :mod:`vektorran.rrm.l3`).
2. **Event A3** (TS 38.331 §5.5.4.4), on the filtered values, intra-frequency (Ofn = Ofp = 0)::

       entry (A3-1):  Mn + Ocn − Hys > Mp + Ocp + Off
       leave (A3-2):  Mn + Ocn + Hys < Mp + Ocp + Off

   Ocn/Ocp = ``cellIndividualOffset`` (``cio_db`` [C], settable at run time with
   :meth:`A3Handover.set_cio` — a mobility-load-balancing / RL lever). The entry condition must
   hold at every evaluation for ``timeToTrigger``; one TTT timer per UE (any neighbour), reset
   when no neighbour satisfies the entry condition (``ttt_reset="entry_fail"``) or only when
   every neighbour satisfies the leave condition (``"leave"``). Target = neighbour with the
   largest Mn + Ocn when the TTT expires (ties: lowest cell index).
3. **Execution** (rrm.md §7): trigger at ``t_trig`` → MeasurementReport (``report_delay_ms``) →
   preparation (``prep_delay_ms``) → HO command at ``t_cmd``; the UE is *interrupted* (not
   schedulable) during ``[t_cmd, t_cmd + interruption)`` and served by the target afterwards.
   ``interruption_ms = 0`` idealizes DAPS / make-before-break (Rel-16).
4. **RLM / RLF** (TS 38.331 §5.3.10, TS 38.133 §8.1): every ``rlm_period_ms`` the mean serving
   wideband SINR (dB) over ``rlm_out_window_ms`` below ``q_out_db`` is an out-of-sync
   indication, the mean over ``rlm_in_window_ms`` above ``q_in_db`` an in-sync indication.
   N310 consecutive out-of-sync start T310, N311 consecutive in-sync stop it; T310 expiry is a
   radio link failure. The UE is then interrupted for ``reestablish_ms`` and re-establishes on
   the strongest cell (max RSRP, TS 38.304 cell selection approximated).
   *HO failure*: RLF while the HO is being prepared, or target wideband SINR (full load,
   computed from the RSRP matrix) below ``q_out_db`` when the execution ends.
5. **Statistics** (rrm.md §9; MRO classes of TS 38.300 §15.5.2.2 / TS 36.300 §22.4.2.2):
   ping-pong = HO back to the previous serving cell within ``pingpong_window_ms`` of the last
   HO (TR 36.839); *too late* = RLF (or HO failure in preparation) with re-establishment in a
   different cell and no recent HO; *too early* = RLF within ``mro_window_ms`` after a HO (or
   an execution failure) with re-establishment in the source cell; *wrong cell* = same but in a
   third cell.

Events (:class:`~vektorran.core.interfaces.HoEvents`, one record per (UE, kind)):

========================  ===========================================  ==============================
kind                      source → target                              t_trigger / t_exec (slots)
========================  ===========================================  ==============================
``ho``                    old → new serving cell                       A3 trigger / serving change
``pingpong``              (same record as the ``ho`` it qualifies)     idem
``ho_failure``            serving → prepared target                    A3 trigger / failure
``rlf``                   serving → −1                                 T310 start / expiry
``reestablish``           failed cell → re-established cell            failure / reconnection
``too_late``, ``too_early``, ``wrong_cell``  failed cell → re-established cell   failure / reconnection
``interruption``          old → new serving cell                       first / one-past-last slot
========================  ===========================================  ==============================

Randomness: only the optional measurement error, drawn with a counter-based generator keyed
by (slot, cell, UE) so it does not depend on the call order. Its seed is ``seed`` unless the
engine passes ``rng=`` to :meth:`A3Handover.start` (then one integer is drawn from it).

PT-BR: Mobilidade em modo conectado: filtro L3 → evento A3 → execução do handover, RLM/RLF e contadores de MRO.

Implementa ``docs/specs/rrm.md`` §5–§9 como um único componente ``handover`` (``a3``):

1. **Medições** — a cada ``l1_period_ms`` (escalonado por UE) a amostra L1 de RSRP de cada célula
   (TS 38.215 §5.1.1; o motor passa o RSRP de larga escala por RE, com erro de medição gaussiano opcional) é
   filtrada em L3 (TS 38.331 §5.5.3.2, :mod:`vektorran.rrm.l3`).
2. **Evento A3** (TS 38.331 §5.5.4.4), sobre os valores filtrados, intrafrequência (Ofn = Ofp = 0): condições
   de entrada (A3-1) e saída (A3-2) como acima.

   Ocn/Ocp = ``cellIndividualOffset`` (``cio_db`` [C], ajustável em tempo de execução com
   :meth:`A3Handover.set_cio` — uma alavanca de balanceamento de carga por mobilidade / RL). A condição de
   entrada deve valer em toda avaliação durante ``timeToTrigger``; um temporizador TTT por UE (qualquer
   vizinha), reiniciado quando nenhuma vizinha satisfaz a condição de entrada (``ttt_reset="entry_fail"``) ou
   apenas quando todas as vizinhas satisfazem a condição de saída (``"leave"``). Alvo = vizinha com o maior
   Mn + Ocn quando o TTT expira (empates: menor índice de célula).
3. **Execução** (rrm.md §7): disparo em ``t_trig`` → MeasurementReport (``report_delay_ms``) → preparação
   (``prep_delay_ms``) → comando de HO em ``t_cmd``; o UE fica *interrompido* (não escalonável) durante
   ``[t_cmd, t_cmd + interruption)`` e é servido pela célula-alvo depois. ``interruption_ms = 0`` idealiza
   DAPS / make-before-break (Rel-16).
4. **RLM / RLF** (TS 38.331 §5.3.10, TS 38.133 §8.1): a cada ``rlm_period_ms``, a SINR wideband média da
   servidora (dB) em ``rlm_out_window_ms`` abaixo de ``q_out_db`` é uma indicação de out-of-sync, e a média
   em ``rlm_in_window_ms`` acima de ``q_in_db`` uma indicação de in-sync. N310 out-of-sync consecutivos
   iniciam o T310, N311 in-sync consecutivos o param; a expiração do T310 é uma falha de enlace de rádio
   (RLF). O UE então fica interrompido por ``reestablish_ms`` e se restabelece na célula mais forte (máximo
   RSRP, seleção de célula da TS 38.304 aproximada). *Falha de HO*: RLF enquanto o HO está sendo preparado,
   ou SINR wideband da célula-alvo (plena carga, calculada da matriz de RSRP) abaixo de ``q_out_db`` ao fim
   da execução.
5. **Estatísticas** (rrm.md §9; classes de MRO da TS 38.300 §15.5.2.2 / TS 36.300 §22.4.2.2): ping-pong = HO de
   volta à servidora anterior dentro de ``pingpong_window_ms`` do último HO (TR 36.839); *too late* = RLF (ou
   falha de HO na preparação) com restabelecimento em outra célula e sem HO recente; *too early* = RLF dentro
   de ``mro_window_ms`` após um HO (ou uma falha de execução) com restabelecimento na célula de origem;
   *wrong cell* = idem, mas numa terceira célula.

Eventos (:class:`~vektorran.core.interfaces.HoEvents`, um registro por (UE, tipo)): ver a tabela acima.

Aleatoriedade: apenas o erro de medição opcional, sorteado com um gerador baseado em contador indexado por (slot,
célula, UE), de modo que não depende da ordem de chamada. Sua semente é ``seed``, a menos que o motor passe
``rng=`` para :meth:`A3Handover.start` (então um inteiro é sorteado dele).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field, field_validator, model_validator

from vektorran.channel.shadowing.fields import hash_normal
from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import HoEvents, SystemInfo
from vektorran.core.registry import register
from vektorran.rrm.l3 import FILTER_COEFFICIENTS, TIME_TO_TRIGGER_MS, L3Filter, effective_coefficient

Array = np.ndarray

CONNECTED, PREPARING, EXECUTING, REESTABLISHING = 0, 1, 2, 3
# cause of a pending re-establishment (MRO classification)
# PT: causa de um restabelecimento pendente (classificação MRO)
_F_RLF, _F_PREP, _F_EXEC = 1, 2, 3

_REFS = [
    "3GPP TS 38.331 §5.5.3.2 (L3 filtering), §5.5.4.4 (event A3), §5.3.10 (RLF), IEs TimeToTrigger, "
    "Hysteresis, FilterCoefficient, RLF-TimersAndConstants",
    "3GPP TS 38.215 §5.1.1 (SS-RSRP)",
    "3GPP TS 38.133 §6.1.1 (HO interruption), §8.1 (radio link monitoring)",
    "3GPP TS 38.300 §15.5.2.2 / TS 36.300 §22.4.2.2 (MRO: too late / too early / wrong cell)",
    "3GPP TR 36.839 V11.1.0 (HO parameter sets, ping-pong)",
]


def ms_to_slots(ms: float, slot_s: float) -> int:
    """ceil(ms / slot duration) (rrm.md §7: ``ms_to_slots(ceil)``).

    PT-BR: ceil(ms / duração do slot) (rrm.md §7: ``ms_to_slots(ceil)``).
    """
    return math.ceil(float(ms) * 1e-3 / slot_s - 1e-9)


def _half_db_step(v: float, name: str) -> float:
    if abs(v * 2.0 - round(v * 2.0)) > 1e-9:
        raise ValueError(f"{name}={v} dB: the RRC IE has 0.5 dB steps")
    return v


class _Events:
    """Accumulates HoEvents records of one slot.

    PT-BR: Acumula os registros de HoEvents de um slot.
    """

    def __init__(self) -> None:
        self.parts: list[tuple[Array, Array, Array, Array, Array, str]] = []

    def add(self, ue: Array, src: Array, tgt: Array | int, t_trig: Array | int, t_exec: Array | int, kind: str) -> None:
        ue = np.asarray(ue, dtype=np.int64)
        if ue.size == 0:
            return
        n = ue.size

        def b(x: Array | int) -> Array:
            return np.broadcast_to(np.asarray(x, dtype=np.int64), (n,)).copy()

        self.parts.append((ue, b(src), b(tgt), b(t_trig), b(t_exec), kind))

    def build(self) -> HoEvents:
        if not self.parts:
            return HoEvents.empty()
        cat = [np.concatenate([p[i] for p in self.parts]) for i in range(5)]
        kinds = [p[5] for p in self.parts for _ in range(p[0].size)]
        return HoEvents(cat[0], cat[1], cat[2], cat[3], cat[4], kinds)


@register(
    "handover",
    "a3",
    summary="A3 handover (L3 filter, offset/hysteresis/TTT, CIO) with execution delay/interruption, RLM/RLF, MRO.",
    description=(
        "L1 RSRP samples every l1_period_ms are L3-filtered (TS 38.331 §5.5.3.2); event A3 with a3-Offset, "
        "hysteresis, CIO and time-to-trigger (§5.5.4.4) triggers a HO that executes after report + preparation "
        "delays and interrupts the UE for interruption_ms. Optional RLM/RLF (Qout/Qin, N310/N311/T310) with "
        "re-establishment on the strongest cell. Emits ho / pingpong / rlf / ho_failure / reestablish / "
        "too_late / too_early / wrong_cell / interruption records (see the module docstring); `metric/handover` "
        "turns them into statistics."
    ),
    references=_REFS,
    status="tested",
    author="VektorRAN contributors",
    examples=[
        {"ttt_ms": 0, "l1_period_ms": 10, "interruption_ms": 0, "rlf_enabled": False},
        {"ttt_reset": "leave", "meas_error_std_db": 1.0, "cio_db": [0.0, 2.0, -2.0]},
    ],
    summary_pt=(
        "Handover A3 (filtro L3, offset/histerese/TTT, CIO) com atraso/interrupção de execução, RLM/RLF e MRO."
    ),
)
class A3Handover(Component):
    """Event-A3 handover state machine (see module docstring).

    PT-BR: Máquina de estados de handover por evento A3 (ver a docstring do módulo).
    """

    class Params(ParamsModel):
        a3_offset_db: float = Field(
            3.0,
            ge=-15,
            le=15,
            description="a3-Offset (TS 38.331, 0.5 dB steps).",
            json_schema_extra={"description_pt": "a3-Offset (TS 38.331, passos de 0.5 dB).", "unit": "dB"},
        )
        hysteresis_db: float = Field(
            1.0,
            ge=0,
            le=15,
            description="Hysteresis (TS 38.331, 0.5 dB steps).",
            json_schema_extra={"description_pt": "Histerese (TS 38.331, passos de 0.5 dB).", "unit": "dB"},
        )
        ttt_ms: int = Field(
            160,
            description="timeToTrigger (TS 38.331 IE value set).",
            json_schema_extra={
                "description_pt": "timeToTrigger (conjunto de valores do IE da TS 38.331).",
                "unit": "ms",
            },
        )
        ttt_reset: Literal["entry_fail", "leave"] = Field(
            "entry_fail",
            description="Reset the TTT when the entry condition fails, or only on the leave condition.",
            json_schema_extra={
                "description_pt": "Reinicia o TTT quando a condição de entrada falha, ou só na condição de saída."
            },
        )
        filter_k: int = Field(
            4,
            description="filterCoefficient k (TS 38.331 IE, default fc4).",
            json_schema_extra={"description_pt": "filterCoefficient k (IE da TS 38.331, padrão fc4)."},
        )
        l1_period_ms: float = Field(
            40.0,
            gt=0,
            le=200,
            description="L1 measurement period (engineering).",
            json_schema_extra={"description_pt": "Período de medição L1 (valor de engenharia).", "unit": "ms"},
        )
        l3_ref_period_ms: float = Field(
            200.0,
            gt=0,
            description="Sample period of the filter coefficient (TS 38.331 §5.5.3.2, TS 38.133 Tab. 9.2.5.2-1).",
            json_schema_extra={
                "description_pt": (
                    "Período de amostragem do coeficiente do filtro (TS 38.331 §5.5.3.2, TS 38.133 Tabela 9.2.5.2-1)."
                ),
                "unit": "ms",
            },
        )
        l1_offset: Literal["staggered", "zero"] = Field(
            "staggered",
            description="L1 sample phase: UE u at slots ≡ u (mod period), or all at slot ≡ 0.",
            json_schema_extra={
                "description_pt": "Fase das amostras L1: UE u nos slots ≡ u (mod período), ou todos no slot ≡ 0."
            },
        )
        meas_error_std_db: float = Field(
            0.0,
            ge=0,
            description="i.i.d. Gaussian L1 measurement error.",
            json_schema_extra={"description_pt": "Erro gaussiano i.i.d. da medição L1.", "unit": "dB"},
        )
        seed: int = Field(
            0,
            ge=0,
            description="Seed of the measurement-error generator (if no rng is given).",
            json_schema_extra={
                "description_pt": "Semente do gerador do erro de medição (se nenhum rng for fornecido)."
            },
        )
        cio_db: list[float] | None = Field(
            None,
            description="cellIndividualOffset per cell [C] (Q-OffsetRange −24..24 dB, TS 38.331); None = 0.",
            json_schema_extra={
                "description_pt": (
                    "cellIndividualOffset por célula [C] (Q-OffsetRange −24..24 dB, TS 38.331); None = 0."
                )
            },
        )
        report_delay_ms: float = Field(
            10.0,
            ge=0,
            le=50,
            description="MeasurementReport delay (TR 36.839 Tab. 5.2.4.1).",
            json_schema_extra={
                "description_pt": "Atraso do MeasurementReport (TR 36.839 Tabela 5.2.4.1).",
                "unit": "ms",
            },
        )
        prep_delay_ms: float = Field(
            40.0,
            ge=0,
            le=200,
            description="Xn HO preparation delay (TR 36.839 V11.1.0 Tab. 5.2.4.1).",
            json_schema_extra={
                "description_pt": "Atraso de preparação do HO via Xn (TR 36.839 V11.1.0 Tabela 5.2.4.1).",
                "unit": "ms",
            },
        )
        interruption_ms: float = Field(
            40.0,
            ge=0,
            le=200,
            description="HO interruption (TS 38.133 §6.1.1.2.2; TR 36.839 Tab. 5.2.4.1; 0 = DAPS idealization).",
            json_schema_extra={
                "description_pt": (
                    "Interrupção do HO (TS 38.133 §6.1.1.2.2; TR 36.839 Tabela 5.2.4.1; 0 = idealização DAPS)."
                ),
                "unit": "ms",
            },
        )
        pingpong_window_ms: float = Field(
            1000.0,
            gt=0,
            description="Ping-pong window t_pp (TR 36.839 §5.2.2).",
            json_schema_extra={"description_pt": "Janela de ping-pong t_pp (TR 36.839 §5.2.2).", "unit": "ms"},
        )
        rlf_enabled: bool = Field(
            True,
            description="Radio link monitoring / RLF / HO failure.",
            json_schema_extra={"description_pt": "Monitoramento do enlace de rádio / RLF / falha de HO."},
        )
        q_out_db: float = Field(
            -8.0,
            description="Qout SINR threshold (~10 % PDCCH BLER, TS 38.133 Tab. 8.1.1-1).",
            json_schema_extra={
                "description_pt": "Limiar de SINR Qout (~10 % de BLER do PDCCH, TS 38.133 Tabela 8.1.1-1).",
                "unit": "dB",
            },
        )
        q_in_db: float = Field(
            -6.0,
            description="Qin SINR threshold (~2 % PDCCH BLER, TS 38.133 Tab. 8.1.1-1).",
            json_schema_extra={
                "description_pt": "Limiar de SINR Qin (~2 % de BLER do PDCCH, TS 38.133 Tabela 8.1.1-1).",
                "unit": "dB",
            },
        )
        rlm_out_window_ms: float = Field(
            200.0,
            gt=0,
            description="Out-of-sync evaluation window.",
            json_schema_extra={"description_pt": "Janela de avaliação de out-of-sync.", "unit": "ms"},
        )
        rlm_in_window_ms: float = Field(
            100.0,
            gt=0,
            description="In-sync evaluation window.",
            json_schema_extra={"description_pt": "Janela de avaliação de in-sync.", "unit": "ms"},
        )
        rlm_period_ms: float = Field(
            10.0,
            gt=0,
            description="Indication period to higher layers (CONFERIR, see docs/standards_check.md).",
            json_schema_extra={
                "description_pt": (
                    "Período de indicação às camadas superiores (CONFERIR, ver docs/standards_check.md)."
                ),
                "unit": "ms",
            },
        )
        n310: int = Field(
            1,
            ge=1,
            le=20,
            description="N310 (TS 38.331 §9.2.3 default).",
            json_schema_extra={"description_pt": "N310 (padrão da TS 38.331 §9.2.3)."},
        )
        n311: int = Field(
            1,
            ge=1,
            le=10,
            description="N311 (TS 38.331 §9.2.3 default).",
            json_schema_extra={"description_pt": "N311 (padrão da TS 38.331 §9.2.3)."},
        )
        t310_ms: float = Field(
            1000.0,
            ge=0,
            description="T310 (TS 38.331 §9.2.3 default).",
            json_schema_extra={"description_pt": "T310 (padrão da TS 38.331 §9.2.3).", "unit": "ms"},
        )
        reestablish_ms: float = Field(
            100.0,
            ge=0,
            description="Interruption after an RLF / HO failure.",
            json_schema_extra={"description_pt": "Interrupção após uma RLF / falha de HO.", "unit": "ms"},
        )
        mro_window_ms: float = Field(
            1000.0,
            gt=0,
            description="'Shortly after a HO' window for too-early / wrong cell (CONFERIR, docs/standards_check.md).",
            json_schema_extra={
                "description_pt": (
                    "Janela de 'logo após um HO' para too-early / wrong cell (CONFERIR, docs/standards_check.md)."
                ),
                "unit": "ms",
            },
        )

        @field_validator("a3_offset_db")
        @classmethod
        def _off(cls, v: float) -> float:
            return _half_db_step(v, "a3_offset_db")

        @field_validator("hysteresis_db")
        @classmethod
        def _hys(cls, v: float) -> float:
            return _half_db_step(v, "hysteresis_db")

        @field_validator("ttt_ms")
        @classmethod
        def _ttt(cls, v: int) -> int:
            if v not in TIME_TO_TRIGGER_MS:
                raise ValueError(f"ttt_ms={v} not in the TimeToTrigger IE set {TIME_TO_TRIGGER_MS}")
            return v

        @field_validator("filter_k")
        @classmethod
        def _k(cls, v: int) -> int:
            if v not in FILTER_COEFFICIENTS:
                raise ValueError(f"filter_k={v} not in the FilterCoefficient IE set {FILTER_COEFFICIENTS}")
            return v

        @model_validator(mode="after")
        def _thresholds(self) -> A3Handover.Params:
            if self.q_in_db < self.q_out_db:
                raise ValueError("q_in_db must be >= q_out_db")
            return self

    params: Params

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        p = self.params
        T = info.slot_duration_s
        self._slot_s = T
        self._l1_slots = max(1, ms_to_slots(p.l1_period_ms, T))
        self._ttt_slots = ms_to_slots(p.ttt_ms, T)
        self._n_report = ms_to_slots(p.report_delay_ms, T)
        self._n_prep = ms_to_slots(p.prep_delay_ms, T)
        self._n_int = ms_to_slots(p.interruption_ms, T)
        self._n_reest = ms_to_slots(p.reestablish_ms, T)
        self._n_pp = ms_to_slots(p.pingpong_window_ms, T)
        self._n_mro = ms_to_slots(p.mro_window_ms, T)
        self._rlm_slots = max(1, ms_to_slots(p.rlm_period_ms, T))
        self._n_out = max(1, round(p.rlm_out_window_ms / (self._rlm_slots * T * 1e3)))
        self._n_in = max(1, round(p.rlm_in_window_ms / (self._rlm_slots * T * 1e3)))
        self._t310_slots = ms_to_slots(p.t310_ms, T)
        self._a_eff = effective_coefficient(p.filter_k, self._l1_slots * T * 1e3, p.l3_ref_period_ms)
        noise_rb = getattr(info, "noise_power_rb_dbm", None)
        self._noise_re_mw = 0.0 if noise_rb is None else 10.0 ** ((noise_rb - 10.0 * np.log10(12.0)) / 10.0)
        self._seed = int(p.seed)
        self.serving = np.zeros(0, dtype=np.int32)
        self.interrupted = np.zeros(0, dtype=bool)
        self.counts: dict[str, int] = {}

    def start(self, serving: Array, rsrp_dbm: Array, rng: np.random.Generator | None = None) -> None:
        """Initial state: serving cells [U] and the first RSRP sample [C,U] (F_0 = M_1).

        PT-BR: Estado inicial: células servidoras [U] e a primeira amostra de RSRP [C,U] (F_0 = M_1).
        """
        if self.info is None:
            raise RuntimeError("reset(info) must be called before start()")
        rsrp = np.asarray(rsrp_dbm, dtype=float)
        n_c, n_u = rsrp.shape
        if rng is not None:
            self._seed = int(rng.integers(0, 2**63 - 1))
        p = self.params
        self.n_cells, self.n_ues = n_c, n_u
        self.serving = np.asarray(serving, dtype=np.int32).copy()
        self.interrupted = np.zeros(n_u, dtype=bool)
        cio = np.zeros(n_c) if p.cio_db is None else np.asarray(p.cio_db, dtype=float)
        if cio.size == 1:
            cio = np.full(n_c, float(cio[0]))
        if cio.size != n_c:
            raise ValueError(f"cio_db has {cio.size} values for {n_c} cells")
        self.set_cio(cio)
        self.l3 = L3Filter(n_c, n_u, self._a_eff)
        self.l3.update(np.arange(n_u), rsrp)
        u = np.arange(n_u)
        self._l1_phase = (u % self._l1_slots) if p.l1_offset == "staggered" else np.zeros(n_u, dtype=np.int64)
        m1 = np.full(n_u, -1, dtype=np.int64)
        self.phase = np.zeros(n_u, dtype=np.int8)
        self.ttt_start = m1.copy()
        self.target = m1.copy()
        self.t_trig = m1.copy()
        self.t_cmd = m1.copy()
        self.t_done = m1.copy()
        self.t_int_start = m1.copy()
        self.prev_cell = m1.copy()  # serving cell before the last HO / PT: servidora antes do último HO
        self.last_ho_slot = m1.copy()  # slot of the last successful HO / PT: slot do último HO bem-sucedido
        self.last_ho_source = m1.copy()
        self.fail_cause = np.zeros(n_u, dtype=np.int8)
        self.fail_slot = m1.copy()
        self.fail_src = m1.copy()
        self.fail_tgt = m1.copy()
        # radio link monitoring
        # PT: monitoramento de enlace de rádio
        L = max(self._n_out, self._n_in)
        self._ring = np.zeros((n_u, L))
        self._ring_ptr = 0
        self._ring_n = np.zeros(n_u, dtype=np.int64)
        self._acc = np.zeros(n_u)
        self._acc_n = np.zeros(n_u, dtype=np.int64)
        self.n_oos = np.zeros(n_u, dtype=np.int64)
        self.n_is = np.zeros(n_u, dtype=np.int64)
        self.t310_start = m1.copy()
        self.counts = {}

    def set_cio(self, cio_db: Array) -> None:
        """Set the cell individual offsets Ocn [C] (dB), e.g. from a load-balancing / RL agent.

        PT-BR: Define os cell individual offsets Ocn [C] (dB), p.ex. vindos de um agente de balanceamento de carga / RL.
        """
        self.cio_db = np.asarray(cio_db, dtype=float).copy()

    def stats(self) -> dict[str, int]:
        """Cumulative number of records per event kind since :meth:`start`.

        PT-BR: Número acumulado de registros por tipo de evento desde :meth:`start`.
        """
        return dict(self.counts)

    # ------------------------------------------------------------------ slot
    def step(self, slot: int, rsrp_dbm: Array, sinr_serv_db: Array, rng: np.random.Generator | None = None) -> HoEvents:
        """Advance the state machine to ``slot`` with the current RSRP [C,U] (dBm per RE) and
        serving wideband SINR [U] (dB); returns the events of this slot.

        PT-BR: Avança a máquina de estados até ``slot`` com o RSRP atual [C,U] (dBm por RE) e a SINR de banda larga da
        servidora [U] (dB); retorna os eventos deste slot.
        """
        rsrp = np.asarray(rsrp_dbm, dtype=float)
        ev = _Events()
        if self.params.rlf_enabled:
            self._monitor(slot, np.asarray(sinr_serv_db, dtype=float), ev)
        self._measure(slot, rsrp, ev)
        go = np.flatnonzero((self.phase == PREPARING) & (slot >= self.t_cmd))
        if go.size:
            self.phase[go] = EXECUTING
            self.t_done[go] = self.t_cmd[go] + self._n_int
            self.t_int_start[go] = self.t_cmd[go]
        done = np.flatnonzero((self.phase == EXECUTING) & (slot >= self.t_done))
        if done.size:
            self._complete(slot, done, rsrp, ev)
        done = np.flatnonzero((self.phase == REESTABLISHING) & (slot >= self.t_done))
        if done.size:
            self._reestablish(slot, done, rsrp, ev)
        self.interrupted = (self.phase == EXECUTING) | (self.phase == REESTABLISHING)
        out = ev.build()
        for k in out.kind:
            self.counts[k] = self.counts.get(k, 0) + 1
        return out

    # ------------------------------------------------------------------ measurements / A3 / medições / A3
    def _measure(self, slot: int, rsrp: Array, ev: _Events) -> None:
        p = self.params
        due = np.flatnonzero(((slot - self._l1_phase) % self._l1_slots == 0) & (self.phase <= PREPARING))
        if due.size == 0:
            return
        m = rsrp[:, due]
        if p.meas_error_std_db > 0:
            z = hash_normal(self._seed, slot, np.arange(self.n_cells)[:, None], due[None, :])
            m = m + p.meas_error_std_db * z.reshape(m.shape)
        f = self.l3.update(due, m)
        sel = self.phase[due] == CONNECTED
        idx, f = due[sel], f[:, sel]
        if idx.size == 0:
            return
        k = np.arange(idx.size)
        s = self.serving[idx]
        mn = f + self.cio_db[:, None]
        ref = f[s, k] + self.cio_db[s] + p.a3_offset_db  # Mp + Ocp + Off
        entry = mn - p.hysteresis_db > ref[None, :]
        entry[s, k] = False
        any_entry = entry.any(axis=0)
        if p.ttt_reset == "entry_fail":
            reset = ~any_entry
        else:
            leave = mn + p.hysteresis_db < ref[None, :]
            leave[s, k] = True
            reset = leave.all(axis=0) & ~any_entry
        self.ttt_start[idx[reset]] = -1
        starting = any_entry & (self.ttt_start[idx] < 0)
        self.ttt_start[idx[starting]] = slot
        ts = self.ttt_start[idx]
        fire = any_entry & (ts >= 0) & (slot - ts >= self._ttt_slots)
        if not fire.any():
            return
        u = idx[fire]
        tgt = np.argmax(np.where(entry[:, fire], mn[:, fire], -np.inf), axis=0)
        self.phase[u] = PREPARING
        self.target[u] = tgt
        self.t_trig[u] = slot
        self.t_cmd[u] = slot + self._n_report + self._n_prep
        self.ttt_start[u] = -1

    # ------------------------------------------------------------------ execution / execução
    def _sinr_full_load_db(self, rsrp: Array, cell: Array, ues: Array) -> Array:
        lin = 10.0 ** (rsrp[:, ues] / 10.0)
        s = lin[cell, np.arange(ues.size)]
        return 10.0 * np.log10(s / np.maximum(lin.sum(axis=0) - s + self._noise_re_mw, 1e-300))

    def _complete(self, slot: int, u: Array, rsrp: Array, ev: _Events) -> None:
        src, tgt = self.serving[u].astype(np.int64), self.target[u]
        fail = np.zeros(u.size, dtype=bool)
        if self.params.rlf_enabled:
            fail = self._sinr_full_load_db(rsrp, tgt, u) < self.params.q_out_db
        ok = ~fail
        uo, so, to = u[ok], src[ok], tgt[ok]
        ev.add(uo, so, to, self.t_trig[uo], slot, "ho")
        pp = (self.last_ho_slot[uo] >= 0) & (to == self.prev_cell[uo]) & (slot - self.last_ho_slot[uo] < self._n_pp)
        ev.add(uo[pp], so[pp], to[pp], self.t_trig[uo[pp]], slot, "pingpong")
        ev.add(uo, so, to, self.t_int_start[uo], slot, "interruption")
        self.prev_cell[uo] = so
        self.last_ho_slot[uo] = slot
        self.last_ho_source[uo] = so
        self.serving[uo] = to
        self._to_connected(uo)
        uf = u[fail]
        if uf.size:
            ev.add(uf, src[fail], tgt[fail], self.t_trig[uf], slot, "ho_failure")
            self._fail(slot, uf, _F_EXEC, src[fail], tgt[fail])

    def _fail(self, slot: int, u: Array, cause: int, src: Array, tgt: Array) -> None:
        """Start a re-establishment (interruption continues if already interrupted).

        PT-BR: Inicia um restabelecimento (a interrupção continua se já estiver interrompido).
        """
        newly = self.phase[u] <= PREPARING
        self.t_int_start[u[newly]] = slot
        self.phase[u] = REESTABLISHING
        self.t_done[u] = slot + self._n_reest
        self.fail_cause[u] = cause
        self.fail_slot[u] = slot
        self.fail_src[u] = src
        self.fail_tgt[u] = tgt

    def _reestablish(self, slot: int, u: Array, rsrp: Array, ev: _Events) -> None:
        old = self.serving[u].astype(np.int64)
        new = np.argmax(rsrp[:, u], axis=0).astype(np.int64)
        ev.add(u, old, new, self.fail_slot[u], slot, "reestablish")
        ev.add(u, old, new, self.t_int_start[u], slot, "interruption")
        cause, src, tgt = self.fail_cause[u], self.fail_src[u], self.fail_tgt[u]
        recent = (self.last_ho_slot[u] >= 0) & (self.fail_slot[u] - self.last_ho_slot[u] < self._n_mro)
        # RLF in a cell reached by a recent HO: too early (back to the HO source) / wrong cell
        # PT: RLF numa célula alcançada por um HO recente: too early (de volta à origem do HO) / wrong cell
        after_ho = (cause == _F_RLF) & recent
        hs = self.last_ho_source[u]
        too_early = (after_ho & (new == hs)) | ((cause == _F_EXEC) & (new == src))
        wrong = (after_ho & (new != hs) & (new != old)) | ((cause == _F_EXEC) & (new != src) & (new != tgt))
        too_late = ((cause == _F_RLF) & ~recent & (new != old)) | ((cause == _F_PREP) & (new != src))
        ev.add(u[too_late], old[too_late], new[too_late], self.fail_slot[u[too_late]], slot, "too_late")
        ev.add(u[too_early], old[too_early], new[too_early], self.fail_slot[u[too_early]], slot, "too_early")
        ev.add(u[wrong], old[wrong], new[wrong], self.fail_slot[u[wrong]], slot, "wrong_cell")
        self.serving[u] = new
        self.last_ho_slot[u] = -1  # a re-establishment is not a HO (no ping-pong across it)
        # PT: um restabelecimento não é um HO (sem ping-pong através dele)
        self.prev_cell[u] = -1
        self.fail_cause[u] = 0
        self._to_connected(u)

    def _to_connected(self, u: Array) -> None:
        self.phase[u] = CONNECTED
        self.ttt_start[u] = -1
        self.target[u] = -1
        self.t_int_start[u] = -1
        self._ring_n[u] = 0
        self._acc[u] = 0.0
        self._acc_n[u] = 0
        self.n_oos[u] = 0
        self.n_is[u] = 0
        self.t310_start[u] = -1

    # ------------------------------------------------------------------ RLM / RLF
    def _monitor(self, slot: int, sinr: Array, ev: _Events) -> None:
        p = self.params
        mon = self.phase <= PREPARING
        self._acc[mon] += sinr[mon]
        self._acc_n[mon] += 1
        if (slot + 1) % self._rlm_slots == 0:
            L = self._ring.shape[1]
            idx = np.flatnonzero(mon & (self._acc_n > 0))
            pos = self._ring_ptr % L
            self._ring[idx, pos] = self._acc[idx] / self._acc_n[idx]
            self._ring_n[idx] += 1
            self._ring_ptr += 1
            self._acc[:] = 0.0
            self._acc_n[:] = 0
            if idx.size:
                age = np.arange(L)
                cols = (pos - age) % L  # newest first / PT: mais recente primeiro
                vals = self._ring[idx][:, cols]
                n_have = self._ring_n[idx][:, None]

                def win(n: int) -> Array:
                    mask = (age[None, :] < n) & (age[None, :] < n_have)
                    return (vals * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)

                out = win(self._n_out) < p.q_out_db
                inn = win(self._n_in) > p.q_in_db
                self.n_oos[idx[out]] += 1
                self.n_is[idx[out]] = 0
                self.n_is[idx[inn & ~out]] += 1
                self.n_oos[idx[inn & ~out]] = 0
                idle = self.t310_start[idx] < 0
                start = idx[idle & (self.n_oos[idx] >= p.n310)]
                self.t310_start[start] = slot
                self.n_is[start] = 0
                stop = idx[~idle & (self.n_is[idx] >= p.n311)]
                self.t310_start[stop] = -1
                self.n_oos[stop] = 0
        rlf = np.flatnonzero(mon & (self.t310_start >= 0) & (slot - self.t310_start >= self._t310_slots))
        if rlf.size:
            src = self.serving[rlf].astype(np.int64)
            ev.add(rlf, src, -1, self.t310_start[rlf], slot, "rlf")
            prep = self.phase[rlf] == PREPARING
            ev.add(rlf[prep], src[prep], self.target[rlf[prep]], self.t_trig[rlf[prep]], slot, "ho_failure")
            cause = np.where(prep, _F_PREP, _F_RLF)
            for c in (_F_PREP, _F_RLF):
                m = cause == c
                if m.any():
                    self._fail(slot, rlf[m], c, src[m], self.target[rlf[m]])
            self.t310_start[rlf] = -1
