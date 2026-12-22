"""Standardized 5QI characteristics (3GPP TS 23.501 Table 5.7.4-1) and ms → slot conversion.

The table lists, per 5QI: resource type (``GBR``, ``Non-GBR``, ``DC-GBR`` = delay-critical
GBR), default priority level, packet delay budget (PDB, CN+AN), packet error rate (PER),
default maximum data burst volume (MDBV, DC-GBR only) and default averaging window (GBR and
DC-GBR). The NOTES of the table (e.g. how much of the PDB is attributed to the core network)
are not reproduced; the RAN share is set with ``cn_delay_ms`` (``traffic_qos.md`` §3.1).
Non-standardized 5QIs (128–254) can be added with :func:`define_5qi`.

PT-BR: Características padronizadas de 5QI (3GPP TS 23.501 Tabela 5.7.4-1) e conversão ms → slot.

A tabela lista, por 5QI: tipo de recurso (``GBR``, ``Non-GBR``, ``DC-GBR`` = GBR crítico em atraso), nível de
prioridade default, orçamento de atraso de pacote (PDB, CN+AN), taxa de erro de pacote (PER), volume máximo de
rajada de dados default (MDBV, só DC-GBR) e janela de média default (GBR e DC-GBR). As NOTAS da tabela (p.ex.
quanto do PDB é atribuído à rede núcleo) não são reproduzidas; a parcela da RAN é definida com ``cn_delay_ms``
(``traffic_qos.md`` §3.1). 5QIs não padronizados (128–254) podem ser adicionados com :func:`define_5qi`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vektorran.core.interfaces import QosArrays
from vektorran.phy.numerology import ms_to_slots as _ms_to_slots

QOS_TABLE_SOURCE = "3GPP TS 23.501 Table 5.7.4-1 (as transcribed in docs/specs/traffic_qos.md §3)"


@dataclass(frozen=True)
class Qos5qi:
    """One row of TS 23.501 Table 5.7.4-1.

    PT-BR: Uma linha da TS 23.501 Tabela 5.7.4-1.
    """

    five_qi: int
    resource_type: str  # "GBR" | "Non-GBR" | "DC-GBR"
    priority: int
    pdb_ms: float
    per: float
    mdbv_bytes: int | None = None
    avg_window_ms: float | None = None
    examples: str = ""

    @property
    def is_gbr(self) -> bool:
        return self.resource_type in ("GBR", "DC-GBR")


def _row(q: int, rt: str, prio: int, pdb: float, per: float, mdbv: int | None, ex: str) -> Qos5qi:
    win = 2000.0 if rt in ("GBR", "DC-GBR") else None
    return Qos5qi(q, rt, prio, pdb, per, mdbv, win, ex)


QOS_TABLE: dict[int, Qos5qi] = {
    r.five_qi: r
    for r in (
        # ---- GBR
        _row(1, "GBR", 20, 100, 1e-2, None, "Conversational voice"),
        _row(2, "GBR", 40, 150, 1e-3, None, "Conversational video (live streaming)"),
        _row(3, "GBR", 30, 50, 1e-3, None, "Real-time gaming, V2X, process automation (monitoring)"),
        _row(4, "GBR", 50, 300, 1e-6, None, "Non-conversational video (buffered streaming)"),
        _row(65, "GBR", 7, 75, 1e-2, None, "Mission-critical push-to-talk voice"),
        _row(66, "GBR", 20, 100, 1e-2, None, "Non-mission-critical push-to-talk voice"),
        _row(67, "GBR", 15, 100, 1e-3, None, "Mission-critical video user plane"),
        _row(75, "GBR", 25, 50, 1e-2, None, "V2X/A2X messages"),
        _row(71, "GBR", 56, 150, 1e-6, None, "Live uplink streaming"),
        _row(72, "GBR", 56, 300, 1e-4, None, "Live uplink streaming"),
        _row(73, "GBR", 56, 300, 1e-8, None, "Live uplink streaming"),
        _row(74, "GBR", 56, 500, 1e-8, None, "Live uplink streaming"),
        _row(76, "GBR", 56, 500, 1e-4, None, "Live uplink streaming"),
        # ---- Non-GBR
        _row(5, "Non-GBR", 10, 100, 1e-6, None, "IMS signalling"),
        _row(6, "Non-GBR", 60, 300, 1e-6, None, "Buffered video streaming, TCP (www, e-mail, ftp)"),
        _row(7, "Non-GBR", 70, 100, 1e-3, None, "Voice, live video streaming, interactive gaming"),
        _row(8, "Non-GBR", 80, 300, 1e-6, None, "Buffered video streaming, TCP"),
        _row(9, "Non-GBR", 90, 300, 1e-6, None, "Buffered video streaming, TCP (default bearer)"),
        _row(10, "Non-GBR", 90, 1100, 1e-6, None, "Buffered video / TCP incl. satellite access"),
        _row(69, "Non-GBR", 5, 60, 1e-6, None, "Mission-critical delay-sensitive signalling"),
        _row(70, "Non-GBR", 55, 200, 1e-6, None, "Mission-critical data"),
        _row(79, "Non-GBR", 65, 50, 1e-2, None, "V2X messages"),
        _row(80, "Non-GBR", 68, 10, 1e-6, None, "Low-latency eMBB, augmented reality"),
        # ---- Delay-critical GBR
        # PT: ---- GBR crítico em atraso
        _row(82, "DC-GBR", 19, 10, 1e-4, 255, "Discrete automation"),
        _row(83, "DC-GBR", 22, 10, 1e-4, 1354, "Discrete automation; V2X platooning"),
        _row(84, "DC-GBR", 24, 30, 1e-5, 1354, "Intelligent transport systems"),
        _row(85, "DC-GBR", 21, 5, 1e-5, 255, "High-voltage electricity distribution; V2X remote driving"),
        _row(86, "DC-GBR", 18, 5, 1e-4, 1354, "V2X collision avoidance, platooning"),
        _row(87, "DC-GBR", 25, 5, 1e-3, 500, "Interactive service - motion tracking data"),
        _row(88, "DC-GBR", 25, 10, 1e-3, 1125, "Interactive service - motion tracking data"),
        _row(89, "DC-GBR", 25, 15, 1e-4, 17000, "Visual content for cloud/edge/split rendering"),
        _row(90, "DC-GBR", 25, 20, 1e-4, 63000, "Visual content for cloud/edge/split rendering"),
    )
}


def define_5qi(row: Qos5qi) -> None:
    """Add a non-standardized 5QI (128–254) to :data:`QOS_TABLE`.

    PT-BR: Adiciona um 5QI não padronizado (128–254) a :data:`QOS_TABLE`.
    """
    if not 128 <= row.five_qi <= 254:
        raise ValueError("only non-standardized 5QI values 128..254 can be defined")
    QOS_TABLE[row.five_qi] = row


def lookup(five_qi: int) -> Qos5qi:
    try:
        return QOS_TABLE[int(five_qi)]
    except KeyError:
        raise KeyError(f"unknown 5QI {five_qi}; standardized: {sorted(QOS_TABLE)}") from None


def ms_to_slots(ms: float | np.ndarray, numerology: int, rounding: str = "ceil") -> np.ndarray:
    """Duration in ms → number of slots (:func:`vektorran.phy.numerology.ms_to_slots`).

    ``ceil`` for deadlines/discard timers, ``floor`` for averaging windows; at least 1 slot.

    PT-BR: Duração em ms → número de slots (:func:`vektorran.phy.numerology.ms_to_slots`).

    ``ceil`` para prazos/discard timers, ``floor`` para janelas de média; pelo menos 1 slot.
    """
    return np.maximum(_ms_to_slots(ms, numerology, rounding), 1).astype(np.int64)  # type: ignore[arg-type]


def build_qos_arrays(
    five_qi: np.ndarray,
    gbr_bps: np.ndarray,
    pdb_ms_override: np.ndarray | None = None,
    cn_delay_ms: float = 0.0,
    rt_pdb_threshold_ms: float = 100.0,
) -> tuple[QosArrays, np.ndarray]:
    """[U] QoS arrays for the scheduler (PDB already reduced by the CN share) and the RAN PDB in ms.

    PT-BR: [U] arrays de QoS para o escalonador (PDB já reduzido pela parcela da CN) e o PDB da RAN em ms.
    """
    fq = np.asarray(five_qi, dtype=np.int64)
    rows = [lookup(int(q)) for q in fq]
    pdb_ms = np.array([r.pdb_ms for r in rows], dtype=float)
    if pdb_ms_override is not None:
        ov = np.asarray(pdb_ms_override, dtype=float)
        pdb_ms = np.where(np.isfinite(ov), ov, pdb_ms)
    pdb_ran_ms = np.maximum(pdb_ms - cn_delay_ms, 0.0)
    is_gbr = np.array([r.is_gbr for r in rows], dtype=bool)
    q = QosArrays(
        five_qi=fq.astype(np.int16),
        priority=np.array([r.priority for r in rows], dtype=np.int16),
        pdb_s=pdb_ran_ms / 1e3,
        per=np.array([r.per for r in rows], dtype=float),
        gbr_bps=np.where(is_gbr, np.asarray(gbr_bps, dtype=float), 0.0),
        is_gbr=is_gbr,
        is_rt=is_gbr | (pdb_ran_ms <= rt_pdb_threshold_ms),
    )
    return q, pdb_ran_ms


def mdbv_bytes(five_qi: np.ndarray) -> np.ndarray:
    """[U] default MDBV in bytes (``nan`` where not defined).

    PT-BR: [U] MDBV default em bytes (``nan`` onde não definido).
    """
    return np.array(
        [math.nan if lookup(int(q)).mdbv_bytes is None else float(lookup(int(q)).mdbv_bytes) for q in five_qi]  # type: ignore[arg-type]
    )
