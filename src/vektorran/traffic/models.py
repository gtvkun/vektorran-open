"""Packet traffic components (kind ``traffic``, ``traffic_qos.md``): CBR, FTP model 3, VoIP,
NGMN video, XR and per-group mixtures, all on the SoA :class:`~vektorran.traffic.queue.PacketQueue`.

Common behaviour (:class:`PacketTraffic`)
---------------------------------------
* Random numbers: on the first ``arrive`` call the given ``traffic`` stream is used once to draw
  an entropy word; UE ``u`` then gets its own generator ``SeedSequence(entropy, spawn_key=(u,))``
  and the group assignment of a mixture uses ``spawn_key=(2**32,)``. Arrivals of a UE therefore
  depend only on the seed (common random numbers across schedulers) and every run (``reset``)
  starts a fresh, independent copy of the traffic state.
* Arrivals are generated in continuous time in blocks of ``lookahead_ms`` (fixed time grid) and
  released in slot ``floor(t / dt_s + 1e-9)``, using the engine's actual slot duration ``dt_s``.
* Sizes are rounded to whole bytes (≥ 1 B) and stored in bits.
* QoS: 5QI row of TS 23.501 Table 5.7.4-1 (``traffic.qos``); RAN PDB = PDB − ``cn_delay_ms``
  (optionally overridden by ``pdb_ms``). Discard timer (``discard="auto"``): PDB·``discard_factor``
  for GBR / delay-critical GBR, none for non-GBR; ``"on"``/``"off"`` force it. Deadlines are
  ``arrival_slot + ceil(discard_ms·2^μ)`` slots. ``gbr_bps`` defaults to the source's mean rate.
* ``max_queue_bytes``: tail drop on arrival (``reason="overflow"``).

PT-BR: Componentes de tráfego por pacotes (kind ``traffic``, ``traffic_qos.md``): CBR, FTP modelo 3, VoIP, vídeo NGMN,
XR e misturas por grupo, todos sobre a :class:`~vektorran.traffic.queue.PacketQueue` SoA.

Comportamento comum (:class:`PacketTraffic`):

* Números aleatórios: na primeira chamada de ``arrive`` o stream ``traffic`` dado é usado uma vez para sortear
  uma palavra de entropia; o UE ``u`` recebe então seu próprio gerador
  ``SeedSequence(entropy, spawn_key=(u,))`` e a atribuição de grupos de uma mistura usa
  ``spawn_key=(2**32,)``. As chegadas de um UE dependem, portanto, apenas da semente (números aleatórios comuns
  entre escalonadores) e toda execução (``reset``) começa com uma cópia nova e independente do estado do
  tráfego.
* As chegadas são geradas em tempo contínuo em blocos de ``lookahead_ms`` (grade de tempo fixa) e liberadas no
  slot ``floor(t / dt_s + 1e-9)``, usando a duração real do slot do motor ``dt_s``.
* Os tamanhos são arredondados para bytes inteiros (≥ 1 B) e guardados em bits.
* QoS: linha do 5QI da TS 23.501 Tabela 5.7.4-1 (``traffic.qos``); PDB da RAN = PDB − ``cn_delay_ms``
  (opcionalmente substituído por ``pdb_ms``). Discard timer (``discard="auto"``): PDB·``discard_factor`` para
  GBR / GBR crítico em atraso, nenhum para non-GBR; ``"on"``/``"off"`` o forçam. Os prazos são
  ``arrival_slot + ceil(discard_ms·2^μ)`` slots. ``gbr_bps`` tem como padrão a taxa média da fonte.
* ``max_queue_bytes``: descarte na cauda na chegada (``reason="overflow"``).
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import QosArrays, SystemInfo
from vektorran.core.registry import register
from vektorran.traffic import sources as src
from vektorran.traffic.qos import QOS_TABLE_SOURCE, build_qos_arrays, lookup, mdbv_bytes, ms_to_slots
from vektorran.traffic.queue import PacketQueue

_ASSIGN_KEY = 2**32
_COMMON_REFS = [
    QOS_TABLE_SOURCE,
    "3GPP TS 38.322 (RLC segmentation), TS 38.323 §5.2.2.2 (PDCP discardTimer)",
]


class _QueueParams(ParamsModel):
    cn_delay_ms: float = Field(
        0.0,
        ge=0,
        description="Core-network share of the PDB (RAN PDB = PDB − this).",
        json_schema_extra={
            "unit": "ms",
            "description_pt": "Parcela do PDB atribuída ao núcleo da rede (PDB da RAN = PDB − este valor).",
        },
    )
    discard: Literal["auto", "on", "off"] = Field(
        "auto",
        description="Deadline discard: auto = only GBR/delay-critical GBR 5QIs.",
        json_schema_extra={
            "description_pt": "Descarte por prazo: auto = apenas 5QIs GBR/GBR de atraso crítico (delay-critical GBR)."
        },
    )
    discard_factor: float = Field(
        1.0,
        gt=0,
        description="Discard timer = factor × RAN PDB.",
        json_schema_extra={"description_pt": "Temporizador de descarte = fator × PDB da RAN."},
    )
    max_queue_bytes: float | None = Field(
        None,
        gt=0,
        description="Per-UE queue limit (tail drop); None = unlimited.",
        json_schema_extra={
            "unit": "B",
            "description_pt": "Limite da fila por UE (descarte de cauda); None = ilimitado.",
        },
    )
    rt_pdb_threshold_ms: float = Field(
        100.0,
        gt=0,
        description="is_rt = GBR or PDB ≤ this.",
        json_schema_extra={"unit": "ms", "description_pt": "is_rt = GBR ou PDB ≤ este valor."},
    )
    lookahead_ms: float = Field(
        100.0,
        gt=0,
        description="Arrival generation block (fixed time grid).",
        json_schema_extra={"unit": "ms", "description_pt": "Bloco de geração de chegadas (grade de tempo fixa)."},
    )
    queue_capacity: int = Field(
        64,
        ge=4,
        description="Initial ring size per UE (grows ×2).",
        json_schema_extra={"description_pt": "Tamanho inicial do buffer circular por UE (cresce ×2)."},
    )


class _GroupSpec:
    """Internal: one traffic group (model, its parameters, QoS).

    PT-BR: Interno: um grupo de tráfego (modelo, seus parâmetros, QoS).
    """

    def __init__(self, name: str, model: str, params: dict[str, Any], five_qi: int, gbr_bps: float | None, pdb_ms):
        self.name, self.model, self.params = name, model, dict(params)
        self.five_qi, self.gbr_bps, self.pdb_ms = int(five_qi), gbr_bps, pdb_ms


def _make_source(model: str, ue: np.ndarray, rngs: list[np.random.Generator], p: dict[str, Any]) -> src.Source | None:
    rp = p.get("phase", "random") == "random"
    if model == "full_buffer":
        return None
    if model == "cbr":
        return src.CbrSource(
            ue, rngs, p.get("size_bytes", 1500), p.get("period_ms", 10.0) / 1e3, p.get("jitter_ms", 0.0) / 1e3, rp
        )
    if model == "ftp3":
        size = p.get("file_size_bytes", 500_000)
        lam = p.get("lambda_per_s")
        if p.get("offered_load_bps") is not None:
            lam = p["offered_load_bps"] / (8.0 * size)
        return src.Ftp3Source(ue, rngs, size, 1.0 if lam is None else lam)
    if model == "voip":
        return src.VoipSource(
            ue,
            rngs,
            p.get("frame_ms", 20.0) / 1e3,
            p.get("p_switch", 0.01),
            p.get("payload_on_bytes", 40),
            p.get("sid_period_ms", 160.0) / 1e3,
            p.get("payload_sid_bytes", 15),
            rp,
        )
    if model == "video_ngmn":
        return src.NgmnVideoSource(
            ue,
            rngs,
            p.get("frame_ms", 100.0) / 1e3,
            p.get("slices_per_frame", 8),
            p.get("size_k_bytes", 40.0),
            p.get("size_alpha", 1.2),
            p.get("size_max_bytes", 250.0),
            p.get("gap_k_ms", 2.5) / 1e3,
            p.get("gap_alpha", 1.2),
            p.get("gap_max_ms", 12.5) / 1e3,
            rp,
        )
    if model == "xr":
        return src.XrSource(
            ue,
            rngs,
            p.get("rate_mbps", 30.0) * 1e6,
            p.get("fps", 60.0),
            p.get("size_std_frac", 0.105),
            (p.get("size_min_frac", 0.5), p.get("size_max_frac", 1.5)),
            p.get("jitter_std_ms", 2.0) / 1e3,
            p.get("jitter_max_ms", 4.0) / 1e3,
            rp,
        )
    raise ValueError(f"unknown traffic model {model!r}")


def mean_rate_bps(model: str, p: dict[str, Any]) -> float:
    """Theoretical mean source rate of a model with parameters ``p`` (0 for full buffer).

    PT-BR: Taxa média teórica da fonte de um modelo com parâmetros ``p`` (0 para buffer cheio).
    """
    if model == "cbr":
        return 8.0 * p.get("size_bytes", 1500) / (p.get("period_ms", 10.0) / 1e3)
    if model == "ftp3":
        size = p.get("file_size_bytes", 500_000)
        if p.get("offered_load_bps") is not None:
            return float(p["offered_load_bps"])
        return 8.0 * size * p.get("lambda_per_s", 1.0)
    if model == "voip":
        f = p.get("frame_ms", 20.0) / 1e3
        sid_every = max(1, round(p.get("sid_period_ms", 160.0) / 1e3 / f))
        return 0.5 * 8.0 * p.get("payload_on_bytes", 40) / f + 0.5 * 8.0 * p.get("payload_sid_bytes", 15) / (
            sid_every * f
        )
    if model == "video_ngmn":
        m = src.truncated_pareto_mean(
            p.get("size_k_bytes", 40.0), p.get("size_alpha", 1.2), p.get("size_max_bytes", 250.0)
        )
        return 8.0 * p.get("slices_per_frame", 8) * m / (p.get("frame_ms", 100.0) / 1e3)
    if model == "xr":
        return p.get("rate_mbps", 30.0) * 1e6
    return 0.0


class PacketTraffic(Component):
    """Base of the packet-queue traffic components (see module docstring).

    PT-BR: Base dos componentes de tráfego com fila de pacotes (ver a docstring do módulo).
    """

    params: _QueueParams

    MODEL: ClassVar[str] = ""
    Params: ClassVar[type[ParamsModel]] = _QueueParams

    # ------------------------------------------------------------------ to override / a sobrescrever
    def _groups(self) -> list[_GroupSpec]:
        p = self.params.model_dump()
        for k in _QueueParams.model_fields:
            p.pop(k, None)
        five_qi = p.pop("five_qi")
        gbr = p.pop("gbr_bps", None)
        pdb = p.pop("pdb_ms", None)
        return [_GroupSpec(self.MODEL, self.MODEL, p, five_qi, gbr, pdb)]

    def _assign(self, n_ue: int, rng: np.random.Generator | None) -> np.ndarray:
        return np.zeros(n_ue, dtype=np.int64)

    # ------------------------------------------------------------------ lifecycle / ciclo de vida
    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        n = info.n_ues
        self.specs = self._groups()
        self.group = np.zeros(n, dtype=np.int64)
        self._init = False
        self._entropy: int | None = None
        self.sources: list[src.Source] = []
        self._gen_until = 0.0
        self._pend_ue = np.zeros(0, np.int64)
        self._pend_t = np.zeros(0)
        self._pend_size = np.zeros(0)
        self._pend_tag = np.zeros(0, np.int64)
        self._setup_qos(info.slot_duration_s)

    def _setup_qos(self, slot_s: float) -> None:
        """QoS arrays and queue for the current group assignment.

        PT-BR: Arrays de QoS e fila para a atribuição de grupos atual.
        """
        assert self.info is not None
        p = self.params
        n = self.info.n_ues
        five_qi = np.array([self.specs[g].five_qi for g in self.group], dtype=np.int64)
        pdb_ov = np.array([np.nan if self.specs[g].pdb_ms is None else self.specs[g].pdb_ms for g in self.group])
        gbr = np.zeros(n)
        for gi, s in enumerate(self.specs):
            sel = self.group == gi
            if s.gbr_bps is not None:
                gbr[sel] = s.gbr_bps
            elif sel.any():
                gbr[sel] = mean_rate_bps(s.model, s.params)
        self._qos, pdb_ran_ms = build_qos_arrays(five_qi, gbr, pdb_ov, p.cn_delay_ms, p.rt_pdb_threshold_ms)
        self.mdbv_bytes = mdbv_bytes(five_qi)
        self.pdb_slots = ms_to_slots(pdb_ran_ms, self.info.numerology)
        self._qos.pdb_slots = self.pdb_slots
        self._qos.group = self.group.astype(np.int32)
        is_gbr = np.array([lookup(int(q)).is_gbr for q in five_qi], dtype=bool)
        on = {"auto": is_gbr, "on": np.ones(n, bool), "off": np.zeros(n, bool)}[p.discard]
        disc_ms = pdb_ran_ms * p.discard_factor
        self.discard_slots = np.where(on, ms_to_slots(disc_ms, self.info.numerology), -1).astype(np.int64)
        fb = np.array([self.specs[g].model == "full_buffer" for g in self.group], dtype=bool)
        self.queue = PacketQueue(n, slot_s, p.queue_capacity, pdb_s=pdb_ran_ms / 1e3, full_buffer=fb)
        self._max_bits = None if p.max_queue_bytes is None else np.full(n, 8.0 * p.max_queue_bytes)

    def _ue_rng(self, u: int | np.integer) -> np.random.Generator:
        assert self._entropy is not None
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(self._entropy, spawn_key=(int(u),))))

    def _first(self, dt_s: float, rng: np.random.Generator) -> None:
        assert self.info is not None
        self._entropy = int(rng.integers(0, 2**63))
        n = self.info.n_ues
        self.group = np.asarray(self._assign(n, self._ue_rng(_ASSIGN_KEY)), dtype=np.int64)
        self._setup_qos(dt_s)
        self.sources = []
        for gi, s in enumerate(self.specs):
            ue = np.flatnonzero(self.group == gi)
            if ue.size == 0:
                continue
            source = _make_source(s.model, ue, [self._ue_rng(u) for u in ue], s.params)
            if source is not None:
                self.sources.append(source)
        self._init = True

    # ------------------------------------------------------------------ Traffic protocol / protocolo Traffic
    def arrive(self, slot: int, t_s: float, dt_s: float, rng: np.random.Generator) -> None:
        if not self._init:
            self._first(dt_s, rng)
        self._dt = dt_s
        t_end = (slot + 1) * dt_s
        block = self.params.lookahead_ms / 1e3
        if t_end > self._gen_until:
            parts = []
            while t_end > self._gen_until:
                self._gen_until += block
                parts += [s.generate(self._gen_until) for s in self.sources]
            if parts:
                self._pend_ue = np.concatenate([self._pend_ue, *[p[0] for p in parts]])
                self._pend_t = np.concatenate([self._pend_t, *[p[1] for p in parts]])
                self._pend_size = np.concatenate([self._pend_size, *[p[2] for p in parts]])
                self._pend_tag = np.concatenate([self._pend_tag, *[p[3] for p in parts]])
        if self._pend_t.size:
            a_slot = np.floor(self._pend_t / dt_s + 1e-9).astype(np.int64)
            now = a_slot <= slot
            if now.any():
                ue = self._pend_ue[now]
                bits = 8.0 * np.maximum(np.round(self._pend_size[now]), 1.0)
                d = self.discard_slots[ue]
                ddl = np.where(d >= 0, a_slot[now] + d, -1)
                self.queue.push(ue, self._pend_t[now], bits, ddl, self._pend_tag[now], self._max_bits)
                keep = ~now
                self._pend_ue, self._pend_t = self._pend_ue[keep], self._pend_t[keep]
                self._pend_size, self._pend_tag = self._pend_size[keep], self._pend_tag[keep]
        self.queue.drop_expired(slot)

    def _slot(self, t_s: float) -> int:
        dt = getattr(self, "_dt", None) or (self.info.slot_duration_s if self.info else 1e-3)
        return round(t_s / dt)

    def buffer_bits(self) -> np.ndarray:
        return self.queue.buffer_bits()

    def hol_delay_s(self, t_s: float) -> np.ndarray:
        return self.queue.hol_delay_s(self._slot(t_s))

    def deadline_remaining_s(self, t_s: float) -> np.ndarray:
        return self.queue.deadline_remaining_s(self._slot(t_s))

    def qos(self) -> QosArrays:
        return self._qos

    def pull(self, bits: np.ndarray, slot: int, tb_id: np.ndarray) -> np.ndarray:
        return self.queue.pull(bits, slot, tb_id)

    def delivered(
        self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, tx_slot: np.ndarray | None = None
    ) -> None:
        self.queue.delivered(ue, tb_id, bits, slot, tx_slot=tx_slot)

    def lost(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, reason: str) -> None:
        self.queue.lost_tb(ue, tb_id, bits, slot, reason)

    def requeue(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int) -> None:
        self.queue.requeue(ue, tb_id, bits, slot)

    def stats(self) -> dict[str, np.ndarray]:
        out = self.queue.stats()
        out["group"] = self.group.copy()
        return out

    # ------------------------------------------------------------------ extra statistics / estatísticas extras
    def user_perceived_throughput_bps(self) -> np.ndarray:
        """Per delivered packet (FTP: per file) ``size / delay`` [bit/s] (3GPP UPT).

        PT-BR: Por pacote entregue (FTP: por arquivo) ``size / delay`` [bit/s] (UPT da 3GPP).
        """
        r = self.queue.rec
        return r["bits"] / np.maximum(r["delay_s"], 1e-12)

    def summary_by_group(self, duration_s: float | None = None) -> dict[str, dict[str, float]]:
        """Aggregated QoS per traffic group: goodput, PLR, mean/p95 delay, PDB violation ratio.

        PT-BR: QoS agregada por grupo de tráfego: goodput, PLR, atraso médio/p95, taxa de violação do PDB.
        """
        st = self.queue.stats()
        rec = self.queue.rec
        out: dict[str, dict[str, float]] = {}
        for gi, s in enumerate(self.specs):
            sel = self.group == gi
            if not sel.any():
                continue
            d = rec["delay_s"][sel[rec["ue"]]]
            arr = float(st["arrived_pkts"][sel].sum())
            res = {
                "n_ues": float(sel.sum()),
                "five_qi": float(s.five_qi),
                "delivered_bits": float(st["delivered_bits"][sel].sum()),
                "packet_loss_ratio": float(st["dropped_pkts"][sel].sum() / arr) if arr else float("nan"),
                "delay_mean_s": float(d.mean()) if d.size else float("nan"),
                "delay_p95_s": float(np.quantile(d, 0.95)) if d.size else float("nan"),
                "pdb_violation_ratio": float(st["pdb_violations"][sel].sum() / arr) if arr else float("nan"),
            }
            if duration_s:
                res["goodput_bps"] = res["delivered_bits"] / duration_s
            out[s.name] = res
        return out


# ============================================================================ single models / modelos únicos
_EX_DISCARD = {"discard": "on", "max_queue_bytes": 20000}


@register(
    "traffic",
    "cbr",
    summary="Constant bit rate: size_bytes every period_ms (+uniform jitter), random phase per UE.",
    summary_pt=("Taxa de bits constante: size_bytes a cada period_ms (+jitter uniforme), fase aleatória por UE."),
    description=__doc__ or "",
    references=_COMMON_REFS,
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[{"size_bytes": 100, "period_ms": 1.0, "jitter_ms": 0.5}, {**_EX_DISCARD, "five_qi": 3}],
)
class CbrTraffic(PacketTraffic):
    """CBR packets.

    PT-BR: Pacotes CBR.
    """

    MODEL = "cbr"

    class Params(_QueueParams):
        size_bytes: float = Field(
            1500,
            ge=1,
            le=1e6,
            description="Packet size.",
            json_schema_extra={"unit": "B", "description_pt": "Tamanho do pacote."},
        )
        period_ms: float = Field(
            10.0,
            gt=0,
            description="Inter-packet period.",
            json_schema_extra={"unit": "ms", "description_pt": "Período entre pacotes."},
        )
        jitter_ms: float = Field(
            0.0,
            ge=0,
            description="Uniform jitter ±j.",
            json_schema_extra={"unit": "ms", "description_pt": "Jitter uniforme ±j."},
        )
        phase: Literal["random", "zero"] = Field(
            "random",
            description="Per-UE phase of the first packet.",
            json_schema_extra={"description_pt": "Fase do primeiro pacote por UE."},
        )
        five_qi: int = Field(
            9,
            description="5QI (TS 23.501 Table 5.7.4-1).",
            json_schema_extra={"description_pt": "5QI (TS 23.501 Tabela 5.7.4-1)."},
        )
        gbr_bps: float | None = Field(
            None,
            ge=0,
            description="GBR (default: mean source rate).",
            json_schema_extra={"description_pt": "GBR (padrão: taxa média da fonte)."},
        )
        pdb_ms: float | None = Field(
            None,
            gt=0,
            description="Override of the 5QI PDB.",
            json_schema_extra={"unit": "ms", "description_pt": "Substitui o PDB do 5QI."},
        )

    params: Params


@register(
    "traffic",
    "ftp3",
    summary="3GPP FTP model 3: fixed-size files with Poisson arrivals per UE.",
    summary_pt="Modelo FTP 3 do 3GPP: arquivos de tamanho fixo com chegadas de Poisson por UE.",
    description=__doc__ or "",
    references=[
        "3GPP TR 36.872 V12.1.0 Annex A.2.1.3; 3GPP TR 36.889 V13.0.0 Annex A (FTP traffic model 3)",
        *_COMMON_REFS,
    ],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[{"file_size_bytes": 20000, "lambda_per_s": 20.0}, {"offered_load_bps": 2e6, "file_size_bytes": 10000}],
)
class Ftp3Traffic(PacketTraffic):
    """FTP model 3 (each file is one packet of the queue, segmented into TBs).

    PT-BR: FTP modelo 3 (cada arquivo é um pacote da fila, segmentado em TBs).
    """

    MODEL = "ftp3"

    class Params(_QueueParams):
        file_size_bytes: float = Field(
            500_000,
            gt=0,
            description="File size (0.5 MB = 5e5 B).",
            json_schema_extra={"unit": "B", "description_pt": "Tamanho do arquivo (0.5 MB = 5e5 B)."},
        )
        lambda_per_s: float = Field(
            1.0,
            gt=0,
            description="File arrival rate per UE.",
            json_schema_extra={"unit": "1/s", "description_pt": "Taxa de chegada de arquivos por UE."},
        )
        offered_load_bps: float | None = Field(
            None,
            gt=0,
            description="Alternative to lambda: λ = load/(8·size).",
            json_schema_extra={"unit": "bit/s", "description_pt": "Alternativa a lambda: λ = load/(8·size)."},
        )
        five_qi: int = Field(
            9,
            description="5QI (TS 23.501 Table 5.7.4-1).",
            json_schema_extra={"description_pt": "5QI (TS 23.501 Tabela 5.7.4-1)."},
        )
        gbr_bps: float | None = Field(
            None,
            ge=0,
            description="GBR (default: mean source rate).",
            json_schema_extra={"description_pt": "GBR (padrão: taxa média da fonte)."},
        )
        pdb_ms: float | None = Field(
            None,
            gt=0,
            description="Override of the 5QI PDB.",
            json_schema_extra={"unit": "ms", "description_pt": "Substitui o PDB do 5QI."},
        )

    params: Params


@register(
    "traffic",
    "voip",
    summary="VoIP on-off (talk/silence Markov per 20 ms frame): 40 B every 20 ms on, 15 B SID every 160 ms off.",
    summary_pt=(
        "VoIP on-off (Markov fala/silêncio por quadro de 20 ms): 40 B a cada 20 ms em "
        "fala, SID de 15 B a cada 160 ms em silêncio."
    ),
    description=__doc__ or "",
    references=[
        "ITU-R M.2135-1 (2009), VoIP traffic model",
        "3GPP TR 36.814 V9.2.0 Annex A (traffic models); 3GPP TR 25.814 V7.1.0 (VoIP capacity criterion)",
        *_COMMON_REFS,
    ],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[{"p_switch": 0.1}],
)
class VoipTraffic(PacketTraffic):
    """Two-state VoIP source.

    PT-BR: Fonte VoIP de dois estados.
    """

    MODEL = "voip"

    class Params(_QueueParams):
        frame_ms: float = Field(
            20.0,
            gt=0,
            description="Voice frame period.",
            json_schema_extra={"unit": "ms", "description_pt": "Período do quadro de voz."},
        )
        p_switch: float = Field(
            0.01,
            gt=0,
            lt=1,
            description="State-change probability per frame.",
            json_schema_extra={"description_pt": "Probabilidade de mudança de estado por quadro."},
        )
        payload_on_bytes: float = Field(
            40,
            gt=0,
            description="Talk-spurt packet size.",
            json_schema_extra={"unit": "B", "description_pt": "Tamanho do pacote em surto de fala."},
        )
        sid_period_ms: float = Field(
            160.0,
            gt=0,
            description="SID period while silent.",
            json_schema_extra={"unit": "ms", "description_pt": "Período de SID durante o silêncio."},
        )
        payload_sid_bytes: float = Field(
            15,
            gt=0,
            description="SID packet size.",
            json_schema_extra={"unit": "B", "description_pt": "Tamanho do pacote SID."},
        )
        phase: Literal["random", "zero"] = Field(
            "random", description="Per-UE frame phase.", json_schema_extra={"description_pt": "Fase de quadro por UE."}
        )
        five_qi: int = Field(
            1,
            description="5QI (TS 23.501 Table 5.7.4-1).",
            json_schema_extra={"description_pt": "5QI (TS 23.501 Tabela 5.7.4-1)."},
        )
        gbr_bps: float | None = Field(
            None,
            ge=0,
            description="GBR (default: mean source rate).",
            json_schema_extra={"description_pt": "GBR (padrão: taxa média da fonte)."},
        )
        pdb_ms: float | None = Field(
            None,
            gt=0,
            description="Override of the 5QI PDB.",
            json_schema_extra={"unit": "ms", "description_pt": "Substitui o PDB do 5QI."},
        )

    params: Params


@register(
    "traffic",
    "video_ngmn",
    summary="NGMN video streaming: 8 truncated-Pareto slices per 100 ms frame (~64 kbit/s).",
    summary_pt=("Streaming de vídeo NGMN: 8 fatias de vídeo (Pareto truncada) por quadro de 100 ms (~64 kbit/s)."),
    description=__doc__ or "",
    references=["NGMN Alliance, 'NGMN Radio Access Performance Evaluation Methodology', v1.0, 2008", *_COMMON_REFS],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[{"frame_ms": 20.0}],
)
class NgmnVideoTraffic(PacketTraffic):
    """NGMN near-real-time video.

    PT-BR: Vídeo NGMN quase tempo real.
    """

    MODEL = "video_ngmn"

    class Params(_QueueParams):
        frame_ms: float = Field(
            100.0,
            gt=0,
            description="Frame period.",
            json_schema_extra={"unit": "ms", "description_pt": "Período de quadro."},
        )
        slices_per_frame: int = Field(
            8, ge=1, description="Packets per frame.", json_schema_extra={"description_pt": "Pacotes por quadro."}
        )
        size_k_bytes: float = Field(
            40.0,
            gt=0,
            description="Pareto scale of slice size.",
            json_schema_extra={"unit": "B", "description_pt": "Escala de Pareto do tamanho da fatia de vídeo."},
        )
        size_alpha: float = Field(
            1.2,
            gt=1,
            description="Pareto shape of slice size.",
            json_schema_extra={"description_pt": "Forma de Pareto do tamanho da fatia de vídeo."},
        )
        size_max_bytes: float = Field(
            250.0,
            gt=0,
            description="Slice size cap.",
            json_schema_extra={"unit": "B", "description_pt": "Teto do tamanho da fatia de vídeo."},
        )
        gap_k_ms: float = Field(
            2.5,
            gt=0,
            description="Pareto scale of inter-slice gap.",
            json_schema_extra={"unit": "ms", "description_pt": "Escala de Pareto do intervalo entre fatias de vídeo."},
        )
        gap_alpha: float = Field(
            1.2,
            gt=1,
            description="Pareto shape of inter-slice gap.",
            json_schema_extra={"description_pt": "Forma de Pareto do intervalo entre fatias de vídeo."},
        )
        gap_max_ms: float = Field(
            12.5,
            gt=0,
            description="Inter-slice gap cap.",
            json_schema_extra={"unit": "ms", "description_pt": "Teto do intervalo entre fatias de vídeo."},
        )
        phase: Literal["random", "zero"] = Field(
            "random", description="Per-UE frame phase.", json_schema_extra={"description_pt": "Fase de quadro por UE."}
        )
        five_qi: int = Field(
            6,
            description="5QI (TS 23.501 Table 5.7.4-1; 6 = buffered streaming).",
            json_schema_extra={"description_pt": "5QI (TS 23.501 Tabela 5.7.4-1; 6 = streaming com buffer)."},
        )
        gbr_bps: float | None = Field(
            None,
            ge=0,
            description="GBR (default: mean source rate).",
            json_schema_extra={"description_pt": "GBR (padrão: taxa média da fonte)."},
        )
        pdb_ms: float | None = Field(
            None,
            gt=0,
            description="Override of the 5QI PDB.",
            json_schema_extra={"unit": "ms", "description_pt": "Substitui o PDB do 5QI."},
        )

    params: Params


@register(
    "traffic",
    "xr",
    summary="3GPP TR 38.838 XR/cloud gaming DL: one truncated-Gaussian frame per 1/fps with ±4 ms jitter.",
    summary_pt=("3GPP TR 38.838 XR/cloud gaming DL: um quadro gaussiano truncado a cada 1/fps com jitter de ±4 ms."),
    description=__doc__ or "",
    references=["3GPP TR 38.838 V17.0.0 §5.1 (XR DL traffic models)", *_COMMON_REFS],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[{"rate_mbps": 8.0, "fps": 30.0, "pdb_ms": 15.0}],
)
class XrTraffic(PacketTraffic):
    """XR video frames (PDU sets modelled as one logical packet).

    PT-BR: Quadros de vídeo XR (PDU sets modelados como um pacote lógico).
    """

    MODEL = "xr"

    class Params(_QueueParams):
        rate_mbps: float = Field(
            30.0,
            gt=0,
            description="Mean source rate R.",
            json_schema_extra={"unit": "Mbit/s", "description_pt": "Taxa média da fonte R."},
        )
        fps: float = Field(
            60.0,
            gt=0,
            description="Frames per second.",
            json_schema_extra={"unit": "1/s", "description_pt": "Quadros por segundo."},
        )
        size_std_frac: float = Field(
            0.105,
            ge=0,
            description="Frame-size std / mean.",
            json_schema_extra={"description_pt": "Desvio-padrão do tamanho do quadro / média."},
        )
        size_min_frac: float = Field(
            0.5,
            gt=0,
            description="Lower truncation of the size / mean.",
            json_schema_extra={"description_pt": "Truncamento inferior do tamanho / média."},
        )
        size_max_frac: float = Field(
            1.5,
            gt=0,
            description="Upper truncation of the size / mean.",
            json_schema_extra={"description_pt": "Truncamento superior do tamanho / média."},
        )
        jitter_std_ms: float = Field(
            2.0,
            ge=0,
            description="Arrival jitter std.",
            json_schema_extra={"unit": "ms", "description_pt": "Desvio-padrão do jitter de chegada."},
        )
        jitter_max_ms: float = Field(
            4.0,
            ge=0,
            description="Jitter truncation ±.",
            json_schema_extra={"unit": "ms", "description_pt": "Truncamento do jitter ±."},
        )
        phase: Literal["random", "zero"] = Field(
            "random", description="Per-UE frame phase.", json_schema_extra={"description_pt": "Fase de quadro por UE."}
        )
        five_qi: int = Field(
            89,
            description="5QI (TS 23.501 Table 5.7.4-1).",
            json_schema_extra={"description_pt": "5QI (TS 23.501 Tabela 5.7.4-1)."},
        )
        gbr_bps: float | None = Field(
            None, ge=0, description="GBR (default: R).", json_schema_extra={"description_pt": "GBR (padrão: R)."}
        )
        pdb_ms: float | None = Field(
            10.0,
            gt=0,
            description="RAN PDB (TR 38.838: 10 ms VR/AR, 15 ms CG).",
            json_schema_extra={"unit": "ms", "description_pt": "PDB da RAN (TR 38.838: 10 ms VR/AR, 15 ms CG)."},
        )

    params: Params


# ============================================================================ mixture / mistura
_MODELS = ("full_buffer", "cbr", "ftp3", "voip", "video_ngmn", "xr")
_DEFAULT_5QI = {"full_buffer": 9, "cbr": 9, "ftp3": 9, "voip": 1, "video_ngmn": 6, "xr": 89}
_MODEL_PARAMS: dict[str, type[ParamsModel]] = {
    "cbr": CbrTraffic.Params,
    "ftp3": Ftp3Traffic.Params,
    "voip": VoipTraffic.Params,
    "video_ngmn": NgmnVideoTraffic.Params,
    "xr": XrTraffic.Params,
}


class TrafficGroup(BaseModel):
    """One group of a mixture.

    PT-BR: Um grupo de uma mistura.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    model: Literal["full_buffer", "cbr", "ftp3", "voip", "video_ngmn", "xr"]
    fraction: float | None = Field(None, ge=0, le=1)
    count: int | None = Field(None, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)
    five_qi: int | None = None
    gbr_bps: float | None = Field(None, ge=0)
    pdb_ms: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _check(self) -> TrafficGroup:
        lookup(self.five_qi if self.five_qi is not None else _DEFAULT_5QI[self.model])
        if self.model in _MODEL_PARAMS:  # validate model parameters (only model-specific keys)
            # PT: valida os parâmetros do modelo (apenas as chaves específicas do modelo)
            allowed = set(_MODEL_PARAMS[self.model].model_fields) - set(_QueueParams.model_fields)
            allowed -= {"five_qi", "gbr_bps", "pdb_ms"}
            bad = set(self.params) - allowed
            if bad:
                raise ValueError(f"unknown parameters for {self.model}: {sorted(bad)}")
            _MODEL_PARAMS[self.model].model_validate(self.params)
        elif self.params:
            raise ValueError("full_buffer takes no parameters")
        return self


def largest_remainder(fractions: np.ndarray, n: int) -> np.ndarray:
    """Integer counts summing to ``n`` proportional to ``fractions`` (Hamilton's method).

    PT-BR: Contagens inteiras que somam ``n`` proporcionais a ``fractions`` (método de Hamilton).
    """
    f = np.asarray(fractions, dtype=float)
    q = f / f.sum() * n
    c = np.floor(q).astype(np.int64)
    rest = n - int(c.sum())
    if rest > 0:
        c[np.argsort(-(q - c), kind="stable")[:rest]] += 1
    return c


@register(
    "traffic",
    "mix",
    summary="Mixture of traffic models by UE group (fraction/count/by_ue_index), each with its own 5QI.",
    summary_pt=(
        "Mistura de modelos de tráfego por grupo de UEs (fraction/count/by_ue_index), cada um com seu próprio 5QI."
    ),
    description=__doc__ or "",
    references=_COMMON_REFS,
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {
            "groups": [
                {
                    "name": "embb",
                    "fraction": 0.5,
                    "model": "ftp3",
                    "params": {"file_size_bytes": 20000, "lambda_per_s": 5},
                },
                {"name": "voice", "fraction": 0.25, "model": "voip"},
                {"name": "xr", "fraction": 0.25, "model": "xr", "params": {"rate_mbps": 2.0}, "five_qi": 89},
            ]
        },
        {
            "assignment": "count",
            "groups": [
                {"name": "fb", "count": 4, "model": "full_buffer"},
                {"name": "cbr", "count": 8, "model": "cbr", "params": {"size_bytes": 200, "period_ms": 2}},
            ],
        },
    ],
)
class MixTraffic(PacketTraffic):
    """Per-group traffic mixture (``traffic_qos.md`` §4.7).

    PT-BR: Mistura de tráfego por grupo (``traffic_qos.md`` §4.7).
    """

    class Params(_QueueParams):
        assignment: Literal["fraction", "count", "by_ue_index"] = Field(
            "fraction",
            description="fraction/count: random UE permutation; by_ue_index: contiguous blocks.",
            json_schema_extra={
                "description_pt": "fraction/count: permutação aleatória dos UEs; by_ue_index: blocos contíguos."
            },
        )
        groups: tuple[TrafficGroup, ...] = Field(
            (TrafficGroup(name="default", model="ftp3", fraction=1.0),),
            description="Traffic groups.",
            json_schema_extra={"description_pt": "Grupos de tráfego."},
        )

        @model_validator(mode="after")
        def _sum(self) -> Any:
            if not self.groups:
                raise ValueError("at least one group is required")
            if self.assignment in ("fraction", "by_ue_index") and all(g.count is None for g in self.groups):
                tot = sum(g.fraction or 0.0 for g in self.groups)
                if abs(tot - 1.0) > 1e-9:
                    raise ValueError(f"group fractions must sum to 1 (got {tot})")
            if self.assignment == "count" and any(g.count is None for g in self.groups):
                raise ValueError("assignment=count needs a count in every group")
            return self

    params: Params

    def _groups(self) -> list[_GroupSpec]:
        return [
            _GroupSpec(
                g.name,
                g.model,
                g.params,
                g.five_qi if g.five_qi is not None else _DEFAULT_5QI[g.model],
                g.gbr_bps,
                g.pdb_ms,
            )
            for g in self.params.groups
        ]

    def counts(self, n_ue: int) -> np.ndarray:
        gs = self.params.groups
        if self.params.assignment == "count" or all(g.fraction is None for g in gs):
            c = np.array([g.count or 0 for g in gs], dtype=np.int64)
            if c.sum() != n_ue:
                raise ValueError(f"group counts sum to {int(c.sum())}, but there are {n_ue} UEs")
            return c
        return largest_remainder(np.array([g.fraction or 0.0 for g in gs]), n_ue)

    def _assign(self, n_ue: int, rng: np.random.Generator | None) -> np.ndarray:
        c = self.counts(n_ue)
        grp = np.repeat(np.arange(c.size), c)
        if self.params.assignment != "by_ue_index" and rng is not None:
            grp = grp[rng.permutation(n_ue)]
        return grp

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        if self.params.assignment == "by_ue_index":  # deterministic: known before the first arrival
            # PT: determinístico: conhecido antes da primeira chegada
            self.group = self._assign(info.n_ues, None)
            self._setup_qos(info.slot_duration_s)


# RLC AM wrapper (registered with the built-in traffic models; module listed here so that it is
# loaded with ``vektorran.traffic.models``, see core.registry.BUILTIN_MODULES)
# PT: wrapper RLC AM (registrado com os modelos de tráfego embutidos; módulo listado aqui para ser carregado com
# ``vektorran.traffic.models``, ver core.registry.BUILTIN_MODULES)
from vektorran.traffic import rlc_am as _rlc_am  # noqa: E402, F401
