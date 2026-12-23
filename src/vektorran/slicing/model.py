"""Data model of RAN slicing (``docs/specs/slicing.md`` §2–§4).

* :class:`SliceTable` — the static description of the slices (names, S-NSSAI, RRM-policy ratios, SLA targets)
  as arrays ``[S]``, built from :class:`vektorran.core.config.SliceConfig` entries.
* :class:`SliceState` — what a ``slice_allocator`` sees at a decision: per cell and slice ``[C,S]`` demand,
  active UEs, per-PRB rate estimate, HOL delay and recent PRB share.
* :class:`SliceBudget` — the decision: integer PRB ``quota`` (guaranteed region), ``cap`` (maximum with the
  shared PRBs) and ``dedicated`` (never lent to another slice) per cell and slice.
* :class:`SliceSlotStats` — per-slot KPIs, published in ``SlotReport.extra["slicing"]``.

PT-BR: Modelo de dados do fatiamento da RAN (``docs/specs/slicing.md`` §2–§4).

* :class:`SliceTable` — a descrição estática das fatias (nomes, S-NSSAI, razões da política de RRM, metas de SLA)
  como arrays ``[S]``, construída a partir de entradas :class:`vektorran.core.config.SliceConfig`.
* :class:`SliceState` — o que um ``slice_allocator`` vê numa decisão: por célula e fatia ``[C,S]`` demanda, UEs
  ativos, estimativa de taxa por PRB, atraso HOL e fração recente de PRBs.
* :class:`SliceBudget` — a decisão: ``quota`` inteira de PRBs (região garantida), ``cap`` (máximo com os PRBs
  compartilhados) e ``dedicated`` (nunca emprestados a outra fatia) por célula e fatia.
* :class:`SliceSlotStats` — KPIs por slot, publicados em ``SlotReport.extra["slicing"]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["SliceBudget", "SliceSlotStats", "SliceState", "SliceTable", "quota_from_shares", "ratio_prbs"]


def ratio_prbs(ratio: np.ndarray, n_rb: int) -> np.ndarray:
    """PRBs of a resource ratio: ``floor(ratio·n_rb)`` (a guarantee never exceeds its ratio).

    PT-BR: PRBs de uma razão de recurso: ``floor(ratio·n_rb)`` (uma garantia nunca passa da sua razão).
    """
    return np.floor(np.asarray(ratio, dtype=float) * n_rb + 1e-9).astype(np.int64)


def quota_from_shares(shares: np.ndarray, n_rb: int) -> np.ndarray:
    """Integer PRB quotas ``[C,S]`` from shares ``[C,S]`` (largest-remainder / Hamilton method per cell).

    Shares must be finite and ``>= 0`` (``ValueError`` otherwise); a row summing to more than 1 is normalized.
    Each row sums to ``floor(min(Σ shares, 1)·n_rb)`` and every quota is within 1 PRB of ``share·n_rb``.

    PT-BR: Cotas inteiras de PRB ``[C,S]`` a partir de frações ``[C,S]`` (método do maior resto / Hamilton por
    célula). As frações devem ser finitas e ``>= 0`` (``ValueError`` caso contrário); uma linha que soma mais que 1 é
    normalizada. Cada linha soma ``floor(min(Σ frações, 1)·n_rb)`` e toda cota fica a menos de 1 PRB de
    ``fração·n_rb``.
    """
    s = np.atleast_2d(np.asarray(shares, dtype=float))
    if not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError(f"slice shares must be finite and >= 0, got {s.tolist()}")
    tot = s.sum(axis=1, keepdims=True)
    s = np.where(tot > 1.0, s / np.where(tot > 0, tot, 1.0), s)
    target = np.floor(np.minimum(tot[:, 0], 1.0) * n_rb + 1e-9).astype(np.int64)
    q = s * n_rb
    base = np.floor(q + 1e-9).astype(np.int64)
    rest = target - base.sum(axis=1)
    out = base.copy()
    for c in np.flatnonzero(rest > 0):
        order = np.argsort(-(q[c] - base[c]), kind="stable")[: int(rest[c])]
        out[c, order] += 1
    return out


@dataclass
class SliceTable:
    """Static slice description, arrays ``[S]`` (see module docstring).

    PT-BR: Descrição estática das fatias, arrays ``[S]`` (ver a docstring do módulo).
    """

    names: list[str]
    types: list[str]
    sst: np.ndarray
    sd: list[str | None]
    share: np.ndarray  # fixed share (nan = not given) / PT: fração fixa (nan = não dada)
    min_ratio: np.ndarray
    max_ratio: np.ndarray
    dedicated_ratio: np.ndarray
    priority: np.ndarray
    weight: np.ndarray
    thpt_ue_bps: np.ndarray  # 0 = no target / PT: 0 = sem meta
    thpt_slice_bps: np.ndarray  # 0 = no target / PT: 0 = sem meta
    delay_budget_s: np.ndarray  # inf = no target / PT: inf = sem meta

    @property
    def n(self) -> int:
        """Number of slices.

        PT-BR: Número de fatias.
        """
        return len(self.names)

    @classmethod
    def from_configs(cls, slices: Sequence[Any]) -> SliceTable:
        """Build from :class:`~vektorran.core.config.SliceConfig` objects (or equivalent mappings).

        PT-BR: Constrói a partir de objetos :class:`~vektorran.core.config.SliceConfig` (ou mapeamentos equivalentes).
        """
        from vektorran.core.config import SliceConfig

        cs = [s if isinstance(s, SliceConfig) else SliceConfig.model_validate(s) for s in slices]

        def arr(key: str, none: float) -> np.ndarray:
            """Array [S] of a SliceConfig field (``none`` where unset).

            PT-BR: Array [S] de um campo de SliceConfig (``none`` onde não dado).
            """
            return np.array([none if getattr(s, key) is None else float(getattr(s, key)) for s in cs], dtype=float)

        delay = arr("max_delay_ms", np.inf) / 1e3
        return cls(
            names=[s.name for s in cs],
            types=[s.type for s in cs],
            sst=np.array([-1 if s.sst is None else int(s.sst) for s in cs], dtype=np.int64),
            sd=[s.sd for s in cs],
            share=arr("share", np.nan),
            min_ratio=arr("min_ratio", 0.0),
            max_ratio=arr("max_ratio", 1.0),
            dedicated_ratio=arr("dedicated_ratio", 0.0),
            priority=arr("priority", 0.0),
            weight=arr("weight", 1.0),
            thpt_ue_bps=arr("thpt_per_ue_bps", 0.0),
            thpt_slice_bps=arr("thpt_per_slice_bps", 0.0),
            delay_budget_s=delay,
        )

    def snssai(self, s: int) -> str:
        """S-NSSAI of slice ``s`` as ``"SST"`` or ``"SST-SD"`` (TS 23.003 §28.4.2, to be confirmed).

        PT-BR: S-NSSAI da fatia ``s`` como ``"SST"`` ou ``"SST-SD"`` (TS 23.003 §28.4.2, a confirmar).
        """
        sd = self.sd[s]
        return f"{int(self.sst[s])}" + (f"-{sd.upper()}" if sd else "")

    def fixed_shares(self) -> np.ndarray:
        """Shares ``[S]`` of the static allocator: the given ``share`` values, the rest split equally.

        PT-BR: Frações ``[S]`` do alocador estático: os valores ``share`` dados, o resto dividido igualmente.
        """
        sh = self.share.copy()
        free = np.isnan(sh)
        if free.any():
            left = max(0.0, 1.0 - float(np.nansum(sh)))
            sh[free] = left / int(free.sum())
        return sh

    def sharing_order(self) -> np.ndarray:
        """Slice indices by decreasing priority (stable: configuration order on ties; the sliced scheduler first
        splits the shared PRBs between equal-priority slices by ``weight``).

        PT-BR: Índices das fatias por prioridade decrescente (estável: ordem de configuração nos empates; o
        escalonador fatiado primeiro divide os PRBs compartilhados entre fatias de mesma prioridade por ``weight``).
        """
        return np.argsort(-self.priority, kind="stable")


@dataclass
class SliceState:
    """Input of a ``slice_allocator`` decision (arrays ``[C,S]`` unless noted).

    PT-BR: Entrada de uma decisão de ``slice_allocator`` (arrays ``[C,S]`` salvo indicação).
    """

    slot: int
    n_rb: int
    slot_duration_s: float
    table: SliceTable
    n_ues: np.ndarray  # attached UEs / PT: UEs conectados
    n_active: np.ndarray  # eligible UEs with data or a pending retx / PT: UEs elegíveis com dados ou retx
    demand_bits: np.ndarray  # queued bits (inf = full buffer) / PT: bits na fila (inf = buffer cheio)
    bits_per_prb: np.ndarray  # mean estimate over the active UEs and PRBs (0 = none) / PT: média estimada
    hol_max_s: np.ndarray  # largest HOL delay of the active UEs / PT: maior atraso HOL dos UEs ativos
    share_ewma: np.ndarray  # EWMA of the PRB share actually used / PT: EWMA da fração de PRBs usada
    served_ewma_bps: np.ndarray  # EWMA of the served rate per cell and slice / PT: EWMA da taxa servida

    @property
    def n_cells(self) -> int:
        """Number of cells.

        PT-BR: Número de células.
        """
        return int(self.n_ues.shape[0])

    @property
    def n_slices(self) -> int:
        """Number of slices.

        PT-BR: Número de fatias.
        """
        return int(self.n_ues.shape[1])

    def demand_prbs(self) -> np.ndarray:
        """PRBs ``[C,S]`` needed to empty the queues at the estimated rate (``n_rb`` for full buffer or no
        estimate with data, 0 without data).

        PT-BR: PRBs ``[C,S]`` necessários para esvaziar as filas à taxa estimada (``n_rb`` para buffer cheio ou sem
        estimativa com dados, 0 sem dados).
        """
        d = np.asarray(self.demand_bits, dtype=float)
        bpp = np.asarray(self.bits_per_prb, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            need = np.where(bpp > 0, np.ceil(d / np.where(bpp > 0, bpp, 1.0)), np.inf)
        need = np.where(d > 0, need, 0.0)
        need = np.where(self.n_active > 0, need, 0.0)
        return np.minimum(need, self.n_rb).astype(np.int64)

    def gbr_prbs(self) -> np.ndarray:
        """PRBs ``[C,S]`` that carry the throughput target of the active slices at the estimated rate.

        PT-BR: PRBs ``[C,S]`` que levam a meta de vazão das fatias ativas à taxa estimada.
        """
        t = self.table
        rate = t.thpt_ue_bps[None, :] * self.n_active + t.thpt_slice_bps[None, :] * (self.n_active > 0)
        bits = rate * self.slot_duration_s
        bpp = np.asarray(self.bits_per_prb, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            need = np.where(bpp > 0, np.ceil(bits / np.where(bpp > 0, bpp, 1.0) - 1e-9), np.where(bits > 0, np.inf, 0))
        return np.minimum(np.where(bits > 0, need, 0.0), self.n_rb).astype(np.int64)


@dataclass
class SliceBudget:
    """Integer PRB budget ``[C,S]`` of one decision (see module docstring).

    PT-BR: Orçamento inteiro de PRBs ``[C,S]`` de uma decisão (ver a docstring do módulo).
    """

    quota: np.ndarray
    cap: np.ndarray
    dedicated: np.ndarray

    @classmethod
    def fixed(
        cls,
        quota: np.ndarray,
        share_unused: bool,
        n_rb: int,
        cap: np.ndarray | None = None,
        dedicated: np.ndarray | None = None,
    ) -> SliceBudget:
        """Budget of fixed quotas: with ``share_unused`` the slices may use the PRBs left over (up to ``cap``,
        default ``n_rb``) and keep ``dedicated`` (default 0) PRBs reserved; otherwise the quotas are hard
        (``cap = dedicated = quota``).

        PT-BR: Orçamento de cotas fixas: com ``share_unused`` as fatias podem usar os PRBs que sobram (até ``cap``,
        padrão ``n_rb``) e mantêm ``dedicated`` (padrão 0) PRBs reservados; senão as cotas são rígidas
        (``cap = dedicated = quota``).
        """
        q = np.asarray(quota, dtype=np.int64)
        if not share_unused:
            return cls(quota=q, cap=q.copy(), dedicated=q.copy())
        c = np.full_like(q, n_rb) if cap is None else np.maximum(np.asarray(cap, dtype=np.int64), q)
        d = np.zeros_like(q) if dedicated is None else np.minimum(np.asarray(dedicated, dtype=np.int64), q)
        return cls(quota=q, cap=c, dedicated=d)

    def check(self, n_rb: int, shape: tuple[int, int] | None = None) -> SliceBudget:
        """Validate the invariants (raises ``ValueError``) and return ``self`` as int64 arrays.

        PT-BR: Valida os invariantes (levanta ``ValueError``) e devolve ``self`` como arrays int64.
        """
        q, c, d = (np.asarray(x) for x in (self.quota, self.cap, self.dedicated))
        if shape is not None and not (q.shape == c.shape == d.shape == shape):
            raise ValueError(f"slice budget arrays must have shape {shape}, got {q.shape}, {c.shape}, {d.shape}")
        for name, x in (("quota", q), ("cap", c), ("dedicated", d)):
            if not np.issubdtype(x.dtype, np.integer):
                raise ValueError(f"slice budget {name} must be integer PRB counts")
        if np.any(d < 0) or np.any(d > q) or np.any(q > c) or np.any(c > n_rb):
            raise ValueError("slice budget must satisfy 0 <= dedicated <= quota <= cap <= n_rb")
        if np.any(q.sum(axis=1) > n_rb):
            raise ValueError(f"slice quotas of a cell sum to more than n_rb = {n_rb}")
        self.quota, self.cap, self.dedicated = (x.astype(np.int64) for x in (q, c, d))
        return self


@dataclass
class SliceSlotStats:
    """Per-slot slicing KPIs (``SlotReport.extra["slicing"]``); arrays ``[C,S]`` unless noted.

    ``guarantee`` is the isolation ratio ``prb / min(quota, demand)`` clipped to [0, 1] (``nan`` where the
    slice asked for nothing); ``violated`` flags the active (cell, slice) pairs that missed an SLA target
    (throughput EWMA below ``thpt_per_ue_bps`` / ``thpt_per_slice_bps`` or HOL delay above ``max_delay_ms``).

    PT-BR: KPIs de fatiamento por slot (``SlotReport.extra["slicing"]``); arrays ``[C,S]`` salvo indicação.

    ``guarantee`` é a razão de isolamento ``prb / min(quota, demanda)`` limitada a [0, 1] (``nan`` onde a fatia não
    pediu nada); ``violated`` marca os pares (célula, fatia) ativos que perderam uma meta de SLA (EWMA de vazão
    abaixo de ``thpt_per_ue_bps`` / ``thpt_per_slice_bps`` ou atraso HOL acima de ``max_delay_ms``).
    """

    slot: int
    names: list[str]
    ue_slice: np.ndarray  # [U] slice of every UE / PT: [U] fatia de todo UE
    quota: np.ndarray
    cap: np.ndarray
    dedicated: np.ndarray
    prb: np.ndarray
    served_bits: np.ndarray
    active: np.ndarray
    violated: np.ndarray
    hol_max_s: np.ndarray
    guarantee: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)
