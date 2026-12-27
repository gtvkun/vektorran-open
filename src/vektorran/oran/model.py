"""Data model of the O-RAN-style interface (``docs/specs/oran.md`` §2–§3).

* :class:`E2NodeInfo` — static description of the simulated RAN as an E2 node: cells, gNBs (sites), slices, the
  scheduler parameters that can be controlled and the control kinds the node supports.
* :class:`KpmSubscription` — what an xApp asks for: report period and granularity period in slots, levels
  (cell / slice / UE) and, optionally, a subset of the measurements.
* :class:`KpmReport` — one periodic measurement report: per granularity period, arrays per cell ``[G,C]``,
  per cell and slice ``[G,C,S]`` and per UE ``[G,U]``.
* :class:`RcControl` and its subclasses — the RC-style control actions; :meth:`RcControl.check` validates a
  control against an :class:`E2NodeInfo` and raises :class:`ControlError` when it is invalid.

These are E2-inspired data structures, not an implementation of the O-RAN E2AP/E2SM encodings.

PT-BR: Modelo de dados da interface no estilo O-RAN (``docs/specs/oran.md`` §2–§3).

* :class:`E2NodeInfo` — descrição estática da RAN simulada como um nó E2: células, gNBs (sites), fatias, os
  parâmetros do escalonador que podem ser controlados e os tipos de controle que o nó aceita.
* :class:`KpmSubscription` — o que um xApp solicita: período de relatório e período de granularidade em slots,
  níveis (célula / fatia / UE) e, opcionalmente, um subconjunto das medidas.
* :class:`KpmReport` — um relatório periódico de medidas: para cada período de granularidade, arrays por célula
  ``[G,C]``, por célula e fatia ``[G,C,S]`` e por UE ``[G,U]``.
* :class:`RcControl` e suas subclasses — as ações de controle no estilo RC; :meth:`RcControl.check` valida um
  controle contra um :class:`E2NodeInfo` e levanta :class:`ControlError` quando ele é inválido.

São estruturas de dados inspiradas na interface E2, e não uma implementação das codificações E2AP/E2SM da O-RAN.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

__all__ = [
    "CELL_METRICS",
    "CIO_RANGE_DB",
    "LEVELS",
    "SLICE_METRICS",
    "UE_METRICS",
    "UE_WEIGHT_MAX",
    "ControlError",
    "E2NodeInfo",
    "HandoverOffsetControl",
    "KpmReport",
    "KpmSubscription",
    "RcControl",
    "ReadOnlyMap",
    "SchedulerInfo",
    "SchedulerParamsControl",
    "SliceQuotaControl",
    "SliceWeightControl",
    "UeWeightControl",
    "as_controls",
]

#: Report levels. / PT: Níveis de relatório.
LEVELS: tuple[str, ...] = ("cell", "slice", "ue")

#: Measurements per cell ``[G,C]`` (``docs/specs/oran.md`` §3.2).
# PT: Medidas por célula ``[G,C]`` (``docs/specs/oran.md`` §3.2).
CELL_METRICS: tuple[str, ...] = (
    "prb_used",
    "prb_util",
    "thp_bps",
    "active_ues",
    "buffer_bits",
    "hol_delay_s",
    "hol_delay_max_s",
    "cqi",
    "sinr_db",
    "bler",
)
#: Measurements per cell and slice ``[G,C,S]``. / PT: Medidas por célula e fatia ``[G,C,S]``.
SLICE_METRICS: tuple[str, ...] = (
    "prb_used",
    "prb_quota",
    "thp_bps",
    "active_ues",
    "buffer_bits",
    "hol_delay_s",
    "hol_delay_max_s",
    "bler",
)
#: Measurements per UE ``[G,U]``. / PT: Medidas por UE ``[G,U]``.
UE_METRICS: tuple[str, ...] = (
    "serving_cell",
    "slice",
    "prb_used",
    "thp_bps",
    "buffer_bits",
    "hol_delay_s",
    "cqi",
    "sinr_db",
    "bler",
)
_METRICS = {"cell": CELL_METRICS, "slice": SLICE_METRICS, "ue": UE_METRICS}

#: Accepted range of a handover cell individual offset (dB). / PT: Faixa aceita de um offset individual de célula.
CIO_RANGE_DB: tuple[float, float] = (-24.0, 24.0)

#: Largest accepted per-UE scheduler weight. / PT: Maior peso por UE aceito no escalonador.
UE_WEIGHT_MAX: float = 1e6


class ControlError(ValueError):
    """An RC-style control that the E2 node cannot accept (wrong shape, out of range, unsupported).

    PT-BR: Um controle no estilo RC que o nó E2 não pode aceitar (forma errada, fora da faixa, não suportado).
    """


# ====================================================================== E2 node / nó E2
class ReadOnlyMap(Mapping):
    """A read-only mapping (unlike ``types.MappingProxyType`` it can be copied and pickled with the simulator).

    PT-BR: Um mapeamento somente leitura (ao contrário de ``types.MappingProxyType``, pode ser copiado e serializado
    junto com o simulador).
    """

    __slots__ = ("_d",)

    def __init__(self, data: Mapping[Any, Any] | None = None):
        object.__setattr__(self, "_d", dict(data or {}))

    def __getitem__(self, key: Any) -> Any:
        return self._d[key]

    def __iter__(self) -> Any:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def __repr__(self) -> str:
        return repr(self._d)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ReadOnlyMap is read-only")

    def __reduce__(self) -> Any:
        return (ReadOnlyMap, (self._d,))


@dataclass(frozen=True)
class SchedulerInfo:
    """A controllable scheduler of the node: registered name, parameter model, current scalar parameters (read
    only), the parameters a ``scheduler_params`` control may change (``runtime_params``: those the scheduler reads
    at every slot) and whether it honours ``ue_weight`` controls.

    PT-BR: Um escalonador controlável do nó: nome registrado, modelo de parâmetros, parâmetros escalares atuais
    (somente leitura), os parâmetros que um controle ``scheduler_params`` pode alterar (``runtime_params``: os que
    o escalonador lê a cada slot) e se ele aceita controles ``ue_weight``.
    """

    name: str
    params_model: type
    params: Mapping[str, Any]
    ue_weights: bool = False
    runtime_params: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", ReadOnlyMap(self.params))
        object.__setattr__(self, "runtime_params", frozenset(self.runtime_params))


@dataclass(frozen=True)
class E2NodeInfo:
    """Static view of the simulated RAN as one E2 node (module docstring).

    ``schedulers`` maps ``""`` (no slicing) or a slice name to its :class:`SchedulerInfo`. ``controls`` lists the
    :attr:`RcControl.kind` values the node accepts. ``slice_delay_budget_s`` is ``inf`` for slices without a delay
    target.

    PT-BR: Visão estática da RAN simulada como um único nó E2 (docstring do módulo).

    ``schedulers`` associa ``""`` (sem fatiamento) ou o nome de uma fatia ao seu :class:`SchedulerInfo`.
    ``controls`` lista os valores de :attr:`RcControl.kind` que o nó aceita. ``slice_delay_budget_s`` vale ``inf``
    para fatias sem meta de atraso.
    """

    n_cells: int
    n_ues: int
    n_rb: int
    slot_duration_s: float
    cell_site: tuple[int, ...]
    slice_names: tuple[str, ...] = ("default",)
    sliced: bool = False
    slice_allocator: str | None = None
    slice_delay_budget_s: tuple[float, ...] = (math.inf,)
    slice_initial_shares: tuple[float, ...] = (1.0,)
    schedulers: Mapping[str, SchedulerInfo] = field(default_factory=dict)
    handover_cio: bool = False
    controls: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "schedulers", ReadOnlyMap(self.schedulers))

    @property
    def n_slices(self) -> int:
        """Number of slices (1 without slicing).

        PT-BR: Número de fatias (1 sem fatiamento).
        """
        return len(self.slice_names)

    @property
    def n_gnbs(self) -> int:
        """Number of gNBs (sites).

        PT-BR: Número de gNBs (sites).
        """
        return len(set(self.cell_site))

    def slots(self, period_ms: float) -> int:
        """Whole number of slots in ``period_ms`` (at least 1).

        PT-BR: Número inteiro de slots em ``period_ms`` (no mínimo 1).
        """
        return max(1, round(float(period_ms) * 1e-3 / self.slot_duration_s))

    def supports(self, kind: str) -> bool:
        """True if the node accepts controls of ``kind``.

        PT-BR: True se o nó aceita controles do tipo ``kind``.
        """
        return kind in self.controls


# ====================================================================== KPM / KPM
@dataclass(frozen=True)
class KpmSubscription:
    """KPM-style subscription: one report every ``period_slots`` slots, with one value per ``granularity_slots``
    slots (``None`` = the period), for the ``levels`` and, optionally, only the ``metrics`` named
    (``"level.name"`` or a bare name for every level).

    PT-BR: Assinatura no estilo KPM: um relatório a cada ``period_slots`` slots, com um valor a cada
    ``granularity_slots`` slots (``None`` = o período), para os ``levels`` e, opcionalmente, só as ``metrics``
    citadas (``"nível.nome"`` ou um nome simples para todos os níveis).
    """

    period_slots: int
    granularity_slots: int | None = None
    levels: tuple[str, ...] = LEVELS
    metrics: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if int(self.period_slots) < 1:
            raise ValueError(f"KpmSubscription: period_slots must be >= 1, got {self.period_slots}")
        g = self.granularity
        if g < 1 or self.period_slots % g:
            raise ValueError(f"KpmSubscription: granularity_slots={g} must divide period_slots={self.period_slots}")
        bad = [lv for lv in self.levels if lv not in LEVELS]
        if bad or not self.levels:
            raise ValueError(f"KpmSubscription: levels must be a non-empty subset of {LEVELS}, got {self.levels}")
        for m in self.metrics or ():
            lv, _, name = m.rpartition(".")
            known = _METRICS[lv] if lv in _METRICS else sum(_METRICS.values(), ())
            if name not in known:
                raise ValueError(f"KpmSubscription: unknown measurement {m!r}")

    @property
    def granularity(self) -> int:
        """Granularity period in slots.

        PT-BR: Período de granularidade em slots.
        """
        return int(self.granularity_slots or self.period_slots)

    @property
    def n_bins(self) -> int:
        """Granularity periods per report (``G``).

        PT-BR: Períodos de granularidade por relatório (``G``).
        """
        return int(self.period_slots) // self.granularity

    def wants(self, level: str, name: str) -> bool:
        """True if measurement ``name`` of ``level`` is part of the subscription.

        PT-BR: True se a medida ``name`` do nível ``level`` faz parte da assinatura.
        """
        if level not in self.levels:
            return False
        return self.metrics is None or name in self.metrics or f"{level}.{name}" in self.metrics


@dataclass
class KpmReport:
    """One KPM-style report (module docstring). ``slot_start``..``slot_end`` (inclusive) is the window;
    ``cell`` / ``slice`` / ``ue`` hold ``[G,...]`` arrays, one row per granularity period, oldest first.

    PT-BR: Um relatório no estilo KPM (docstring do módulo). ``slot_start``..``slot_end`` (inclusive) é a janela;
    ``cell`` / ``slice`` / ``ue`` contêm arrays ``[G,...]``, uma linha por período de granularidade, do mais
    antigo ao mais recente.

    ``weights`` holds, per level, the denominators ``[G,...]`` of the ratio metrics (active UE-slots for
    ``hol_delay_s``, transport blocks sent for ``bler``, CQI samples for ``cqi``, UE-slots for the cell
    ``sinr_db``), so that :meth:`mean` pools them instead of averaging ratios.

    PT-BR: ``weights`` guarda, por nível, os denominadores ``[G,...]`` das medidas que são razões (pares UE-slot
    ativos para ``hol_delay_s``, blocos de transporte enviados para ``bler``, amostras de CQI para ``cqi``, pares
    UE-slot para a ``sinr_db`` da célula), de modo que :meth:`mean` os agrega em vez de tirar a média das razões.
    """

    xapp: str
    subscription: int
    slot_start: int
    slot_end: int
    t_s: float
    granularity_slots: int
    slot_duration_s: float
    slice_names: tuple[str, ...]
    cell: dict[str, np.ndarray] = field(default_factory=dict)
    slice: dict[str, np.ndarray] = field(default_factory=dict)
    ue: dict[str, np.ndarray] = field(default_factory=dict)
    weights: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    kind: ClassVar[str] = "kpm"

    @property
    def period_slots(self) -> int:
        """Slots covered by the report.

        PT-BR: Slots cobertos pelo relatório.
        """
        return self.slot_end - self.slot_start + 1

    @property
    def n_bins(self) -> int:
        """Granularity periods in the report (``G``).

        PT-BR: Períodos de granularidade no relatório (``G``).
        """
        return self.period_slots // self.granularity_slots

    def level(self, level: str) -> dict[str, np.ndarray]:
        """The ``[G,...]`` arrays of ``level`` (``"cell"``, ``"slice"`` or ``"ue"``).

        PT-BR: Os arrays ``[G,...]`` do nível ``level`` (``"cell"``, ``"slice"`` ou ``"ue"``).
        """
        if level not in LEVELS:
            raise KeyError(f"unknown level {level!r}; levels: {LEVELS}")
        return dict(getattr(self, level))

    def latest(self, level: str) -> dict[str, np.ndarray]:
        """Values of the last granularity period of ``level``.

        PT-BR: Valores do último período de granularidade do nível ``level``.
        """
        return {k: v[-1] for k, v in self.level(level).items()}

    def mean(self, level: str) -> dict[str, np.ndarray]:
        """Value of ``level`` over the whole report window. Ratio metrics are pooled (sum of numerators over sum
        of denominators, see ``weights``), so idle granularity periods do not pull ``hol_delay_s`` towards 0 and
        ``bler`` is errors / blocks of the window; maxima are maxima; ``buffer_bits``, ``serving_cell``, ``slice``
        and ``prb_quota`` are the last value; the other metrics (equal-length periods) are plain means.

        PT-BR: Valor de ``level`` sobre a janela inteira do relatório. As medidas que são razões são agregadas (soma
        dos numeradores sobre a soma dos denominadores, ver ``weights``), de modo que períodos de granularidade
        ociosos não puxam ``hol_delay_s`` para 0 e ``bler`` é erros / blocos da janela; máximos continuam máximos;
        ``buffer_bits``, ``serving_cell``, ``slice`` e ``prb_quota`` são o último valor; as demais medidas
        (períodos de mesma duração) são médias simples.
        """
        out: dict[str, np.ndarray] = {}
        wts = self.weights.get(level, {})
        for k, v in self.level(level).items():
            if k.endswith("_max_s"):
                out[k] = np.max(v, axis=0)
            elif k in ("buffer_bits", "serving_cell", "slice", "prb_quota"):
                out[k] = v[-1]
            elif k in wts:
                w = np.asarray(wts[k], dtype=float)
                use = (w > 0) & np.isfinite(v)
                num = np.where(use, v * w, 0.0).sum(axis=0)
                den = np.where(use, w, 0.0).sum(axis=0)
                with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out[k] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nanmean(v, axis=0))
            else:
                with warnings.catch_warnings():  # all-NaN columns / PT: colunas só com NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out[k] = np.nanmean(v, axis=0)
        return out


# ====================================================================== RC controls / controles RC
def _finite(x: Any, what: str) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ControlError(f"{what}: not numeric: {x!r}") from None
    if not np.all(np.isfinite(a)):
        raise ControlError(f"{what}: values must be finite, got {a.tolist()}")
    return a


def _scalar(x: Any, what: str) -> float:
    a = _finite(x, what)
    if a.ndim != 0:
        raise ControlError(f"{what}: expected a scalar value, got shape {a.shape}")
    return float(a)


def _cell(cell: int | None, node: E2NodeInfo, what: str) -> int | None:
    if cell is None:
        return None
    if isinstance(cell, bool) or not isinstance(cell, (int, np.integer)) or not 0 <= int(cell) < node.n_cells:
        raise ControlError(f"{what}: cell {cell!r} out of range [0, {node.n_cells})")
    return int(cell)


@dataclass(frozen=True)
class RcControl:
    """Base of the RC-style controls. Subclasses set :attr:`kind` and implement :meth:`check`, which returns a
    normalized copy (plain tuples / floats) or raises :class:`ControlError`.

    PT-BR: Base dos controles no estilo RC. As subclasses definem :attr:`kind` e implementam :meth:`check`, que
    devolve uma cópia normalizada (tuplas / floats simples) ou levanta :class:`ControlError`.
    """

    kind: ClassVar[str] = ""

    def check(self, node: E2NodeInfo) -> RcControl:
        raise NotImplementedError

    def _require(self, node: E2NodeInfo) -> None:
        if not node.supports(self.kind):
            raise ControlError(f"{self.kind}: not supported by this E2 node (supported: {list(node.controls)})")

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form (for logs).

        PT-BR: Forma em dados simples (para logs).
        """
        from dataclasses import asdict

        return {"kind": self.kind, **asdict(self)}


@dataclass(frozen=True)
class SliceQuotaControl(RcControl):
    """PRB shares ``[S]`` of the slices of ``cell`` (``None`` = every cell); needs
    ``slicing.allocator: external``. Shares are finite and ``>= 0``; a sum above 1 is normalized by the
    allocator, which also projects them onto the RRM-policy ratios of the slices.

    PT-BR: Frações de PRBs ``[S]`` das fatias da ``cell`` (``None`` = todas as células); exige
    ``slicing.allocator: external``. As frações são finitas e ``>= 0``; uma soma acima de 1 é normalizada pelo
    alocador, que também as projeta nas razões da política de RRM das fatias.
    """

    shares: tuple[float, ...]
    cell: int | None = None
    kind: ClassVar[str] = "slice_quota"

    def check(self, node: E2NodeInfo) -> SliceQuotaControl:
        self._require(node)
        sh = _finite(self.shares, "slice_quota.shares")
        if sh.shape != (node.n_slices,):
            raise ControlError(f"slice_quota: expected {node.n_slices} shares {node.slice_names}, got {sh.shape}")
        if np.any(sh < 0) or sh.sum() <= 0:
            raise ControlError(f"slice_quota: shares must be >= 0 with a positive sum, got {sh.tolist()}")
        return SliceQuotaControl(tuple(float(x) for x in sh), _cell(self.cell, node, "slice_quota"))


@dataclass(frozen=True)
class SliceWeightControl(RcControl):
    """Weights ``[S]`` (``> 0``) of the slices in the sharing of the PRBs left after the guarantees (allocators
    that share by weight, e.g. ``sla_dynamic``); applies to every cell.

    PT-BR: Pesos ``[S]`` (``> 0``) das fatias na divisão dos PRBs que sobram após as garantias (alocadores que
    dividem por peso, p.ex. ``sla_dynamic``); vale para todas as células.
    """

    weights: tuple[float, ...]
    kind: ClassVar[str] = "slice_weight"

    def check(self, node: E2NodeInfo) -> SliceWeightControl:
        self._require(node)
        w = _finite(self.weights, "slice_weight.weights")
        if w.shape != (node.n_slices,) or np.any(w <= 0):
            raise ControlError(f"slice_weight: expected {node.n_slices} weights > 0, got {w.tolist()}")
        return SliceWeightControl(tuple(float(x) for x in w))


@dataclass(frozen=True)
class SchedulerParamsControl(RcControl):
    """New values of scalar parameters of the scheduler (e.g. ``{"alpha": 1.0, "beta": 2.0}`` for PF). Without
    slicing ``slice`` must be ``None``; with slicing ``None`` targets every slice scheduler, a name only that
    slice. Values are validated by the parameter model of each target scheduler.

    PT-BR: Novos valores de parâmetros escalares do escalonador (p.ex. ``{"alpha": 1.0, "beta": 2.0}`` para o
    PF). Sem fatiamento ``slice`` deve ser ``None``; com fatiamento ``None`` atinge todos os escalonadores das
    fatias, e um nome só o daquela fatia. Os valores são validados pelo modelo de parâmetros de cada escalonador
    atingido.
    """

    params: Mapping[str, Any]
    slice: str | None = None
    kind: ClassVar[str] = "scheduler_params"

    def targets(self, node: E2NodeInfo) -> list[str]:
        """Keys of ``node.schedulers`` hit by the control.

        PT-BR: Chaves de ``node.schedulers`` atingidas pelo controle.
        """
        if self.slice is None:
            return list(node.schedulers)
        if self.slice not in node.schedulers or self.slice == "":
            raise ControlError(f"scheduler_params: unknown slice {self.slice!r} (slices: {list(node.slice_names)})")
        return [self.slice]

    def check(self, node: E2NodeInfo) -> SchedulerParamsControl:
        self._require(node)
        if not isinstance(self.params, Mapping) or not self.params:
            raise ControlError("scheduler_params: give a non-empty mapping of parameter values")
        clean: dict[str, Any] = {}
        for k, v in self.params.items():
            if isinstance(v, (bool, np.bool_)):
                clean[str(k)] = bool(v)
            elif isinstance(v, (int, float, np.integer, np.floating)):
                if not math.isfinite(float(v)):
                    raise ControlError(f"scheduler_params: {k} must be finite, got {v}")
                clean[str(k)] = v.item() if isinstance(v, np.generic) else v
            else:
                raise ControlError(f"scheduler_params: {k} must be a scalar (number or bool), got {v!r}")
        for key in self.targets(node):
            s = node.schedulers[key]
            fields = getattr(s.params_model, "model_fields", {})
            unknown = [k for k in clean if k not in fields]
            if unknown:
                raise ControlError(f"scheduler_params: scheduler {s.name!r} has no parameter(s) {unknown}")
            frozen = sorted(k for k in clean if k not in s.runtime_params)
            if frozen:
                raise ControlError(
                    f"scheduler_params: scheduler {s.name!r} reads {frozen} only at reset, so a change would not "
                    f"take effect (runtime parameters: {sorted(s.runtime_params)})"
                )
            try:
                s.params_model.model_validate({**dict(s.params), **clean})  # type: ignore[attr-defined]
            except Exception as exc:  # pydantic ValidationError
                raise ControlError(f"scheduler_params: invalid for scheduler {s.name!r}: {exc}") from None
        return SchedulerParamsControl(clean, self.slice)


@dataclass(frozen=True)
class UeWeightControl(RcControl):
    """Per-UE priority weights in ``(0, UE_WEIGHT_MAX]`` multiplied into the metric of the schedulers that opt in
    (``supports_ue_weight``: PF, Max C/I, α-fair, BET, the delay rules, FLS): a full ``[U]`` vector, or a mapping
    ``{ue: weight}`` that updates only those UEs. Weight 1 leaves a UE unchanged.

    PT-BR: Pesos de prioridade por UE em ``(0, UE_WEIGHT_MAX]`` multiplicados na métrica dos escalonadores que
    aderem explicitamente (``supports_ue_weight``: PF, Max C/I, α-fair, BET, as regras de atraso, FLS): um vetor
    ``[U]`` completo, ou um mapeamento ``{ue: peso}`` que atualiza só esses UEs. Peso 1 mantém o UE inalterado.
    """

    weights: Any
    kind: ClassVar[str] = "ue_weight"

    def check(self, node: E2NodeInfo) -> UeWeightControl:
        self._require(node)
        if isinstance(self.weights, Mapping):
            out: dict[int, float] = {}
            for u, w in self.weights.items():
                if isinstance(u, bool) or not isinstance(u, (int, np.integer)) or not 0 <= int(u) < node.n_ues:
                    raise ControlError(f"ue_weight: UE {u!r} out of range [0, {node.n_ues})")
                wf = _scalar(w, "ue_weight")
                if not 0 < wf <= UE_WEIGHT_MAX:
                    raise ControlError(f"ue_weight: weights must be in (0, {UE_WEIGHT_MAX:g}], got {wf} for UE {u}")
                out[int(u)] = wf
            if not out:
                raise ControlError("ue_weight: empty mapping")
            return UeWeightControl(dict(sorted(out.items())))
        w = _finite(self.weights, "ue_weight.weights")
        if w.shape != (node.n_ues,) or np.any(w <= 0) or np.any(w > UE_WEIGHT_MAX):
            raise ControlError(
                f"ue_weight: expected {node.n_ues} weights in (0, {UE_WEIGHT_MAX:g}], got shape {w.shape}"
            )
        return UeWeightControl(tuple(float(x) for x in w))


@dataclass(frozen=True)
class HandoverOffsetControl(RcControl):
    """Cell individual offsets (dB) of the A3 handover: a full ``[C]`` vector, or a mapping ``{cell: dB}`` that
    updates only those cells; every value within :data:`CIO_RANGE_DB`. Needs ``rrm.handover: a3``.

    PT-BR: Offsets individuais de célula (dB) do handover A3: um vetor ``[C]`` completo, ou um mapeamento
    ``{célula: dB}`` que atualiza só essas células; todo valor dentro de :data:`CIO_RANGE_DB`. Exige
    ``rrm.handover: a3``.
    """

    cio_db: Any
    kind: ClassVar[str] = "handover_offset"

    def check(self, node: E2NodeInfo) -> HandoverOffsetControl:
        self._require(node)
        lo, hi = CIO_RANGE_DB
        if isinstance(self.cio_db, Mapping):
            out: dict[int, float] = {}
            for c, v in self.cio_db.items():
                ci = _cell(c, node, "handover_offset")
                vf = _scalar(v, "handover_offset")
                if not lo <= vf <= hi:
                    raise ControlError(f"handover_offset: {vf} dB outside [{lo}, {hi}] for cell {c}")
                out[int(ci)] = vf  # type: ignore[arg-type]
            if not out:
                raise ControlError("handover_offset: empty mapping")
            return HandoverOffsetControl(dict(sorted(out.items())))
        a = _finite(self.cio_db, "handover_offset.cio_db")
        if a.shape != (node.n_cells,) or np.any(a < lo) or np.any(a > hi):
            raise ControlError(f"handover_offset: expected {node.n_cells} values in [{lo}, {hi}] dB, got {a.tolist()}")
        return HandoverOffsetControl(tuple(float(x) for x in a))


def as_controls(out: RcControl | Sequence[RcControl] | None) -> list[RcControl]:
    """Normalize what ``XApp.control()`` returns (``None``, one control or a sequence) to a list.

    PT-BR: Normaliza o que ``XApp.control()`` devolve (``None``, um controle ou uma sequência) para uma lista.
    """
    if out is None:
        return []
    if isinstance(out, RcControl):
        return [out]
    lst = list(out)
    for c in lst:
        if not isinstance(c, RcControl):
            raise ControlError(f"xApp control() must return RcControl objects, got {type(c).__name__}")
    return lst
