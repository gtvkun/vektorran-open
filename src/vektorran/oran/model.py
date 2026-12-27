"""Data model of the O-RAN-style interface (``docs/specs/oran.md`` §2–§3).

* :class:`E2NodeInfo` — static description of the simulated RAN as an E2 node: cells, gNBs (sites), slices, the
  scheduler parameters that can be controlled and the control kinds the node supports. With
  ``oran.node_scope: per_gnb`` every gNB is its own E2 node; :meth:`E2NodeInfo.select` gives the view of one node
  or of a set of nodes (the cells in scope and the controls allowed there).
* :class:`KpmSubscription` — what an xApp asks for: report period and granularity period in slots, levels
  (cell / slice / UE) and, optionally, a subset of the measurements.
* :class:`KpmReport` — one periodic measurement report: per granularity period, arrays per cell ``[G,C]``,
  per cell and slice ``[G,C,S]`` and per UE ``[G,U]``.
* :class:`RcControl` and its subclasses — the RC-style control actions; :meth:`RcControl.check` validates a
  control against an :class:`E2NodeInfo` and raises :class:`ControlError` when it is invalid.

These are E2-inspired data structures, not an implementation of the O-RAN E2AP/E2SM encodings.

PT-BR: Modelo de dados da interface no estilo O-RAN (``docs/specs/oran.md`` §2–§3).

* :class:`E2NodeInfo` — descrição estática da RAN simulada como um nó E2: células, gNBs (sites), fatias, os
  parâmetros do escalonador que podem ser controlados e os tipos de controle que o nó aceita. Com
  ``oran.node_scope: per_gnb`` cada gNB é um nó E2 próprio; :meth:`E2NodeInfo.select` fornece a visão de um nó ou
  de um conjunto de nós (as células no escopo e os controles permitidos nele).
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
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import numpy as np

__all__ = [
    "CELL_METRICS",
    "CIO_RANGE_DB",
    "LEVELS",
    "NODE_SCOPES",
    "RAN_WIDE_CONTROLS",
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
    "normalize_nodes",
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

#: Values of ``oran.node_scope``. / PT: Valores de ``oran.node_scope``.
NODE_SCOPES: tuple[str, ...] = ("ran", "per_gnb")

#: Controls that act on the whole RAN at once (one scheduler and one slice-weight table for every cell): only an
#: xApp whose scope covers every cell may send them.
# PT: Controles que atuam sobre a RAN inteira de uma vez (um escalonador e uma tabela de pesos de fatia para todas
# PT: as células): só um xApp cujo escopo cobre todas as células pode enviá-los.
RAN_WIDE_CONTROLS: tuple[str, ...] = ("scheduler_params", "slice_weight")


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
    _d: dict[Any, Any]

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

    Node scope: ``node_scope`` is ``"ran"`` (one E2 node, id 0, for the whole RAN) or ``"per_gnb"`` (one E2 node
    per gNB; the node id is the site index of ``cell_site``). ``node`` is ``None`` for the view of the whole RAN,
    or the ids of the nodes of a view built by :meth:`select`; ``cells`` is then the sorted tuple of the cells in
    scope. Cell and UE indices stay global (``0..n_cells-1``, ``0..n_ues-1``) in every view, so ``n_cells`` and
    ``n_ues`` are always those of the RAN.

    PT-BR: Visão estática da RAN simulada como um nó E2 (docstring do módulo).

    ``schedulers`` associa ``""`` (sem fatiamento) ou o nome de uma fatia ao seu :class:`SchedulerInfo`.
    ``controls`` lista os valores de :attr:`RcControl.kind` que o nó aceita. ``slice_delay_budget_s`` vale ``inf``
    para fatias sem meta de atraso.

    Escopo de nós: ``node_scope`` vale ``"ran"`` (um nó E2, id 0, para a RAN inteira) ou ``"per_gnb"`` (um nó E2 por
    gNB; o id do nó é o índice de site de ``cell_site``). ``node`` é ``None`` na visão da RAN inteira, ou os ids dos
    nós de uma visão construída por :meth:`select`; ``cells`` é então a tupla ordenada das células no escopo. Os
    índices de célula e de UE continuam globais (``0..n_cells-1``, ``0..n_ues-1``) em toda visão, de modo que
    ``n_cells`` e ``n_ues`` são sempre os da RAN.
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
    node_scope: str = "ran"
    node: tuple[int, ...] | None = None
    cells: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "schedulers", ReadOnlyMap(self.schedulers))
        if self.node_scope not in NODE_SCOPES:
            raise ValueError(f"E2NodeInfo: node_scope must be one of {NODE_SCOPES}, got {self.node_scope!r}")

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

    # ------------------------------------------------------------------ node scope / escopo de nós
    @property
    def node_ids(self) -> tuple[int, ...]:
        """Ids of the E2 nodes of the RAN: ``(0,)`` with ``node_scope="ran"``, the site indices with ``"per_gnb"``.

        PT-BR: Ids dos nós E2 da RAN: ``(0,)`` com ``node_scope="ran"``, os índices de site com ``"per_gnb"``.
        """
        if self.node_scope == "ran":
            return (0,)
        return tuple(sorted({int(s) for s in self.cell_site}))

    def node_cells(self, node_id: int) -> tuple[int, ...]:
        """Cells of the E2 node ``node_id`` (``ValueError`` for an unknown id).

        PT-BR: Células do nó E2 ``node_id`` (``ValueError`` para um id desconhecido).
        """
        if node_id not in self.node_ids:
            raise ValueError(f"unknown E2 node {node_id!r} (nodes: {list(self.node_ids)}, scope {self.node_scope})")
        if self.node_scope == "ran":
            return tuple(range(self.n_cells))
        return tuple(c for c, s in enumerate(self.cell_site) if int(s) == int(node_id))

    @property
    def scope_cells(self) -> tuple[int, ...]:
        """Cells in the scope of this view (every cell for the whole RAN).

        PT-BR: Células no escopo desta visão (todas as células para a RAN inteira).
        """
        return tuple(range(self.n_cells)) if self.cells is None else self.cells

    @property
    def full_scope(self) -> bool:
        """True if the view covers every cell of the RAN (RAN-wide controls allowed).

        PT-BR: True se a visão cobre todas as células da RAN (controles de alcance global permitidos).
        """
        return self.cells is None or len(self.cells) == self.n_cells

    def in_scope(self, cell: int) -> bool:
        """True if ``cell`` is in the scope of this view.

        PT-BR: True se ``cell`` está no escopo desta visão.
        """
        return self.cells is None or int(cell) in self.cells

    def select(self, nodes: int | Sequence[int] | None) -> E2NodeInfo:
        """View of the E2 node ``nodes`` (an id) or of the union of several nodes (a sequence of ids); ``None`` =
        the whole RAN (``self`` unchanged). The view keeps the global indices; it sets ``node`` and ``cells`` and,
        unless it covers every cell, drops the :data:`RAN_WIDE_CONTROLS` from ``controls``. ``ValueError`` for an
        unknown node id.

        PT-BR: Visão do nó E2 ``nodes`` (um id) ou da união de vários nós (uma sequência de ids); ``None`` = a RAN
        inteira (``self`` inalterado). A visão mantém os índices globais; define ``node`` e ``cells`` e, a menos que
        cubra todas as células, retira os :data:`RAN_WIDE_CONTROLS` de ``controls``. ``ValueError`` para um id de
        nó desconhecido.
        """
        ids = normalize_nodes(nodes)
        if ids is None:
            return self
        cells = tuple(sorted({c for n in ids for c in self.node_cells(n)}))
        controls = self.controls
        if len(cells) < self.n_cells:
            controls = tuple(k for k in self.controls if k not in RAN_WIDE_CONTROLS)
        return replace(self, node=ids, cells=cells, controls=controls)

    def _require_scope(self, what: str) -> None:
        if not self.full_scope:
            raise ControlError(
                f"{what}: acts on every cell of the RAN, outside the scope of E2 node(s) {list(self.node or ())} "
                f"(cells {list(self.scope_cells)}); give the cells / UEs explicitly or subscribe to every node"
            )


def normalize_nodes(nodes: Any) -> tuple[int, ...] | None:
    """``None`` (the whole RAN), an E2 node id or a sequence of ids -> ``None`` or a sorted tuple of unique ids
    (``ValueError`` for anything else, e.g. an empty list or a negative id).

    PT-BR: ``None`` (a RAN inteira), um id de nó E2 ou uma sequência de ids -> ``None`` ou uma tupla ordenada de ids
    únicos (``ValueError`` para qualquer outra coisa, p.ex. uma lista vazia ou um id negativo).
    """
    if nodes is None:
        return None
    seq = [nodes] if isinstance(nodes, (int, np.integer)) and not isinstance(nodes, bool) else nodes
    try:
        items = list(seq)
    except TypeError:
        raise ValueError(f"E2 node(s) must be an id or a list of ids, got {nodes!r}") from None
    if not items:
        raise ValueError("E2 node list must not be empty (use None for the whole RAN)")
    out = set()
    for n in items:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
            raise ValueError(f"E2 node ids must be integers >= 0, got {n!r}")
        out.add(int(n))
    return tuple(sorted(out))


# ====================================================================== KPM / KPM
@dataclass(frozen=True)
class KpmSubscription:
    """KPM-style subscription: one report every ``period_slots`` slots, with one value per ``granularity_slots``
    slots (``None`` = the period), for the ``levels`` and, optionally, only the ``metrics`` named
    (``"level.name"`` or a bare name for every level). ``node`` is the E2 node subscribed to: ``None`` (default)
    = every node (the whole RAN), an id, or a sequence of ids whose union is reported together; it is stored as
    ``None`` or a sorted tuple.

    PT-BR: Assinatura no estilo KPM: um relatório a cada ``period_slots`` slots, com um valor a cada
    ``granularity_slots`` slots (``None`` = o período), para os ``levels`` e, opcionalmente, só as ``metrics``
    citadas (``"nível.nome"`` ou um nome simples para todos os níveis). ``node`` é o nó E2 assinado: ``None``
    (padrão) = todos os nós (a RAN inteira), um id, ou uma sequência de ids cuja união é relatada em conjunto; é
    armazenado como ``None`` ou como uma tupla ordenada.
    """

    period_slots: int
    granularity_slots: int | None = None
    levels: tuple[str, ...] = LEVELS
    metrics: tuple[str, ...] | None = None
    node: int | tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "node", normalize_nodes(self.node))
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

    Node scope: ``node`` is ``None`` for a report of the whole RAN, else the ids of the subscribed E2 nodes, and
    ``cells`` the cells in scope. The arrays keep the global shapes; entries outside the scope are NaN (weight 0):
    the rows of the cells of other nodes, and the UEs not served by a cell in scope at the end of the granularity
    period. ``ue_mask`` ``[G,U]`` is True for the UEs in scope (``None`` = all, or no UE level), so a UE moves to
    the node of its new serving cell after a handover.

    PT-BR: Escopo de nós: ``node`` é ``None`` num relatório da RAN inteira; caso contrário, os ids dos nós E2
    assinados, e ``cells`` as células no escopo. Os arrays mantêm as formas globais; as entradas fora do escopo
    valem NaN (peso 0): as linhas das células de outros nós e os UEs que não estavam servidos por uma célula do
    escopo ao fim do período de granularidade. ``ue_mask`` ``[G,U]`` vale True para os UEs no escopo (``None`` =
    todos, ou sem nível de UE); assim, após um handover, o UE passa para o nó da sua nova célula servidora.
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
    node: tuple[int, ...] | None = None
    cells: tuple[int, ...] | None = None
    ue_mask: np.ndarray | None = None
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
    if not node.in_scope(int(cell)):
        raise ControlError(
            f"{what}: cell {int(cell)} is outside the scope of E2 node(s) {list(node.node or ())} "
            f"(cells {list(node.scope_cells)})"
        )
    return int(cell)


def _cells_label(kind: str, cells: Any, n: int) -> frozenset[str]:
    return frozenset(f"{kind}/cell{c}" for c in (range(n) if cells is None else cells))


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
            if self.kind in RAN_WIDE_CONTROLS and not node.full_scope:
                node._require_scope(self.kind)
            raise ControlError(f"{self.kind}: not supported by this E2 node (supported: {list(node.controls)})")

    def claims(self, node: E2NodeInfo) -> frozenset[str]:
        """Targets the control sets, as labels such as ``"slice_quota/cell3"`` (two controls of different xApps
        that share a target are in conflict, ``docs/specs/oran.md`` §5.2). Call it on a validated control.

        PT-BR: Alvos que o controle define, como rótulos do tipo ``"slice_quota/cell3"`` (dois controles de xApps
        diferentes que compartilham um alvo estão em conflito, ``docs/specs/oran.md`` §5.2). Chame-o sobre um
        controle já validado.
        """
        return frozenset({self.kind})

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
        if self.cell is None:
            node._require_scope("slice_quota with cell=None")
        return SliceQuotaControl(tuple(float(x) for x in sh), _cell(self.cell, node, "slice_quota"))

    def claims(self, node: E2NodeInfo) -> frozenset[str]:
        return _cells_label(self.kind, None if self.cell is None else (self.cell,), node.n_cells)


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

    def claims(self, node: E2NodeInfo) -> frozenset[str]:
        return frozenset(f"{self.kind}/{key or 'default'}/{p}" for key in self.targets(node) for p in self.params)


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
        node._require_scope("ue_weight with a full [U] vector")
        w = _finite(self.weights, "ue_weight.weights")
        if w.shape != (node.n_ues,) or np.any(w <= 0) or np.any(w > UE_WEIGHT_MAX):
            raise ControlError(
                f"ue_weight: expected {node.n_ues} weights in (0, {UE_WEIGHT_MAX:g}], got shape {w.shape}"
            )
        return UeWeightControl(tuple(float(x) for x in w))

    def claims(self, node: E2NodeInfo) -> frozenset[str]:
        ues = self.weights if isinstance(self.weights, Mapping) else range(node.n_ues)
        return frozenset(f"{self.kind}/ue{u}" for u in ues)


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
        node._require_scope("handover_offset with a full [C] vector")
        a = _finite(self.cio_db, "handover_offset.cio_db")
        if a.shape != (node.n_cells,) or np.any(a < lo) or np.any(a > hi):
            raise ControlError(f"handover_offset: expected {node.n_cells} values in [{lo}, {hi}] dB, got {a.tolist()}")
        return HandoverOffsetControl(tuple(float(x) for x in a))

    def claims(self, node: E2NodeInfo) -> frozenset[str]:
        cells = self.cio_db if isinstance(self.cio_db, Mapping) else None
        return _cells_label(self.kind, cells, node.n_cells)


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
