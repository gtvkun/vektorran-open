"""Simulation driver shared by the Gymnasium and PettingZoo environments (``rl.md`` §2–3).

:class:`SchedulingCore` owns a :class:`~vektorran.core.engine.Simulator` and drives it with
``begin_slot`` / ``end_slot``: one decision = ``decision_period`` slots of the agent cells
(the action is held and re-materialized every slot); the other cells use the configured
scheduler (``mac.scheduler`` or ``default_scheduler``). Observations, actions and rewards are
per agent cell (lists); the environments stack or split them.

Held actions map by UE identity (``rl.md`` §2.1): action row ``i`` means the UE that held slot
``i`` when the action was chosen, for every slot of the decision (:func:`~vektorran.rl.view.hold_view`);
a UE that leaves the cell mid-period drops out, one that enters gets the neutral action until
the next decision. With a TDD ``uplink.duplex`` pattern and ``skip_non_dl`` (default) the slots
without DL are simulated between decisions (empty DL allocation) and are neither observed nor
rewarded; ``t`` and ``episode_slots`` count controlled slots only.

Common random numbers: ``reset(seed)`` rebuilds every component from ``SeedSequence(seed)``
(one stream per purpose, ``core/rng.py``), so channel, traffic arrivals and decoding uniforms
do not depend on the actions; two policies evaluated with the same seed see the same channels.

Post-warm-up snapshots (``reset_cache=N``, ``rl.md`` §2.3): the state right after the warm-up
of the last ``N`` seeds is kept (``copy.deepcopy``, LRU); a later ``reset`` with one of those
seeds restores it instead of rebuilding the simulator and re-running the warm-up, and yields the
same episode as a cold reset. Observers added to ``core.sim`` are kept, but they do not see the
warm-up slots of a restored episode; ``core.sim`` is a new object after such a reset.

Joint DL+UL control (``joint_ul=True``, scenario ``link: both``, ``rl.md`` §2.4): observations
and actions become ``{"dl": ..., "ul": ...}`` dictionaries; the UL part is materialized on
``sim.ul_ctx`` by its own action component (``ul_action``, default: the DL one) and rewarded by
``ul_reward`` (default: the DL reward spec) on the UL report. With TDD every slot with DL or UL
is a decision; ``info["dl_active"]`` / ``info["ul_active"]`` say which half of the action has an
effect (the other is ignored and not rewarded).

PT-BR: Driver de simulação compartilhado pelos ambientes Gymnasium e PettingZoo (``rl.md`` §2–3).

:class:`SchedulingCore` possui um :class:`~vektorran.core.engine.Simulator` e o conduz com ``begin_slot`` /
``end_slot``: uma decisão = ``decision_period`` slots das células agente (a ação é mantida e rematerializada a
cada slot); as outras células usam o escalonador configurado (``mac.scheduler`` ou ``default_scheduler``).
Observações, ações e recompensas são por célula agente (listas); os ambientes as empilham ou separam.

Ações mantidas mapeiam pela identidade do UE (``rl.md`` §2.1): a linha ``i`` da ação significa o UE que ocupava a
posição ``i`` quando a ação foi escolhida, em todo slot da decisão (:func:`~vektorran.rl.view.hold_view`); um UE
que sai da célula no meio do período é descartado, um que entra recebe a ação neutra até a próxima decisão. Com
um padrão TDD em ``uplink.duplex`` e ``skip_non_dl`` (padrão) os slots sem DL são simulados entre as decisões
(alocação de DL vazia) e não são observados nem recompensados; ``t`` e ``episode_slots`` contam apenas os slots
controlados.

Números aleatórios comuns: ``reset(seed)`` reconstrói todo componente a partir de ``SeedSequence(seed)`` (um fluxo
por finalidade, ``core/rng.py``), então canal, chegadas de tráfego e uniformes de decodificação não dependem das
ações; duas políticas avaliadas com a mesma semente veem os mesmos canais.

Snapshots pós-aquecimento (``reset_cache=N``, ``rl.md`` §2.3): o estado logo após o aquecimento das últimas ``N``
sementes é guardado (``copy.deepcopy``, LRU); um ``reset`` posterior com uma dessas sementes o restaura em vez de
reconstruir o simulador e executar o aquecimento de novo, e produz o mesmo episódio que um reset a frio. Observadores
acrescentados a ``core.sim`` são mantidos, mas não veem os slots de aquecimento de um episódio restaurado;
``core.sim`` é um objeto novo após um reset desses.

Controle conjunto DL+UL (``joint_ul=True``, cenário ``link: both``, ``rl.md`` §2.4): observações e ações se tornam
dicionários ``{"dl": ..., "ul": ...}``; a parte de UL é materializada sobre ``sim.ul_ctx`` pelo seu próprio
componente de ação (``ul_action``, padrão: o de DL) e recompensada por ``ul_reward`` (padrão: a especificação de
recompensa de DL) sobre o relatório de UL. Com TDD todo slot com DL ou UL é uma decisão; ``info["dl_active"]`` /
``info["ul_active"]`` dizem qual metade da ação tem efeito (a outra é ignorada e não recompensada).
"""

from __future__ import annotations

import copy
import functools
import inspect
import itertools
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vektorran.core import registry
from vektorran.core.config import deep_merge
from vektorran.core.engine import Simulator
from vektorran.core.interfaces import Allocation, SlotContext, SlotReport
from vektorran.rl.materialize import Decision, Materializer
from vektorran.rl.observations import slot_type_of
from vektorran.rl.rewards import COST_NAMES, RewardSet, StepData
from vektorran.rl.view import CellView, auto_u_max, cell_view, hold_view

#: Defaults of the environment parameters (overridden by the scenario ``rl:`` section, then by
#: explicit keyword arguments).
#: PT-BR: Padrões dos parâmetros do ambiente (sobrescritos pela seção ``rl:`` do cenário e depois por argumentos
#: nomeados
#: explícitos).
DEFAULTS: dict[str, Any] = {
    "action": "scores",
    "observation": "ue_features",
    "reward": {"pf_utility": 1.0},
    "agent_cells": [0],
    "decision_period": 1,
    "episode_slots": 1000,
    "warmup_slots": 100,
    "u_max": None,
    "default_scheduler": None,
    "ue_slots": "sorted",
    "skip_non_dl": True,
    "reward_aggregation": "sum",
    "warmup_policy": None,
    "reset_cache": 0,
    "joint_ul": False,
    "ul_action": None,
    "ul_observation": "ul_ue_features",
    "ul_reward": None,
}

#: Attributes of :class:`SchedulingCore` that a post-warm-up snapshot does not copy (configuration
#: and the cache itself); everything else (simulator, components, episode state) is restored.
#: PT-BR: Atributos de :class:`SchedulingCore` que um snapshot pós-aquecimento não copia (configuração e o próprio
#: cache); todo o resto (simulador, componentes, estado do episódio) é restaurado.
_SNAPSHOT_SKIP = frozenset(
    {"scenario", "base_overrides", "_given", "_overrides", "conf", "_snapshots", "_snap_stats", "_extra_observer"}
)

#: Largest number of consecutive non-DL slots skipped before a decision (guards against a duplex
#: pattern without DL slots).
#: PT-BR: Maior número de slots sem DL consecutivos pulados antes de uma decisão (protege contra um padrão de
#: duplexação sem slots de DL).
MAX_SKIP_SLOTS = 10_000


#: Keys of the scenario ``rl:`` section that describe the task but do not configure the
#: environment (``benchmark``: evaluation protocol of the ``bench/`` scenarios, see
#: :mod:`vektorran.rl.bench`).
#: PT-BR: Chaves da seção ``rl:`` do cenário que descrevem a tarefa mas não configuram o ambiente (``benchmark``:
#: protocolo
#: de avaliação dos cenários ``bench/``, ver :mod:`vektorran.rl.bench`).
INFO_KEYS: tuple[str, ...] = ("benchmark",)


def spec_of(x: Any) -> tuple[str, dict[str, Any]]:
    """``"name"`` or ``{"name": ..., "params": {...}}`` → ``(name, params)``.

    PT-BR: ``"name"`` ou ``{"name": ..., "params": {...}}`` → ``(name, params)``.
    """
    if isinstance(x, str):
        return x, {}
    if isinstance(x, Mapping):
        return str(x["name"]), dict(x.get("params") or {})
    raise TypeError(f"invalid component spec {x!r}")


def allocate_cells(scheduler: Any, ctx: SlotContext, cells: np.ndarray) -> Allocation:
    """``scheduler.allocate(ctx, cells=cells)`` when the scheduler accepts ``cells``
    (:class:`~vektorran.mac.base.MetricScheduler`), else a full ``allocate(ctx)`` (e.g. ``mu_sus``).

    PT-BR: ``scheduler.allocate(ctx, cells=cells)`` quando o escalonador aceita ``cells``
    (:class:`~vektorran.mac.base.MetricScheduler`), senão um ``allocate(ctx)`` completo (ex.: ``mu_sus``).
    """
    if _accepts_cells(scheduler.__class__):
        return scheduler.allocate(ctx, cells=cells)
    return scheduler.allocate(ctx)


@functools.cache
def _accepts_cells(cls: Any) -> bool:
    try:
        return "cells" in inspect.signature(cls.allocate).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins / C extensions
        return False


def _counter_memo(sim: Any, memo: dict[int, Any]) -> None:
    """Pre-copy the ``itertools.count`` tie-breaker of the event queue (``deepcopy`` of itertools
    objects is deprecated since Python 3.12); the copy continues from the same value.

    PT-BR: Pré-copia o contador ``itertools.count`` de desempate da fila de eventos (``deepcopy`` de objetos do
    itertools é obsoleto desde o Python 3.12); a cópia continua do mesmo valor.
    """
    c = getattr(getattr(sim, "events", None), "_counter", None)
    if isinstance(c, itertools.count):
        r = repr(c)
        if "," in r:  # a step other than 1: let deepcopy handle it / PT: passo diferente de 1: fica com o deepcopy
            return
        nxt = int(r[len("count(") : -1])  # "count(7)" -> 7, without consuming the counter
        # PT: "count(7)" -> 7, sem consumir o contador
        memo[id(c)] = itertools.count(nxt)


class SchedulingCore:
    """See module docstring. Parameters (``None`` = scenario ``rl:`` section, then
    :data:`DEFAULTS`): ``action``, ``observation`` (component specs), ``reward`` (see
    :class:`RewardSet`), ``agent_cells`` (list or ``"all"``), ``decision_period``,
    ``episode_slots``, ``warmup_slots``, ``u_max``, ``default_scheduler`` (scheduler spec for
    the non-agent cells and the warm-up), ``ue_slots`` (``"sorted"`` or ``"persistent"``, see
    :mod:`vektorran.rl.view`), ``skip_non_dl`` (TDD: skip the slots without DL), ``reward_aggregation``
    (``"sum"`` or ``"mean"`` of the per-slot rewards of a decision; costs are always averaged),
    ``warmup_policy`` (``None`` = configured scheduler, ``"neutral"`` = the neutral action of the
    mode, or a callable ``(obs_list, info) -> actions``), ``reset_cache`` (number of post-warm-up
    snapshots kept, LRU; 0 = off), ``joint_ul`` (joint DL+UL action, needs ``link: both``),
    ``ul_action`` / ``ul_observation`` / ``ul_reward`` (UL component specs of the joint mode;
    ``None`` = the DL action / reward spec), ``overrides`` (scenario overrides).

    PT-BR: Ver a docstring do módulo. Parâmetros (``None`` = seção ``rl:`` do cenário, depois :data:`DEFAULTS`):
    ``action``,
    ``observation`` (especificações de componente), ``reward`` (ver :class:`RewardSet`), ``agent_cells`` (lista ou
    ``"all"``), ``decision_period``, ``episode_slots``, ``warmup_slots``, ``u_max``, ``default_scheduler``
    (especificação de escalonador para as células não agente e o aquecimento), ``ue_slots`` (``"sorted"`` ou
    ``"persistent"``, ver
    :mod:`vektorran.rl.view`), ``skip_non_dl`` (TDD: pula os slots sem DL), ``reward_aggregation`` (``"sum"`` ou
    ``"mean"`` das recompensas por slot de uma decisão; os custos são sempre a média), ``warmup_policy`` (``None`` =
    escalonador configurado, ``"neutral"`` = a ação neutra do modo, ou um chamável ``(obs_list, info) -> ações``),
    ``reset_cache`` (número de snapshots pós-aquecimento guardados, LRU; 0 = desligado), ``joint_ul`` (ação conjunta
    DL+UL, exige ``link: both``), ``ul_action`` / ``ul_observation`` / ``ul_reward`` (especificações dos componentes de
    UL do modo conjunto; ``None`` = a especificação de ação / recompensa de DL), ``overrides`` (sobrescritas do
    cenário).
    """

    def __init__(
        self,
        scenario: Any = "drl_small",
        *,
        action: Any = None,
        observation: Any = None,
        reward: Any = None,
        agent_cells: Any = None,
        decision_period: int | None = None,
        episode_slots: int | None = None,
        warmup_slots: int | None = None,
        u_max: int | None = None,
        default_scheduler: Any = None,
        ue_slots: str | None = None,
        skip_non_dl: bool | None = None,
        reward_aggregation: str | None = None,
        warmup_policy: Any = None,
        reset_cache: int | None = None,
        joint_ul: bool | None = None,
        ul_action: Any = None,
        ul_observation: Any = None,
        ul_reward: Any = None,
        overrides: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ):
        self.scenario = scenario
        self.base_overrides: dict[str, Any] = {"results": {"record": False}}
        if overrides:
            self.base_overrides = deep_merge(self.base_overrides, dict(overrides))
        given = {
            "action": action,
            "observation": observation,
            "reward": reward,
            "agent_cells": agent_cells,
            "decision_period": decision_period,
            "episode_slots": episode_slots,
            "warmup_slots": warmup_slots,
            "u_max": u_max,
            "default_scheduler": default_scheduler,
            "ue_slots": ue_slots,
            "skip_non_dl": skip_non_dl,
            "reward_aggregation": reward_aggregation,
            "warmup_policy": warmup_policy,
            "reset_cache": reset_cache,
            "joint_ul": joint_ul,
            "ul_action": ul_action,
            "ul_observation": ul_observation,
            "ul_reward": ul_reward,
        }
        self._given = given
        self._snapshots: OrderedDict[tuple[int, Any], dict[str, Any]] = OrderedDict()
        self._snap_stats = {"hits": 0, "misses": 0}
        self._overrides = dict(self.base_overrides)
        self._build_sim(self._overrides, seed)

    # ------------------------------------------------------------------ construction / construção
    def _build_sim(self, overrides: Mapping[str, Any], seed: int | None) -> None:
        from vektorran.core.config import load_scenario

        cfg = load_scenario(self.scenario, overrides)
        conf = dict(DEFAULTS)
        conf.update({k: v for k, v in (cfg.rl or {}).items() if k in DEFAULTS})
        unknown = set(cfg.rl or {}) - set(DEFAULTS) - set(INFO_KEYS)
        if unknown:
            raise ValueError(f"unknown keys in the scenario rl: section: {sorted(unknown)}")
        conf.update({k: v for k, v in self._given.items() if v is not None})
        self.conf = conf
        if conf["default_scheduler"] is not None:
            name, params = spec_of(conf["default_scheduler"])
            cfg = cfg.with_overrides({"mac.scheduler": {"name": name, "params": params}})
        self.sim = Simulator(cfg, seed=seed)
        self._fresh_seed = seed  # the simulator was just reset with this seed
        # PT: o simulador acabou de ser reiniciado com esta semente
        self.sim.add_observer(self._on_report)
        info = self.sim.info
        cells = conf["agent_cells"]
        self.agent_cells: list[int] = (
            list(range(info.n_cells)) if cells == "all" else [int(c) for c in np.atleast_1d(cells)]
        )
        if not self.agent_cells or min(self.agent_cells) < 0 or max(self.agent_cells) >= info.n_cells:
            raise ValueError(f"agent_cells {cells!r} out of range [0, {info.n_cells})")
        self.u_max = int(conf["u_max"] or auto_u_max(info))
        self.decision_period = int(conf["decision_period"])
        self.episode_slots = int(conf["episode_slots"])
        self.warmup_slots = int(conf["warmup_slots"])
        if conf["ue_slots"] not in ("sorted", "persistent"):
            raise ValueError(f"ue_slots must be 'sorted' or 'persistent', got {conf['ue_slots']!r}")
        if conf["reward_aggregation"] not in ("sum", "mean"):
            raise ValueError(f"reward_aggregation must be 'sum' or 'mean', got {conf['reward_aggregation']!r}")
        wp = conf["warmup_policy"]
        if not (wp is None or wp == "neutral" or callable(wp)):
            raise ValueError(f"warmup_policy must be None, 'neutral' or a callable, got {wp!r}")
        self.ue_slots = str(conf["ue_slots"])
        self.skip_non_dl = bool(conf["skip_non_dl"])
        self.reward_aggregation = str(conf["reward_aggregation"])
        self.reset_cache = int(conf["reset_cache"] or 0)
        if self.reset_cache < 0:
            raise ValueError(f"reset_cache must be >= 0, got {self.reset_cache}")
        self._snapshots.clear()  # snapshots belong to one scenario / PT: snapshots pertencem a um cenário
        self.joint_ul = bool(conf["joint_ul"])
        if self.joint_ul and getattr(self.sim, "link_mode", "dl") != "both":
            raise ValueError("joint_ul needs a scenario with link: both (overrides={'link': 'both'})")
        self.action = self._create("action", conf["action"])
        self.observation = self._create("observation", conf["observation"])
        self.rewards = RewardSet(conf["reward"])
        self.materializer = Materializer()
        if self.joint_ul:
            self.ul_action = self._create("action", conf["ul_action"] or conf["action"])
            self.ul_observation = self._create("observation", conf["ul_observation"])
            self.ul_rewards = RewardSet(conf["ul_reward"] or conf["reward"])
            self.ul_materializer = Materializer()
        self._setup_components()

    def _create(self, kind: str, spec: Any) -> Any:
        name, params = spec_of(spec)
        return registry.create(kind, name, {**params, "u_max": params.get("u_max", self.u_max)})

    def _setup_components(self) -> None:
        sim = self.sim
        cfg = sim.config
        if (getattr(cfg, "slicing", None) is not None or cfg.mac.scheduler.name == "sliced") and not getattr(
            self.action, "slice_aware", False
        ):
            # an agent that writes RB owners would bypass the slice budgets (docs/specs/slicing.md §6)
            # PT: um agente que escreve donos de RB contornaria os orçamentos das fatias (docs/specs/slicing.md §6)
            raise ValueError(
                f"action {self.action.ref()} ignores the slice budgets of a slicing scenario; use action "
                "slice_shares (or remove the slicing: section)"
            )
        for c in (self.action, self.observation, *self.rewards.terms):
            c.bind(sim.layout)
            c.reset(sim.info)
            c.attach(sim)
        self.materializer.reset(sim.info)
        if self.joint_ul:
            ul_info = sim.ul.info
            for c in (self.ul_action, self.ul_observation, *self.ul_rewards.terms):
                c.bind(sim.layout)
                c.reset(ul_info)
                c.attach(sim)
            self.ul_materializer.reset(ul_info)

    def _on_report(self, report: SlotReport) -> None:
        self.action.observe(report)
        if self.joint_ul:
            ul = report.extra.get("ul_report")
            if ul is not None:
                self.ul_action.observe(ul)

    # ------------------------------------------------------------------ properties / propriedades
    @property
    def info(self) -> Any:
        return self.sim.info

    @property
    def n_agents(self) -> int:
        return len(self.agent_cells)

    @property
    def reward_names(self) -> list[str]:
        return list(self.rewards.names)

    def observation_space(self) -> Any:
        space = self.observation.space(self.sim.info)
        if not self.joint_ul:
            return space
        from gymnasium import spaces

        return spaces.Dict({"dl": space, "ul": self.ul_observation.space(self.sim.ul.info)})

    def action_space(self) -> Any:
        space = self.action.space(self.sim.info)
        if not self.joint_ul:
            return space
        from gymnasium import spaces

        return spaces.Dict({"dl": space, "ul": self.ul_action.space(self.sim.ul.info)})

    def neutral(self) -> Any:
        """Neutral action of one agent cell (``{"dl", "ul"}`` in the joint mode): proportional fair.

        PT-BR: Ação neutra de uma célula agente (``{"dl", "ul"}`` no modo conjunto): proportional fair.
        """
        if self.joint_ul:
            return {"dl": self.action.neutral(), "ul": self.ul_action.neutral()}
        return self.action.neutral()

    def cache_info(self) -> dict[str, int]:
        """Snapshot cache statistics: ``hits``, ``misses``, ``size`` and ``maxsize`` (``reset_cache``).

        PT-BR: Estatísticas do cache de snapshots: ``hits``, ``misses``, ``size`` e ``maxsize`` (``reset_cache``).
        """
        return {**self._snap_stats, "size": len(self._snapshots), "maxsize": self.reset_cache}

    def clear_cache(self) -> None:
        """Drop every post-warm-up snapshot. PT-BR: Descarta todos os snapshots pós-aquecimento."""
        self._snapshots.clear()

    def make_scheduler(self, spec: Any) -> Any:
        """A scheduler component reset for the current run (for baselines / behaviour policies).

        PT-BR: Um componente escalonador reiniciado para a execução atual (para referências / políticas de
        comportamento).
        """
        name, params = spec_of(spec)
        s = registry.create("scheduler", name, params)
        s.bind(self.sim.layout)
        s.reset(self.sim.info)
        return s

    # ------------------------------------------------------------------ episode / episódio
    def reset(
        self,
        seed: int,
        scenario_overrides: Mapping[str, Any] | None = None,
        warmup_policy: Any = None,
    ) -> tuple[list[Any], dict]:
        """Start an episode: rebuild/reset the simulator, run the warm-up, return ``(obs, info)``.

        ``warmup_policy`` (overrides the configured one): ``None`` runs the warm-up with the
        configured scheduler (``sim.step``); ``"neutral"`` or a callable ``(obs_list, info) ->
        actions`` runs it as agent decisions that are not counted in ``t`` nor in the statistics.
        With ``reset_cache > 0`` and a non-callable warm-up policy the post-warm-up state is
        restored from (or stored in) the snapshot cache (see the module docstring).

        PT-BR: Inicia um episódio: reconstrói/reinicia o simulador, executa o aquecimento e retorna ``(obs, info)``.
        ``warmup_policy`` (sobrescreve a configurada): ``None`` executa o aquecimento com o escalonador configurado
        (``sim.step``); ``"neutral"`` ou um chamável ``(obs_list, info) -> ações`` o executa como decisões do agente que
        não contam em ``t`` nem nas estatísticas. Com ``reset_cache > 0`` e uma política de aquecimento não chamável
        o estado pós-aquecimento é restaurado do (ou guardado no) cache de snapshots (ver a docstring do módulo).
        """
        ov = deep_merge(self.base_overrides, dict(scenario_overrides)) if scenario_overrides else self.base_overrides
        if ov != self._overrides:
            self.sim.remove_observer(self._on_report)
            self._overrides = dict(ov)
            self._build_sim(ov, seed)
        wp = warmup_policy if warmup_policy is not None else self.conf["warmup_policy"]
        key = (int(seed), wp) if self.reset_cache > 0 and not callable(wp) else None
        if key is not None and key in self._snapshots:
            self._restore(key)
            return self.observe(), self._info_reset()
        if key is not None:
            self._snap_stats["misses"] += 1
        if self._fresh_seed is None or int(self._fresh_seed) != int(seed):
            self.sim.reset(seed)
            self._setup_components()
        self._fresh_seed = None
        self.seed = int(seed)
        self.rewards.reset(self.sim.info)
        self.t = 0
        self.last_report: SlotReport | None = None
        self._prev_views: list[CellView] | None = None
        self._recording = False
        self._extra_observer: Any = None
        self._skipped = 0
        self._init_stats()
        if wp is None:
            for _ in range(self.warmup_slots):
                self.last_report = self.sim.step()
            self._init_stats()
            self._recording = True
            self._q0 = self._queue_snapshot()
            self._begin()
        else:
            if not (wp == "neutral" or callable(wp)):
                raise ValueError(f"warmup_policy must be None, 'neutral' or a callable, got {wp!r}")
            self._begin()
            done = 0
            while done < self.warmup_slots:
                if wp == "neutral":
                    acts = [self.neutral() for _ in self.agent_cells]
                else:
                    acts = list(wp(self.observe(), self._info_reset()))
                self._step_actions(acts, record=False)
                done += self.decision_period
            self._init_stats()
            self._recording = True
            self._q0 = self._queue_snapshot()
        self._skipped = 0
        if key is not None:
            self._store(key)
        return self.observe(), self._info_reset()

    # ------------------------------------------------------------------ snapshots / snapshots
    def _snapshot_state(self) -> dict[str, Any]:
        """Deep copy of the episode state (simulator, components, statistics), without the
        simulator observers (they stay those of the live simulator).

        PT-BR: Cópia profunda do estado do episódio (simulador, componentes, estatísticas), sem os observadores do
        simulador (continuam os do simulador vivo).
        """
        state = {k: v for k, v in self.__dict__.items() if k not in _SNAPSHOT_SKIP}
        # memo: references to this core stay this core (bound observer methods), the observer list is not copied
        # PT: memo: referências a este core continuam sendo este core (métodos observadores), a lista de
        # PT: observadores não é copiada
        memo: dict[int, Any] = {id(self): self, id(self.sim._observers): []}
        _counter_memo(self.sim, memo)
        return copy.deepcopy(state, memo)

    def _store(self, key: tuple[int, Any]) -> None:
        self._snapshots[key] = self._snapshot_state()
        self._snapshots.move_to_end(key)
        while len(self._snapshots) > self.reset_cache:
            self._snapshots.popitem(last=False)

    def _restore(self, key: tuple[int, Any]) -> None:
        """Replace the episode state by a copy of the snapshot ``key`` (the snapshot stays reusable).

        PT-BR: Substitui o estado do episódio por uma cópia do snapshot ``key`` (o snapshot continua reutilizável).
        """
        observers = self.sim._observers
        snap = self._snapshots[key]
        self._snapshots.move_to_end(key)
        memo: dict[int, Any] = {id(self): self}
        _counter_memo(snap["sim"], memo)
        state = copy.deepcopy(snap, memo)
        self.__dict__.update(state)
        self.sim._observers = observers
        self._fresh_seed = None
        self._snap_stats["hits"] += 1

    def _init_stats(self) -> None:
        n_u = self.sim.info.n_ues
        self.stats: dict[str, Any] = {
            "served_bits": np.zeros(n_u),
            "present_slots": np.zeros(n_u),
            "tx": 0,
            "nack": 0,
            "slots": 0,
            "return": np.zeros(self.n_agents),
            "costs": np.zeros((self.n_agents, len(COST_NAMES))),
            "invalid": 0,
        }
        if self.joint_ul:
            self.stats["ul_served_bits"] = np.zeros(n_u)

    def _queue(self) -> Any:
        """The packet queue of the traffic model (``None`` for full buffer).

        PT-BR: A fila de pacotes do modelo de tráfego (``None`` para buffer cheio).
        """
        try:
            return getattr(self.sim.traffic, "queue", None)
        except AttributeError:  # pragma: no cover - traffic models without a queue
            return None

    def _queue_snapshot(self) -> dict[str, Any] | None:
        q = self._queue()
        if q is None:
            return None
        return {
            "rec_n": int(q.rec.n),
            "arrived_pkts": np.asarray(q.arrived_pkts).copy(),
            "dropped_pkts": np.asarray(q.dropped_pkts).sum(axis=1).copy(),
            "pdb_violations": np.asarray(q.pdb_violations).copy(),
        }

    # ------------------------------------------------------------------ slots / slots
    def slot_type(self, slot: int | None = None) -> str:
        """Duplex type of ``slot`` (default: current): ``"D"``, ``"U"``, ``"S"`` or ``"F"`` (FDD / no pattern).

        PT-BR: Tipo de duplexação do ``slot`` (padrão: o atual): ``"D"``, ``"U"``, ``"S"`` ou ``"F"`` (FDD / sem
        padrão).
        """
        return slot_type_of(self.sim, self.sim.slot if slot is None else slot)

    def _controlled(self) -> bool:
        """The agent controls the current slot (False only for the non-DL slots of a TDD pattern).

        PT-BR: O agente controla o slot atual (False apenas nos slots sem DL de um padrão TDD).
        """
        if not self.skip_non_dl or getattr(self.sim, "link_mode", "dl") == "ul":
            return True
        if self.joint_ul:  # a decision in every slot with DL or UL / PT: uma decisão em todo slot com DL ou UL
            return bool(self.sim.dl_active()) or bool(self.sim.ul.ul_active(self.sim.slot))
        return bool(self.sim.dl_active())

    def _ul_on(self) -> bool:
        """Joint mode: the UL transmits in the current (begun) slot. PT-BR: Modo conjunto: o UL transmite no slot."""
        return bool(self.joint_ul and self.sim.ul.active)

    def _begin_slot(self) -> SlotContext:
        """``begin_slot``, simulating (empty DL) the non-controlled slots before the next controlled one.

        PT-BR: ``begin_slot``, simulando (DL vazio) os slots não controlados antes do próximo controlado.
        """
        sim = self.sim
        ctx = sim.begin_slot()
        n = 0
        while not self._controlled():
            info = sim.info
            report = sim.end_slot(Allocation.empty(info.n_cells, info.n_ues, info.n_rb))
            if self._extra_observer is not None and self._extra_observer is not sim.scheduler:
                self._extra_observer.observe(report)
            if self._recording:
                self._record(report)
            self.last_report = report
            self._skipped += 1
            n += 1
            if n > MAX_SKIP_SLOTS:
                raise RuntimeError(f"no DL slot in {MAX_SKIP_SLOTS} slots: check uplink.duplex or skip_non_dl")
            ctx = sim.begin_slot()
        self.ctx: SlotContext = ctx
        return ctx

    def _begin(self) -> None:
        """Begin the first slot of a decision and build the decision views.

        PT-BR: Inicia o primeiro slot de uma decisão e constrói as visões da decisão.
        """
        ctx = self._begin_slot()
        prev = self._prev_views if self.ue_slots == "persistent" else None
        serv = ctx.serving_cell
        self.views: list[CellView] = [
            cell_view(serv, c, self.u_max, prev[i] if prev is not None else None)
            for i, c in enumerate(self.agent_cells)
        ]
        self._prev_views = self.views
        self._act_views: list[CellView] = self.views

    def _record(self, report: SlotReport) -> None:
        """Episode statistics of one slot (UEs of the agent cells).

        PT-BR: Estatísticas do episódio de um slot (UEs das células agente).
        """
        st = self.stats
        cell_mask = np.zeros(self.sim.info.n_cells, dtype=bool)
        cell_mask[self.agent_cells] = True
        in_a = cell_mask[np.asarray(report.ue["serving_cell"])]
        st["served_bits"] += np.where(in_a, report.ue["served_bits"], 0.0)
        st["present_slots"] += in_a
        # carrier aggregation: the TBs of every CC / PT: agregação de portadoras: os TBs de toda CC
        for rep in report.extra.get("cc_reports") or (report,):
            sched = np.asarray(rep.ue["scheduled"], dtype=bool) & in_a
            st["tx"] += int(sched.sum())
            st["nack"] += int((sched & ~np.asarray(rep.ue["ack"], dtype=bool)).sum())
        st["slots"] += 1
        if self.joint_ul:
            ul = report.extra.get("ul_report")
            if ul is not None:
                st["ul_served_bits"] += np.where(in_a, ul.ue["served_bits"], 0.0)

    def observe(self) -> list[Any]:
        dl = [self.observation.observe(self.ctx, self.last_report, view=v) for v in self.views]
        if not self.joint_ul:
            return dl
        ul_ctx = self.sim.ul_ctx
        last = self.last_report.extra.get("ul_report") if self.last_report is not None else None
        ul = [self.ul_observation.observe(ul_ctx, last, view=v) for v in self.views]
        return [{"dl": d, "ul": u} for d, u in zip(dl, ul, strict=True)]

    def masks(self) -> list[np.ndarray | None]:
        return [self.action.mask(self.ctx, view=v) for v in self.views]

    def ul_masks(self) -> list[np.ndarray | None]:
        """Joint mode: masks of the UL action (on ``sim.ul_ctx``). PT-BR: Modo conjunto: máscaras da ação de UL."""
        return [self.ul_action.mask(self.sim.ul_ctx, view=v) for v in self.views]

    def ue_ids(self) -> list[np.ndarray]:
        """Global UE index of every slot of the current decision views (``-1`` = padding).

        PT-BR: Índice global do UE de cada posição das visões da decisão atual (``-1`` = preenchimento).
        """
        return [v.ues.copy() for v in self.views]

    def _info_reset(self) -> dict[str, Any]:
        info = {
            "action_mask": self.masks(),
            "t": self.t,
            "slot": int(self.ctx.slot),
            "slot_type": self.slot_type(),
            "ue_ids": self.ue_ids(),
            "seed": self.seed,
        }
        self._joint_info(info)
        return info

    def _joint_info(self, info: dict[str, Any]) -> None:
        """Joint mode: which half of the next action has an effect, and the UL masks.

        PT-BR: Modo conjunto: qual metade da próxima ação tem efeito, e as máscaras de UL.
        """
        if self.joint_ul:
            info["dl_active"] = bool(self.sim.dl_active())
            info["ul_active"] = self._ul_on()
            info["ul_action_mask"] = self.ul_masks()

    def _cell_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """(agent cells, other cells) as boolean masks [C].

        PT-BR: (células agente, outras células) como máscaras [C].
        """
        agent = np.zeros(self.sim.info.n_cells, dtype=bool)
        agent[self.agent_cells] = True
        return agent, ~agent

    def _base(self, ctx: SlotContext) -> Allocation | None:
        """Allocation of the configured scheduler for the non-agent cells only (``cells=``: no link
        adaptation / ``post_allocate`` state for the agent cells, which the materializer fills).

        PT-BR: Alocação do escalonador configurado apenas para as células não agente (``cells=``: sem adaptação de
        enlace / estado de ``post_allocate`` para as células agente, que o materializador preenche).
        """
        if len(self.agent_cells) == self.sim.info.n_cells:
            return None
        return allocate_cells(self.sim.scheduler, ctx, self._cell_masks()[1])

    def _ul_base(self, ul_ctx: SlotContext) -> Allocation | None:
        if len(self.agent_cells) == self.sim.info.n_cells:
            return None
        return allocate_cells(self.sim.ul.scheduler, ul_ctx, self._cell_masks()[1])

    def _action_fn(self, actions: Sequence[Any]) -> Any:
        if len(actions) != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {len(actions)}")

        def alloc_fn(ctx: SlotContext) -> tuple[Allocation, list[Decision]]:
            # held views: action row i keeps meaning the UE of slot i at the decision (identity)
            # PT: visões mantidas: a linha i da ação continua sendo o UE da posição i na decisão (identidade)
            dec = [self.action.to_scheduler(a, ctx, view=v) for a, v in zip(actions, self._act_views, strict=True)]
            return self.materializer.allocate_decisions(ctx, dec, self._base(ctx)), dec

        return alloc_fn

    def _ul_action_fn(self, actions: Sequence[Any]) -> Any:
        """Joint mode: UL counterpart of :meth:`_action_fn` (on ``sim.ul_ctx``).

        PT-BR: Modo conjunto: equivalente de UL de :meth:`_action_fn` (sobre ``sim.ul_ctx``).
        """

        def alloc_fn(ul_ctx: SlotContext) -> tuple[Allocation, list[Decision]]:
            pairs = zip(actions, self._act_views, strict=True)
            dec = [self.ul_action.to_scheduler(a, ul_ctx, view=v) for a, v in pairs]
            return self.ul_materializer.allocate_decisions(ul_ctx, dec, self._ul_base(ul_ctx)), dec

        return alloc_fn

    def _step_actions(self, actions: Sequence[Any], record: bool = True) -> tuple[list[Any], np.ndarray, bool, dict]:
        if not self.joint_ul:
            return self._advance(self._action_fn(actions), record=record)
        if len(actions) != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {len(actions)}")
        try:
            dl = [a["dl"] for a in actions]
            ul = [a["ul"] for a in actions]
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("joint_ul: every action must be a dict {'dl': ..., 'ul': ...}") from exc
        return self._advance(self._action_fn(dl), record=record, ul_fn=self._ul_action_fn(ul))

    def step(self, actions: Sequence[Any]) -> tuple[list[Any], np.ndarray, bool, dict[str, Any]]:
        """Apply one action per agent cell (joint mode: ``{"dl", "ul"}`` dicts); returns
        ``(obs, rewards [A], truncated, info)``.

        PT-BR: Aplica uma ação por célula agente (modo conjunto: dicts ``{"dl", "ul"}``); retorna
        ``(obs, rewards [A], truncated, info)``.
        """
        return self._step_actions(actions)

    def step_scheduler(self, scheduler: Any, name: str = "") -> tuple[list[Any], np.ndarray, bool, dict[str, Any]]:
        """One decision where the agent cells are allocated by ``scheduler`` (a component, e.g.
        from :meth:`make_scheduler`); ``info["equivalent_action"]`` gives the action of the
        configured mode closest to it (exact for ``rb_discrete``).

        PT-BR: Uma decisão em que as células agente são alocadas por ``scheduler`` (um componente, ex.: de
        :meth:`make_scheduler`); ``info["equivalent_action"]`` dá a ação do modo configurado mais próxima dela (exata
        para ``rb_discrete``).
        """
        from vektorran.rl.materialize import merge_rows

        eq: list[Any] = []

        def alloc_fn(ctx: SlotContext) -> tuple[Allocation, list[Decision]]:
            a = allocate_cells(scheduler, ctx, self._cell_masks()[0])
            base = self._base(ctx)
            if base is not None:
                merge_rows(base, a, self.agent_cells, np.asarray(ctx.serving_cell))
                a = base
            if not eq:
                eq.extend(self.action.from_allocation(a, ctx, v, scheduler=name) for v in self.views)
            return a, []

        out = self._advance(alloc_fn, extra_observer=scheduler)
        # no DL slot in the decision (joint TDD mode): the neutral action
        # PT: nenhum slot de DL na decisão (modo conjunto TDD): a ação neutra
        out[3]["equivalent_action"] = eq or [self.action.neutral() for _ in self.views]
        return out

    def _advance(
        self, alloc_fn: Any, extra_observer: Any = None, record: bool = True, ul_fn: Any = None
    ) -> tuple[list[Any], np.ndarray, bool, dict]:
        sim = self.sim
        n_a = self.n_agents
        k_terms = len(self.rewards.names)
        rew = np.zeros(n_a)
        vec = np.zeros((n_a, k_terms))
        costs = np.zeros((n_a, len(COST_NAMES)))
        invalid = np.zeros(n_a, dtype=np.int64)
        rb_owner = None
        rew_dl = np.zeros(n_a)
        rew_ul = np.zeros(n_a)
        ul_invalid = np.zeros(n_a, dtype=np.int64)
        st = self.stats
        self._extra_observer = extra_observer
        self._recording = record
        self._skipped = 0
        dec_views = self.views
        try:
            for k in range(self.decision_period):
                if k > 0:
                    ctx = self._begin_slot()
                    self._act_views = [hold_view(v, ctx.serving_cell) for v in dec_views]
                ctx = self.ctx
                if self.joint_ul:
                    dl_on, ul_on = bool(sim.dl_active()), self._ul_on()
                    ul_ctx = sim.ul_ctx
                    if dl_on:
                        alloc, dec = alloc_fn(ctx)
                    else:  # as Simulator.step: no DL scheduler call / PT: como Simulator.step: sem escalonador de DL
                        info_s = sim.info
                        alloc, dec = Allocation.empty(info_s.n_cells, info_s.n_ues, info_s.n_rb), []
                    ul_alloc, ul_dec = ul_fn(ul_ctx) if (ul_fn is not None and ul_on) else (None, [])
                    report = sim.end_slot(alloc, ul_alloc)
                else:
                    dl_on, ul_on = True, False
                    alloc, dec = alloc_fn(ctx)
                    report = sim.end_slot(alloc)
                if extra_observer is not None and extra_observer is not sim.scheduler:
                    extra_observer.observe(report)
                inv = {d.cell: d.invalid for d in dec}
                data = StepData(hol_delay_s=np.asarray(sim.traffic.hol_delay_s(sim.t_s)), invalid=inv)
                for i, v in enumerate(self._act_views):
                    if dl_on:
                        r, vv = self.rewards.compute(report, self.last_report, ctx, v, data)
                        rew[i] += r
                        rew_dl[i] += r
                        vec[i] += vv
                    costs[i] += RewardSet.costs(report, ctx, v, data)
                    invalid[i] += inv.get(v.cell, 0)
                if ul_on:
                    ul_rep = report.extra["ul_report"]
                    last_ul = self.last_report.extra.get("ul_report") if self.last_report is not None else None
                    ul_inv = {d.cell: d.invalid for d in ul_dec}
                    ul_data = StepData(hol_delay_s=np.asarray(sim.ul.traffic.hol_delay_s(sim.t_s)), invalid=ul_inv)
                    for i, v in enumerate(self._act_views):
                        r, _ = self.ul_rewards.compute(ul_rep, last_ul, ul_ctx, v, ul_data)
                        rew[i] += r
                        rew_ul[i] += r
                        ul_invalid[i] += ul_inv.get(v.cell, 0)
                if k == 0:
                    rb_owner = np.asarray(alloc.rb_owner)[self.agent_cells].copy()
                if record:
                    self._record(report)
                self.last_report = report
            costs /= self.decision_period
            if self.reward_aggregation == "mean":
                rew /= self.decision_period
                vec /= self.decision_period
                rew_dl /= self.decision_period
                rew_ul /= self.decision_period
            if record:
                st["return"] += rew
                st["costs"] += costs
                st["invalid"] += int(invalid.sum()) + int(ul_invalid.sum())
                self.t += self.decision_period
            truncated = self.t >= self.episode_slots
            self._begin()
        finally:
            self._extra_observer = None
        info = {
            "action_mask": self.masks(),
            "reward_terms": {n: float(vec[:, j].mean()) for j, n in enumerate(self.rewards.names)},
            "reward_vec": vec.astype(np.float32),
            "costs": {n: float(costs[:, j].mean()) for j, n in enumerate(COST_NAMES)},
            "cost_vec": costs.astype(np.float32),
            "invalid_actions": invalid,
            "rb_owner": rb_owner,
            "t": self.t,
            "slot": int(self.ctx.slot),
            "slot_type": self.slot_type(),
            "ue_ids": self.ue_ids(),
            "skipped_slots": int(self._skipped),
        }
        if self.joint_ul:
            info["reward_dl"] = float(rew_dl.mean())
            info["reward_ul"] = float(rew_ul.mean())
            info["ul_invalid_actions"] = ul_invalid
            self._joint_info(info)
        return self.observe(), rew, truncated, info

    # ------------------------------------------------------------------ statistics / estatísticas
    def episode_metrics(self) -> dict[str, float]:
        """Metrics of the episode so far (UEs of the agent cells, after warm-up).

        PT-BR: Métricas do episódio até agora (UEs das células agente, após o aquecimento).
        """
        st = self.stats
        T = self.sim.info.slot_duration_s
        pres = st["present_slots"] > 0
        tput = st["served_bits"][pres] / (st["present_slots"][pres] * T) / 1e6
        n_slots = max(st["slots"], 1)
        jain = float(tput.sum() ** 2 / (tput.size * np.sum(tput**2))) if tput.size and np.any(tput > 0) else 0.0
        dec = max(self.t // max(self.decision_period, 1), 1)
        util = float(np.mean(np.log(np.maximum(tput, 1e-3)))) if tput.size else 0.0
        return {
            "return": float(st["return"].mean()),
            "tput_mean_mbps": float(tput.mean()) if tput.size else 0.0,
            "tput_p5_mbps": float(np.percentile(tput, 5)) if tput.size else 0.0,
            "cell_tput_mbps": float(st["served_bits"].sum() / (n_slots * T) / 1e6 / self.n_agents),
            "jain": jain,
            "bler": float(st["nack"] / st["tx"]) if st["tx"] else 0.0,
            "delay_violation": float(st["costs"][:, 0].mean() / dec),
            "invalid_per_decision": float(st["invalid"] / dec),
            "pf_utility": util,
            **self._qos_metrics(),
            **self._ul_metrics(),
        }

    def _ul_metrics(self) -> dict[str, float]:
        """Joint mode: UL throughput of the agent cells (``ul_tput_mean_mbps``, ``ul_tput_p5_mbps``,
        ``ul_cell_tput_mbps``).

        PT-BR: Modo conjunto: vazão de UL das células agente (``ul_tput_mean_mbps``, ``ul_tput_p5_mbps``,
        ``ul_cell_tput_mbps``).
        """
        if not self.joint_ul:
            return {}
        st = self.stats
        T = self.sim.info.slot_duration_s
        pres = st["present_slots"] > 0
        tput = st["ul_served_bits"][pres] / (st["present_slots"][pres] * T) / 1e6
        n_slots = max(st["slots"], 1)
        return {
            "ul_tput_mean_mbps": float(tput.mean()) if tput.size else 0.0,
            "ul_tput_p5_mbps": float(np.percentile(tput, 5)) if tput.size else 0.0,
            "ul_cell_tput_mbps": float(st["ul_served_bits"].sum() / (n_slots * T) / 1e6 / self.n_agents),
        }

    def _qos_metrics(self) -> dict[str, float]:
        """Packet statistics of the episode (after warm-up) for the UEs that spent at least half of
        the episode in the agent cells: delay p95 [ms] of delivered packets, packet loss ratio and
        PDB-violation ratio (per arrived packet). NaN for full-buffer traffic.

        PT-BR: Estatísticas de pacotes do episódio (após o aquecimento) para os UEs que passaram pelo menos metade do
        episódio nas células agente: p95 do atraso [ms] dos pacotes entregues, taxa de perda de pacotes e taxa de
        violação do PDB (por pacote chegado). NaN para tráfego de buffer cheio.
        """
        nan = float("nan")
        out = {"delay_p95_ms": nan, "delay_mean_ms": nan, "plr": nan, "pdb_violation_ratio": nan}
        q = self._queue()
        q0 = getattr(self, "_q0", None)
        if q is None or q0 is None:
            return out
        st = self.stats
        mine = st["present_slots"] >= 0.5 * max(st["slots"], 1)
        if not mine.any():
            return out
        rec_ue = q.rec["ue"][q0["rec_n"] :]
        d = q.rec["delay_s"][q0["rec_n"] :][mine[rec_ue]]
        arr = float((np.asarray(q.arrived_pkts) - q0["arrived_pkts"])[mine].sum())
        drop = float((np.asarray(q.dropped_pkts).sum(axis=1) - q0["dropped_pkts"])[mine].sum())
        viol = float((np.asarray(q.pdb_violations) - q0["pdb_violations"])[mine].sum())
        if d.size:
            out["delay_p95_ms"] = float(np.quantile(d, 0.95) * 1e3)
            out["delay_mean_ms"] = float(d.mean() * 1e3)
        if arr > 0:
            out["plr"] = drop / arr
            out["pdb_violation_ratio"] = viol / arr
        return out
