"""Simulation driver shared by the Gymnasium and PettingZoo environments (``rl.md`` §2–3).

:class:`SchedulingCore` owns a :class:`~vektorran.core.engine.Simulator` and drives it with
``begin_slot`` / ``end_slot``: one decision = ``decision_period`` slots of the agent cells
(the action is held and re-materialized every slot); the other cells use the configured
scheduler (``mac.scheduler`` or ``default_scheduler``). Observations, actions and rewards are
per agent cell (lists); the environments stack or split them.

Common random numbers: ``reset(seed)`` rebuilds every component from ``SeedSequence(seed)``
(one stream per purpose, ``core/rng.py``), so channel, traffic arrivals and decoding uniforms
do not depend on the actions; two policies evaluated with the same seed see the same channels.

PT-BR: Driver de simulação compartilhado pelos ambientes Gymnasium e PettingZoo (``rl.md`` §2–3).

:class:`SchedulingCore` possui um :class:`~vektorran.core.engine.Simulator` e o conduz com ``begin_slot`` /
``end_slot``: uma decisão = ``decision_period`` slots das células agente (a ação é mantida e rematerializada a
cada slot); as outras células usam o escalonador configurado (``mac.scheduler`` ou ``default_scheduler``).
Observações, ações e recompensas são por célula agente (listas); os ambientes as empilham ou separam.

Números aleatórios comuns: ``reset(seed)`` reconstrói todo componente a partir de ``SeedSequence(seed)`` (um fluxo
por finalidade, ``core/rng.py``), então canal, chegadas de tráfego e uniformes de decodificação não dependem das
ações; duas políticas avaliadas com a mesma semente veem os mesmos canais.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vektorran.core import registry
from vektorran.core.config import deep_merge
from vektorran.core.engine import Simulator
from vektorran.core.interfaces import Allocation, SlotContext, SlotReport
from vektorran.rl.materialize import Decision, Materializer
from vektorran.rl.rewards import COST_NAMES, RewardSet, StepData
from vektorran.rl.view import CellView, auto_u_max, cell_view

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
}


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


class SchedulingCore:
    """See module docstring. Parameters (``None`` = scenario ``rl:`` section, then
    :data:`DEFAULTS`): ``action``, ``observation`` (component specs), ``reward`` (see
    :class:`RewardSet`), ``agent_cells`` (list or ``"all"``), ``decision_period``,
    ``episode_slots``, ``warmup_slots``, ``u_max``, ``default_scheduler`` (scheduler spec for
    the non-agent cells and the warm-up), ``overrides`` (scenario overrides).

    PT-BR: Ver a docstring do módulo. Parâmetros (``None`` = seção ``rl:`` do cenário, depois :data:`DEFAULTS`):
    ``action``,
    ``observation`` (specs de componente), ``reward`` (ver :class:`RewardSet`), ``agent_cells`` (lista ou
    ``"all"``), ``decision_period``, ``episode_slots``, ``warmup_slots``, ``u_max``, ``default_scheduler`` (spec de
    escalonador para as células não agente e o aquecimento), ``overrides`` (sobrescritas do cenário).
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
        }
        self._given = given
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
        an, ap = spec_of(conf["action"])
        on, op = spec_of(conf["observation"])
        self.action = registry.create("action", an, {**ap, "u_max": ap.get("u_max", self.u_max)})
        self.observation = registry.create("observation", on, {**op, "u_max": op.get("u_max", self.u_max)})
        self.rewards = RewardSet(conf["reward"])
        self.materializer = Materializer()
        self._setup_components()

    def _setup_components(self) -> None:
        sim = self.sim
        for c in (self.action, self.observation, *self.rewards.terms):
            c.bind(sim.layout)
            c.reset(sim.info)
            c.attach(sim)
        self.materializer.reset(sim.info)

    def _on_report(self, report: SlotReport) -> None:
        self.action.observe(report)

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
        return self.observation.space(self.sim.info)

    def action_space(self) -> Any:
        return self.action.space(self.sim.info)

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
    def reset(self, seed: int, scenario_overrides: Mapping[str, Any] | None = None) -> tuple[list[Any], dict]:
        ov = deep_merge(self.base_overrides, dict(scenario_overrides)) if scenario_overrides else self.base_overrides
        if ov != self._overrides:
            self.sim.remove_observer(self._on_report)
            self._overrides = dict(ov)
            self._build_sim(ov, seed)
        elif self._fresh_seed is None or int(self._fresh_seed) != int(seed):
            self.sim.reset(seed)
            self._setup_components()
        self._fresh_seed = None
        self.seed = int(seed)
        self.rewards.reset(self.sim.info)
        self.t = 0
        self.last_report: SlotReport | None = None
        for _ in range(self.warmup_slots):
            self.last_report = self.sim.step()
        n_u = self.sim.info.n_ues
        self.stats = {
            "served_bits": np.zeros(n_u),
            "present_slots": np.zeros(n_u),
            "tx": 0,
            "nack": 0,
            "slots": 0,
            "return": np.zeros(self.n_agents),
            "costs": np.zeros((self.n_agents, len(COST_NAMES))),
            "invalid": 0,
        }
        self._q0 = self._queue_snapshot()
        self._begin()
        return self.observe(), self._info_reset()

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

    def _begin(self) -> None:
        self.ctx: SlotContext = self.sim.begin_slot()
        self.views: list[CellView] = [cell_view(self.ctx.serving_cell, c, self.u_max) for c in self.agent_cells]

    def observe(self) -> list[Any]:
        return [self.observation.observe(self.ctx, self.last_report, view=v) for v in self.views]

    def masks(self) -> list[np.ndarray | None]:
        return [self.action.mask(self.ctx, view=v) for v in self.views]

    def _info_reset(self) -> dict[str, Any]:
        return {"action_mask": self.masks(), "t": self.t, "slot": int(self.ctx.slot), "seed": self.seed}

    def _base(self, ctx: SlotContext) -> Allocation | None:
        if len(self.agent_cells) == self.sim.info.n_cells:
            return None
        return self.sim.scheduler.allocate(ctx)  # type: ignore[attr-defined]

    def step(self, actions: Sequence[Any]) -> tuple[list[Any], np.ndarray, bool, dict[str, Any]]:
        """Apply one action per agent cell; returns ``(obs, rewards [A], truncated, info)``.

        PT-BR: Aplica uma ação por célula agente; devolve ``(obs, rewards [A], truncated, info)``.
        """
        if len(actions) != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {len(actions)}")

        def alloc_fn(ctx: SlotContext) -> tuple[Allocation, list[Decision]]:
            dec = [self.action.to_scheduler(a, ctx, view=v) for a, v in zip(actions, self.views, strict=True)]
            return self.materializer.allocate_decisions(ctx, dec, self._base(ctx)), dec

        return self._advance(alloc_fn)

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
            a = scheduler.allocate(ctx)
            base = self._base(ctx)
            if base is not None:
                merge_rows(base, a, self.agent_cells, np.asarray(ctx.serving_cell))
                a = base
            if not eq:
                eq.extend(self.action.from_allocation(a, ctx, v, scheduler=name) for v in self.views)
            return a, []

        out = self._advance(alloc_fn, extra_observer=scheduler)
        out[3]["equivalent_action"] = eq
        return out

    def _advance(self, alloc_fn: Any, extra_observer: Any = None) -> tuple[list[Any], np.ndarray, bool, dict]:
        sim = self.sim
        n_a = self.n_agents
        k_terms = len(self.rewards.names)
        rew = np.zeros(n_a)
        vec = np.zeros((n_a, k_terms))
        costs = np.zeros((n_a, len(COST_NAMES)))
        invalid = np.zeros(n_a, dtype=np.int64)
        rb_owner = None
        st = self.stats
        cell_mask = np.zeros(sim.info.n_cells, dtype=bool)
        cell_mask[self.agent_cells] = True
        for k in range(self.decision_period):
            if k > 0:
                self._begin()
            ctx = self.ctx
            alloc, dec = alloc_fn(ctx)
            report = sim.end_slot(alloc)
            if extra_observer is not None and extra_observer is not sim.scheduler:
                extra_observer.observe(report)
            inv = {d.cell: d.invalid for d in dec}
            data = StepData(hol_delay_s=np.asarray(sim.traffic.hol_delay_s(sim.t_s)), invalid=inv)  # type: ignore[attr-defined]
            for i, v in enumerate(self.views):
                r, vv = self.rewards.compute(report, self.last_report, ctx, v, data)
                rew[i] += r
                vec[i] += vv
                costs[i] += RewardSet.costs(report, ctx, v, data)
                invalid[i] += inv.get(v.cell, 0)
            if k == 0:
                rb_owner = np.asarray(alloc.rb_owner)[self.agent_cells].copy()
            # episode statistics (UEs of the agent cells)
            # PT: estatísticas do episódio (UEs das células agente)
            in_a = cell_mask[np.asarray(report.ue["serving_cell"])]
            st["served_bits"] += np.where(in_a, report.ue["served_bits"], 0.0)
            st["present_slots"] += in_a
            sched = np.asarray(report.ue["scheduled"], dtype=bool) & in_a
            st["tx"] += int(sched.sum())
            st["nack"] += int((sched & ~np.asarray(report.ue["ack"], dtype=bool)).sum())
            st["slots"] += 1
            self.last_report = report
        costs /= self.decision_period
        st["return"] += rew
        st["costs"] += costs
        st["invalid"] += int(invalid.sum())
        self.t += self.decision_period
        truncated = self.t >= self.episode_slots
        self._begin()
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
        }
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
        }

    def _qos_metrics(self) -> dict[str, float]:
        """Packet statistics of the episode (after warm-up) for the UEs that spent at least half of
        the episode in the agent cells: delay p95 [ms] of delivered packets, packet loss ratio and
        PDB-violation ratio (per arrived packet). NaN for full-buffer traffic.

        PT-BR: Estatísticas de pacotes do episódio (após o aquecimento) para os UEs que passaram pelo menos metade do
        episódio
        nas células agente: p95 do atraso [ms] dos pacotes entregues, taxa de perda de pacotes e taxa de violação do
        PDB (por pacote chegado). NaN para tráfego de buffer cheio.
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
