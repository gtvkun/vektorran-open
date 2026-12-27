"""Gymnasium wrapper in which the agent is an xApp (``docs/specs/oran.md`` §7; needs the ``[rl]`` extra).

One environment step is one control period of the near-RT RIC: the action is turned into an RC-style control
(default: the PRB shares of the slices of one cell), the simulator runs until the next KPM report, and the
observation is built from that report. Timing is the RIC's: a control answering the report of slot ``t`` acts
from slot ``t + 1 + control_delay_slots``.

* action — ``Box(-1, 1, (S,))``: shares ``softmax(kappa·a)`` of the ``S`` slices of ``cell``
  (:class:`~vektorran.oran.model.SliceQuotaControl`); needs ``slicing.allocator: external``.
* observation — ``Box(0, 1, (S·7,))``: for every slice of ``cell``, the columns of :data:`OBS_FEATURES`
  (report means, normalized).
* reward — fraction of the active slices that met their delay budget (``hol_delay_max_s`` ≤ budget; slices without
  a budget count as met) plus ``thp_weight`` × the cell throughput normalized by a nominal peak
  (``n_rb · 12 · 14 · 6 bit / slot``). Replace it with ``reward_fn(report, env) -> float``.

PT-BR: Wrapper do Gymnasium em que o agente é um xApp (``docs/specs/oran.md`` §7; exige o extra ``[rl]``).

Um passo do ambiente é um período de controle do RIC near-RT: a ação é convertida num controle no estilo RC
(padrão: as frações de PRBs das fatias de uma célula), o simulador executa até o próximo relatório KPM e a
observação é construída a partir desse relatório. A temporização é a do RIC: um controle que responde ao relatório
do slot ``t`` atua a partir do slot ``t + 1 + control_delay_slots``.

* ação — ``Box(-1, 1, (S,))``: frações ``softmax(kappa·a)`` das ``S`` fatias da ``cell``
  (:class:`~vektorran.oran.model.SliceQuotaControl`); exige ``slicing.allocator: external``.
* observação — ``Box(0, 1, (S·7,))``: para cada fatia da ``cell``, as colunas de :data:`OBS_FEATURES` (médias do
  relatório, normalizadas).
* recompensa — fração das fatias ativas que cumpriram o seu orçamento de atraso (``hol_delay_max_s`` ≤ orçamento;
  fatias sem orçamento contam como cumpridas) mais ``thp_weight`` × a vazão da célula normalizada por um pico
  nominal (``n_rb · 12 · 14 · 6 bit / slot``). Substitua-a com ``reward_fn(report, env) -> float``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - depends on the environment
    from vektorran.core.registry import MissingExtraError

    raise MissingExtraError("rl", "gymnasium") from exc

from vektorran.core.config import deep_merge
from vektorran.oran.model import KpmReport, KpmSubscription, SliceQuotaControl
from vektorran.oran.ric import NearRtRic
from vektorran.oran.xapp import XApp

__all__ = ["OBS_FEATURES", "XAppEnv"]

#: Observation columns per slice. / PT: Colunas da observação por fatia.
OBS_FEATURES: tuple[str, ...] = (
    "prb_share",
    "quota_share",
    "thp_share",
    "active_frac",
    "buffer",
    "delay_over_budget",
    "bler",
)
_LOG_BUF = np.log1p(1e8)  # 100 Mbit / PT: 100 Mbit
_DELAY_REF_S = 0.1  # delay normalization without a budget / PT: normalização do atraso sem orçamento


class _AgentXApp(XApp):
    """The xApp the agent plays: it stores the reports; its controls come from :meth:`XAppEnv.step`.

    PT-BR: O xApp que o agente desempenha: guarda os relatórios; os seus controles vêm de :meth:`XAppEnv.step`.
    """

    name = "agent"

    def start(self, node: Any) -> list[KpmSubscription]:
        subs = super().start(node)
        self.inbox: list[KpmReport] = []
        return subs

    def on_report(self, report: KpmReport) -> None:
        self.inbox.append(report)


class XAppEnv(gym.Env):
    """A DRL agent as an xApp (module docstring). ``scenario`` needs RAN slicing with the ``external`` allocator
    (e.g. ``drl_slicing``); an ``oran:`` section of the scenario only gives the control delay (its xApps are not
    run). ``episode_reports`` control periods make an episode (truncation); ``warmup_reports`` reports are
    simulated after ``reset`` with the initial shares.

    PT-BR: Um agente de DRL como xApp (docstring do módulo). ``scenario`` exige fatiamento da RAN com o alocador
    ``external`` (p.ex. ``drl_slicing``); uma seção ``oran:`` do cenário só fornece o atraso de controle (os seus
    xApps não são executados). ``episode_reports`` períodos de controle formam um episódio (truncamento);
    ``warmup_reports`` relatórios são simulados após o ``reset`` com as frações iniciais.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] = "drl_slicing",
        cell: int = 0,
        period_ms: float = 50.0,
        granularity_slots: int | None = None,
        control_delay_slots: int | None = None,
        episode_reports: int = 40,
        warmup_reports: int = 1,
        kappa: float = 2.0,
        thp_weight: float = 0.5,
        reward_fn: Callable[[KpmReport, XAppEnv], float] | None = None,
        overrides: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ):
        from vektorran.core.engine import Simulator

        ov = deep_merge(dict(overrides or {}), {"oran": {"enabled": False}})
        self.sim = Simulator(scenario, seed=seed, overrides=ov)
        cfg = self.sim.config.oran
        delay = control_delay_slots if control_delay_slots is not None else (cfg.control_delay_slots if cfg else 0)
        self.agent = _AgentXApp({"period_ms": period_ms, "granularity_slots": granularity_slots, "levels": ["slice"]})
        self.ric = NearRtRic.attach(self.sim, [self.agent], control_delay_slots=int(delay))
        node = self.ric.node
        assert node is not None
        self.node_info = node.info
        if not self.node_info.supports("slice_quota"):
            raise ValueError("XAppEnv needs RAN slicing with slicing.allocator: external (e.g. scenario drl_slicing)")
        if not 0 <= int(cell) < self.node_info.n_cells:
            raise ValueError(f"cell {cell} out of range [0, {self.node_info.n_cells})")
        self.cell = int(cell)
        self.kappa, self.thp_weight, self.reward_fn = float(kappa), float(thp_weight), reward_fn
        self.episode_reports, self.warmup_reports = int(episode_reports), int(warmup_reports)
        n_s = self.node_info.n_slices
        self.action_space = spaces.Box(-1.0, 1.0, (n_s,), dtype=np.float32)
        self.observation_space = spaces.Box(0.0, 1.0, (n_s * len(OBS_FEATURES),), dtype=np.float32)
        self._seed = int(self.sim.seed)
        self._episode = 0
        self.report: KpmReport | None = None
        self._k = 0

    # ------------------------------------------------------------------ helpers / auxiliares
    def shares(self, action: Any) -> np.ndarray:
        """Slice shares of an action: ``softmax(kappa·a)``.

        PT-BR: Frações das fatias de uma ação: ``softmax(kappa·a)``.
        """
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0) * self.kappa
        e = np.exp(a - a.max())
        return e / e.sum()

    def _next_report(self) -> KpmReport:
        while not self.agent.inbox:
            self.sim.step()
        return self.agent.inbox.pop(0)

    def observation(self, report: KpmReport) -> np.ndarray:
        """Observation ``[S·7]`` of ``report`` (module docstring).

        PT-BR: Observação ``[S·7]`` do ``report`` (docstring do módulo).
        """
        info, c = self.node_info, self.cell
        m = report.mean("slice")
        n_rb = float(info.n_rb)
        thp = np.nan_to_num(m["thp_bps"][c])
        budget = np.asarray(info.slice_delay_budget_s, dtype=float)
        ref = np.where(np.isfinite(budget), budget, _DELAY_REF_S)
        n_ue_cell = max(1.0, float(info.n_ues) / info.n_cells)
        cols = [
            m["prb_used"][c] / n_rb,
            m["prb_quota"][c] / n_rb,
            thp / max(float(thp.sum()), 1.0),
            m["active_ues"][c] / n_ue_cell,
            np.log1p(np.nan_to_num(m["buffer_bits"][c], posinf=1e8)) / _LOG_BUF,
            m["hol_delay_max_s"][c] / (2.0 * ref),
            np.nan_to_num(m["bler"][c]),
        ]
        obs = np.stack(cols, axis=1)
        return np.clip(np.nan_to_num(obs, nan=0.0, posinf=1.0), 0.0, 1.0).astype(np.float32).reshape(-1)

    def reward(self, report: KpmReport) -> float:
        """Default reward (module docstring) or ``reward_fn``.

        PT-BR: Recompensa padrão (docstring do módulo) ou ``reward_fn``.
        """
        if self.reward_fn is not None:
            return float(self.reward_fn(report, self))
        info, c = self.node_info, self.cell
        m = report.mean("slice")
        active = m["active_ues"][c] > 0
        budget = np.asarray(info.slice_delay_budget_s, dtype=float)
        met = m["hol_delay_max_s"][c] <= budget
        sla = float(met[active].mean()) if active.any() else 1.0
        peak = info.n_rb * 12 * 14 * 6.0 / info.slot_duration_s
        thp = float(np.nansum(m["thp_bps"][c])) / peak
        return sla + self.thp_weight * min(thp, 1.0)

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:  # a new base seed / PT: uma nova semente base
            self._seed, self._episode = int(seed), 0
        self.sim.reset(self._seed + self._episode)  # episode k: seed base + k / PT: episódio k: semente base + k
        self._episode += 1
        self._k = 0
        rep = self._next_report()
        for _ in range(self.warmup_reports):
            rep = self._next_report()
        self.report = rep
        return self.observation(rep), {"slot": rep.slot_end}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.report is not None, "call reset() first"
        sh = self.shares(action)
        self.ric.submit(
            [SliceQuotaControl(tuple(float(x) for x in sh), cell=self.cell)], xapp=0, report_slot=self.report.slot_end
        )
        rep = self._next_report()
        self.report = rep
        self._k += 1
        info = {"slot": rep.slot_end, "shares": sh}
        return self.observation(rep), self.reward(rep), False, self._k >= self.episode_reports, info
