"""Gymnasium wrapper in which the agent is an xApp (``docs/specs/oran.md`` §7; needs the ``[rl]`` extra).

One environment step is one control period of the near-RT RIC: the action is turned into an RC-style control
(default: the PRB shares of the slices of one cell), the simulator runs until the next KPM report, and the
observation is built from that report. Timing is the RIC's: a control answering the report of slot ``t`` acts
from slot ``t + 1 + control_delay_slots``.

* action — ``Box(-1, 1, (S,))``: shares ``softmax(kappa·a)`` of the ``S`` slices of ``cell``
  (:class:`~vektorran.oran.model.SliceQuotaControl`); needs ``slicing.allocator: external``.
* observation — ``Box(0, 1, (S·7,))``: for every slice of ``cell``, the columns of :data:`OBS_FEATURES`
  (report means, normalized).
* reward — ``sla − delay_weight · excess + thp_weight · served``: ``sla`` is the fraction of the
  active slices that met their delay budget (``hol_delay_max_s`` ≤ budget; slices without a budget count as met);
  ``excess`` is the mean, over the active slices with a budget, of ``min(max(0, hol_delay_max_s / budget − 1),
  10)`` (how far the budget was overshot, so that a near miss and a 10× miss differ); ``served`` is the share of
  the cell's demand served in the window, ``bits / (bits + buffer_end)`` (bits delivered over bits delivered plus
  bits still queued; with infinite full-buffer queues it falls back to the throughput over a nominal peak of
  ``n_rb · 12 · 14 · 6 bit / slot``). Replace it with ``reward_fn(report, env) -> float``.
* seeds — episode ``k`` after ``reset(seed=b)`` (or the constructor seed) simulates with seed
  ``SeedSequence([b, k]).generate_state(1)[0]``, so the episodes of different base seeds never coincide.

PT-BR: Wrapper do Gymnasium em que o agente é um xApp (``docs/specs/oran.md`` §7; exige o extra ``[rl]``).

Um passo do ambiente é um período de controle do RIC near-RT: a ação é convertida num controle no estilo RC
(padrão: as frações de PRBs das fatias de uma célula), o simulador executa até o próximo relatório KPM e a
observação é construída a partir desse relatório. A temporização é a do RIC: um controle que responde ao relatório
do slot ``t`` atua a partir do slot ``t + 1 + control_delay_slots``.

* ação — ``Box(-1, 1, (S,))``: frações ``softmax(kappa·a)`` das ``S`` fatias da ``cell``
  (:class:`~vektorran.oran.model.SliceQuotaControl`); exige ``slicing.allocator: external``.
* observação — ``Box(0, 1, (S·7,))``: para cada fatia da ``cell``, as colunas de :data:`OBS_FEATURES` (médias do
  relatório, normalizadas).
* recompensa — ``sla − delay_weight · excesso + thp_weight · atendido``: ``sla`` é a fração das
  fatias ativas que cumpriram o seu orçamento de atraso (``hol_delay_max_s`` ≤ orçamento; fatias sem orçamento
  contam como cumpridas); ``excesso`` é a média, sobre as fatias ativas com orçamento, de
  ``min(max(0, hol_delay_max_s / orçamento − 1), 10)`` (o quanto o orçamento foi ultrapassado, de modo que uma
  violação por pouco e uma de 10× se distinguem); ``atendido`` é a parcela da demanda da célula atendida na
  janela, ``bits / (bits + buffer_final)`` (bits entregues sobre bits entregues mais bits ainda em fila; com filas
  infinitas de buffer cheio, recai na vazão dividida por um pico nominal de ``n_rb · 12 · 14 · 6 bit / slot``).
  Substitua-a com ``reward_fn(report, env) -> float``.
* sementes — o episódio ``k`` após ``reset(seed=b)`` (ou a semente do construtor) é simulado com a semente
  ``SeedSequence([b, k]).generate_state(1)[0]``, de modo que os episódios de sementes base diferentes nunca
  coincidem.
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
    run). ``episode_reports`` control periods make an episode (truncation). After ``reset`` the simulator runs
    ``warmup_reports + 1`` report periods with the initial shares: the first ``warmup_reports`` are discarded and
    the last one gives the first observation.

    PT-BR: Um agente de DRL como xApp (docstring do módulo). ``scenario`` exige fatiamento da RAN com o alocador
    ``external`` (p.ex. ``drl_slicing``); uma seção ``oran:`` do cenário só fornece o atraso de controle (os seus
    xApps não são executados). ``episode_reports`` períodos de controle formam um episódio (truncamento). Após o
    ``reset``, o simulador executa ``warmup_reports + 1`` períodos de relatório com as frações iniciais: os
    ``warmup_reports`` primeiros são descartados e o último fornece a primeira observação.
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
        delay_weight: float = 1.0,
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
        self.delay_weight = float(delay_weight)
        self.episode_reports, self.warmup_reports = int(episode_reports), int(warmup_reports)
        n_s = self.node_info.n_slices
        self.action_space = spaces.Box(-1.0, 1.0, (n_s,), dtype=np.float32)
        self.observation_space = spaces.Box(0.0, 1.0, (n_s * len(OBS_FEATURES),), dtype=np.float32)
        self._seed = int(self.sim.seed)
        self._episode = 0
        self.report: KpmReport | None = None
        self._k = 0

    # ------------------------------------------------------------------ helpers / auxiliares
    @staticmethod
    def episode_seed(base: int, k: int) -> int:
        """Simulator seed of episode ``k`` of base seed ``base`` (module docstring).

        PT-BR: Semente do simulador no episódio ``k`` da semente base ``base`` (docstring do módulo).
        """
        return int(np.random.SeedSequence([int(base) % 2**63, int(k)]).generate_state(1)[0])

    def shares(self, action: Any) -> np.ndarray:
        """Slice shares of an action: ``softmax(kappa·a)``.

        PT-BR: Frações das fatias de uma ação: ``softmax(kappa·a)``.
        """
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0) * self.kappa
        e = np.exp(a - np.max(a))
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
        hol = np.asarray(m["hol_delay_max_s"][c], dtype=float)
        sla = float((hol <= budget)[active].mean()) if active.any() else 1.0
        has = active & np.isfinite(budget) & (budget > 0)
        excess = float(np.mean(np.clip(hol[has] / budget[has] - 1.0, 0.0, 10.0))) if has.any() else 0.0
        thp = float(np.nansum(m["thp_bps"][c]))
        backlog = np.asarray(m["buffer_bits"][c], dtype=float)
        if np.all(np.isfinite(backlog)):
            bits = thp * report.period_slots * info.slot_duration_s
            tot = bits + float(np.nansum(backlog))
            served = bits / tot if tot > 0 else 1.0
        else:  # full-buffer queues: no finite demand / PT: filas de buffer cheio: sem demanda finita
            served = min(thp / (info.n_rb * 12 * 14 * 6.0 / info.slot_duration_s), 1.0)
        return sla - self.delay_weight * excess + self.thp_weight * served

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:  # a new base seed / PT: uma nova semente base
            self._seed, self._episode = int(seed), 0
        self.sim.reset(self.episode_seed(self._seed, self._episode))
        self._episode += 1
        self._k = 0
        rep = self._next_report()
        for _ in range(self.warmup_reports):
            rep = self._next_report()
        self.report = rep
        return self.observation(rep), {"slot": rep.slot_end, "seed": int(self.sim.seed)}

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
