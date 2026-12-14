"""Contract checks for your own RL observation, reward and action (and the whole environment).

Use them in the tests of a DRL-scheduler project (``vektor new drl-scheduler`` generates such
tests)::

    from vektorran.testing.rl import assert_rl_contracts, check_env_neutral_is_pf

    def test_my_action():
        assert_rl_contracts("action", MyAction)

    def test_env_neutral_is_pf():
        check_env_neutral_is_pf("env.yaml")

:func:`assert_rl_contracts` runs the generic contracts of :mod:`vektorran.testing` for the kind
(registration card, observation inside its space, action materializes, finite reward) and the
extra checks below:

* observation: finite, inside [0, 1] when the space says so, zero rows for padding UE slots;
* reward: finite under random allocations, magnitude of order 1 (``|r| ≤ max_abs``);
* action: the neutral action gives the proportional-fair allocation (for actions declaring
  ``neutral_is_pf``), and random actions change the allocation at least sometimes (otherwise
  the agent cannot influence anything).

PT-BR: Verificações de contrato para a sua própria observação, recompensa e ação (e para o
ambiente inteiro). Use-as nos testes de um projeto de escalonador DRL (``vektor new
drl-scheduler`` gera esses testes). :func:`assert_rl_contracts` roda os contratos genéricos de
:mod:`vektorran.testing` para o kind e as verificações extras: observação finita, dentro de
[0, 1] e com linhas zeradas para posições de preenchimento; recompensa finita e da ordem de 1;
ação neutra igual ao PF (para ações que declaram ``neutral_is_pf``) e ações aleatórias que mudam
a alocação ao menos às vezes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core import registry
from vektorran.core.component import Component
from vektorran.testing.contracts import ContractEnv, assert_contracts
from vektorran.testing.fixtures import fake_report, make_context

__all__ = [
    "assert_rl_contracts",
    "check_action_changes_allocation",
    "check_env_neutral_is_pf",
    "check_neutral_is_pf",
    "check_observation",
    "check_reward",
]


def _env(cls: type[Component], params: dict[str, Any] | None) -> ContractEnv:
    return ContractEnv(cls, params)


def _cls(kind: str, component: str | type[Component]) -> type[Component]:
    return registry.get(kind, component) if isinstance(component, str) else component


def check_observation(obs: str | type[Component], params: dict[str, Any] | None = None, n: int = 5) -> None:
    """Observation is finite, inside its space and zero on padding UE slots.

    PT-BR: A observação é finita, está dentro do seu espaço e é zero nas posições de preenchimento.
    """
    env = _env(_cls("observation", obs), params)
    o = env.make()
    space = o.space(env.info)
    for s in range(n):
        ctx = make_context(env.info, seed=s, slot=s)
        x = np.asarray(o.observe(ctx, None))
        assert np.all(np.isfinite(x)), "observation has NaN/inf"
        assert space.contains(x.astype(space.dtype)), "observation outside its space"
        u_max = getattr(o, "u_max", None)
        if u_max and x.size % u_max == 0:
            rows = x.reshape(u_max, -1)
            view = o.view_of(ctx, None)
            assert np.all(rows[~view.valid] == 0), "padding UE slots must be all-zero"


def check_reward(
    reward: str | type[Component], params: dict[str, Any] | None = None, n: int = 10, max_abs: float = 100.0
) -> None:
    """Reward is a finite float of moderate magnitude under random allocations.

    PT-BR: A recompensa é um float finito de magnitude moderada sob alocações aleatórias.
    """
    env = _env(_cls("reward", reward), params)
    r = env.make()
    rng = np.random.default_rng(0)
    for name in ("proportional_fair", "round_robin", "max_ci"):
        sched = registry.create("scheduler", name)
        sched.reset(env.info)
        prev = None
        for slot in range(n):
            ctx = make_context(env.info, seed=int(rng.integers(1 << 30)), slot=slot)
            rep = fake_report(ctx, sched.allocate(ctx), success=bool(rng.random() < 0.9))
            v = r.reward(rep, prev, ctx)
            assert isinstance(v, float) and np.isfinite(v), f"reward {v!r} is not a finite float"
            assert abs(v) <= max_abs, f"|reward| = {abs(v):.3g} > {max_abs}: normalize the term to order 1 per slot"
            prev = rep


def _materialize(action: Any, act: Any, ctx: Any) -> Any:
    from vektorran.rl.materialize import Materializer

    mat = Materializer()
    mat.reset(ctx.info)
    return mat.allocate_decisions(ctx, [action.to_scheduler(act, ctx)])


def check_neutral_is_pf(action: str | type[Component], params: dict[str, Any] | None = None, n: int = 5) -> None:
    """The neutral action allocates the agent cell exactly like ``proportional_fair``.

    PT-BR: A ação neutra aloca a célula agente exatamente como o ``proportional_fair``.
    """
    env = _env(_cls("action", action), params)
    a = env.make()
    pf = registry.create("scheduler", "proportional_fair")
    pf.reset(env.info)
    cell = int(getattr(a.params, "cell", 0))
    for s in range(n):
        ctx = make_context(env.info, seed=s, slot=s)
        got = _materialize(a, a.neutral(), ctx).rb_owner[cell]
        ref = pf.allocate(ctx).rb_owner[cell]
        assert np.array_equal(got, ref), f"neutral action differs from PF in cell {cell} (seed {s})"


def check_action_changes_allocation(
    action: str | type[Component], params: dict[str, Any] | None = None, n: int = 20
) -> float:
    """Fraction of random actions whose allocation differs from the neutral one (must be > 0).

    PT-BR: Fração de ações aleatórias cuja alocação difere da neutra (deve ser > 0).
    """
    env = _env(_cls("action", action), params)
    a = env.make()
    space = a.space(env.info)
    space.seed(0)
    cell = int(getattr(a.params, "cell", 0))
    changed = 0
    for s in range(n):
        ctx = make_context(env.info, seed=s, slot=s)
        base = _materialize(a, a.neutral(), ctx).rb_owner[cell]
        other = _materialize(a, space.sample(), ctx).rb_owner[cell]
        changed += int(not np.array_equal(base, other))
    frac = changed / n
    assert frac > 0, "no random action changed the allocation: the agent cannot influence the scheduler"
    return frac


def assert_rl_contracts(kind: str, component: str | type[Component], params: dict[str, Any] | None = None) -> list[Any]:
    """Generic contracts of ``kind`` + the RL checks of this module (raises on failure).

    PT-BR: Contratos genéricos de ``kind`` + as verificações de RL deste módulo (levanta erro se falhar).
    """
    if kind not in ("observation", "reward", "action"):
        raise ValueError(f"kind must be observation, reward or action, got {kind!r}")
    res = assert_contracts(kind, component, params)
    if kind == "observation":
        check_observation(component, params)
    elif kind == "reward":
        check_reward(component, params)
    else:
        cls = _cls("action", component)
        if getattr(cls, "neutral_is_pf", False) or getattr(cls, "name", "") == "scores":
            check_neutral_is_pf(cls, params)
        check_action_changes_allocation(cls, params)
    return res


def check_env_neutral_is_pf(scenario: Any, slots: int = 16, seed: int = 3, **env_kwargs: Any) -> None:
    """In the full environment, the neutral action reproduces a plain PF simulation slot by slot.

    ``scenario`` is a scenario name or YAML path with an ``rl:`` section whose action has a PF
    neutral action. The other cells use PF in both runs.

    PT-BR: No ambiente completo, a ação neutra reproduz uma simulação PF pura, slot a slot.
    ``scenario`` é um nome de cenário ou caminho YAML com seção ``rl:`` cuja ação tem neutra = PF.
    """
    from vektorran.core.engine import Simulator
    from vektorran.rl.env import VektorRanEnv

    kw = {"episode_slots": slots, "warmup_slots": 0, "default_scheduler": "proportional_fair", **env_kwargs}
    env = VektorRanEnv(str(scenario), **kw)
    got: list[np.ndarray] = []
    env.core.sim.add_observer(lambda r: got.append(np.asarray(r.allocation.rb_owner).copy()))
    env.reset(seed=seed)
    neutral = env.core.action.neutral()
    act = neutral if env.core.n_agents == 1 else np.stack([neutral] * env.core.n_agents)
    while not env.step(act)[3]:
        pass
    sim = Simulator(str(scenario), seed=seed, overrides={"mac.scheduler": "proportional_fair", "results.record": False})
    ref: list[np.ndarray] = []
    sim.add_observer(lambda r: ref.append(np.asarray(r.allocation.rb_owner).copy()))
    sim.run(slots)
    assert len(got) == len(ref) == slots
    for t, (a, b) in enumerate(zip(got, ref, strict=True)):
        assert np.array_equal(a, b), f"slot {t}: the neutral action does not reproduce PF"
