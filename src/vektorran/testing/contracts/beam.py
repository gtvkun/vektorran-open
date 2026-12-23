"""Contracts of the kind ``beam_scheduler`` (``docs/specs/beam_management.md`` §6).

PT-BR: Contratos do kind ``beam_scheduler`` (``docs/specs/beam_management.md`` §6).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.testing.contracts.base import ContractEnv, contract


def _view(env: ContractEnv, n_rf: int = 1, seed: int = 7, slot: int = 0, idle: bool = False) -> Any:
    from vektorran.beam.scheduler import synthetic_view

    v = synthetic_view(n_cells=env.info.n_cells, n_ues=env.info.n_ues, n_beams=8, n_rf=n_rf, seed=seed, slot=slot)
    if idle:
        v.demand = np.zeros(v.n_ues, dtype=bool)
        v.retx = np.zeros(v.n_ues, dtype=bool)
        v.buffer_bits = np.zeros(v.n_ues)
    return v


def _check(out: Any, view: Any) -> np.ndarray:
    a = np.asarray(out)
    assert a.shape == (view.n_cells, view.n_rf), (
        f"select() must return [C,K] = {(view.n_cells, view.n_rf)}, got {a.shape}"
    )
    assert np.issubdtype(a.dtype, np.integer), "beam indices must be integers"
    assert np.all((a >= -1) & (a < view.n_beams)), "beam indices outside [-1, n_beams)"
    for c in range(view.n_cells):
        b = a[c][a[c] >= 0]
        assert np.unique(b).size == b.size, f"cell {c} points the same beam twice"
    return a


@contract("beam_scheduler")
def beam_scheduler_shapes(env: ContractEnv) -> None:
    """``[C,K]`` integer beams in ``[-1, NB)``, distinct within a cell, for 1 and 2 RF chains.

    PT-BR: Feixes inteiros ``[C,K]`` em ``[-1, NB)``, distintos dentro de uma célula, para 1 e 2 cadeias de RF.
    """
    for k in (1, 2):
        c = env.make()
        for slot in range(4):
            view = _view(env, n_rf=k, slot=slot, seed=slot)
            _check(c.select(slot, view, env.rng(slot)), view)


@contract("beam_scheduler")
def beam_scheduler_deterministic(env: ContractEnv) -> None:
    """Same view sequence and same stream → same beams.

    PT-BR: Mesma sequência de visões e mesmo stream → mesmos feixes.
    """
    runs = []
    for _ in range(2):
        c, rng = env.make(), env.rng(3)
        runs.append([np.asarray(c.select(s, _view(env, slot=s, seed=s), rng)).copy() for s in range(5)])
    for a, b in zip(*runs, strict=True):
        assert np.array_equal(a, b), "non-deterministic beam selection"


@contract("beam_scheduler")
def beam_scheduler_serves_demand(env: ContractEnv) -> None:
    """A cell with demand points at least one beam that has demand; a beam with demand is never skipped in favour
    of an idle one.

    PT-BR: Uma célula com demanda aponta pelo menos um feixe que tem demanda; um feixe com demanda nunca é preterido
    por um ocioso.
    """
    c = env.make()
    view = _view(env)
    a = _check(c.select(0, view, env.rng(0)), view)
    has = view.beam_weight(np.ones(view.n_ues)) > 0
    for cell in range(view.n_cells):
        if has[cell].any():
            assert np.any(a[cell] >= 0), f"cell {cell} has demand but points no beam"
            on = a[cell][a[cell] >= 0]
            if has[cell].sum() >= on.size:
                assert has[cell, on].all(), f"cell {cell} points an idle beam while beams with demand wait"


@contract("beam_scheduler", severity="recommended")
def beam_scheduler_idle_without_demand(env: ContractEnv) -> None:
    """Without any demand no beam needs to be pointed (``-1`` everywhere).

    PT-BR: Sem nenhuma demanda nenhum feixe precisa ser apontado (``-1`` em toda parte).
    """
    c = env.make()
    view = _view(env, idle=True)
    a = _check(c.select(0, view, env.rng(0)), view)
    assert np.all(a == -1), "beams pointed without demand"


@contract("beam_scheduler", severity="recommended")
def beam_scheduler_no_starvation(env: ContractEnv) -> None:
    """With a static view (no retransmission) every beam with demand is pointed within ``n_beams`` slots. Skipped
    for classes that declare ``starvation_free = False`` (greedy policies such as ``max_weight``).

    PT-BR: Com uma visão estática (sem retransmissão) todo feixe com demanda é apontado em até ``n_beams`` slots.
    Ignorado para classes que declaram ``starvation_free = False`` (políticas gulosas como ``max_weight``).
    """
    if not getattr(env.cls, "starvation_free", True):
        return
    c, rng = env.make(), env.rng(0)
    view = _view(env)
    view.retx = np.zeros(view.n_ues, dtype=bool)
    has = view.beam_weight(np.ones(view.n_ues)) > 0
    seen = np.zeros_like(has)
    for s in range(view.n_beams):
        view.slot = s
        a = _check(c.select(s, view, rng), view)
        for cell in range(view.n_cells):
            on = a[cell][a[cell] >= 0]
            seen[cell, on] = True
    assert np.all(seen[has]), "some beams with demand are never pointed"
