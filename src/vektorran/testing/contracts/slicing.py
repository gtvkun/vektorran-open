"""Contracts of the kind ``slice_allocator`` (``docs/specs/slicing.md`` §4).

PT-BR: Contratos do kind ``slice_allocator`` (``docs/specs/slicing.md`` §4).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.testing.contracts.base import ContractEnv, contract


def _state(env: ContractEnv, seed: int, slot: int = 0) -> Any:
    """A random but reproducible :class:`~vektorran.slicing.model.SliceState` (3 slices).

    PT-BR: Um :class:`~vektorran.slicing.model.SliceState` aleatório mas reproduzível (3 fatias).
    """
    from vektorran.slicing.model import SliceState, SliceTable

    table = SliceTable.from_configs(
        [
            {"name": "embb", "min_ratio": 0.2, "thpt_per_ue_bps": 2e6},
            {"name": "urllc", "type": "URLLC", "min_ratio": 0.3, "dedicated_ratio": 0.1, "max_delay_ms": 5.0},
            {"name": "mmtc", "type": "mMTC", "max_ratio": 0.5, "share": 0.2},
        ]
    )
    rng = np.random.default_rng(seed)
    info = env.info
    shape = (info.n_cells, table.n)
    n_ues = rng.integers(0, 5, shape)
    n_act = np.minimum(n_ues, rng.integers(0, 5, shape))
    demand = np.where(n_act > 0, rng.uniform(1e3, 1e6, shape), 0.0)
    demand[0, 0] = np.inf if n_act[0, 0] > 0 else 0.0
    return SliceState(
        slot=slot,
        n_rb=info.n_rb,
        slot_duration_s=info.slot_duration_s,
        table=table,
        n_ues=n_ues,
        n_active=n_act,
        demand_bits=demand,
        bits_per_prb=np.where(n_act > 0, rng.uniform(50, 800, shape), 0.0),
        hol_max_s=np.where(n_act > 0, rng.uniform(0, 0.01, shape), 0.0),
        share_ewma=rng.uniform(0, 0.5, shape),
        served_ewma_bps=rng.uniform(0, 1e7, shape),
    )


@contract("slice_allocator")
def slice_budget_valid(env: ContractEnv) -> None:
    """Integer budgets [C,S] with 0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb and Σ quota ≤ n_rb per cell, inside the
    RRM-policy bounds: cap ≤ floor(max_ratio·n_rb), dedicated ≥ floor(dedicated_ratio·n_rb) and, for active
    slices, quota ≥ min(floor(min_ratio·n_rb), demand in PRBs).

    PT-BR: Orçamentos inteiros [C,S] com 0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb e Σ quota ≤ n_rb por célula, dentro dos
    limites da política de RRM: cap ≤ floor(max_ratio·n_rb), dedicated ≥ floor(dedicated_ratio·n_rb) e, para fatias
    ativas, quota ≥ min(floor(min_ratio·n_rb), demanda em PRBs).
    """
    from vektorran.slicing.model import ratio_prbs

    a = env.make()
    for k in range(4):
        st = _state(env, seed=k, slot=k)
        b = a.budgets(k, st, env.rng(k))
        b.check(st.n_rb, (st.n_cells, st.n_slices))
        t = st.table
        mx = np.maximum(ratio_prbs(t.max_ratio, st.n_rb), ratio_prbs(t.min_ratio, st.n_rb))
        assert np.all(b.cap <= mx[None, :]), f"cap {b.cap.tolist()} above floor(max_ratio·n_rb) {mx.tolist()}"
        dd = ratio_prbs(t.dedicated_ratio, st.n_rb)
        assert np.all(b.dedicated >= dd[None, :]), f"dedicated {b.dedicated.tolist()} below {dd.tolist()}"
        lo = np.minimum(ratio_prbs(t.min_ratio, st.n_rb)[None, :], st.demand_prbs())
        act = st.n_active > 0
        assert np.all(b.quota[act] >= lo[act]), "an active slice got less than min(min_ratio PRBs, demand)"


@contract("slice_allocator")
def slice_budget_deterministic(env: ContractEnv) -> None:
    """Same state sequence and stream → same budgets.

    PT-BR: Mesma sequência de estados e mesmo stream → mesmos orçamentos.
    """
    runs = []
    for _ in range(2):
        a, rng = env.make(), env.rng(5)
        runs.append([a.budgets(k, _state(env, seed=10 + k, slot=k), rng) for k in range(3)])
    for x, y in zip(*runs, strict=True):
        for f in ("quota", "cap", "dedicated"):
            assert np.array_equal(getattr(x, f), getattr(y, f)), f"non-deterministic {f}"
