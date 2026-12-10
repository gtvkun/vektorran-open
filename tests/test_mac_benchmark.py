"""ms/slot of every scheduler on C=21 cells, U=210 UEs, B=50 RBs (reported, never fails CI:
``schedulers.md`` §3.3 item 9). Run ``pytest tests/test_mac_benchmark.py -s`` to see the table;
set ``VEKTOR_BENCH_OPTIM=1`` to include the (slow) per-slot MILP."""

import os
import time

import numpy as np
import pytest

from vektorran.mac.optim import has_cvxpy
from vektorran.mac.proportional_fair import ProportionalFair
from vektorran.mac.round_robin import RoundRobin
from vektorran.mac.rules.channel import AlphaFair, BlindEqualThroughput, GeneralizedPF, MaxCI
from vektorran.mac.rules.external import ScoreScheduler, WeightedRuleScheduler
from vektorran.mac.rules.fls import FLS
from vektorran.mac.rules.qos import MLWDF, ExpPF, ExpRule, LogRule
from vektorran.testing.fixtures import make_context, make_info

SCHEDULERS = {
    "round_robin": RoundRobin,
    "proportional_fair": ProportionalFair,
    "max_ci": MaxCI,
    "gpf": GeneralizedPF,
    "alpha_fair": AlphaFair,
    "bet": BlindEqualThroughput,
    "mlwdf": MLWDF,
    "exp_pf": ExpPF,
    "exp_rule": ExpRule,
    "log_rule": LogRule,
    "fls": FLS,
    "score": ScoreScheduler,
    "weighted": WeightedRuleScheduler,
}
if has_cvxpy() and os.environ.get("VEKTOR_BENCH_OPTIM"):  # ~40 s/slot: opt-in
    from vektorran.mac.optim.milp import MilpSlotScheduler

    SCHEDULERS["optim_milp_slot"] = MilpSlotScheduler

INFO = make_info(n_cells=21, n_ues=210, n_rb=50)


@pytest.fixture(scope="module")
def contexts():
    out = []
    for s in range(10):
        ctx = make_context(INFO, seed=s, slot=s, p_empty=0.2)
        rt = np.random.default_rng(s).random(INFO.n_ues) < 0.3
        ctx.qos.is_rt[:] = rt
        ctx.qos.pdb_s[rt] = 0.05
        ctx.extra["scores"] = np.random.default_rng(s).uniform(-1, 1, INFO.n_ues)
        out.append(ctx)
    return out


@pytest.mark.parametrize("name", list(SCHEDULERS))
def test_ms_per_slot(name, contexts, record_property):
    sched = SCHEDULERS[name]()
    sched.reset(INFO)
    n = 2 if name.startswith("optim") else len(contexts)
    sched.allocate(contexts[0])  # warm-up
    t0 = time.perf_counter()
    for ctx in contexts[:n]:
        a = sched.allocate(ctx)
    ms = (time.perf_counter() - t0) * 1e3 / n
    record_property("ms_per_slot", ms)
    print(f"\n[bench] {name:18s} {ms:9.2f} ms/slot  (C=21, U=210, B=50)")
    assert (a.rb_owner >= 0).any()
