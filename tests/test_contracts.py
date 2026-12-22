import numpy as np
import pytest

from vektorran.core import registry
from vektorran.mac.base import MetricScheduler, per_cell_argmax
from vektorran.mac.round_robin import RoundRobin
from vektorran.testing import assert_contracts, run_contracts


def test_every_registered_component_passes_its_contracts(vektor_component):
    kind, name = vektor_component
    res = assert_contracts(kind, name)
    assert res, "no contracts ran"
    warnings = [r for r in res if not r.passed]
    assert not warnings, "\n".join(map(str, warnings))


def test_broken_scheduler_is_caught():
    class Greedy(RoundRobin):
        """Ignores eligibility: gives RBs to UEs without data."""

        def eligible(self, ctx):
            return np.ones(ctx.n_ues, dtype=bool)

    registry.register("scheduler", "test_greedy_broken", summary="broken")(Greedy)
    try:
        res = run_contracts("scheduler", "test_greedy_broken")
        failed = {r.check for r in res if not r.passed}
        assert "scheduler_only_eligible_ues" in failed
        with pytest.raises(AssertionError):
            assert_contracts("scheduler", "test_greedy_broken")
    finally:
        registry.unregister("scheduler", "test_greedy_broken")


def test_broken_pathloss_is_caught():
    from vektorran.channel.pathloss.free_space import FreeSpace

    class Decreasing(FreeSpace):
        def compute(self, d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los):
            return 200.0 - super().compute(d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los)

    registry.register("pathloss", "test_decreasing", summary="broken")(Decreasing)
    try:
        failed = {r.check for r in run_contracts("pathloss", "test_decreasing") if not r.passed}
        assert "pathloss_monotonic_in_distance" in failed
    finally:
        registry.unregister("pathloss", "test_decreasing")


def test_per_cell_argmax_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n_c, n_u, n_b = rng.integers(1, 6), rng.integers(0, 30), rng.integers(1, 9)
        serving = rng.integers(0, n_c, n_u)
        m = rng.integers(0, 4, (n_u, n_b)).astype(float)  # many ties
        m[rng.random((n_u, n_b)) < 0.2] = -np.inf
        got = per_cell_argmax(m, serving, n_c)
        for c in range(n_c):
            for b in range(n_b):
                best, bu = -np.inf, -1
                for u in range(n_u):
                    if serving[u] == c and np.isfinite(m[u, b]) and m[u, b] > best:
                        best, bu = m[u, b], u
                assert got[c, b] == bu


def test_metric_scheduler_requires_metric():
    with pytest.raises(NotImplementedError):
        MetricScheduler().metric(None)
