"""Tests of the example plugin. Run after `pip install` of the package: pytest tests/

PT-BR: Testes do plugin de exemplo. Execute após o `pip install` do pacote: pytest tests/
"""

import numpy as np

from vektorran import Simulator, catalog
from vektorran.testing import assert_contracts


def test_components_are_discovered_through_entry_points():
    names = {(c.kind, c.name) for c in catalog()}
    assert ("scheduler", "pf_min_rate") in names
    assert ("pathloss", "close_in") in names


def test_contracts():
    assert_contracts("scheduler", "pf_min_rate")
    assert_contracts("pathloss", "close_in")


def test_k_zero_is_proportional_fair():
    a = Simulator("minimal", seed=2, overrides={"mac.scheduler": {"name": "pf_min_rate", "params": {"k": 0}}})
    b = Simulator("minimal", seed=2, overrides={"mac.scheduler": "proportional_fair"})
    ra, rb = a.run(30), b.run(30)
    assert ra.summary["sum_tput_mbps"] == rb.summary["sum_tput_mbps"]


def test_close_in_equals_free_space_for_n2():
    sim = Simulator("minimal", seed=1, overrides={"channel.pathloss": {"name": "close_in", "params": {"n_los": 2.0}}})
    ref = Simulator("minimal", seed=1)
    assert np.allclose(sim.links.pathloss_db, ref.links.pathloss_db, atol=1e-9)
