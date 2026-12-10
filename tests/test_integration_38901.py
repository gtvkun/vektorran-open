"""End-to-end smoke test: the TR 38.901 deployment/LOS/pathloss/antenna/mobility components in
the engine (modules imported explicitly, independent of BUILTIN_MODULES)."""

import numpy as np

import vektorran.antenna.tr38901
import vektorran.channel.los.tr38901
import vektorran.channel.pathloss.tr38901
import vektorran.deployment.tr38901
import vektorran.mobility.models  # noqa: F401
from vektorran import Simulator


def test_uma_scenario_runs():
    ov = {
        "simulation.n_slots": 10,
        "deployment": {"name": "uma", "params": {"n_rings": 1, "ue_per_cell": 3}},
        "channel.los": "uma",
        "channel.pathloss": "uma",
        "antenna": {"name": "tr38901_panel", "params": {"m": 10, "n": 1, "p": 1}},
        "mobility": {"name": "random_walk", "params": {"speed_kmh": 30}},
    }
    sim = Simulator("minimal", overrides=ov)
    s = sim.run(10).summary
    assert sim.info.n_cells == 21 and sim.info.n_ues == 63
    assert np.isfinite(s["mean_ue_tput_mbps"]) and s["mean_ue_tput_mbps"] > 0
    L = sim.links
    assert np.all(L.pathloss_db > 0) and L.antenna_gain_db.max() <= 18.0
    # co-sited sectors share the LOS state
    assert np.array_equal(L.los[0], L.los[1]) and np.array_equal(L.los[0], L.los[2])
