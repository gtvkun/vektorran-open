import math

import numpy as np
import pytest

from vektorran.studies import (
    StudyError,
    Variant,
    compare,
    mean_ci,
    parse_grid,
    prepare_config,
    resolve_component,
    run_many,
    sweep,
    variants_from_grid,
)


def test_mean_ci():
    d = mean_ci([1.0, 2.0, 3.0])
    assert d["mean"] == 2.0 and d["n"] == 3
    assert math.isclose(d["ci"], 4.302652729911275 * 1.0 / math.sqrt(3), rel_tol=1e-9)  # t_{0.975,2}
    assert math.isnan(mean_ci([1.0])["ci"]) and mean_ci([])["n"] == 0
    assert mean_ci([1.0, float("nan"), 3.0])["n"] == 2


def test_names_and_aliases():
    assert resolve_component("scheduler", "pf") == "proportional_fair"
    assert resolve_component("scheduler", "RR") == "round_robin"
    with pytest.raises(StudyError, match="Did you mean: proportional_fair"):
        resolve_component("scheduler", "proportional_fare")
    with pytest.raises(StudyError, match="Did you mean: scheduler"):
        resolve_component("sheduler", "pf")
    cfg = prepare_config("minimal", {"mac.scheduler": "rr", "mac.scheduler.params": {}})
    assert cfg.mac.scheduler.name == "round_robin"
    with pytest.raises(StudyError, match="ue_per_cell"):
        prepare_config("minimal", {"deployment.params.n_ue_per_sector": 5})
    with pytest.raises(StudyError, match="Did you mean: tc_slots"):
        prepare_config("minimal", {"mac.tc_slot": 5})
    with pytest.raises(StudyError) as ei:
        prepare_config("minimall")
    assert ei.value.code == "not_found" and "minimal" in str(ei.value)


def test_grid_parsing():
    g = parse_grid(["mac.scheduler=pf,rr", "deployment.params.ue_per_cell=5,10"])
    assert g == {"mac.scheduler": ["pf", "rr"], "deployment.params.ue_per_cell": [5, 10]}
    vs = variants_from_grid(g)
    assert len(vs) == 4 and vs[0].label == "scheduler=pf,ue_per_cell=5"
    assert vs[3].coords == {"mac.scheduler": "rr", "deployment.params.ue_per_cell": 10}


def test_crn_same_seed_same_channel_for_both_schedulers():
    """Common random numbers: for one seed, PF and RR see the identical deployment and channel
    (block fading) — only the allocations differ."""
    res = compare("minimal", ["pf", "rr"], seeds=[7], slots=6, overrides={"channel.fading": "block"}, record=True)
    a, b = (r["dataset"] for r in res.runs)
    assert np.array_equal(a["ue_x_m"].values, b["ue_x_m"].values)
    assert np.array_equal(a["ue_wideband_sinr_db"].values, b["ue_wideband_sinr_db"].values, equal_nan=True)
    assert not np.array_equal(a["ue_n_rb"].values, b["ue_n_rb"].values)  # the schedulers do differ
    st = res.stats(["mean_wideband_sinr_db"])
    assert st["rr"]["mean_wideband_sinr_db"]["diff"] == 0.0  # paired difference of a channel metric


def test_compare_dataset_and_tables(tmp_path):
    res = compare("minimal", {"pf": {"mac.scheduler": "pf"}, "rr": {"mac.scheduler": "rr"}}, seeds=3, slots=4)
    ds = res.dataset()
    assert ds["mean_ue_tput_mbps"].dims == ("variant", "seed") and list(ds.seed.values) == [1, 2, 3]
    st = res.stats()
    assert st["pf"]["mean_ue_tput_mbps"]["n"] == 3 and "diff" in st["rr"]["jain_index"]
    assert not res.warnings()
    md = res.to_markdown(["mean_ue_tput_mbps"])
    assert md.startswith("| variant | mean_ue_tput_mbps |") and "±" in md
    p = res.to_csv(tmp_path / "x.csv", ["jain_index"])
    assert p.read_text(encoding="utf-8").splitlines()[0] == (
        "variant,n_seeds,jain_index_mean,jain_index_ci95,jain_index_diff,jain_index_diff_ci95"
    )
    assert res.to_dict()["stats"]["rr"]["jain_index"]["n"] == 3


def test_run_many_parallel_matches_inline(tmp_path):
    inline = run_many("minimal", seeds=2, slots=4)
    par = run_many("minimal", seeds=2, slots=4, workers=2, out_dir=tmp_path)
    for m in ("mean_ue_tput_mbps", "jain_index"):
        assert np.array_equal(inline.values(m), par.values(m))
    assert (tmp_path / "seed_1" / "results.nc").exists() and (tmp_path / "seed_2" / "summary.json").exists()


def test_sweep_and_guard():
    res = sweep("minimal", {"deployment.params.ue_per_cell": [1, 2]}, slots=3)
    ds = res.dataset()
    assert list(ds["deployment.params.ue_per_cell"].values) == [1, 2]
    assert [r["n_ues"] for r in res.runs] == [21, 42]
    with pytest.raises(StudyError) as ei:
        sweep("minimal", ["mac.scheduler=pf,rr"], seeds=3, max_runs=5)
    assert ei.value.code == "budget_exceeded"


def test_invalid_values_rejected_before_running():
    res = run_many("minimal", seeds=1, slots=2, overrides={"simulation.n_slots": 1})
    assert not res.errors and Variant("x", {}).coords == {}
    with pytest.raises(StudyError):
        run_many("minimal", slots=2, overrides={"simulation.n_slots": 0})
