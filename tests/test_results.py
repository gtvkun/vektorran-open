import importlib.util
import json

import numpy as np

from vektorran import Simulator


def test_dataset_and_provenance(tmp_path):
    sim = Simulator("minimal_dense", overrides={"results.every": 2})
    res = sim.run(10)
    ds = res.dataset
    assert ds is not None
    assert ds.sizes["slot"] == 5 and ds.sizes["ue"] == 210 and ds.sizes["cell"] == 21
    assert list(ds["slot"].values) == [0, 2, 4, 6, 8]
    assert ds["ue_served_bits"].dims == ("slot", "ue")
    assert ds["cell_rb_used"].dims == ("slot", "cell")
    prov = res.provenance
    assert prov["lineage"] == ["catalog:minimal", "catalog:minimal_dense"]
    assert prov["rng"]["master_seed"] == 1
    assert prov["components"]["mac.scheduler"]["ref"] == "scheduler/proportional_fair"
    assert prov["components"]["mac.scheduler"]["version"] == "0.1.0"
    assert prov["config"]["carrier"]["n_rb"] == 50
    assert "commit" in prov["git"]
    assert prov["system"]["n_ues"] == 210

    # Parquet needs the optional [io] extra (pyarrow); skip that format without it.
    # PT: Parquet exige a extra opcional [io] (pyarrow); sem ela, esse formato é pulado.
    has_parquet = importlib.util.find_spec("pyarrow") is not None
    formats = ("netcdf", "parquet") if has_parquet else ("netcdf",)
    written = res.save(tmp_path, formats=formats)
    assert (tmp_path / "summary.json").exists() and (tmp_path / "results.nc").exists()
    p = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert p["scenario"] == "minimal_dense"
    import xarray as xr

    back = xr.open_dataset(written["netcdf"])
    try:
        assert np.allclose(back["ue_served_bits"].values, ds["ue_served_bits"].values)
        assert json.loads(back.attrs["provenance"])["scenario"] == "minimal_dense"
    finally:
        back.close()
    if has_parquet:
        assert "parquet_ue" in written


def test_recording_disabled():
    sim = Simulator("minimal", overrides={"results.record": False})
    res = sim.run(3)
    assert res.dataset is None and res.summary["n_slots"] == 3.0


def test_summary_metrics():
    s = Simulator("minimal").run(50).summary
    for k in ("mean_ue_tput_mbps", "p5_ue_tput_mbps", "jain_index", "mean_wideband_sinr_db"):
        assert k in s
    assert 0 < s["jain_index"] <= 1
    assert s["mean_ue_tput_mbps"] > 0
