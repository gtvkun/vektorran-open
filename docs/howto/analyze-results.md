# How-to: analyse results with xarray

**Script:** `examples/analyze_results.py`

## What a run produces

`Simulator.run(n)` returns a `Results` object:

| attribute | type | content |
|---|---|---|
| `summary` | `dict[str, float]` | metrics of the configured `metrics:` observers (`mean_ue_tput_mbps`, `p5_ue_tput_mbps`, `jain_index`, `bler`, HO statistics, ...) |
| `dataset` | `xarray.Dataset` or `None` | per-slot arrays, when `results.record: true` |
| `provenance` | `dict` | config, lineage, components, seeds, versions, git (see [reproducibility](reproducibility.md)) |

`results.save(dir, formats=("netcdf", "parquet"))` writes `summary.json`,
`provenance.json`, `results.nc` and, with `parquet`, `ue.parquet` / `cell.parquet` (this
needs the `io` extra). The CLI does the same with `vektor run ... --out dir --format netcdf,parquet`.

## The dataset

```text
Dimensions:  (slot: 500, ue: 210, cell: 21)
Coordinates:
  * slot     (slot) int64      0 1 2 ...
    t_s      (slot) float64    0.0 0.001 ...
  * ue       (ue) int64        0 1 2 ...
    ue_x_m, ue_y_m   (ue)      initial UE positions
  * cell     (cell) int64      0 1 2 ...
    cell_x_m, cell_y_m (cell)  cell positions
Data variables:
    ue_served_bits       (slot, ue)    payload bits ACKed in the slot
    ue_n_rb              (slot, ue)    RBs allocated
    ue_sinr_eff_db       (slot, ue)    effective SINR of the transmission (nan if not scheduled)
    ue_wideband_sinr_db  (slot, ue)
    ue_serving_cell      (slot, ue)
    cell_rb_used         (slot, cell)
    cell_served_bits     (slot, cell)
Attributes:  provenance, summary   (JSON strings)
```

You choose which fields are recorded, and how often:

```yaml
results:
  record: true
  every: 10                      # one slot out of 10 (long runs)
  ue_fields: [served_bits, n_rb, sinr_eff_db, wideband_sinr_db, serving_cell, buffer_bits, mcs]
  cell_fields: [rb_used, served_bits]
```

Any `[U]` / `[C]` array of the `SlotReport` (`report.ue[...]`, `report.cell[...]`) can be
recorded. See [Interfaces](../INTERFACES.md).

## Typical analyses

```python
import xarray as xr

ds = xr.load_dataset("results/run1/results.nc")
slot_s = float(ds.t_s[1] - ds.t_s[0])
duration_s = ds.sizes["slot"] * slot_s

# per-UE throughput [Mbit/s] and its percentiles
ue_tput = ds.ue_served_bits.sum("slot") / duration_s / 1e6
ue_tput.quantile([0.05, 0.5, 0.95])

# discard a warm-up period (e.g. the first 200 slots)
steady = ds.isel(slot=slice(200, None))

# RB utilisation per cell
util = (ds.cell_rb_used / ds.cell_rb_used.max()).mean("slot")

# system throughput time series in 10-slot windows
ts = ds.cell_served_bits.sum("cell").coarsen(slot=10, boundary="trim").sum() / (10 * slot_s) / 1e6

# group-by serving cell
serving = ds.ue_serving_cell.isel(slot=-1).rename("serving")
ds.ue_wideband_sinr_db.mean("slot").groupby(serving).mean()

# spectral efficiency per cell [bit/s/Hz] (bandwidth from the provenance)
import json
prov = json.loads(ds.attrs["provenance"])
bw_hz = prov["config"]["carrier"]["bandwidth_mhz"] * 1e6
se = ds.cell_served_bits.sum("slot") / duration_s / bw_hz

# pandas
df = ds[["ue_served_bits", "ue_n_rb"]].to_dataframe()
```

## Several runs together

Give each run its own coordinate and concatenate the runs. This is what you do when you
compare schedulers by hand:

```python
runs = {}
for s in ["round_robin", "proportional_fair"]:
    res = Simulator("minimal_dense", seed=1, overrides={"mac.scheduler": s, "results.record": True}).run(500)
    runs[s] = res.dataset
all_ds = xr.concat(list(runs.values()), dim="scheduler").assign_coords(scheduler=list(runs))
(all_ds.ue_served_bits.sum("slot") / 0.5 / 1e6).quantile(0.05, dim="ue")   # 5 % UE tput per scheduler
```

`vektor compare --out table.nc` and `vektor sweep --out table.nc` write the summary tables of
multi-seed studies as NetCDF (or `.csv`, `.md`, `.json`), with one entry per variant and
seed.

## Live analysis during a run

For quantities that the dataset does not hold (per-packet delays, HARQ events, handover
events), use an **observer**: a callable `f(report)`, or an object with `on_slot(report)` and
optionally `on_reset(sim)`. Read the components after the run, for example
`sim.traffic.stats()` or `sim.traffic.summary_by_group()`. See
[Tutorial 4](../tutorials/04-qos-study.md) and [Tutorial 5](../tutorials/05-mimo.md).

```python
served_per_slot = []
sim.add_observer(lambda rep: served_per_slot.append(rep.cell["served_bits"].sum()))
```
