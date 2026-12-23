# How-to: performance tips

For DRL training (block fading, `top_k_cells`, N parallel environments and their measured error) see
[Speed for DRL training](../performance.md).

VektorRAN is vectorized. A slot costs a fixed number of NumPy operations on arrays of size
about C × U, U × B, or (detailed links) × B. So most of the time is spent in a few large
array operations, and the knobs below change the size of those arrays. Measure with:

```bash
python scripts/bench.py <scenario> --slots 200 [--scheduler NAME] [--record]
python -m cProfile -o prof.out scripts/bench.py 3gpp_uma --slots 100    # then: snakeviz prof.out
```

Measured effect of the main knobs (same machine as the [benchmarks](../benchmarks.md),
slots/s, higher is better):

Measured in one process after the catalog benchmarks, while other jobs were loading the
machine, so absolute values are lower than in the [benchmarks](../benchmarks.md) table. Compare only the rows within
one block (same run, same load). Measurement noise is about ±15 %.

| scenario | variant | slots/s | vs. default |
|---|---|---|---|
| `3gpp_uma` | TDL, `top_k_cells: 1` | 27.2 | 1.8× |
| `3gpp_uma` | TDL, `top_k_cells: 3` | 25.8 | 1.7× |
| `3gpp_uma` | **TDL, `top_k_cells: 8` (default)** | 15.4 | 1 |
| `3gpp_uma` | TDL, every link detailed (`top_k_cells: null`, 57 per UE) | 4.1 | 0.27× |
| `3gpp_uma` | `channel.fading: flat` (no small-scale fading) | 24.0 | 1.6× |
| `3gpp_uma` | 100 MHz (273 PRB) | 2.7 | 0.18× |
| `3gpp_uma` | `results.record: true` (every slot) | 10.1 | 0.66× |
| `3gpp_uma_mimo` | `top_k_cells: 1` | 8.9 | 1.2× |
| `3gpp_uma_mimo` | **`top_k_cells: 3` (default)** | 7.2 | 1 |
| `3gpp_uma_mimo` | `top_k_cells: 8` | 4.8 | 0.67× |
| `3gpp_uma_mimo` | `phy.max_layers: 1` | 8.6 | 1.2× |
| `3gpp_uma_mimo` | `mac.scheduler: mu_sus` | 5.9 | 0.82× |
| `minimal_dense` | round_robin | 224 | — |
| `minimal_dense` | max_ci | 242 | — |
| `minimal_dense` | score | 230 | — |
| `minimal_dense` | fls | 198 | — |
| `minimal_dense` | exp_rule | 187 | — |
| `minimal_dense` | mlwdf | 179 | — |

In the full 3GPP scenarios the scheduler is a small part of the slot. The `minimal_dense`
block (no fading, Shannon PHY) shows the relative cost of the scheduler rules themselves.

## 1. Fast fading: detailed links (`top_k_cells`) and sparse output

Fading is usually the largest cost. The TDL / CDL / stochastic models compute the detailed
frequency-selective channel only for the `top_k_cells` strongest cells of each UE. That
always includes the serving cell. The other links keep their large-scale gain (fading gain 1),
which is accurate for weak interferers. When K < C·U detailed links exist, the output is
**sparse**: a `[K, B]` array plus the link indices, instead of a dense `[C, U, B]`
(`channel.fading.params.output: auto | dense | sparse`).

* `top_k_cells: 8` (in `3gpp_uma`) captures nearly all the interference power at the
  cell edge.
* `top_k_cells: 3` (in `3gpp_uma_mimo`) makes the MIMO path about 1.5× faster than 8
  (table above). The scenario file reports a −0.15 dB change in effective SINR over
  200 slots.
* `channel.fading: flat` removes small-scale fading completely. Use it for large-scale
  studies and calibration, never for scheduler gains, because multi-user diversity comes
  from fading.

## 2. SISO vs MIMO

The MIMO path (`phy.max_layers > 1` or `carrier.n_tx/n_rx > 1`) builds channel matrices
`[R, T]` per detailed link and RB group. It also evaluates per-layer MMSE SINR and the RI/PMI
search. It costs about 1.3–2× SISO at 4T2R, and grows with the number of ports.

| knob | cheaper | more faithful |
|---|---|---|
| `phy.max_layers` | 1 (beamforming only) | 2–4 |
| `phy.mimo.matrix_top_k` | 1–2 (others spatially white) | `None` (all detailed links) |
| `phy.mimo.coherence_rb` | larger (fewer independent signatures) | 1 |
| `phy.mimo.update_slots` | larger | 1 |
| `channel.fading` | `tdl` + Kronecker fallback | `stochastic_38901` (native rays, ~1.5× slower) |
| `carrier.n_tx` | 4 | 32 (~4× slower) |

Use SISO for most scheduler studies. Switch to MIMO when the scheduler decides layers or
co-scheduling (MU-MIMO), or when the absolute spectral efficiency matters.

## 3. System size

* **Bandwidth**: the cost is roughly linear in the number of PRBs (51 PRB at 20 MHz, 273 at
  100 MHz, about 5–6× slower). Scheduler comparisons rarely need 100 MHz.
* **Layout**: `deployment.params.n_rings: 1` (7 sites, 21 cells) instead of 2 (19 sites,
  57 cells) is about 3× fewer cells and UEs. Wrap-around keeps the interference
  statistics of an infinite network.
* **UEs per cell**: linear in U.
* **Large scale**: large-scale parameters are recomputed only for UEs that moved more than
  `simulation.ls_update_distance_m`. Static scenarios pay this once, at `init`.

## 4. Recording and metrics

* `results.record: false` skips the per-slot xarray recording. `vektor run` without `--out`
  and `vektor compare` already do this. When you need time series, record one slot in N
  (`results.every: 10`) and only the fields you need (`results.ue_fields`).
* Each `metrics:` entry is an observer called every slot. Keep only the ones you use.

## 5. Schedulers

`MetricScheduler` subclasses (PF, M-LWDF, ...) cost one `[U, B]` metric plus a per-cell
argmax. This is negligible next to the channel in 3GPP scenarios. To keep a custom metric
cheap:

* compute per-UE factors on `[U]` and broadcast (`m * w[:, None]`). Do not loop over UEs or
  cells in Python;
* avoid `np.exp` / `np.log` on `[U, B]` when a `[U]` factor gives the same ordering;
* `optim_milp_slot` solves a MILP per slot. It is a reference, not a production scheduler.

## 6. Many runs

Single runs are single-threaded. For studies, run seeds and variants in parallel processes:

```bash
vektor compare --scenario 3gpp_uma --schedulers pf,rr,mlwdf --seeds 8 --workers 8
vektor sweep --scenario 3gpp_uma --grid deployment.params.ue_per_cell=5,10,20 --seeds 4 --workers 8
```

If NumPy uses a multithreaded BLAS (MIMO path), limit it to one thread per process when you
run many workers. Otherwise the threads compete for the cores:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 vektor compare ... --workers 8`.
