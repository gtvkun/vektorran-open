# Benchmarks

Simulation speed of the catalog scenarios, measured with `scripts/bench.py`. Each figure is
the time per slot of the full slot loop: mobility, large scale when due, fading, traffic,
CSI, scheduling, SINR, link abstraction, HARQ and metrics. Per-slot recording is off
(`results.record: false`), and there are 20 warm-up slots.

```bash
python scripts/bench.py minimal_dense --slots 2000
python scripts/bench.py 3gpp_uma --slots 200
python scripts/bench.py 3gpp_uma --slots 200 --scheduler mlwdf --record
```

## Catalog scenarios

Machine: laptop with an Intel 11th-generation (Tiger Lake) CPU, 8 logical cores, Windows 11, Python 3.12,
NumPy 2.5, single process. VektorRAN 0.1.0.dev0 (commit 9886b89 + working tree, 2026-12-10).
Other jobs were running on the machine at the same time, so treat the numbers as ±20 %.

| scenario | cells | UEs | PRB | scheduler | init [s] | slots/s | ms/slot | simulated time per wall-clock minute |
|---|---|---|---|---|---|---|---|---|
| `minimal` | 21 | 105 | 52 | proportional_fair | 1.5 | 478 | 2.1 | 29 s (μ = 0) |
| `minimal_dense` | 21 | 210 | 50 | proportional_fair | 1.6 | 529 | 1.9 | 32 s (μ = 0) |
| `drl_small` | 21 | 84 | 24 | score | 2.4 | 68 | 14.6 | 2.0 s |
| `3gpp_uma` | 57 | 570 | 51 | proportional_fair | 1.9 | 16 | 64 | 0.47 s |
| `3gpp_umi` | 57 | 570 | 51 | proportional_fair | 2.7 | 16 | 63 | 0.48 s |
| `3gpp_rma` | 57 | 570 | 52 | proportional_fair | 2.1 | 18 | 57 | 1.06 s (μ = 0) |
| `3gpp_inh` | 36 | 360 | 51 | proportional_fair | 3.8 | 25 | 39 | 0.76 s |
| `qos_mix` | 57 | 285 | 51 | mlwdf | 1.6 | 35 | 29 | 1.04 s |
| `3gpp_uma_mobility` | 57 | 570 | 51 | proportional_fair | 2.5 | 16 | 62 | 0.48 s |
| `3gpp_uma_mimo` (4T2R, rank ≤ 2) | 57 | 570 | 51 | proportional_fair | 2.0 | 12 | 84 | 0.36 s |
| `3gpp_uma_cdl` (§7.5 stochastic) | 57 | 570 | 51 | proportional_fair | 2.6 | 17 | 58 | 0.51 s |

The last column assumes μ = 1 (0.5 ms slots) unless noted. `init` includes the first
large-scale computation of every link, and the module imports on the first run.

## Cost of options

Measured in one process after the catalog benchmarks, while other jobs were loading the
machine, so absolute values are lower than in the table above. Compare only the rows within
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

## Notes

* Runs are single-threaded NumPy. Parallelism comes from running independent seeds and
  variants in separate processes: `vektor run --seeds N --workers J`,
  `vektor compare ... --workers J`, `vektor sweep ... --workers J`. This scales almost
  linearly up to the number of physical cores.
* The cost grows roughly linearly with UEs × RBs for the PHY/MAC part, and with
  UEs × `top_k_cells` × RBs for fading. See [performance tips](howto/performance.md).
* To reproduce on your machine, run the commands above. Please include the output of
  `python -c "import numpy; numpy.show_config()"` when you report numbers (BLAS matters
  for the MIMO path).
