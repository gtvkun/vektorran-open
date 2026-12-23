# Speed for DRL training

DRL training needs millions of slots, so simulator speed decides which scenarios are practical. This page
covers two kinds of speed-up:

* **exact** ones, always on, with bit-identical results;
* **opt-in** ones that trade accuracy for speed. They are off by default, and their error is measured below.

The general cost model and the size knobs (bandwidth, layout, recording, MIMO) are in
[How-to: performance tips](howto/performance.md). The measurement scripts are in `benchmarks/perf/`
(see its `README.md`).

## 1. What stays exact

The default configuration of every scenario gives the same results, bit for bit, as before the
optimizations. Two checks guard this:

* the golden KPI tests (`tests/test_golden_kpis.py`), at the exact tier;
* `benchmarks/perf/check_bitexact.py`. It hashes (SHA-256) every array of every slot report and the
  summary, for 9 catalog scenarios (`minimal`, `drl_small`, `3gpp_uma`, `3gpp_uma_mimo`, `3gpp_uma_cdl`,
  `3gpp_uma_ca`, `slicing_embb_urllc`, `3gpp_umi_fr2`, and `3gpp_uma_mobility` over 400 slots for mobility
  and handover), plus the RL step path of `drl_small` and `drl_slicing` (observations and rewards). It
  compares the hashes with `bitexact_reference.json`, which was recorded from the code before the work.

```bash
python benchmarks/perf/check_bitexact.py --check     # exit code 1 on any mismatch
```

Floating-point results are bit-reproducible only on the same platform (CPU, BLAS, NumPy version). On
another machine, record your own reference first with `--save`.

The exact speed-ups are internal and need no configuration. The sparse received-power path builds its
interference term in one buffer. It reuses that term while the fading output does not change, and it skips
a `[K, B]` gather when every cell transmits on every RB (full buffer). The mutual-information and BLER-curve
lookups avoid redundant passes over the data. Measured gain: 1.00–1.09× depending on the scenario
(table in `benchmarks/perf/README.md`).

## 2. Opt-in: block fading (`update_period_slots`)

```yaml
channel:
  fading:
    name: tdl            # also cdl and stochastic_38901
    params:
      update_period_slots: 4
```

By default the small-scale channel is evaluated in every slot. With `update_period_slots: N` it is
evaluated every N slots and held in between, as block fading with a block of N slots. The hold ends at
once when the large scale changes (`links.version`: a new drop, mobility updates of the large scale) or a
serving cell changes (handover): the detailed links are then re-selected, so the new serving link is
always detailed. The large scale itself (pathloss, shadowing, the wideband SINR, handover decisions) is not
approximated.

The error stays small while N slots are much shorter than the channel coherence time, T_c ≈ 0.423 / f_D.
At 3 km/h and 3.5 GHz, f_D ≈ 9.7 Hz and T_c ≈ 43 ms, which is 87 slots at μ = 1. The last slot of a block
uses a channel that is (N − 1) slots old. Its correlation with the true channel is
J0(2π f_D (N − 1) T_slot):

| speed (3.5 GHz, μ = 1) | N = 2 | N = 4 | N = 8 |
|---|---:|---:|---:|
| 3 km/h | 0.9998 | 0.998 | 0.989 |
| 30 km/h | 0.977 | 0.80 | 0.14 |
| 60 km/h | 0.91 | 0.32 | −0.36 |

The option suits the static and pedestrian scenarios (the catalog UMa/UMi use a 3 km/h virtual
velocity). For vehicular speeds, keep N at 1 or 2.

With TDL and MIMO, the MIMO fallback builds its matrices from `fading.channel()`, so the SISO gains and
the link selection are held as well; only the spatial signature keeps evolving every slot, and the
fallback is not faster. CDL and `stochastic_38901` hold their `matrix()` output too. To make MIMO itself
cheaper use `phy.mimo.update_slots` ([How-to: performance tips](howto/performance.md) §2).

## 3. Measured speed and error (`3gpp_uma`, 1000 slots)

`python benchmarks/perf/approx_error.py 3gpp_uma --slots 1000` compares each variant with the exact
default run (same seed); it also prints a speed-up (best of `--repeat 3` blocks of `--time-slots 40`
slots, CPU time, sequential). The speed-ups in the tables below are instead the paired runs of
`ab_compare.py` (§ machine and method in `benchmarks/perf/README.md`), which also give the RL-step column
(`--rl`). Two "noise floor" rows
show how much the KPIs move with no approximation at all: the same drop with another small-scale
realization, and another drop (seed 2). An approximation whose error sits inside that noise floor costs
nothing measurable at this run length.

| variant (overrides of `channel.fading.params`) | speed-up sim (paired) | speed-up RL step | mean UE tput | p5 UE tput | mean eff. SINR | BLER |
|---|---:|---:|---:|---:|---:|---:|
| `update_period_slots: 2` | 1.20× | — | +0.03 % | −1.0 % | +0.008 dB | −0.0001 |
| `update_period_slots: 4` | 1.36× | 1.37× | +0.00 % | −0.8 % | −0.004 dB | +0.0003 |
| `update_period_slots: 8` | 1.63× | — | −0.31 % | −2.6 % | −0.028 dB | +0.0007 |
| `top_k_cells: 4` | 1.22× | 1.21× | +0.04 % | +0.9 % | −0.011 dB | −0.0000 |
| `n_sinusoids: 8` | 1.04× | — | +0.16 % | +4.7 % | +0.053 dB | +0.0005 |
| `update_period_slots: 4` + `top_k_cells: 4` | **1.61×** | **1.55×** | −0.03 % | −0.6 % | −0.010 dB | +0.0002 |
| *noise floor: same drop, other fading realization* | — | — | +0.75 % | +4.3 % | +0.087 dB | −0.0004 |
| *noise floor: other drop (seed 2)* | — | — | −4.1 % | +11.3 % | −0.368 dB | +0.0022 |

The wideband SINR is unchanged in every variant (+0.000 dB), because the large scale is not touched. The
speed-ups come from paired runs (two simulators at once, which share the memory bandwidth). A single
simulator alone measured about 1.7× for hold 4 and 1.85–2× for hold 4 + top-k 4, because the TDL kernels
are memory-bound.

* **hold 4** gives most of the gain. Its throughput and SINR errors are far below the realization noise.
* **`top_k_cells: 4`** (instead of 8) halves the number of detailed links. Links beyond the 4 strongest
  cells keep their large-scale gain, which is accurate for weak interferers.
* **`n_sinusoids: 8`** (instead of 16) saves less and changes the Doppler spectrum. It is not
  recommended.

For DRL on `drl_small` (21 cells, 84 UEs, already `top_k_cells: 4`):

| variant | speed-up sim | speed-up RL step | mean UE tput | mean eff. SINR | BLER |
|---|---:|---:|---:|---:|---:|
| `update_period_slots: 4` | 1.10× | 1.06× | −0.44 % | −0.054 dB | +0.0010 |
| *noise floor: other fading realization* | — | — | −0.50 % | +0.063 dB | −0.0005 |

In `drl_small` the fading is a small part of the slot (84 UEs, 4 detailed links each), so the hold gains
little there. The 5th-percentile throughput of the bursty FTP3 traffic is too unstable over 1000 slots
to compare (the noise floor alone moves it by 50 %).

## 4. Recipe for DDPG on the full 3GPP UMa

1. Develop and tune on `drl_small`, then move to `3gpp_uma`.
2. On `3gpp_uma`, set `channel.fading.params.update_period_slots: 4` and `top_k_cells: 4`. The RL
   environment accepts these as scenario overrides:
   `VektorRanEnv("3gpp_uma", ...)` with `reset(options={"scenario_overrides": {...}})`, or a small
   scenario file with `extends: 3gpp_uma`.
3. Run several environments in parallel. One simulator uses one core, so
   `make_env("3gpp_uma", n_envs=4, vectorization="async")` multiplies the transitions per second until
   the cores run out. Measure your machine with `python benchmarks/perf/parallel_envs.py 3gpp_uma`. Set
   `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` for the workers.
4. Evaluate the final policy on the exact configuration (no hold, `top_k_cells: 8`).

Measured on the same loaded 4-core laptop (`parallel_envs.py`, `AsyncVectorEnv`, BLAS one thread per
process):

| `3gpp_uma` | 1 env | 2 envs | 4 envs |
|---|---:|---:|---:|
| exact defaults, transitions/s | 33 | — | 66 |
| hold 4 + `top_k_cells: 4`, transitions/s | 53 | 93 | 137 |

At 137 transitions/s, one million DDPG transitions on the full 57-cell UMa take about 2 h, against about
4.2 h for the exact configuration with 4 environments. Without the hold and the parallel environments it
would take about 8.4 h (33 transitions/s). A desktop with more cores and memory channels scales further.

## 5. Where the time goes

After these changes, about a third of a `3gpp_uma` slot is the TDL sum-of-sinusoids update. That is the
phasor rotation `Z ← Z·R` on a `[K, L, 2, N]` complex64 array (K = 4560 detailed links, L = 23 or 13 taps,
N = 16) and its sum over N. The frequency response `[K, L] × [L, B]` adds about 7 %. The rest is spread
over many small vectorized kernels: CSI (MIESM over `[U', B]`), link adaptation (BLER curves over
`[U, 28]`), the received-power and SINR terms (`[K, B]` and `[U, C] × [C, B]`), MAC and HARQ. Each of
these takes a few percent. `benchmarks/perf/README.md` lists the kernels with their array shapes.
