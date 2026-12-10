# Tutorial 7 — Calibration against 3GPP (TR 38.901 §7.8.1, R1-165974)

**Goal:** reproduce the large-scale calibration of the channel model against the results
that 21 companies submitted to 3GPP. Then read the acceptance criterion, and plot our CDFs
over the reference band.

**Script:** `examples/07_calibration_plot.py` (uses `scripts/calibrate.py`)

## 1. What is calibrated

TR 38.901 §7.8.1 (Table 7.8-1) defines a *large-scale* calibration. It has no fast fading,
a 10×1 antenna column per sector with electrical tilt, and UMa / UMi-Street Canyon /
InH-Office layouts at 6, 30 and 70 GHz. The metrics are:

* **coupling gain** of the serving cell, CG = G_BS − PL + SF (= −coupling loss);
* **geometry**: wideband SINR with all cells at full power, with and without white noise
  (SINR and SIR).

The reference is 3GPP R1-165974 (RAN1 #85). It is the e-mail summary of the large-scale
calibration, with the CDFs of 21 companies. We store only across-company summary
statistics (mean, std, min, max per percentile) in
`tests/calibration/r1_165974_large_scale.csv`. The provenance of every number is in the
[calibration reference](../calibration_reference.md).

**Acceptance** (`specs/calibration.md`, eq. C-3; a project decision): at p = 5, 10, 50, 90,
95 %,

$$|F_{VR}^{-1}(p) - \bar F_{ref}^{-1}(p)| \le \max(1\ \mathrm{dB},\ 2\,s(p)),$$

where s(p) is the spread between companies. In addition, the Kolmogorov–Smirnov distance to
the mean reference CDF must be ≤ 0.05.

## 2. Run one campaign

```bash
python examples/07_calibration_plot.py --campaign uma:6 --plot uma6.png   # 20 drops, ~20 s
python examples/07_calibration_plot.py --campaign inh:30 --drops 5
python scripts/calibrate.py                     # all 9 campaigns, 20 drops (~3 min)
VEKTORRAN_SLOW=1 pytest tests/calibration       # the same as a test
```

Output for UMa at 6 GHz (20 drops = 11 400 UEs, seed 1):

| metric | p5 | p10 | p50 | p90 | p95 | KS |
|---|---|---|---|---|---|---|
| coupling gain, Δ [dB] (tol) | +0.17 (2.93) | +0.34 (2.25) | +0.27 (2.51) | +0.56 (1.60) | +0.19 (1.77) | 0.010 |
| geometry SINR, Δ [dB] (tol) | −0.10 (2.82) | −0.11 (1.76) | −0.33 (1.00) | −0.48 (1.00) | −0.19 (1.00) | 0.023 |
| geometry SIR, Δ [dB] (tol) | −0.46 (1.00) | −0.30 (1.00) | −0.65 (1.00) | −0.26 (1.00) | −0.14 (1.00) | 0.030 |

All 9 campaigns pass. The full table is in the
[calibration reference](../calibration_reference.md#11-results-vektorran-20-drops-seed-1-all-9-campaigns-pass).
UMa and UMi SIR sit about 0.5–0.7 dB below the reference mean near the median. This is
within the tolerance, but systematic, and it is noted there as an open point.

## 3. How the script builds a campaign

`scripts/calibrate.py` does not use a special code path. It sets up the `3gpp_uma` scenario
with overrides for Table 7.8-1: `channel.fading = flat`, the 10×1 panel with 102°/110° tilt,
the TX power and bandwidth per frequency, open-office LOS for InH, and association by
coupling gain. It then reads the engine's own large-scale link state (`sim.links`) after each
`reset(seed)`. So the calibrated models are exactly the ones the system-level runs use.

```python
cal = load_calibrate()                        # imports scripts/calibrate.py
camp = cal.Campaign("uma", 6.0)
samples = cal.run_campaign(camp, drops=20, seed=1)     # {metric: [n_ue * drops]}
ref = cal.load_reference()
c = cal.compare(samples["geometry_sinr_db"], ref[("uma", 6.0, "geometry_sinr_db")])
c["delta"], c["tol"], c["pass"], c["ks"]
```

## 4. What is *not* calibrated yet

* The **full calibration** of TR 38.901 §7.8.2 (with fast fading: delay/angle spreads,
  singular values; R1-165975) needs digitized reference curves. They are not in the
  repository yet.
* A **system-level** calibration (throughput / spectral efficiency CDFs, ITU-R M.2412 /
  3GPP TR 37.910 self-evaluation) is pending. The ITU-R M.2410 minimum requirements are
  listed in the calibration reference for later comparison.

Contributions of digitized public reference data are very welcome. Please cite the exact
document and table.
