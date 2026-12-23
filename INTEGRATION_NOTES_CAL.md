# Integration notes — WP-CAL (TR 38.901 §7.8.2 full calibration)

## CHANGELOG lines (EN)

- Validation: the TR 38.901 §7.8.2 full calibration now covers all 24 campaigns of 3GPP
  R1-165975 (UMa, UMi, InH × 6/30/60/70 GHz × BS configs 1 and 2); results and investigation in
  `docs/validation.md` §2.
- Fixed (calibration script only): `validation/calibrate_full.py` now applies the Tab. 7.8-2 UE
  array orientation Ω_UT,β = 90° (it used 0°); `--ue-beta` restores the old value. This changes
  the config-2 singular values (InH σ2 median −25.3 → −21.6 dB, reference −19.0 dB).
- `validation/calibrate_full.py`: InH and 60/70 GHz in the default campaign list, `--report
  VARIANT` (markdown pass/fail matrix), ~2× faster drops (port-0 field from one element × array
  factor, no unused SISO channel build, TR 25.996 Annex A Δ search on a 5° grid refined to
  0.5°). Drop cache layout `drop_<seed>_k<top_k>_b<β>_m4.npz` (older caches are ignored).
- Tests: UE orientation, config-1 port array, report matrix (fast); slow regression tests for
  60/70 GHz (UMa 70 config 1, UMi 60 config 2) and InH coupling gain.

## Results (C-3 rule; ✓ all metrics of the row pass)

| scenario | config | default model (V17) | `2016_sf_indep` (config 1) |
|---|---|---|---|
| UMa 6/30/60/70 | 1 | CG, SIR, ASD, ZSD ✓; DS (KS), ASA, ZSA ✗ | all ✓ (70 GHz SIR KS 0.052) |
| UMa 6/30/60/70 | 2 | ✓ (6 GHz σ2 KS 0.060) | — |
| UMi 6/30/60/70 | 1 | CG, SIR, ASD, ZSD ✓; DS (KS), ASA, ZSA ✗ | all ✓ except ZSA (KS 0.053–0.062) |
| UMi 6/30/60/70 | 2 | ✓ (6/70 GHz σ2 KS 0.057/0.055) | — |
| InH 6/30/60/70 | 1 | CG ✓ (30 GHz 1.07 ✗); SIR narrow ✗; DS ✓/narrow ✗; ASD/ASA/ZSD/ZSA ✗ | CG ✓; SIR ✓ 60/70; DS (KS), angle spreads ✗ |
| InH 6/30/60/70 | 2 | CG ✓; SIR narrow ✗; σ1 ✗; σ2, σ1/σ2 KS ✗ (70 GHz ratio ✓) | — |

Drops: InH config 1 20, everything else 10 (seed 1). Full matrices in `docs/validation.md` §2.

## Root causes

- UMa/UMi DS/ASA/ZSA: 2016 parameter set (TR 38.900 V14.0.0 O2I column) + coupling-gain SF
  independent of DS/AS (already known; now confirmed at 60/70 GHz).
- Calibration script: UE Ω_UT,β = 90° of Tab. 7.8-2 was not applied; it now is, read literally
  in the §7.1.3 rotation. The value is ambiguous (Tab. 7.8-1 uses the zenith convention for the
  BS tilt, where 90° = horizontal, i.e. β = 0); InH σ2 favours 90°, UMa/UMi 6 GHz σ2 favours 0.
  Only the script applies it; the engine keeps β = γ = 0.
- InH: no implementation error (tables checked against TR 38.901 V16.0.0; an independent
  re-implementation of steps 5–7 for LOS links reproduces the realized spreads within
  0.03 dex). The reference deviates by metric-specific, frequency-independent offsets in LOS
  links; most likely the 2016 InH parameter set/procedure (CRs after 2016, incl. "Correction on
  3D-InH channel model", V14.3.0). Not verifiable without TR 38.900 V14.0.0 → open.
- UMi ZSA (2016 variant): lower tail made of outdoor LOS links (same population as InH).

## Goldens

No change: nothing under `src/` was modified; only `validation/`, `tests/validation/` and docs.

## Limitations / open items

- InH angle spreads (and InH SIR/σ1, narrowly) do not pass; needs the InH column of
  TR 38.900 V14.0.0 (not downloaded: no-download rule). `docs/specs/calibration.md` C-4 still
  states the eq. A-1 formula for the §7.8.2 AS (owned by the standards check).
- 10 drops for most campaigns (CPU/memory budget of the shared machine); KS values near 0.05
  have ~±0.01 sampling noise. The `2016_sf_indep` variant was not run for config 2.
- The UMa/UMi config-2 σ2 sits +0.9 dB above the reference at 6 GHz with β = 90° (−0.2 dB with
  β = 0); both pass the percentile rule, but with β = 90° σ2 misses KS narrowly (uma:6:2 0.060,
  umi:6:2 0.057, umi:70:2 0.055).
- `--merge`/`--report` only use the summary rows of the selected `--ue-beta` (default 90).
