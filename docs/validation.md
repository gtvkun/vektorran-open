# Validation

This page reports how VektorRAN was checked beyond its unit tests: (1) a black-box comparison
with an independent reference simulator, (2) the TR 38.901 §7.8.2 full calibration against
the 3GPP R1-165975 curves, and (3) the investigation of the ~0.6 dB SIR offset of the §7.8.1 large-scale
calibration. The large-scale calibration itself (all 9 campaigns pass) is documented in
[Calibration reference](calibration_reference.md).

Everything here can be re-run from the repository:

| what | command | outputs |
|---|---|---|
| comparison with a reference simulator (needs reference data, see §1.1) | `python validation/compare_reference.py --reference DIR` | `validation/results/<setup>/`, `validation/results/comparison.csv` |
| SIR-offset sensitivity study | `python validation/sir_offset_study.py` | `validation/results/sir_offset/` |
| full calibration (§7.8.2) | `python validation/calibrate_full.py` | `validation/results/full_calibration/` |
| tests | `pytest tests/validation` (`VEKTORRAN_SLOW=1` for the campaign test) | |

The `validation/` folder is not part of the installed package.

## 1. Black-box comparison with a reference simulator

### 1.1 Method

The reference is **an independent private reference implementation** of a system-level
simulator. It is **not distributed, not imported and not described here**; neither its outputs
nor any adapter for it are part of this repository. Only aggregate comparison results are
published.

`validation/compare_reference.py` is generic: it defines the setups below, exports them as JSON
(`--export-setups DIR`), and reads, from a directory given by the user (`--reference DIR` or
`VEKTORRAN_REFERENCE_DATA`), plain CSV files that any external simulator can produce: BS/UE
positions, per-link coupling gain (and LOS flag), and per-UE serving cell, wideband SINR,
throughput and BLER (format in the script's docstring). Anyone can therefore repeat the
comparison against their own reference simulator.

VektorRAN rebuilds the **same geometry** with `deployment: explicit` (the reference BS and UE
positions, sector azimuths and wrap-around images, via the `wrap_offsets_m` parameter) and
runs the same schedulers. Large-scale quantities are compared link by link; dynamic quantities
(throughput, BLER) as distributions (mean, p5, p50, p95, two-sample KS distance).

Common settings: 2 GHz, 5 MHz (25 PRB, 15 kHz), BS 43 dBm (S1: 0 dBm), UE noise figure 9 dB,
CSI every slot with 1 slot delay, full buffer, PF time constant 100 slots, 5 warm-up slots,
no minimum coupling loss.

| setup | layout | channel | schedulers | checks |
|---|---|---|---|---|
| S1 `s1_awgn_single_cell` | 1 omni BS, 24 UEs at 40 m … 6 km on a line | free space, AWGN | RR | SNR per UE; spectral efficiency vs SNR (link abstraction + CQI/MCS/TBS chain) |
| S2 `s2_hex21_geometry` | 7 sites × 3 sectors (ISD 500 m) in a 1 km × 1 km torus, 210 UEs | free space, AWGN, 3-sector pattern (15 dBi, 65°, 20 dB) | — | per-link coupling gain, wrap-around, association, wideband SINR |
| S3 `s3_hex21_uma_fullbuffer` | as S2 | TR 38.901 UMa LOS probability and pathloss, all UEs outdoor, no shadowing, frequency-selective fading, 30 km/h | RR, PF, Max C/I | per-link pathloss by LOS state, SINR / throughput CDFs, scheduler ordering |
| S4 `s4_hex21_uma_harq_olla` | as S3 | as S3 | PF + HARQ (4 tx) + OLLA (10 % target) | BLER, throughput |

**Expected differences** (the reason dynamic metrics are compared as distributions, not to
the decimal): the two simulators use different PHY abstractions (CQI/MCS tables, BLER curves,
RE overhead; VektorRAN: NR MCS table 1 of TS 38.214, MIESM `analytic-v1`, 132 RE/PRB by
default), different fading models with the same rms delay spread (≈45 ns) and Doppler
(VektorRAN: TDL-A scaled, `tdl` with `ds_source: fixed`), different per-slot resource sharing
in RR (VektorRAN: one UE per slot over the full band; long-run averages are comparable), and
independently drawn LOS states (same probability law). VektorRAN HARQ: `harq/nr`, 8 processes,
K1 = 4, IR combining. When two cells are exactly equally strong for a UE, either choice is
correct, so the serving cell counts as "equivalent" when both choices have the same coupling
gain (±0.01 dB).

### 1.2 Results

**S1 — isolated cell, AWGN.** Per-UE SNR agrees to 0.002–0.02 dB (constant free-space
constant + noise-bandwidth rounding). Spectral efficiency on the resources actually used
(`validation/results/s1_awgn_single_cell/se_vs_snr.csv`, plot `se_vs_snr.png`):

| SNR [dB] | reference | VektorRAN (132 RE/PRB, default) | VektorRAN (155 RE/PRB, overhead matched to the reference) |
|---|---|---|---|
| 26.7 | 4.30 | 3.69 | 4.30 |
| 16.5 | 3.46 | 2.97 | 3.48 |
| 10.9 | 2.07 | 1.79 | 2.10 |
| 5.2 | 1.07 | 0.97 | 1.15 |
| −0.4 | 0.36 | 0.40 | 0.48 |
| −6.1 | 0.006 | 0.10 | 0.12 |

With the RE overhead matched, the two independent PHY chains agree within ±2 % from 5 to
27 dB (same 64QAM ceiling). The 14 % gap of the default is the NR overhead assumption
(132 vs ≈155 RE/PRB), not the abstraction. Below ~2 dB VektorRAN is more aggressive: the NR
MCS table starts lower than the reference's lowest CQI, and at −6 dB VektorRAN still transmits
MCS 0 with 22 % BLER (a UE between the CQI-1 and MCS-0 thresholds; by design, see open issues).

**S2 — same geometry, free space, AWGN, 3-sector, torus wrap.** All 4410 links agree to
−0.002 dB, the wideband SINR of all 210 UEs to < 0.001 dB, and the serving cell is
equivalent for 100 % of the UEs. This validates, against an independent code base, the
wrap-around image selection, the sector pattern and azimuth convention, association and the
SINR bookkeeping.

**S3 — UMa, fading, full buffer** (210 UEs, 300 slots; `validation/results/comparison.csv`,
`s3_hex21_uma_fullbuffer/cdf.png`). On every link where both simulators drew the same LOS state
(86 % of the links) the TR 38.901 UMa coupling gain agrees to 0.005 dB; the LOS fraction per
distance bin follows the same law (`los_probability.csv`).

| metric | VektorRAN mean / p5 / p50 / p95 | reference mean / p5 / p50 / p95 | KS |
|---|---|---|---|
| coupling gain [dB] | −85.6 / −103.9 / −87.7 / −64.3 | −85.8 / −103.2 / −87.7 / −65.6 | 0.17 |
| wideband SINR [dB] | 4.5 / −4.7 / 3.3 / 15.6 | 4.6 / −3.5 / 2.9 / 17.9 | 0.08 |
| RR throughput [Mbit/s] | 0.41 / 0.050 / 0.25 / 1.28 | 0.43 / 0.053 / 0.25 / 1.43 | 0.08 |
| PF throughput [Mbit/s] | 0.76 / 0.13 / 0.51 / 2.16 | 0.80 / 0.18 / 0.61 / 2.08 | 0.13 |
| Max C/I throughput [Mbit/s] | 1.04 / 0 / 0.09 / 4.95 | 1.38 / 0 / 0.03 / 9.03 | 0.10 |
| BLER RR / PF / Max C/I | 0.25 / 0.18 / 0.30 | 0.20 / 0.08 / 0.05 | |

Scheduler ordering is the same in both: mean UE throughput RR < PF < Max C/I, cell-edge (p5)
RR < PF and Max C/I starving the edge (p5 = 0).

**S4 — UMa + HARQ + OLLA (PF).** VektorRAN 0.77 / 0.14 / 0.56 / 2.22 Mbit/s
(mean / p5 / p50 / p95) vs reference 0.79 / 0.17 / 0.57 / 2.16; first-transmission BLER
0.12 (OLLA target 0.10) vs 0.07.

### 1.3 Conclusions of the comparison

* **Matches (independent implementations):** free-space and TR 38.901 UMa pathloss per link,
  LOS probability law, 3-sector pattern, wrap-around, association, geometry SINR (S2: exact);
  AWGN spectral efficiency vs SNR once the RE overhead is matched (±2 %, 5–27 dB); mean
  throughput of RR/PF within 5–6 % and with HARQ+OLLA within 3 %; scheduler ordering.
* **Differences explained by design:** default NR overhead (−14 % peak rate); NR MCS table at
  low SNR; RR as TDMA vs per-slot RB sharing.
* **Differences attributable to the reference:** its geometry-SINR tails are wider (p95 17.9
  vs 15.6 dB); consistent with a LOS state drawn per sector link rather than once per site–UE
  pair as TR 38.901 (and VektorRAN) prescribe. Its layout produces exact ties between
  equally strong cells for some UEs (handled as "equivalent" above).
* **Real behavioural difference (not a bug):** without OLLA, VektorRAN's BLER is 2–6× higher
  at 30 km/h with 1-slot-old CQI (PF 0.18, Max C/I 0.30). Diagnosis (re-run with the cached
  geometry): with CSI delay 0 the BLER drops to 0.02 (PF) / 0.006 (Max C/I), at 3 km/h to
  0.05 / 0.01; the TDL temporal autocorrelation matches Jakes (|h|² lag 1 ms: 0.93 vs 0.94,
  2 ms: 0.74 vs 0.78). The CQI is therefore *aged* correctly and the opportunistic schedulers
  pick RBs whose reported CQI has a positive error (selection bias). The reference is much less
  sensitive to CSI age; its exact cause is not visible from outside. With OLLA (S4) the BLER
  converges near the target and the throughputs agree. The p5 PF throughput is 27 % lower in
  S3 for the same reason (edge UEs hit by the aged-CSI BLER).
* **Bugs found in VektorRAN:** none in the model code. One feature was added to make the
  comparison possible: `deployment/explicit` now accepts `wrap_offsets_m` (wrap-around images
  for user-given layouts; tested in `tests/validation`).

## 2. Full calibration (TR 38.901 §7.8.2)

**Status (UMa/UMi, 6 and 30 GHz, configs 1 and 2, 20 drops each).** With the default model
(TR 38.901 V17 tables, SF of the coupling gain taken from the correlated LSP vector) coupling
gain, wideband SIR, ASD, ZSD and the three singular-value metrics pass; DS fails KS (uniform
−0.1 dex), ASA fails in UMi and borderline in UMa, ZSA fails its lower tail. The cause is
explained (§2.1): the 2016 reference used the TR 38.900 V14.0.0 O2I parameters and, as most
companies did, a coupling-gain SF independent of DS/AS. With that configuration
(`--variant 2016_sf_indep`) every metric passes except UMi ZSA, which meets the percentile rule
and misses KS by 0.002–0.010. The default model is unchanged (V17 is the current standard).

**Reference.** 3GPP R1-165975 (Samsung, *"E-mail discussion summary of the full scale
calibration"*, RAN1#85, 19 companies), archive
<https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip>
with `Phase2Config1Calibration_v35_CMCC.xlsx` and `Phase2Config2Calibration_v28_CMCC.xlsx`.
`scripts/calibrate_extract_r1_165975.py` reduces them (per-company CDF values at 0..100 %) to
across-company mean/std/min/max/n in `tests/calibration/r1_165975_full.csv` (all 12
scenario/frequency sheets of both configs; DS/AS converted to log10 per company). Details in
[Calibration reference §1.2](calibration_reference.md#12-tr-38901-782-full-calibration-3gpp-r1-165975).
Comparison rule C-3: |Δ(p)| ≤ max(1 dB, 2s) (dB metrics) or max(0.05, 2s) (log10 DS/AS) at
p = 5/10/50/90/95, and KS ≤ 0.05.

**Implementation** (`validation/calibrate_full.py`). Engine large scale with
`shadowing/lsp_coupled` (SF and DS/AS/K drawn jointly) and the rays of
`fading/stochastic_38901` at t = 0; the Tab. 7.8-2 antennas are built explicitly:

* config 1: BS M=4, N=4, P=2, M_g=1, N_g=2 (0.5λ / 2.5λ, ±45°); port 0 = the 16 +45° elements
  of panel 0 with the column-tilt weights (102°), no panning; UE X-pol 0°/90° isotropic with
  random bearing;
* config 2: BS M=N=2, P=1, each element one port (H is 2×4).

Metrics per serving link: coupling gain from the port-0 RSRP (|H|² over RBs and both UE
antennas, cluster delays and ray phases included), serving cell by max RSRP; wideband SIR
(the 20 strongest links per UE with fading, the rest with their large-scale gain); DS from the
path powers/delays and ASD/ASA/ZSD/ZSA from the ray powers incl. the LOS ray, without antenna
weighting, with the "circular angle spread definition of TR 25.996" that Tab. 7.8-2 prescribes
(TR 25.996 Annex A: power-weighted rms of the wrapped angles, minimized over a common shift Δ;
the circular std of TR 38.901 eq. A-1 is kept as `*_circ_*` diagnostic columns); config 2: eigenvalues of HᴴH per PRB (= squared singular values,
small scale and antenna only) and their ratio.

Results of the default model (20 drops × ~570 UEs, seed 1; `python validation/calibrate_full.py
<campaigns> --drops 20 --jobs 2`, which runs campaigns in parallel processes and merges
`summary.csv`; finished drops are cached in `validation/results/full_calibration/cache/` (not
versioned), so an interrupted run resumes when re-run with the same arguments). VektorRAN /
reference mean; "worst" = max over the 5 percentiles of |Δ|/tol (≤ 1 passes):

| campaign | metric | p5 | p50 | p95 | worst | KS | result |
|---|---|---|---|---|---|---|---|
| uma:6:1 | coupling_gain_db | -146.48 / -147.08 | -117.45 / -118.00 | -89.26 / -88.75 | 0.26 | 0.016 | pass |
| uma:6:1 | sir_db | -3.08 / -3.07 | 4.23 / 4.42 | 24.60 / 24.54 | 0.17 | 0.017 | pass |
| uma:6:1 | ds_log10_s | -7.41 / -7.32 | -6.74 / -6.64 | -6.13 / -6.03 | 0.65 | 0.104 | **fail (KS)** |
| uma:6:1 | asd_log10_deg | 0.81 / 0.80 | 1.32 / 1.30 | 1.89 / 1.89 | 0.26 | 0.018 | pass |
| uma:6:1 | asa_log10_deg | 1.46 / 1.50 | 1.78 / 1.80 | 1.96 / 1.98 | 0.98 | 0.050 | **fail (KS)** |
| uma:6:1 | zsd_log10_deg | -0.69 / -0.67 | 0.25 / 0.28 | 1.09 / 1.12 | 0.32 | 0.031 | pass |
| uma:6:1 | zsa_log10_deg | 0.56 / 0.80 | 1.05 / 1.11 | 1.57 / 1.58 | 4.83 | 0.209 | **fail** |
| uma:6:2 | coupling_gain_db | -151.35 / -151.36 | -122.58 / -122.92 | -94.27 / -93.48 | 0.28 | 0.009 | pass |
| uma:6:2 | sir_db | -3.63 / -3.70 | 2.82 / 2.93 | 17.80 / 18.05 | 0.27 | 0.009 | pass |
| uma:6:2 | eig_max_db | 3.91 / 3.54 | 10.67 / 10.53 | 16.45 / 16.24 | 0.37 | 0.016 | pass |
| uma:6:2 | eig_min_db | -19.59 / -19.00 | -5.66 / -5.45 | 2.94 / 3.04 | 0.26 | 0.017 | pass |
| uma:6:2 | eig_ratio_db | 6.35 / 6.17 | 16.32 / 15.79 | 30.69 / 30.01 | 0.38 | 0.029 | pass |
| umi:6:1 | coupling_gain_db | -133.11 / -132.35 | -105.73 / -106.18 | -77.99 / -77.44 | 0.35 | 0.017 | pass |
| umi:6:1 | sir_db | -3.35 / -3.47 | 3.52 / 3.46 | 21.31 / 20.96 | 0.13 | 0.011 | pass |
| umi:6:1 | ds_log10_s | -7.77 / -7.59 | -6.83 / -6.72 | -6.22 / -6.12 | 0.72 | 0.110 | **fail (KS)** |
| umi:6:1 | asd_log10_deg | 0.76 / 0.77 | 1.31 / 1.29 | 1.90 / 1.89 | 0.54 | 0.029 | pass |
| umi:6:1 | asa_log10_deg | 1.32 / 1.42 | 1.75 / 1.78 | 1.95 / 1.97 | 1.36 | 0.075 | **fail** |
| umi:6:1 | zsd_log10_deg | -0.58 / -0.59 | -0.08 / -0.06 | 0.67 / 0.69 | 0.14 | 0.019 | pass |
| umi:6:1 | zsa_log10_deg | 0.51 / 0.74 | 0.97 / 1.04 | 1.58 / 1.58 | 4.73 | 0.226 | **fail** |
| umi:6:2 | coupling_gain_db | -136.14 / -135.74 | -109.49 / -109.59 | -82.78 / -82.29 | 0.25 | 0.013 | pass |
| umi:6:2 | sir_db | -3.66 / -3.76 | 2.49 / 2.45 | 16.57 / 16.71 | 0.22 | 0.013 | pass |
| umi:6:2 | eig_max_db | 3.96 / 3.62 | 10.80 / 10.61 | 16.45 / 16.27 | 0.34 | 0.020 | pass |
| umi:6:2 | eig_min_db | -25.69 / -23.43 | -6.74 / -6.43 | 2.73 / 2.77 | 0.56 | 0.027 | pass |
| umi:6:2 | eig_ratio_db | 6.74 / 6.47 | 17.50 / 16.83 | 36.49 / 34.39 | 0.65 | 0.036 | pass |
| uma:30:1 | coupling_gain_db | -167.37 / -167.32 | -136.35 / -137.33 | -104.82 / -104.76 | 0.45 | 0.022 | pass |
| uma:30:1 | sir_db | -3.28 / -3.18 | 3.92 / 4.26 | 24.00 / 23.98 | 0.33 | 0.021 | pass |
| uma:30:1 | ds_log10_s | -7.43 / -7.34 | -6.75 / -6.66 | -6.17 / -6.07 | 0.63 | 0.114 | **fail (KS)** |
| uma:30:1 | asd_log10_deg | 0.81 / 0.81 | 1.31 / 1.30 | 1.89 / 1.89 | 0.37 | 0.015 | pass |
| uma:30:1 | asa_log10_deg | 1.46 / 1.51 | 1.76 / 1.78 | 1.95 / 1.97 | 1.06 | 0.065 | **fail** |
| uma:30:1 | zsd_log10_deg | -0.68 / -0.67 | 0.24 / 0.27 | 1.09 / 1.11 | 0.29 | 0.027 | pass |
| uma:30:1 | zsa_log10_deg | 0.56 / 0.80 | 1.02 / 1.08 | 1.57 / 1.58 | 4.82 | 0.209 | **fail** |
| uma:30:2 | coupling_gain_db | -173.25 / -172.76 | -142.21 / -142.36 | -109.56 / -108.74 | 0.33 | 0.011 | pass |
| uma:30:2 | sir_db | -3.71 / -3.72 | 2.83 / 2.92 | 17.89 / 17.95 | 0.15 | 0.010 | pass |
| uma:30:2 | eig_max_db | 3.67 / 3.55 | 10.52 / 10.43 | 16.31 / 16.16 | 0.15 | 0.012 | pass |
| uma:30:2 | eig_min_db | -20.02 / -19.36 | -5.79 / -5.25 | 2.80 / 3.09 | 0.28 | 0.034 | pass |
| uma:30:2 | eig_ratio_db | 6.30 / 6.08 | 16.28 / 15.55 | 30.90 / 30.06 | 0.34 | 0.043 | pass |
| umi:30:1 | coupling_gain_db | -155.31 / -154.78 | -125.39 / -125.70 | -93.35 / -92.62 | 0.32 | 0.014 | pass |
| umi:30:1 | sir_db | -3.23 / -3.33 | 3.76 / 3.61 | 21.54 / 21.27 | 0.21 | 0.010 | pass |
| umi:30:1 | ds_log10_s | -7.95 / -7.74 | -6.83 / -6.72 | -6.22 / -6.11 | 0.81 | 0.110 | **fail (KS)** |
| umi:30:1 | asd_log10_deg | 0.75 / 0.77 | 1.30 / 1.28 | 1.89 / 1.89 | 0.39 | 0.024 | pass |
| umi:30:1 | asa_log10_deg | 1.30 / 1.40 | 1.75 / 1.78 | 1.95 / 1.98 | 1.35 | 0.077 | **fail** |
| umi:30:1 | zsd_log10_deg | -0.58 / -0.59 | -0.08 / -0.07 | 0.67 / 0.68 | 0.12 | 0.020 | pass |
| umi:30:1 | zsa_log10_deg | 0.51 / 0.72 | 0.96 / 1.03 | 1.57 / 1.58 | 4.32 | 0.233 | **fail** |
| umi:30:2 | coupling_gain_db | -158.37 / -157.94 | -129.18 / -129.36 | -97.56 / -97.22 | 0.19 | 0.015 | pass |
| umi:30:2 | sir_db | -3.51 / -3.66 | 2.65 / 2.63 | 16.84 / 16.75 | 0.19 | 0.009 | pass |
| umi:30:2 | eig_max_db | 3.72 / 3.62 | 10.67 / 10.62 | 16.36 / 16.26 | 0.10 | 0.009 | pass |
| umi:30:2 | eig_min_db | -25.57 / -23.67 | -6.77 / -6.23 | 2.68 / 2.86 | 0.50 | 0.036 | pass |
| umi:30:2 | eig_ratio_db | 6.63 / 6.42 | 17.42 / 16.65 | 36.43 / 34.54 | 0.53 | 0.041 | pass |

Per-campaign CSVs (all percentiles) and `summary.csv` (deltas, tolerances, KS, variant) are in
`validation/results/full_calibration/`. The singular-value metrics of the workbook
("10log10(1st/2nd singular value)") match our eigenvalues of HᴴH in dB (squared singular
values) within 0.4 dB at the median, so the two conventions agree. The 60/70 GHz and InH
reference curves are in the CSV but were not run (CPU budget).

### 2.1 Investigation of the DS/ASA/ZSA failures

Primary sources (3GPP archive, read as untrusted data): TR 38.900 V0.4.0, V1.0.0, V14.0.0 and
V14.2.0 (`Specs/archive/38_series/38.900/`), TR 38.901 V16.0.0 and TR 25.996 V19.0.0.

1. **Generation is consistent with the tables.** Per propagation state the realized DS/AS of
   the serving links reproduce the drawn LSPs (UMa O2I: DS −6.72 realized vs −6.69 drawn, ASA
   1.78 vs 1.78, ZSA 1.06 vs 1.04), and the LSP generator is unbiased (mean/std of the 7
   correlated normals 0 ± 0.02 / 1 ± 0.02). No bug in `lsp_tables`, `fading/stochastic` or the
   LOS scaling (C_τ, C_φ, C_θ of eqs. 7.5-3/10/15 checked against the text).
2. **Table version.** The 2016 campaigns used TR 38.900 V14.0.0 (June 2016; V0.4/V1.0/V14.2
   have the same values). Compared with the V17 tables we implement, the UMa/UMi **O2I** column
   differs: cluster ASA
   20° (V17: 8°), cluster ZSA 6° (V17: 3°) and the cross-correlations ASA–SF 0.53 (0),
   ASD–SF 0 (0.2), ASA–DS 0 (0.4), ZSA–SF 0.4 (0), ZSA–DS −0.53 (−0.2), ZSA–ASD 0.42 (0),
   ZSD–DS 0 (−0.6), ZSD–ASD 0 (−0.2), ZSA–ASA 0 (0.5), ZSD–ZSA 0 (0.5). The LSP means and
   standard deviations, the K-factor and the LOS/NLOS cluster parameters and cross-correlations
   we checked are identical. The ZSA lower tail
   (p5 3.6° vs 6.3° in the reference) is the intra-cluster floor of the O2I links: 3° in V17,
   6° in 2016. Implemented as an optional `table_version: "2016"` of `shadowing/lsp_coupled`
   and `fading/stochastic_38901` (calibration only; default `"v17"`; tests in
   `tests/validation/test_table_versions.py`).
3. **Angle-spread definition.** Tab. 7.8-2 (TR 38.900 V14.0.0 and TR 38.901 V16.0.0) asks for the "circular angle spread
   definition of TR 25.996", i.e. TR 25.996 Annex A (rms around the power-weighted mean,
   minimized over a common rotation Δ). Our calibration script used the circular standard
   deviation of TR 38.901 eq. A-1, which TR 38.901 cites only for the indoor-factory
   calibration (§7.8.4). For large spreads the two differ (A-1 grows faster), which inflated the ASA upper
   tail. **This was a bug in `validation/calibrate_full.py` and is fixed** (TR 25.996 is now the
   primary metric; `test_annex_a_as_matches_circular_for_small_spreads`). Note: the spec text
   in `docs/specs/calibration.md` (C-4) states the eq. A-1 formula for this metric and should
   be aligned (owned by the standards check).
4. **SF coupling.** The uniform −0.1 dex DS shift comes from serving-cell selection with the
   SF–DS anticorrelation of the LSP vector (−0.5 for O2I, −0.4 LOS/NLOS): the selected (strong)
   links have low DS. With the coupling-gain SF drawn independently of DS/AS
   (`*_sf_indep`, i.e. `shadowing/spatial` for the coupling gain and the fading's own LSP
   generator) the DS matches. Using the LSP vector's SF in the coupling gain is what TR 38.901
   step 4/12 describes, so the default keeps it; the reference companies apparently did not
   (inferred, not stated in R1-165975).
5. **O2I UEs** are part of the reference CDFs (Tab. 7.8-2 uses the Tab. 7.8-1 drop, 80 %
   indoor); their exclusion is not an explanation.

Variant study (config 1, 20 drops each; worst |Δ|/tol / KS, ✓ = C-3 pass):

| campaign | variant | DS | ASA | ZSA | ASA (eq. A-1) |
|---|---|---|---|---|---|
| uma:6:1 | v17 | 0.65 / 0.104 ✗ | 0.98 / 0.050 ✗ | 4.83 / 0.209 ✗ | 1.53 / 0.074 ✗ |
| uma:6:1 | v17_sf_indep | 0.22 / 0.010 ✓ | 1.03 / 0.046 ✗ | 4.76 / 0.213 ✗ | 1.57 / 0.076 ✗ |
| uma:6:1 | 2016 | 0.72 / 0.109 ✗ | 0.62 / 0.086 ✗ | 0.50 / 0.054 ✗ | 1.65 / 0.120 ✗ |
| uma:6:1 | 2016_sf_indep | 0.24 / 0.013 ✓ | 0.33 / 0.033 ✓ | 0.16 / 0.031 ✓ | 1.30 / 0.081 ✗ |
| umi:6:1 | v17 | 0.72 / 0.110 ✗ | 1.36 / 0.075 ✗ | 4.73 / 0.226 ✗ | 1.86 / 0.086 ✗ |
| umi:6:1 | v17_sf_indep | 0.15 / 0.025 ✓ | 1.03 / 0.059 ✗ | 4.63 / 0.220 ✗ | 1.43 / 0.068 ✗ |
| umi:6:1 | 2016 | 0.71 / 0.111 ✗ | 1.08 / 0.060 ✗ | 0.88 / 0.055 ✗ | 1.82 / 0.103 ✗ |
| umi:6:1 | 2016_sf_indep | 0.15 / 0.021 ✓ | 0.53 / 0.031 ✓ | 0.80 / 0.052 ✗ | 1.34 / 0.066 ✗ |
| uma:30:1 | v17 | 0.63 / 0.114 ✗ | 1.06 / 0.065 ✗ | 4.82 / 0.209 ✗ | 1.57 / 0.073 ✗ |
| uma:30:1 | 2016_sf_indep | 0.23 / 0.012 ✓ | 0.24 / 0.028 ✓ | 0.19 / 0.029 ✓ | 1.20 / 0.066 ✗ |
| umi:30:1 | v17 | 0.81 / 0.110 ✗ | 1.35 / 0.077 ✗ | 4.32 / 0.233 ✗ | 1.81 / 0.087 ✗ |
| umi:30:1 | 2016_sf_indep | 0.23 / 0.029 ✓ | 0.48 / 0.031 ✓ | 0.73 / 0.060 ✗ | 1.19 / 0.065 ✗ |

DS is fixed by the SF independence alone; ZSA by the 2016 O2I parameters alone; ASA needs both
plus the TR 25.996 definition (it fails with eq. A-1 in every variant). The remaining UMi ZSA
KS (0.052/0.060, percentiles within tolerance) is small. Slow tests (`VEKTORRAN_SLOW=1`,
3 drops, 1.5× tolerance margin): `test_full_calibration_6ghz_vs_r1_165975` (default model,
the metrics that pass) and `test_full_calibration_6ghz_2016_variant_spreads` (2016 variant,
DS/ASA/ZSA/ASD/ZSD).

## 3. The 0.6 dB SIR offset of the large-scale calibration

The large-scale campaigns pass, but the geometry SIR of UMa and UMi is 0.5–0.7 dB below the
across-company mean around the median at every frequency (the SIR does not depend on the
frequency, the O2I loss or the TX power, so one cause explains all six campaigns).
`validation/sir_offset_study.py` re-runs UMa/UMi 6 GHz (20 drops, 11 400 UEs) changing one
modelling choice at a time; Δ = VektorRAN − R1-165974 mean (dB):

| variant | Tab. 7.8-1 compliant | UMa 6 SIR Δp5 / Δp50 / Δp95 | UMa 6 CG Δp50 | UMi 6 SIR Δp5 / Δp50 / Δp95 | UMi 6 CG Δp50 |
|---|---|---|---|---|---|
| `baseline` | yes | -0.46 / -0.65 / -0.14 | +0.27 | -0.34 / -0.62 / -0.20 | +0.61 |
| `drop_uniform_area` | yes | -0.41 / -0.58 / -0.06 | +0.61 | -0.39 / -0.49 / -0.16 | +0.84 |
| `los_draw_per_link_rng` | no (probe) | -0.46 / -0.62 / -0.13 | +0.44 | -0.33 / -0.46 / -0.10 | +0.68 |
| `sf_off` | no (probe) | -0.35 / -0.48 / -0.09 | -1.04 | -0.53 / -0.24 / -0.04 | -0.68 |
| `sf_iid_links` | yes | -0.37 / -0.64 / -0.09 | +0.47 | -0.42 / -0.61 / -0.06 | +0.54 |
| `sf_inter_site_corr_0.5` | no (probe) | -0.41 / -0.58 / -0.09 | -0.11 | -0.34 / -0.53 / -0.13 | +0.11 |
| `h_ut_fixed_1.5m` | no (probe) | -0.46 / -0.82 / -0.48 | +0.88 | +0.15 / +0.49 / -0.05 | +7.82 |
| `element_amax_sla_20db` | no (probe) | -0.66 / -1.43 / -9.35 | +0.27 | -0.57 / -1.23 / -8.77 | +0.61 |
| `single_element_12deg_tilt` | no (probe) | -2.06 / -3.69 / -3.15 | +0.16 | -1.24 / -2.89 / -4.50 | +5.28 |
| `no_wrap_around` | no (probe) | +0.19 / +0.95 / +0.31 | -0.36 | +0.10 / +0.75 / +0.61 | -0.14 |

Findings:

* The offset is **inside the company spread**: at p50 the 21 companies range over
  7.80…8.90 dB (UMa) and 6.54…7.79 dB (UMi); VektorRAN gives 7.90 / 6.72 dB. At p5 it sits at
  the lower edge (UMa −1.43 vs company minimum −1.35 dB).
* It is **insensitive to every spec-compliant choice** we could identify as ambiguous: UE drop
  per sector vs uniform over the area, LOS and shadowing granularity, spatially correlated vs
  i.i.d. shadowing, 0.5 inter-site SF correlation (all within ±0.15 dB of the baseline).
  Removing the shadowing entirely only reduces it to −0.48 / −0.24 dB.
* It **is** sensitive to the amount of interference from the outer tiers and side lobes
  (non-compliant probes): no wrap-around flips it to +0.95 / +0.75 dB; a 20 dB element
  front-to-back/side-lobe limit or a single element with 12° mechanical tilt make it 1–4 dB
  worse. A 0.6 dB offset corresponds to ~15 % more total interference power.
* The deterministic checks of the pieces involved pass: the 10×1 column gain (calibration.md
  §3.5 table, ±0.01 dB), the wrap-around image selection and the sector convention against the
  independent reference simulator (§1, S2: exact), the UMa/UMi pathloss per link (S3: exact).

Conclusion: no bug was found. A plausible (unverified) explanation is a population effect of the
reference (several companies with slightly less far interference, e.g. fewer wrap images or
radio-distance wrap-around, which Tab. 7.8-1 allows as an option) rather than a VektorRAN
error; the value is kept, documented, and the tolerance test continues to pass. It can only
be settled with per-company curves of companies that document their wrap-around method.

## 4. Open issues

1. **§7.8.2 DS/ASA/ZSA** (§2.1): explained by the 2016 parameter set (O2I) and the SF coupling;
   with `--variant 2016_sf_indep` only UMi ZSA misses KS (by ≤ 0.010). 60/70 GHz and InH not
   yet run. `docs/specs/calibration.md` C-4 should name TR 25.996 Annex A for the §7.8.2 AS.
2. **Aged-CSI BLER without OLLA** (§1.3): VektorRAN's opportunistic schedulers are much more
   sensitive to a 1-slot CQI delay at 30 km/h than the reference. Physically consistent, but
   worth a closer look at how the CQI is quantized per sub-band (2-bit differential) and
   whether a CQI back-off should exist without OLLA.
3. **UEs between the CQI-1 and MCS-0 thresholds** are scheduled at MCS 0 with ~20 % BLER
   (`cqi0_policy` only covers CQI 0). An option "ineligible below MCS-0 threshold" could be added.
4. **SIR offset** (§3): explained as within the company spread, not fixed.
5. The reference comparison is single-seed (210 UEs); tails (p5/p95) have ~±0.5 dB / ±10 %
   sampling uncertainty.
