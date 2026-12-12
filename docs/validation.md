# Validation

This page reports how VektorRAN was checked beyond its unit tests: (1) a black-box comparison
with an independent reference simulator, (2) the TR 38.901 §7.8.2 full calibration against
the 3GPP R1-165975 curves, and (3) the investigation of the ~0.6 dB SIR offset of the §7.8.1 large-scale
calibration. The large-scale calibration itself (all 9 campaigns pass) is documented in
[Calibration reference](calibration_reference.md).

Everything here can be re-run from the repository:

| what | command | outputs |
|---|---|---|
| comparison with the reference simulator | `python validation/compare_translation.py` | `validation/results/<setup>/`, `validation/results/comparison.csv` |
| SIR-offset sensitivity study | `python validation/sir_offset_study.py` | `validation/results/sir_offset/` |
| full calibration (§7.8.2) | `python validation/calibrate_full.py` | `validation/results/full_calibration/` |
| tests | `pytest tests/validation` (`VEKTORRAN_SLOW=1` for the campaign test) | |

The `validation/` folder is not part of the installed package.

## 1. Black-box comparison with a reference simulator

### 1.1 Method

The reference is an independent, private system-level simulator (LTE-style PHY abstraction:
LTE CQI/MCS mapping, its own BLER curves, ITU pedestrian channel traces). It is **not
distributed and not imported**: a small local driver (git-ignored) runs it in a subprocess and
writes CSV files (BS/UE positions, per-link pathloss/antenna gain/LOS flags, per-UE serving cell,
wideband SINR, throughput and BLER). These CSVs are stored under
`validation/results/<setup>/reference/`, so the comparison re-runs without the reference.

VektorRAN then rebuilds the **same geometry** with `deployment: explicit` (the reference BS
and UE positions, sector azimuths and its wrap-around images, via the new
`wrap_offsets_m` parameter) and runs the same schedulers. Large-scale quantities can then be
compared link by link; dynamic quantities (throughput, BLER) are compared per UE and as
distributions (mean, p5, p50, p95, two-sample KS distance).

Common settings: 2 GHz, 5 MHz (25 PRB, 15 kHz), BS 43 dBm (S1: 0 dBm), UE noise figure 9 dB,
CSI every slot with 1 slot delay, full buffer, PF time constant 100 slots, 5 warm-up slots.

| setup | layout | channel | schedulers | checks |
|---|---|---|---|---|
| S1 `s1_awgn_single_cell` | 1 omni BS, 24 UEs at 40 m … 6 km on a line | free space, AWGN | RR | SNR per UE; spectral efficiency vs SNR (link abstraction + CQI/MCS/TBS chain) |
| S2 `s2_hex21_geometry` | 7 sites × 3 sectors (ISD 500 m) in a 1 km × 1 km torus, 210 UEs | free space, AWGN, 3-sector pattern (15 dBi, 65°, 20 dB) | — | per-link coupling gain, wrap-around, association, wideband SINR |
| S3 `s3_hex21_uma_fullbuffer` | as S2 | TR 38.901 UMa LOS probability and pathloss, all UEs outdoor, no shadowing, frequency-selective fading, 30 km/h | RR, PF, Max C/I | per-link pathloss by LOS state, SINR / throughput CDFs, scheduler ordering |
| S4 `s4_hex21_uma_harq_olla` | as S3 | as S3 | PF + HARQ (4 tx) + OLLA (10 % target) | BLER, throughput |

**Mismatches by design** (they are the reason dynamic metrics are compared as distributions,
not to the decimal):

* PHY: the reference uses LTE-style CQI/MCS (4-bit CQI, 64QAM) with its own BLER curves and
  ~8 % RE overhead; VektorRAN uses NR MCS table 1 (64QAM, TS 38.214), its own MIESM BLER
  curves (`analytic-v1`) and 132 RE/PRB (21 % overhead) by default.
* RR: the reference shares the RBs of every slot among *all* attached UEs (including UEs that
  cannot transmit); VektorRAN's RR serves UEs in turn over the full band. Long-run averages are
  comparable, per-slot shares are not.
* Fading: the reference uses ITU Pedestrian-A traces (rms DS ≈ 45 ns); VektorRAN uses TDL-A
  scaled to 45 ns with the same Doppler (`tdl`, `ds_source: fixed`).
* LOS states are drawn independently by each simulator (same probability law), so S3/S4
  geometry SINR differs per UE but not in distribution.
* HARQ: the reference uses 8 processes, feedback after 4 slots; VektorRAN `harq/nr` with
  8 processes, K1 = 4, IR combining.
* The reference has a minimum coupling loss of 70 dB by default; it was set to 0 dB for these runs.
* The reference hexagonal grid in a square torus places sites at y = ±500 m, which coincide
  under the 1 km wrap: ~15 % of the UEs see two *identical* best cells (exact ties). The
  comparison therefore counts the serving cell as "equivalent" when both choices have the same
  coupling gain (±0.01 dB).

### 1.2 Results

**S1 — isolated cell, AWGN.** Per-UE SNR agrees to 0.002–0.02 dB (constant free-space
constant + noise-bandwidth rounding). Spectral efficiency on the resources actually used
(`validation/results/s1_awgn_single_cell/se_vs_snr.csv`, plot `se_vs_snr.png`):

| SNR [dB] | reference | VektorRAN (132 RE/PRB, default) | VektorRAN (155 RE/PRB ≈ reference overhead) |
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
MCS table starts lower than the LTE-style CQI table, and at −6 dB VektorRAN still transmits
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
* **Differences explained by the reference:** it draws the LOS state independently per sector
  link (co-sited sectors agree only ~80 % of the time), while TR 38.901 (and VektorRAN) use one
  state per site–UE pair; this widens its SINR tails (p95 17.9 vs 15.6 dB). Its square torus
  duplicates two sites (exact ties in S2).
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

**Status (6 and 30 GHz, UMa/UMi, configs 1 and 2, 20 drops each): coupling gain, wideband SIR, ASD, ZSD
and all three singular-value metrics pass; DS passes the percentile rule but not KS; ASA and
ZSA fail in their tails.** §7.8.2 is therefore *not* claimed as fully passed.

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
path powers/delays and circular ASD/ASA/ZSD/ZSA (eq. C-4) from the ray powers incl. the LOS ray,
without antenna weighting; config 2: eigenvalues of HᴴH per PRB (= squared singular values,
small scale and antenna only) and their ratio.

Results (20 drops × ~570 UEs, seed 1; `python validation/calibrate_full.py <campaigns> --drops 20
--jobs 4`, which runs the campaigns in parallel processes and merges `summary.csv`; finished
drops are cached in `validation/results/full_calibration/cache/` (not versioned), so an
interrupted run resumes when re-run with the same arguments). VektorRAN / reference mean; "worst" = max over the 5
percentiles of |Δ|/tol (≤ 1 passes):

| campaign | metric | p5 | p50 | p95 | worst | KS | result |
|---|---|---|---|---|---|---|---|
| uma:6:1 | coupling_gain_db | -146.48 / -147.08 | -117.45 / -118.00 | -89.26 / -88.75 | 0.26 | 0.016 | pass |
| uma:6:1 | sir_db | -3.08 / -3.07 | 4.23 / 4.42 | 24.60 / 24.54 | 0.17 | 0.017 | pass |
| uma:6:1 | ds_log10_s | -7.41 / -7.32 | -6.74 / -6.64 | -6.13 / -6.03 | 0.65 | 0.104 | **fail (KS)** |
| uma:6:1 | asd_log10_deg | 0.81 / 0.80 | 1.32 / 1.30 | 1.92 / 1.89 | 0.59 | 0.023 | pass |
| uma:6:1 | asa_log10_deg | 1.43 / 1.50 | 1.78 / 1.80 | 2.04 / 1.98 | 1.53 | 0.074 | **fail** |
| uma:6:1 | zsd_log10_deg | -0.69 / -0.67 | 0.25 / 0.28 | 1.09 / 1.12 | 0.34 | 0.031 | pass |
| uma:6:1 | zsa_log10_deg | 0.56 / 0.80 | 1.05 / 1.11 | 1.57 / 1.58 | 4.83 | 0.210 | **fail** |
| uma:6:2 | coupling_gain_db | -151.35 / -151.36 | -122.58 / -122.92 | -94.27 / -93.48 | 0.28 | 0.009 | pass |
| uma:6:2 | sir_db | -3.63 / -3.70 | 2.82 / 2.93 | 17.80 / 18.05 | 0.27 | 0.009 | pass |
| uma:6:2 | eig_max_db | 3.91 / 3.54 | 10.67 / 10.53 | 16.45 / 16.24 | 0.37 | 0.016 | pass |
| uma:6:2 | eig_min_db | -19.59 / -19.00 | -5.66 / -5.45 | 2.94 / 3.04 | 0.26 | 0.017 | pass |
| uma:6:2 | eig_ratio_db | 6.35 / 6.17 | 16.32 / 15.79 | 30.69 / 30.01 | 0.38 | 0.029 | pass |
| umi:6:1 | coupling_gain_db | -133.11 / -132.35 | -105.73 / -106.18 | -77.99 / -77.44 | 0.35 | 0.017 | pass |
| umi:6:1 | sir_db | -3.35 / -3.47 | 3.52 / 3.46 | 21.31 / 20.96 | 0.13 | 0.011 | pass |
| umi:6:1 | ds_log10_s | -7.77 / -7.59 | -6.83 / -6.72 | -6.22 / -6.12 | 0.72 | 0.110 | **fail (KS)** |
| umi:6:1 | asd_log10_deg | 0.76 / 0.77 | 1.31 / 1.29 | 1.93 / 1.89 | 0.76 | 0.027 | pass |
| umi:6:1 | asa_log10_deg | 1.27 / 1.42 | 1.75 / 1.78 | 2.03 / 1.97 | 1.86 | 0.086 | **fail** |
| umi:6:1 | zsd_log10_deg | -0.58 / -0.59 | -0.08 / -0.06 | 0.67 / 0.69 | 0.14 | 0.019 | pass |
| umi:6:1 | zsa_log10_deg | 0.51 / 0.74 | 0.97 / 1.04 | 1.58 / 1.58 | 4.75 | 0.227 | **fail** |
| umi:6:2 | coupling_gain_db | -136.14 / -135.74 | -109.49 / -109.59 | -82.78 / -82.29 | 0.25 | 0.013 | pass |
| umi:6:2 | sir_db | -3.66 / -3.76 | 2.49 / 2.45 | 16.57 / 16.71 | 0.22 | 0.013 | pass |
| umi:6:2 | eig_max_db | 3.96 / 3.62 | 10.80 / 10.61 | 16.45 / 16.27 | 0.34 | 0.020 | pass |
| umi:6:2 | eig_min_db | -25.69 / -23.43 | -6.74 / -6.43 | 2.73 / 2.77 | 0.56 | 0.027 | pass |
| umi:6:2 | eig_ratio_db | 6.74 / 6.47 | 17.50 / 16.83 | 36.49 / 34.39 | 0.65 | 0.036 | pass |
| uma:30:1 | coupling_gain_db | -167.37 / -167.32 | -136.35 / -137.33 | -104.82 / -104.76 | 0.45 | 0.022 | pass |
| uma:30:1 | sir_db | -3.28 / -3.18 | 3.92 / 4.26 | 24.00 / 23.98 | 0.33 | 0.021 | pass |
| uma:30:1 | ds_log10_s | -7.43 / -7.34 | -6.75 / -6.66 | -6.17 / -6.07 | 0.63 | 0.114 | **fail (KS)** |
| uma:30:1 | asd_log10_deg | 0.81 / 0.81 | 1.31 / 1.30 | 1.92 / 1.89 | 0.65 | 0.022 | pass |
| uma:30:1 | asa_log10_deg | 1.43 / 1.51 | 1.76 / 1.78 | 2.02 / 1.97 | 1.57 | 0.073 | **fail** |
| uma:30:1 | zsd_log10_deg | -0.68 / -0.67 | 0.24 / 0.27 | 1.09 / 1.11 | 0.30 | 0.027 | pass |
| uma:30:1 | zsa_log10_deg | 0.56 / 0.80 | 1.02 / 1.08 | 1.57 / 1.58 | 4.82 | 0.210 | **fail** |
| uma:30:2 | coupling_gain_db | -173.25 / -172.76 | -142.21 / -142.36 | -109.56 / -108.74 | 0.33 | 0.011 | pass |
| uma:30:2 | sir_db | -3.71 / -3.72 | 2.83 / 2.92 | 17.89 / 17.95 | 0.15 | 0.010 | pass |
| uma:30:2 | eig_max_db | 3.67 / 3.55 | 10.52 / 10.43 | 16.31 / 16.16 | 0.15 | 0.012 | pass |
| uma:30:2 | eig_min_db | -20.02 / -19.36 | -5.79 / -5.25 | 2.80 / 3.09 | 0.28 | 0.034 | pass |
| uma:30:2 | eig_ratio_db | 6.30 / 6.08 | 16.28 / 15.55 | 30.90 / 30.06 | 0.34 | 0.043 | pass |
| umi:30:1 | coupling_gain_db | -155.31 / -154.78 | -125.39 / -125.70 | -93.35 / -92.62 | 0.32 | 0.014 | pass |
| umi:30:1 | sir_db | -3.23 / -3.33 | 3.76 / 3.61 | 21.54 / 21.27 | 0.21 | 0.010 | pass |
| umi:30:1 | ds_log10_s | -7.95 / -7.74 | -6.83 / -6.72 | -6.22 / -6.11 | 0.81 | 0.110 | **fail (KS)** |
| umi:30:1 | asd_log10_deg | 0.75 / 0.77 | 1.30 / 1.28 | 1.92 / 1.89 | 0.57 | 0.022 | pass |
| umi:30:1 | asa_log10_deg | 1.24 / 1.40 | 1.75 / 1.78 | 2.03 / 1.98 | 1.81 | 0.087 | **fail** |
| umi:30:1 | zsd_log10_deg | -0.58 / -0.59 | -0.08 / -0.07 | 0.67 / 0.68 | 0.12 | 0.020 | pass |
| umi:30:1 | zsa_log10_deg | 0.51 / 0.72 | 0.96 / 1.03 | 1.57 / 1.58 | 4.32 | 0.234 | **fail** |
| umi:30:2 | coupling_gain_db | -158.37 / -157.94 | -129.18 / -129.36 | -97.56 / -97.22 | 0.19 | 0.015 | pass |
| umi:30:2 | sir_db | -3.51 / -3.66 | 2.65 / 2.63 | 16.84 / 16.75 | 0.19 | 0.009 | pass |
| umi:30:2 | eig_max_db | 3.72 / 3.62 | 10.67 / 10.62 | 16.36 / 16.26 | 0.10 | 0.009 | pass |
| umi:30:2 | eig_min_db | -25.57 / -23.67 | -6.77 / -6.23 | 2.68 / 2.86 | 0.50 | 0.036 | pass |
| umi:30:2 | eig_ratio_db | 6.63 / 6.42 | 17.42 / 16.65 | 36.43 / 34.54 | 0.53 | 0.041 | pass |

Per-campaign CSVs (all percentiles) and `summary.csv` (deltas, tolerances, KS) are in
`validation/results/full_calibration/`. The singular-value metrics of the workbook
("10log10(1st/2nd singular value)") match our eigenvalues of HᴴH in dB (squared singular
values) within 0.4 dB at the median, so the two conventions agree. At 30 GHz the pattern is
the same as at 6 GHz (same metrics pass and fail, with nearly the same deltas). The 60/70 GHz and
InH reference curves are in the CSV but were not run (CPU budget).

**Investigation of the failures.** (a) *Generation is consistent with the tables:* per
propagation state, the realized DS/AS of the serving links reproduce the drawn LSPs (UMa:
O2I DS −6.72 realized vs −6.69 drawn, ASA 1.78 vs 1.78, ZSA 1.06 vs 1.04; NLOS within 0.04;
LOS DS within 0.03), and the LSP generator is unbiased (mean/std of the 7 correlated normals
0 ± 0.02 / 1 ± 0.02 over 30 independent fields). (b) *ZSA lower tail* (p5 3.6° vs 6.3°): it
comes from the O2I links (80 % of UEs), whose lgZSA has σ = 0.43 and an intra-cluster spread
c_ZSA = 3° in the tables we implement; the reference lower tail is much narrower. (c) *ASA
lower tail*: comes from the LOS links, whose realized ASA is ~0.3 dex below the drawn ASA
because of the K-factor LOS ray (eq. 7.5-10 compensation applied). (d) *DS*: a uniform
−0.09…−0.11 dex shift (≈ −20 %) at every percentile, inside the 2s tolerance but with KS ≈ 0.1;
part of it is the −0.5 SF–DS cross-correlation of O2I links combined with serving-cell
selection (selected links have high SF, hence lower DS). No implementation bug was found;
the remaining hypothesis is that the 2016 campaign used earlier versions of some Tab. 7.5-6
parameters (O2I ZSA, DS) or a different spread definition — **not verified**, and left open
(§4). Slow tests: `tests/validation::test_full_calibration_6ghz_vs_r1_165975`
(`VEKTORRAN_SLOW=1`, 3 drops, 1.5× tolerance margin for the sampling noise) assert the metrics that pass.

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

1. **§7.8.2 DS/ASA/ZSA** (§2): ZSA and ASA lower tails fail C-3 and DS fails KS against
   R1-165975 at 6 and 30 GHz; generation reproduces the drawn LSPs, so the cause is suspected in
   parameter versions/definitions (unverified). 60/70 GHz and InH not yet run.
2. **Aged-CSI BLER without OLLA** (§1.3): VektorRAN's opportunistic schedulers are much more
   sensitive to a 1-slot CQI delay at 30 km/h than the reference. Physically consistent, but
   worth a closer look at how the CQI is quantized per sub-band (2-bit differential) and
   whether a CQI back-off should exist without OLLA.
3. **UEs between the CQI-1 and MCS-0 thresholds** are scheduled at MCS 0 with ~20 % BLER
   (`cqi0_policy` only covers CQI 0). An option "ineligible below MCS-0 threshold" could be added.
4. **SIR offset** (§3): explained as within the company spread, not fixed.
5. The reference comparison is single-seed (210 UEs); tails (p5/p95) have ~±0.5 dB / ±10 %
   sampling uncertainty.
