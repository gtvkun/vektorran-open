# Validation

This page reports how VektorRAN was checked beyond its unit tests: (1) a black-box comparison
with an independent reference simulator, (2) the TR 38.901 §7.8.2 full calibration against
the 3GPP R1-165975 curves, and (3) the investigation of the ~0.6 dB SIR offset of the §7.8.1 large-scale
calibration. The large-scale calibration itself (all 9 campaigns pass) is documented in
[Calibration reference](calibration_reference.md). The IMT-2020 spectral-efficiency evaluation
(ITU-R M.2412 / M.2410, with the 3GPP TR 37.910 NR results as reference ranges) has its own page,
[IMT-2020 evaluation](imt2020.md). The cross-simulator layer, a like-for-like comparison with the open-source
5G-LENA (ns-3 `nr`) on its DenseA calibration scenario that anyone can repeat, is in
[Cross-simulator comparison with 5G-LENA](cross_sim_5glena.md).

Versions, sections and official download links of every standard used here, and the reference values as CSV with their source: [Standards used](standards.md) and `validation/reference/`.

Everything here can be re-run from the repository:

| what | command | outputs |
|---|---|---|
| comparison with a reference simulator (needs reference data, see §1.1) | `python validation/compare_reference.py --reference DIR` | `validation/results/<setup>/`, `validation/results/comparison.csv` |
| SIR-offset sensitivity study | `python validation/sir_offset_study.py` | `validation/results/sir_offset/` |
| full calibration (§7.8.2) | `python validation/calibrate_full.py` | `validation/results/full_calibration/` |
| IMT-2020 spectral efficiency (ITU-R M.2412 / M.2410), see [IMT-2020 evaluation](imt2020.md) | `python scripts/imt2020_eval.py` | stdout table, `--json FILE` |
| cross-simulator comparison with 5G-LENA (DenseA), see [Cross-simulator comparison](cross_sim_5glena.md) | `python scripts/cross_sim_5glena.py run/compare`, `scripts/5glena/` | `validation/results/cross_sim_5glena/` |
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

**Status (all 24 campaigns of R1-165975: UMa, UMi, InH × 6/30/60/70 GHz × configs 1 and 2).**
With the default model (TR 38.901 V17 tables, SF of the coupling gain taken from the correlated
LSP vector):

* **UMa and UMi, every frequency:** coupling gain, wideband SIR, ASD, ZSD and the three
  singular-value metrics pass (σ2 misses KS by ≤ 0.010 at 6 GHz and UMi 70 GHz, percentiles within
  tolerance); DS fails KS, ASA and ZSA fail. The cause is explained (§2.1): the 2016 reference
  used the TR 38.900 V14.0.0 O2I parameters and a coupling-gain SF independent of DS/AS. With
  that configuration (`--variant 2016_sf_indep`) DS, ASA, ZSA pass as well, except the UMi ZSA
  lower tail (KS 0.053–0.062, LOS links, §2.1 item 8; UMa 70 GHz SIR misses KS by 0.002). The UMi ZSA
  misses are 0.91–1.15 across-company standard deviations (within the reference spread at 6/70 GHz,
  marginal at 30/60 GHz, §2.1 item 11). The SIR miss is 3.73 standard deviations by that measure,
  but the companies agree so closely (one-company KS 0.014) that the measure is not meaningful
  there; the miss is within the KS sampling noise.
* **InH (open office), every frequency:** with the default V17 model the coupling gain passes
  (InH 30 GHz config 1 marginally fails, worst |Δ|/tol 1.07), SIR fails narrowly at the upper
  tail, DS fails at 6 and 60 GHz, the four angle spreads fail clearly (ASA by 3–5 tolerances) and
  in config 2 σ1 fails its lower tail. The cause is the parameter set: the InH-Office column of
  3GPP TR 38.900 V14.0.0 (2016-06), used by the 2016 campaigns, differs from V17 in most entries
  (§2.1 item 7). With it and an independent coupling-gain SF (`--variant 2016_sf_indep`,
  config 1, 20 drops) coupling gain, SIR, DS, ASD and ASA pass at 6/30/70 GHz and ZSD at
  6/30 GHz (KS-only misses: DS 0.056 at 60 GHz, ZSD 0.081/0.059 at 60/70 GHz; 60 GHz has
  5 companies); ZSA has its percentiles within tolerance but is 0.04–0.07 dex low and fails KS
  (0.14–0.25). In config 2 (10 drops) coupling gain and SIR pass, σ1 passes at 30–70 GHz, σ2 and
  σ1/σ2 fail KS (at 60 GHz also their percentiles, 1.02/1.01). The DS/ZSD KS misses (1.07–1.66
  across-company standard deviations) and the config-2 σ2, σ1/σ2 (1.05–1.84; σ2 depends on the
  reading of Ω_UT,β) are marginal: consistent with the spread between the reference companies, not
  proven by it. ZSA (1.32–2.20, same-sign offset at every frequency) and σ1 at 6 GHz in config 2
  (2.13) remain open (§2.1 item 11).

The default model is unchanged (V17 is the current standard).

**Reference.** 3GPP R1-165975 (Samsung, *"E-mail discussion summary of the full scale
calibration"*, RAN1#85, 19 companies; 16 for InH, 5 for InH 60 GHz), archive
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
`fading/stochastic_38901` at t = 0; Tab. 7.8-1/7.8-2 settings per campaign (20 MHz at 6 GHz,
100 MHz above; 49/44 dBm UMa/UMi at 6 GHz, 35 dBm above, 24 dBm InH; InH open office, 12 sites ×
3 sectors); the Tab. 7.8-2 antennas are built explicitly:

* config 1: BS M=4, N=4, P=2, M_g=1, N_g=2 (0.5λ / 2.5λ, ±45°); port 0 = the 16 +45° elements
  of panel 0 with the column-tilt weights (102° UMa/UMi, 110° InH), no panning;
* config 2: BS M=N=2, P=1, each element one port (H is 2×4);
* UE: X-pol 0°/90° isotropic, orientation Ω_UT,α ~ U[0°, 360°), **Ω_UT,β = 90°**, Ω_UT,γ = 0°
  (Tab. 7.8-2; `--ue-beta`, default 90).

Metrics per serving link: coupling gain from the port-0 RSRP (|H|² over RBs and both UE
antennas, cluster delays and ray phases included), serving cell by max RSRP; wideband SIR
(the 20 strongest links per UE with fading, the rest with their large-scale gain); DS from the
path powers/delays and ASD/ASA/ZSD/ZSA from the ray powers incl. the LOS ray, without antenna
weighting, with the "circular angle spread definition of TR 25.996" that Tab. 7.8-2 prescribes
(TR 25.996 Annex A: power-weighted rms of the wrapped angles, minimized over a common shift Δ,
searched on a 5° grid refined to 0.5°; the circular std of TR 38.901 eq. A-1 is kept as
`*_circ_*` diagnostic columns); config 2: eigenvalues of HᴴH per PRB (= squared singular
values, small scale and antenna only) and their ratio.

Runs: 20 drops for InH config 1 (7200 UEs; it was the first and the cheapest campaign set, run
before the CPU budget of the shared machine forced 10 drops), 10 drops for the other campaigns
(5700 UEs UMa/UMi, 3600 InH), seed 1. With 10 drops a KS value has a sampling noise of about
±0.01, so KS results between 0.04 and 0.06 are not significant either way; `python validation/calibrate_full.py <campaigns> --drops 10 --jobs 2` runs
campaigns in parallel processes and merges `summary.csv`; finished drops are cached in
`validation/results/full_calibration/cache/` (not versioned), so an interrupted run resumes when
re-run with the same arguments. `python validation/calibrate_full.py --report v17` prints the
matrix below from `summary.csv`. `--merge` and `--report` use only the summary rows of the selected
`--ue-beta` (default 90). `--sigma-report VARIANT` lists the KS misses in units of the
across-company spread (§2.1 item 11).

Default model (v17). ✓ = C-3 pass; ✗ a / b = worst |Δ|/tol over p5..p95 (≤ 1 passes) / KS
distance; "✗ ks" = only the KS criterion fails. σ1, σ2 = largest/smallest PRB singular value:

| campaign | CG | SIR | DS | ASD | ASA | ZSD | ZSA | σ1 | σ2 | σ1/σ2 |
|---|---|---|---|---|---|---|---|---|---|---|
| uma:6:1 | ✓ | ✓ | ✗ ks 0.108 | ✓ | ✗ 1.06 / 0.050 | ✓ | ✗ 4.85 / 0.211 |  |  |  |
| uma:30:1 | ✓ | ✓ | ✗ ks 0.112 | ✓ | ✗ 1.16 / 0.071 | ✓ | ✗ 4.87 / 0.213 |  |  |  |
| uma:60:1 | ✓ | ✓ | ✗ ks 0.113 | ✓ | ✗ ks 0.069 | ✓ | ✗ 4.84 / 0.212 |  |  |  |
| uma:70:1 | ✓ | ✓ | ✗ ks 0.075 | ✓ | ✗ 1.18 / 0.069 | ✓ | ✗ 4.85 / 0.211 |  |  |  |
| uma:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.060 | ✓ |
| uma:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:6:1 | ✓ | ✓ | ✗ ks 0.111 | ✓ | ✗ 1.36 / 0.071 | ✓ | ✗ 4.65 / 0.226 |  |  |  |
| umi:30:1 | ✓ | ✓ | ✗ ks 0.115 | ✓ | ✗ 1.24 / 0.076 | ✓ | ✗ 4.27 / 0.232 |  |  |  |
| umi:60:1 | ✓ | ✓ | ✗ ks 0.111 | ✓ | ✗ 1.23 / 0.072 | ✓ | ✗ 3.67 / 0.230 |  |  |  |
| umi:70:1 | ✓ | ✓ | ✗ 1.36 / 0.063 | ✓ | ✗ 1.13 / 0.087 | ✓ | ✗ 3.68 / 0.230 |  |  |  |
| umi:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.057 | ✓ |
| umi:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.055 | ✓ |
| inh:6:1 | ✓ | ✗ 1.50 / 0.064 | ✗ 1.06 / 0.086 | ✗ 1.72 / 0.185 | ✗ 4.03 / 0.463 | ✗ 2.67 / 0.211 | ✗ 1.93 / 0.216 |  |  |  |
| inh:30:1 | ✗ 1.07 / 0.042 | ✗ 1.56 / 0.059 | ✓ | ✗ 1.79 / 0.193 | ✗ 4.62 / 0.381 | ✗ 2.17 / 0.181 | ✗ 1.94 / 0.338 |  |  |  |
| inh:60:1 | ✓ | ✗ 1.41 / 0.053 | ✗ 1.71 / 0.034 | ✗ 1.52 / 0.172 | ✗ 3.23 / 0.313 | ✗ 1.41 / 0.164 | ✗ 1.07 / 0.337 |  |  |  |
| inh:70:1 | ✓ | ✗ 1.20 / 0.058 | ✓ | ✗ 1.71 / 0.196 | ✗ 4.57 / 0.336 | ✗ 1.70 / 0.180 | ✗ 1.63 / 0.429 |  |  |  |
| inh:6:2 | ✓ | ✗ 1.06 / 0.066 |  |  |  |  |  | ✗ 1.24 / 0.132 | ✗ ks 0.086 | ✗ ks 0.111 |
| inh:30:2 | ✓ | ✗ 1.33 / 0.075 |  |  |  |  |  | ✗ 1.51 / 0.117 | ✗ ks 0.072 | ✗ ks 0.067 |
| inh:60:2 | ✓ | ✗ 1.20 / 0.069 |  |  |  |  |  | ✗ 1.74 / 0.093 | ✗ ks 0.090 | ✗ ks 0.065 |
| inh:70:2 | ✓ | ✗ 1.10 / 0.069 |  |  |  |  |  | ✗ 1.25 / 0.106 | ✗ ks 0.073 | ✓ |

Variant `2016_sf_indep` (TR 38.900 V14.0.0 O2I parameters, coupling-gain SF independent of
DS/AS; UMa/UMi configs 1 and 2, 10 drops). For InH the 2016 tables are the TR 38.900 V14.0.0
InH-Office column (§2.1 item 7; config 1 20 drops, config 2 10 drops):

| campaign | CG | SIR | DS | ASD | ASA | ZSD | ZSA | σ1 | σ2 | σ1/σ2 |
|---|---|---|---|---|---|---|---|---|---|---|
| uma:6:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:30:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:60:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:70:1 | ✓ | ✗ ks 0.052 | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |
| uma:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.056 | ✓ |
| uma:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| uma:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:6:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.053 |  |  |  |
| umi:30:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.062 |  |  |  |
| umi:60:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.061 |  |  |  |
| umi:70:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.061 |  |  |  |
| umi:6:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| umi:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ | ✓ |
| inh:6:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.139 |  |  |  |
| inh:30:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.166 |  |  |  |
| inh:60:1 | ✓ | ✓ | ✗ ks 0.056 | ✓ | ✓ | ✗ ks 0.081 | ✗ ks 0.252 |  |  |  |
| inh:70:1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ ks 0.059 | ✗ ks 0.171 |  |  |  |
| inh:6:2 | ✓ | ✓ |  |  |  |  |  | ✗ ks 0.077 | ✗ ks 0.173 | ✗ ks 0.121 |
| inh:30:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.169 | ✗ ks 0.138 |
| inh:60:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ 1.02 / 0.186 | ✗ 1.01 / 0.163 |
| inh:70:2 | ✓ | ✓ |  |  |  |  |  | ✓ | ✗ ks 0.146 | ✗ ks 0.119 |

Variant `2016` for InH (TR 38.900 V14.0.0 InH-Office column with the coupled SF of the LSP
vector; same drops): DS fails KS (0.10–0.14; at 60 GHz also p5, 2.08), ASD/ASA fail KS
(0.05–0.10), ZSA fails, SIR fails narrowly at 6/30 GHz; the SF–DS/AS anticorrelation of the
LSP vector biases the selected serving links, as in UMa/UMi (§2.1 item 4). For InH, too, the
reference matches an independent coupling-gain SF:

| campaign | CG | SIR | DS | ASD | ASA | ZSD | ZSA | σ1 | σ2 | σ1/σ2 |
|---|---|---|---|---|---|---|---|---|---|---|
| inh:6:1 | ✓ | ✗ 1.13 / 0.038 | ✗ ks 0.133 | ✗ ks 0.063 | ✗ ks 0.099 | ✓ | ✗ 1.08 / 0.175 |  |  |  |
| inh:30:1 | ✓ | ✗ 1.11 / 0.036 | ✗ ks 0.127 | ✗ ks 0.072 | ✗ ks 0.102 | ✓ | ✗ ks 0.203 |  |  |  |
| inh:60:1 | ✓ | ✓ | ✗ 2.08 / 0.144 | ✗ ks 0.052 | ✗ ks 0.068 | ✗ ks 0.065 | ✗ 1.07 / 0.290 |  |  |  |
| inh:70:1 | ✓ | ✓ | ✗ ks 0.097 | ✗ ks 0.072 | ✗ ks 0.094 | ✓ | ✗ ks 0.205 |  |  |  |
| inh:6:2 | ✓ | ✗ 1.26 / 0.054 |  |  |  |  |  | ✗ ks 0.085 | ✗ ks 0.134 | ✗ ks 0.088 |
| inh:30:2 | ✓ | ✗ 1.06 / 0.051 |  |  |  |  |  | ✗ ks 0.060 | ✗ ks 0.135 | ✗ ks 0.102 |
| inh:60:2 | ✓ | ✓ |  |  |  |  |  | ✗ 1.18 / 0.049 | ✗ ks 0.151 | ✗ ks 0.126 |
| inh:70:2 | ✓ | ✗ ks 0.051 |  |  |  |  |  | ✗ ks 0.061 | ✗ ks 0.117 | ✗ ks 0.088 |

Per-campaign CSVs (all percentiles) and `summary.csv` (deltas, tolerances, KS, variant, UE
downtilt) are in `validation/results/full_calibration/`. The singular-value metrics of the
workbook ("10log10(1st/2nd singular value)") match our eigenvalues of HᴴH in dB (squared
singular values) within 1 dB at the median, so the two conventions agree.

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
   of UMa/UMi we checked are identical (InH differs, item 7). The ZSA lower tail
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
   primary metric; `test_annex_a_as_matches_circular_for_small_spreads`). `docs/specs/calibration.md`
   (C-4) now states the TR 25.996 Annex A formula; eq. A-1 is (C-4b), diagnostic only.
4. **SF coupling.** The uniform −0.1 dex DS shift comes from serving-cell selection with the
   SF–DS anticorrelation of the LSP vector (−0.5 for O2I, −0.4 LOS/NLOS): the selected (strong)
   links have low DS. With the coupling-gain SF drawn independently of DS/AS
   (`*_sf_indep`, i.e. `shadowing/spatial` for the coupling gain and the fading's own LSP
   generator) the DS matches. Using the LSP vector's SF in the coupling gain is what TR 38.901
   step 4/12 describes, so the default keeps it; the reference companies apparently did not
   (inferred, not stated in R1-165975).
5. **O2I UEs** are part of the reference CDFs (Tab. 7.8-2 uses the Tab. 7.8-1 drop, 80 %
   indoor); their exclusion is not an explanation.
6. **UE orientation (calibration script now follows Tab. 7.8-2 literally).** Tab. 7.8-2 sets
   Ω_UT,β = 90° (also listed in [standards check](standards_check.md), row 7); the script used
   β = 0. With β = 90° in the §7.1.3 rotation (β = downtilt about y') the X-pol pair
   is turned so that a vertically polarized wave from the horizon couples into the 90° element
   (`test_ue_orientation_tab_7_8_2`). The value is ambiguous: Tab. 7.8-1 gives the BS tilt in
   the zenith convention (102° = 12° below the horizon, 90° = horizontal), and if Ω_UT,β = 90°
   follows that convention it means an untilted UE, i.e. β = 0 in the §7.1.3 rotation. The
   coupling gain, SIR and angle spreads do not depend on it (the pair captures the whole
   transverse field; the spreads have no antenna weighting); the singular values do, and the
   evidence is mixed. InH config 2, median σ2: −25.3 dB (β = 0) → −21.6 dB (β = 90°) against
   −19.0 dB in the reference; σ1/σ2 36.5 → 32.7 dB (reference 28.9), i.e. better with 90°.
   UMa/UMi config 2 at 6 GHz: σ2 median −0.2 dB from the reference with β = 0 and +0.9 dB with
   β = 90° (σ1/σ2 +0.5 / −0.6 dB), i.e. σ2 better with 0 (both pass the percentile rule; with
   β = 90° σ2 misses KS by ≤ 0.010). The script uses the literal reading (`--ue-beta`, default
   90; `--ue-beta 0` reproduces the earlier runs); all campaigns were re-run. Only the
   calibration script applies it: the engine's `fading/stochastic_38901` keeps its UE
   orientation β = γ = 0 (bearing only, `ray_base.py`), so simulations are unchanged.
7. **InH angle spreads: the TR 38.900 V14.0.0 InH-Office column.** 98 % of the InH serving links
   are LOS (open office). Our default tables match TR 38.901 V16.0.0/V17 Tab. 7.5-6 Part-2 and
   Tab. 7.5-10 value by value, and the realized spreads of LOS links are 0.12 dex below the drawn
   LSPs because the LOS ray (K ≈ 7 dB) dominates the power-weighted rms (an independent
   re-implementation of steps 5–7 gives the same compression within 0.03 dex). The InH column of
   3GPP TR 38.900 V14.0.0 (2016-06; archive `Specs/archive/38_series/38.900/38900-e00.zip`, read
   as untrusted data), the version of the 2016 campaigns, differs from V17 in almost every entry
   (V14.0.0 / V17, L = log10(1+fc), fc in GHz):
   * LOS: µlgDS −0.01L−7.79 / −0.01L−7.692, σlgDS −0.16L+0.50 / 0.18; µlgASA −0.19L+1.86 /
     −0.19L+1.781, σlgASA 0.12L / 0.12L+0.119; µlgZSA −0.26L+1.21 / −0.26L+1.44, σlgZSA
     −0.04L+0.17 / −0.04L+0.264; µlgZSD −1.43L+2.25 / −1.43L+2.228, σlgZSD 0.13L+0.15 /
     0.13L+0.30; K-factor µ 0.84L+2.12 / 7 dB, σ −0.58L+6.19 / 4 dB (2.8–3.7 dB instead of 7 dB
     at 6–70 GHz); N = 8 / 15 clusters; r_τ 2.15 / 3.6; XPR 15±3 / 11±4 dB; cluster ASD 7° / 5°,
     cluster ASA −6.2L+16.72 / 8°, cluster ZSA −3.85L+10.28 / 9°; ASD 1.60±0.18 and ζ = 6 dB
     unchanged;
   * NLOS: µlgDS −0.28L−7.29 / −0.28L−7.173, σlgDS 0.10L+0.11 / 0.10L+0.055; lgASD 1.49±0.17 /
     1.62±0.25; µlgASA −0.11L+1.80 / −0.11L+1.863, σlgASA 0.12L / 0.12L+0.059; µlgZSA
     −0.15L+1.04 / −0.15L+1.387, σlgZSA −0.09L+0.24 / −0.09L+0.746; lgZSD 1.37±0.38 /
     1.08±0.36; N = 10 / 19; r_τ 1.84 / 3.0; XPR 12±7 / 10±4 dB; cluster ASD 3° / 5°, cluster ASA
     −13.0L+30.53 / 11°, cluster ZSA −3.72L+10.25 / 9°;
   * cross-correlations (DS/ASD/ASA vs SF and the K pairs are identical to V17), LOS: ZSA–SF
     −0.1 (V17 0.3), ZSD–ASD 0.2 (0.5), ZSA–ASD 0.2 (0), ZSD–ASA 0.1 (0), ZSA–ASA 0.3 (0.5),
     ZSD–ZSA 0.2 (0); NLOS: ZSA–SF −0.1 (0), ZSD–DS −0.1 (−0.27), ZSA–DS −0.1 (−0.06), ZSD–ASD
     0.3 (0.35), ZSA–ASD 0.2 (0.23), ZSD–ASA 0.1 (−0.08), ZSA–ASA 0 (0.43), ZSD–ZSA 0.4 (0.42).
     Both matrices are positive definite (smallest eigenvalues 3·10⁻⁴ LOS, 0.22 NLOS). An
     earlier transcription of this work had lost the en-dash minus signs of five cells (LOS
     ASA–SF −0.5, ASD–SF −0.4, DS–SF −0.8; NLOS ASA–SF −0.4, DS–SF −0.5), which made the LOS
     matrix look non-positive-definite; the values were re-read from the document's text pieces
     and all results below were re-run;
   * correlation distances of ZSA/ZSD 3 m (V17: 4 m). V14.0.0 defines the InH column for
     fc > 6 GHz; the fc < 6 GHz → 6 GHz floor is the V17 convention, reused. Identical: pathloss and σ_SF
     (Tab. 7.4.1-1), LOS probability (Tab. 7.4.2-1), ZOD offset 0, the C_φ/C_θ tables, the
     Tab. 7.2-2 layout and the Tab. 7.8-1/7.8-2 InH settings.

   Implemented as part of `table_version: "2016"` (calibration only; default `"v17"` and the
   goldens unchanged; tests in `tests/validation/test_table_versions.py`). **Result: the
   hypothesis is confirmed for DS, ASD, ASA and ZSD, not for ZSA.** With the V14.0.0 InH column
   and an independent coupling-gain SF, DS, ASD and ASA pass C-3 at 6/30/70 GHz (median deltas
   ≤ 0.017 dex), where ASA failed by 3–5 tolerances with V17, and ZSD passes at 6/30 GHz; the
   lower K-factor removes most of the LOS-ray compression. KS-only misses: DS at 60 GHz (0.056),
   ZSD at 60/70 GHz (0.081/0.059; median −0.075/−0.039 dex). **ZSA** remains 0.04–0.07 dex
   below the reference at the median at every frequency: percentiles within tolerance (worst
   0.94), KS 0.14–0.25. Its cause was not identified: the ZOA steps of V14.0.0 (V14.0.0
   numbering: eqs. 7.13–7.17, C_θ^LOS = C_θ·(1.3086 + 0.0339K − 0.0077K² + 0.0002K³), checked
   in the document's equation objects) are the ones implemented. Follow-up in item 11 (the ZSD
   KS at 60/70 GHz and the config-2 σ2, σ1/σ2 are marginal against the company spread; ZSA open).
8. **UMi ZSA (2016 variant).** The remaining miss is the lower tail (p5 0.63 vs 0.74). 69 % of
   the UEs in the lowest ZSA decile are outdoor LOS links (11 % of all UEs; median ZSA 0.67,
   V17 UMi LOS µlgZSA = 0.645 at 6 GHz), i.e. the same LOS-link population as in InH.
9. **InH coupling gain and SIR.** With the 2016 InH column and an independent SF both pass in every
   campaign; with the coupled SF the coupling gain passes everywhere and the SIR misses narrowly
   at 6/30 GHz (config 2: also KS 0.051 at 70 GHz). With the V17 tables and the default coupled SF the coupling gain passes except
   InH 30 GHz (worst 1.07); with an independent SF it passes at every frequency (KS ≤ 0.033) and
   the SIR passes at 60/70 GHz (6/30 GHz: worst 1.0–1.2 at the upper tail). A probe that widens
   ZSD by +0.2 dex does not change the coupling gain, so it is not a consequence of the ZSD
   deviation.
10. **60/70 GHz** behave as 6/30 GHz in UMa/UMi (same metrics pass/fail, same deltas within
    sampling noise); nothing frequency-specific was found. The InH 60 GHz reference has only 5
    companies.
11. **Remaining KS misses of `2016_sf_indep` measured against the spread between companies.**
    The KS criterion compares with the across-company mean CDF. A company whose CDF is shifted by
    one across-company standard deviation s(p50) has, against that mean, KS ≈ s(p50) · 0.8 /
    (x̄(p90) − x̄(p10)) (`ks_one_sigma` in `validation/calibrate_full.py`; `--sigma-report
    2016_sf_indep` prints KS and the ratio KS / this value, written "σ" below). 0.8 / (x̄(p90) −
    x̄(p10)) is the mean CDF density between p10 and p90, not its peak (≈ 22 % lower for a
    Gaussian), so the one-company KS is under-estimated and the ratios are over-stated, i.e.
    conservative. The measure ignores our own sampling noise (10 drops: KS ±0.01) and the small
    company counts (5 at InH 60 GHz), and it is not meaningful where the companies agree more
    closely than that noise: UMa 70 GHz SIR, KS 0.052, is 3.73 σ only because its one-company
    KS is 0.014. **Rule:** ≤ 1 σ = within the reference spread; 1–2 σ = marginal, not settled by
    the spread alone; > 2 σ = open. One-company KS: UMi ZSA 0.054–0.061, InH DS 60 GHz 0.053, InH
    ZSD 60/70 GHz 0.049/0.051, InH σ2 and σ1/σ2 0.086–0.123, InH ZSA 0.063–0.146. Classified:
    * **Within the spread (≤ 1 σ):** UMi ZSA at 6 and 70 GHz (0.91 / 0.99 σ).
    * **Marginal (1–2 σ):** UMi ZSA at 30/60 GHz (1.15 / 1.06 σ), InH DS 60 GHz (1.07 σ), InH ZSD
      70 GHz (1.16 σ) and 60 GHz (1.66 σ, 5 companies; its p50 is 0.007 dex below the lowest
      company, i.e. outside the envelope). At p1–p95 the UMi ZSA, InH DS 60 GHz (except p5, 0.017
      dex below the lowest company) and InH ZSD 70 GHz curves are inside the min–max envelope of
      the companies. The UMi ZSA lower tail is where the companies differ most: s = 0.19/0.11/0.07
      dex at p1/p3/p5 (p1 min–max 0.25–0.79); ours p5 0.626 vs company minimum 0.605. No model
      change; consistent with the reference spread, not proven by it.
    * **Marginal (1–2 σ), InH config 2:** σ2 1.41–1.84 σ, σ1/σ2 1.05–1.62 σ. The companies differ
      by 3.3–4.3 dB at the median (6 GHz min–max −24.0 … −10.3 dB). Both readings of Ω_UT,β (item
      6) are inside that range and bracket the mean: median σ2 −14.7 dB (β = 90°) / −22.2 dB
      (β = 0°) at 6 GHz, reference −19.0 dB; −16.8 / −23.3 dB at 60 GHz, reference −22.3 dB
      (`--ue-beta 0`, 10 drops: 60 GHz then passes σ1 and σ2 and misses σ1/σ2 by KS 0.052; 6 GHz
      σ2 KS 0.173 → 0.115, σ1/σ2 0.121 → 0.141). The mean of the companies lies between the two
      readings, as expected if both were used: **consistent with the reference spread plus the
      Ω_UT,β ambiguity, not proven**; the literal reading stays the default.
    * UMa/UMi config 2 with `2016_sf_indep` (run now, 10 drops): every metric passes except UMa
      6 GHz σ2 (KS 0.056; v17 0.060), within the KS sampling noise.
    * **Open (> 2 σ, or a same-sign offset at every frequency):** InH ZSA, 2.20 σ at 6 GHz and
      1.84 / 1.72 / 1.32 σ at 30/60/70 GHz, always below the reference; InH 6 GHz config 2 σ1
      (KS 0.077 = 2.13 σ; 0.087 with β = 0°). Our ZSA CDF follows the lowest companies (at the
      company minimum at p30–p70 at 6/30/60 GHz). Probes: (a) C_θ^NLOS also for LOS links, i.e.
      without the K-factor correction of eq. 7.5-15 (`fading/stochastic_38901`
      `los_zenith_scaling: false`, `--variant 2016_sf_indep_cnlos`; InH, UMi, UMa 6 GHz config 1,
      10 drops): InH ZSA KS 0.139 → 0.069 but the median overshoots by +0.020 dex, and ZSD, which
      passed, fails (KS 0.029 → 0.095, median +0.055 dex); UMi ZSA KS 0.053 → 0.046 with p5
      unchanged; UMa unchanged. Rejected: no consistent improvement, and eq. 7.14 of V14.0.0
      (checked in the document's equation object) prescribes the correction. (b) A stand-alone
      Monte Carlo of steps 5–7 for an InH LOS link: a cluster ZSA × 1.3 raises only the lower tail
      (+0.036 dex at p5, +0.008 at p95); a +0.06–0.08 dex shift of µlgZSA would reproduce the
      60 GHz offset, but neither is supported by the V14.0.0 text. Settling it needs the
      per-company curves or the drafts before V14.0.0.

Variant study (config 1, 10 drops each, UE downtilt 90°; worst |Δ|/tol / KS, ✓ = C-3 pass):

| campaign | variant | DS | ASA | ZSA | ASA (eq. A-1) |
|---|---|---|---|---|---|
| uma:6:1 | v17 | 0.83 / 0.108 ✗ | 1.06 / 0.050 ✗ | 4.85 / 0.211 ✗ | 1.67 / 0.078 ✗ |
| uma:6:1 | v17_sf_indep | 0.52 / 0.017 ✓ | 1.12 / 0.052 ✗ | 4.73 / 0.213 ✗ | 1.81 / 0.074 ✗ |
| uma:6:1 | 2016 | 0.80 / 0.110 ✗ | 0.60 / 0.082 ✗ | 0.45 / 0.052 ✗ | 1.63 / 0.119 ✗ |
| uma:6:1 | 2016_sf_indep | 0.54 / 0.020 ✓ | 0.36 / 0.034 ✓ | 0.19 / 0.031 ✓ | 1.27 / 0.077 ✗ |
| umi:6:1 | v17 | 0.74 / 0.111 ✗ | 1.36 / 0.071 ✗ | 4.65 / 0.226 ✗ | 1.98 / 0.081 ✗ |
| umi:6:1 | v17_sf_indep | 0.18 / 0.024 ✓ | 1.19 / 0.059 ✗ | 4.67 / 0.225 ✗ | 1.71 / 0.068 ✗ |
| umi:6:1 | 2016 | 0.76 / 0.109 ✗ | 1.27 / 0.066 ✗ | 0.85 / 0.053 ✗ | 1.91 / 0.105 ✗ |
| umi:6:1 | 2016_sf_indep | 0.18 / 0.020 ✓ | 0.68 / 0.031 ✓ | 0.80 / 0.053 ✗ | 1.40 / 0.068 ✗ |
| uma:30:1 | v17 | 0.63 / 0.112 ✗ | 1.16 / 0.071 ✗ | 4.87 / 0.213 ✗ | 1.76 / 0.071 ✗ |
| uma:30:1 | 2016_sf_indep | 0.33 / 0.020 ✓ | 0.25 / 0.036 ✓ | 0.21 / 0.025 ✓ | 1.21 / 0.067 ✗ |
| umi:30:1 | v17 | 0.85 / 0.115 ✗ | 1.24 / 0.076 ✗ | 4.27 / 0.232 ✗ | 1.83 / 0.082 ✗ |
| umi:30:1 | 2016_sf_indep | 0.26 / 0.026 ✓ | 0.60 / 0.034 ✓ | 0.74 / 0.062 ✗ | 1.32 / 0.064 ✗ |
| uma:70:1 | v17 | 0.77 / 0.075 ✗ | 1.18 / 0.069 ✗ | 4.85 / 0.211 ✗ | 1.71 / 0.074 ✗ |
| uma:70:1 | 2016_sf_indep | 0.53 / 0.045 ✓ | 0.44 / 0.038 ✓ | 0.31 / 0.046 ✓ | 1.34 / 0.082 ✗ |
| umi:70:1 | v17 | 1.36 / 0.063 ✗ | 1.13 / 0.087 ✗ | 3.68 / 0.230 ✗ | 1.72 / 0.078 ✗ |
| umi:70:1 | 2016_sf_indep | 0.67 / 0.038 ✓ | 0.35 / 0.042 ✓ | 0.61 / 0.061 ✗ | 1.42 / 0.085 ✗ |

DS is fixed by the SF independence alone; ZSA by the 2016 O2I parameters alone; ASA needs both
plus the TR 25.996 definition (it fails with eq. A-1 in every variant). The remaining UMi ZSA
miss (KS 0.053–0.062, percentiles within tolerance) is the LOS lower tail (item 8). Slow tests
(`VEKTORRAN_SLOW=1`, 3 drops, 1.5× tolerance margin): `test_full_calibration_6ghz_vs_r1_165975`
(default model, the metrics that pass), `test_full_calibration_high_freq_vs_r1_165975` (UMa
70 GHz config 1, UMi 60 GHz config 2), `test_full_calibration_inh_coupling_gain` (InH 6 GHz
config 2) and `test_full_calibration_6ghz_2016_variant_spreads` (2016 variant,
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

1. **§7.8.2** (§2.1): UMa/UMi DS/ASA/ZSA explained by the 2016 parameter set (O2I) and the SF
   coupling; with `--variant 2016_sf_indep` only the UMi ZSA (LOS lower tail) misses KS by
   ≤ 0.012, i.e. 0.91–1.15 across-company standard deviations (§2.1 item 11: within the reference
   spread at 6/70 GHz, marginal at 30/60 GHz). InH: DS/ASD/ASA/ZSD explained by the TR 38.900
   V14.0.0 InH-Office column (§2.1 item 7); the KS misses of DS at 60 GHz, ZSD at 60/70 GHz
   (1.07–1.66) and σ2, σ1/σ2 in config 2 (1.05–1.84; Ω_UT,β ambiguity) are marginal: consistent
   with the company spread, not proven (§2.1 item 11). **Still open: InH ZSA** (0.04–0.07 dex
   low, KS 0.14–0.25 = 1.32–2.20 company standard deviations, same sign at every frequency; the
   C_θ^LOS probe was rejected) and InH 6 GHz config 2 σ1 (KS 0.077 = 2.13). UMa/UMi config 2 with
   `2016_sf_indep`: all pass (UMa 6 GHz σ2 KS 0.056).
2. **Aged-CSI BLER without OLLA** (§1.3): VektorRAN's opportunistic schedulers are much more
   sensitive to a 1-slot CQI delay at 30 km/h than the reference. Physically consistent, but
   worth a closer look at how the CQI is quantized per sub-band (2-bit differential) and
   whether a CQI back-off should exist without OLLA.
3. **UEs between the CQI-1 and MCS-0 thresholds** are scheduled at MCS 0 with ~20 % BLER
   (`cqi0_policy` only covers CQI 0). An option "ineligible below MCS-0 threshold" could be added.
4. **SIR offset** (§3): explained as within the company spread, not fixed.
5. The reference comparison is single-seed (210 UEs); tails (p5/p95) have ~±0.5 dB / ±10 %
   sampling uncertainty.
