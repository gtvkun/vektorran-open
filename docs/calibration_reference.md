# Calibration reference data and results

Public reference numbers used by `scripts/calibrate.py` and `tests/calibration/` (spec:
[calibration](specs/calibration.md)). Every value below comes from a public document cited
next to it. No simulator code or data from any other simulator was used.

Versions, sections and official download links of every standard used here, and the reference values as CSV with their source: [Standards used](standards.md) and `validation/reference/`.

## 1. TR 38.901 §7.8.1 large-scale calibration (3GPP R1-165974)

**Source.** 3GPP TSG RAN WG1 #85 (Nanjing, May 2016), **R1-165974**, Samsung, *"E-mail
discussion summary of the large scale calibration"* (e-mail discussion [85-19]). It has an
attachment `Phase1Calibration_v42_CMCC.xlsx` with the results of 21 companies (20 for InH).
Public download:
<https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip>. TR 38.901 §7.8.1
(V16.1.0 and later) names this contribution as the reference for the large-scale calibration
(done with TR 38.900 V14.0.0).

**Content.** There is one sheet per {UMa, UMi-Street Canyon, Indoor-office} × {6, 30, 70} GHz. For
each company it gives the x value of the empirical CDF at 0, 1, …, 100 % of:

| metric (file) | definition (calibration.md) |
|---|---|
| `coupling_gain_db` | −(coupling loss) of the serving cell, eq. (C-1): G_BS − PL − L_O2I + SF |
| `geometry_sinr_db` | geometry with white noise, eq. (C-2) |
| `geometry_sir_db` | geometry without noise, eq. (C-2) |

**Data file.** `tests/calibration/r1_165974_large_scale.csv` (our own format). For each
(scenario, fc_ghz, metric, percentile 0..100) it holds the across-company `mean`, `std`
(ddof = 1), `min`, `max` and `n` (number of companies). Only these summary statistics are
stored, not the per-company curves. `scripts/calibrate_extract_r1_165974.py` regenerates the
file from the workbook (stdlib only; run it with `python -I`, the workbook is external input).

Reference values (across-company mean ± std, dB), percentiles 5 / 50 / 95:

| campaign | coupling gain | geometry SINR | geometry SIR |
|---|---|---|---|
| UMa 6 GHz | −150.4±1.5 / −120.3±1.3 / −86.0±0.9 | −9.5±1.4 / 5.8±0.3 / 24.7±0.3 | −1.0±0.2 / 8.5±0.3 / 25.5±0.2 |
| UMa 30 GHz | −172.0±1.6 / −140.1±1.3 / −102.0±1.1 | −51.7±1.6 / −19.8±1.4 / 12.8±1.0 | −1.0±0.2 / 8.6±0.3 / 25.6±0.2 |
| UMa 70 GHz | −191.4±1.7 / −156.6±1.4 / −110.7±1.1 | −71.1±1.8 / −36.3±1.5 / 6.5±0.9 | −0.9±0.2 / 8.5±0.3 / 25.6±0.2 |
| UMi 6 GHz | −142.3±1.3 / −112.2±1.5 / −74.8±0.8 | −7.0±1.2 / 5.5±0.5 / 23.9±0.4 | −1.7±0.1 / 7.3±0.3 / 24.9±0.3 |
| UMi 30 GHz | −164.6±1.4 / −132.4±1.5 / −89.3±0.8 | −44.4±1.5 / −12.2±1.6 / 17.5±0.7 | −1.6±0.1 / 7.5±0.3 / 24.9±0.3 |
| UMi 70 GHz | −184.2±1.6 / −149.1±1.7 / −96.8±0.6 | −64.0±1.6 / −28.8±1.9 / 14.4±0.6 | −1.6±0.1 / 7.5±0.3 / 25.0±0.3 |
| InH 6 GHz | −71.1±0.3 / −59.3±0.4 / −45.0±0.4 | −4.4±0.1 / 3.0±0.3 / 17.9±0.3 | ≈ SINR (interference-limited) |
| InH 30 GHz | −85.0±0.3 / −73.3±0.4 / −59.1±0.5 | −4.3±0.1 / 3.1±0.3 / 18.0±0.3 | ≈ SINR |
| InH 70 GHz | −92.4±0.3 / −80.7±0.3 / −66.4±0.3 | −4.3±0.1 / 3.1±0.3 / 18.0±0.3 | ≈ SINR |

**Settings (Tab. 7.8-1, as in `scripts/calibrate.py`).**
- UMa/UMi: 19 sites × 3 sectors with wrap-around, 10 UEs per sector, 80 % indoor (TR 36.873
  floors), O2I 50 % low-loss / 50 % high-loss.
- InH: 12 sites × 3 sectors, UEs uniform, **open office** (LOS probability eq. P-25; the
  mixed-office default of `los/tr38901` gives 5–11 dB lower coupling gain and fails).
- BS antenna: 10×1 column (d_V = 0.5λ), electrical tilt 102° (UMa/UMi) or 110° (InH).
  TX power: 49 / 44 dBm at 6 GHz (UMa / UMi), 35 dBm at 30/70 GHz, 24 dBm InH. Bandwidth:
  20 MHz at 6 GHz, 100 MHz above.
- UE: isotropic, NF 9 dB. No fast fading. Serving cell = maximum coupling gain (0 dB margin).
- 20 drops (11 400 UEs for UMa/UMi, 7 200 for InH).

**Acceptance (calibration.md C-3).** |Δ(p)| ≤ max(1 dB, 2·s(p)) at p = 5, 10, 50, 90, 95 %, and a
KS distance ≤ 0.05 to the mean reference CDF (piecewise linear through the 1..99 % mean
percentiles).

### 1.1 Results (VektorRAN, 20 drops, seed 1): **all 9 campaigns pass**

Δ = VR − reference mean (dB) at p5 / p50 / p95. The largest |Δ| over all five percentiles and
the KS distance are in the last two columns.

| campaign | coupling gain Δ | SINR Δ | SIR Δ | max \|Δ\| (tol) | max KS |
|---|---|---|---|---|---|
| UMa 6 | +0.2 / +0.3 / +0.2 | −0.1 / −0.3 / −0.2 | −0.5 / −0.6 / −0.1 | 0.6 (1.0) | 0.030 |
| UMa 30 | +0.1 / +0.3 / +0.2 | −0.2 / +0.1 / +0.2 | −0.5 / −0.7 / −0.1 | 0.8 (2.4) | 0.032 |
| UMa 70 | +0.1 / +0.3 / −0.5 | −0.2 / −0.0 / −0.3 | −0.5 / −0.6 / −0.1 | 0.6 (1.0) | 0.032 |
| UMi 6 | +0.0 / +0.6 / +0.4 | −0.1 / −0.3 / −0.1 | −0.3 / −0.6 / −0.2 | 0.9 (2.0) | 0.027 |
| UMi 30 | +0.1 / +0.7 / +0.2 | −0.2 / +0.4 / −0.3 | −0.3 / −0.7 / −0.2 | 0.7 (1.0) | 0.030 |
| UMi 70 | +0.1 / +0.6 / −0.2 | −0.2 / +0.3 / −0.6 | −0.3 / −0.6 / −0.2 | 0.6 (1.0) | 0.030 |
| InH 6 | +0.2 / +0.2 / +0.3 | −0.0 / −0.0 / +0.3 | −0.0 / −0.0 / +0.3 | 0.3 (1.0) | 0.012 |
| InH 30 | +0.2 / +0.2 / +0.4 | −0.1 / −0.1 / +0.3 | −0.0 / −0.1 / +0.3 | 0.4 (1.0) | 0.010 |
| InH 70 | +0.1 / +0.2 / +0.3 | −0.0 / −0.1 / +0.3 | −0.0 / −0.1 / +0.3 | 0.3 (1.0) | 0.010 |

Observation: the UMa/UMi SIR runs about 0.5–0.7 dB below the reference mean around the median.
That is inside the tolerance, but it is systematic. It stays inside the spread of the 21
companies (UMa 6 GHz p50: reference min 7.80 dB, ours 7.90 dB) and does not move with any
Tab. 7.8-1-compliant modelling choice we tried (UE drop method, LOS and SF granularity,
inter-site SF correlation); only interference-changing, non-compliant variants move it. The
sensitivity study is in [Validation §3](validation.md#3-the-06-db-sir-offset-of-the-large-scale-calibration).

Reproduce: `python scripts/calibrate.py` (about 1 min per campaign), or
`VEKTORRAN_SLOW=1 pytest tests/calibration`. The fast tests in `tests/calibration` (reference
file, T1 noise, comparison helper, a one-drop UMa smoke run) always run.

### 1.2 TR 38.901 §7.8.2 full calibration (3GPP R1-165975)

**Source.** 3GPP TSG RAN WG1 #85 (Nanjing, May 2016), **R1-165975**, Samsung, *"E-mail
discussion summary of the full scale calibration"* (e-mail discussion [85-20], 19 companies).
Public download:
<https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip>
(23.2 MB), attachments `Phase2Config1Calibration_v35_CMCC.xlsx` (BS antenna config 1) and
`Phase2Config2Calibration_v28_CMCC.xlsx` (config 2). One sheet per scenario/frequency (UMi,
UMa, InH × 6/30/60/70 GHz); per company the CDF x value at 0..100 % of: coupling loss (given
as coupling gain, dB), wideband SIR (dB), and for config 1 DS (ns) and ASD/ZSD/ASA/ZSA
(degrees), for config 2 10log10 of the 1st and 2nd singular value and of their ratio.
Companies per sheet: 19 (UMa/UMi), 16 (InH; 5 at 60 GHz); some metrics have 18.

**Reduction.** `python -I scripts/calibrate_extract_r1_165975.py <config1.xlsx> <config2.xlsx>
tests/calibration/r1_165975_full.csv` (standard library only; the workbooks are treated as
untrusted data, no macros). Output columns: scenario, fc_ghz, config, metric, percentile, mean,
std (ddof 1), min, max, n. DS/AS are converted to log10(s)/log10(deg) per company before
averaging. Results and pass/fail: [Validation §2](validation.md#2-full-calibration-tr-38901-782).

**Parameter version.** The 2016 campaigns used TR 38.900 V14.0.0 (3GPP archive
`Specs/archive/38_series/38.900/38900-e00.zip`, dated 2016-06), whose UMa/UMi O2I column
(cluster ASA/ZSA and cross-correlations) and whole InH-Office column (LSP statistics, K-factor,
ZSD, cross-correlations, cluster parameters; pathloss and LOS probability are identical) differ
from the TR 38.901 V17 tables; VektorRAN offers it as
`table_version: "2016"` for calibration only, see
[Validation §2.1](validation.md#21-investigation-of-the-dsasazsa-failures). The §7.8.2 angle
spreads use the TR 25.996 Annex A definition (3GPP archive `Specs/archive/25_series/25.996/`).

**Settings and results (summary).** Tab. 7.8-2 on top of Tab. 7.8-1: config 1 (4×4×2 X-pol,
2 panels, port 0 = 16 +45° elements with the large-scale downtilt) or config 2 (2×2 vertical,
one port per element); UE X-pol 0°/90° isotropic, Ω_UT,α random, Ω_UT,β = 90°, Ω_UT,γ = 0°
(applied in the calibration script only, see [Validation §2.1](validation.md#21-investigation-of-the-dsasazsa-failures));
serving cell by port-0 RSRP; 60 GHz uses the 30/70 GHz settings (100 MHz, 35 dBm). All 24
campaigns were run (10–20 drops). Default model: UMa/UMi pass coupling gain, SIR, ASD and ZSD at
6/30/60/70 GHz, and the singular values except σ2, which misses KS narrowly at UMa 6 GHz (0.060),
UMi 6 GHz (0.057) and UMi 70 GHz (0.055) with the percentiles within tolerance; DS/ASA/ZSA need
the 2016 parameter set with an independent coupling-gain SF (then UMi ZSA misses KS, 0.053–0.062,
and UMa 70 GHz SIR misses KS, 0.052); InH passes the coupling gain except InH 30 GHz config 1
(worst |Δ|/tol 1.07), but not the angle spreads; with the TR 38.900 V14.0.0 InH column and an
independent coupling-gain SF the InH coupling gain, SIR, DS, ASD, ASA and ZSD pass (KS-only
misses: DS at 60 GHz, ZSD at 60/70 GHz), ZSA stays 0.04–0.07 dex low (percentiles within
tolerance, KS 0.14–0.25)
and σ2, σ1/σ2 miss KS in config 2.
Full tables: [Validation §2](validation.md#2-full-calibration-tr-38901-782).

## 2. ITU-R M.2410-0 minimum requirements (eMBB)

Source: Report ITU-R M.2410-0 (11/2017), *"Minimum requirements related to technical
performance for IMT-2020 radio interface(s)"*, §4.2–4.6, Tables 1–2,
<https://www.itu.int/pub/R-REP-M.2410-2017>. Checked against the official PDF; the values in
calibration.md §6 are confirmed.

| quantity | Indoor Hotspot-eMBB | Dense Urban-eMBB (macro layer) | Rural-eMBB |
|---|---|---|---|
| 5th percentile user SE, DL / UL [bit/s/Hz] (Tab. 1) | 0.3 / 0.21 | 0.225 / 0.15 | 0.12 / 0.045 (not for LMLC) |
| average SE, DL / UL [bit/s/Hz/TRxP] (Tab. 2) | 9 / 6.75 | 7.8 / 5.4 | 3.3 / 1.6 (also LMLC) |

Other values in the same report: peak SE 30 (DL) / 15 (UL) bit/s/Hz (§4.2); user experienced
data rate 100 / 50 Mbit/s in Dense Urban (§4.3); area traffic capacity 10 Mbit/s/m² in InH DL
(§4.6); normalized traffic channel link data rate 1.5 (InH, 10 km/h), 1.12 (DU, 30 km/h), 0.8
(Rural, 120 km/h), 0.45 (Rural, 500 km/h) bit/s/Hz (Tab. 4).

ITU-R M.2412-0 sets the evaluation configurations (test environments, antennas, bandwidths)
but gives no reference CDFs. These requirements need a full system-level run (PHY/MAC) and
are not part of the large-scale calibration. The full-buffer evaluation against these
requirements, with the 3GPP TR 37.910 NR results as reference ranges, is on the
[IMT-2020 evaluation](imt2020.md) page.
