# Specification — Calibration and validation (TR 38.901 §7.8 and ITU-R M.2412)

Status: specification for implementation (clean-room). Sources: 3GPP TR 38.901 v17.0.0 §7.8 (Tab. 7.8-1 to 7.8-5);
3GPP contributions R1-165974 (large-scale calibration results), R1-165975 (full calibration),
R1-1700990 (additional components) — **reference curves are not included here; they must be obtained from the public
3GPP server: `tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip`, `TSGR1_85/Docs/R1-165975.zip` and
`TSGR1_AH/NR_AH_1701/Docs/R1-1700990.zip`. The company CDFs come in attached `.xlsx` spreadsheets, so no
digitization is needed** (checked); ITU-R M.2412-0 and M.2410-0.

## 1. Purpose

Define the campaigns, metrics, post-processing procedures and acceptance criteria with which VektorRAN validates the
channel components (`deployment`, `los`, `pathloss`, `shadowing`, `antenna`, `fading`) and, later, the complete
system. A passed campaign promotes the components to `status: validated` in the `ComponentCard`.

Three levels:
1. **Unit/numeric tests** (each spec, "Test cases" section) — deterministic.
2. **3GPP calibration** (this document §3–5): CDFs compared with the reference curves of the 3GPP companies.
3. **IMT-2020 evaluation** (§6): M.2412/M.2410 system-level metrics (depends on PHY/MAC).

## 2. Interface (calibration tool)

It is not a component `kind`; it is a `vektorran.calibration` package + a CLI command:
```
vektor calibrate <campaign> [--drops N] [--seed S] [--out dir]
campaigns: 38901_large_scale_{uma,umi,inh}_{6,30,70}ghz, 38901_full_{uma,umi,inh}_{6,30,60,70}ghz[_cfg1|_cfg2],
           38901_o2_absorption, 38901_large_bw_array, 38901_spatial_consistency
```
Output: `xarray.Dataset` with per-UE samples (coupling loss, geometry, DS, ASD, ZSD, ASA, ZSA, singular values),
empirical CDFs, a report (`report.html`/`.md`) overlaid on the reference curves, and a verdict per metric.
Reference curves live in `calibration/reference/<campaign>/<metric>.csv` (columns `x, cdf, source`).

## 3. Large-scale calibration (TR 38.901 §7.8.1, Tab. 7.8-1)

### 3.1 Configuration (Tab. 7.8-1)

| Parameter | Value |
|---|---|
| Scenarios | UMa, UMi-Street Canyon, Indoor-office (open office) |
| Sectorization | 3 sectors per site: 30°, 150°, 270° |
| BS antenna | M_g = N_g = 1; (M, N, P) = (10, 1, 1), d_V = 0.5λ |
| Mapping | the 10 elements → 1 CRS port |
| Electrical downtilt | 102° (UMa, UMi), 110° (indoor) |
| Virtualization | DFT precoding per TR 36.897 with panning and tilting (= weights (A-12) of `antenna.md`) |
| BS power | 6 GHz: 44 dBm (UMi), 49 dBm (UMa); 30 and 70 GHz: 35 dBm (UMa, UMi); indoor: 24 dBm (all) |
| Bandwidth | 20 MHz (6 GHz); 100 MHz (30 and 70 GHz) |
| UT antenna | 1 element, vertical polarization, isotropic |
| Handover margin | 0 dB |
| UT distribution | TR 36.873 for UMa/UMi (3D dropping); uniform indoor, min d2D 0 m |
| Association | by pathloss considering the LOS angle (i.e. coupling loss including the antenna gain in the LOS direction) |
| UT noise figure | 9 dB |
| Fast fading | not modelled |
| O2I | 50 % low-loss, 50 % high-loss |
| fc | 6, 30, 70 GHz |
| Wrap-around | geographic (mandatory); radio distance (optional) |
| Metrics | (1) coupling loss of the serving cell; (2) geometry (with and without white noise) |

Other scenario parameters: `deployment.md` §3.2 (ISD 500/200 m, h_BS 25/10/3 m, 80 % indoor, UE 3 km/h).

### 3.2 Metric definitions

For UE u and cell c (without fast fading):
$$CL_{c,u}\,[\text{dB}] = PL_{c,u} + L_{\text{O2I},u} - SF_{c,u} - G_{\text{BS},c}(\theta_{\text{LOS,ZOD}},\phi_{\text{LOS,AOD}}) - G_{\text{UT}} \tag{C-1}$$
(positive coupling loss = loss; G in dBi from `antenna.gain_db` with tilt weights; G_UT = 0 dBi.)
Serving cell: $c^\*(u) = \arg\min_c CL_{c,u}$ (0 dB margin) — metric (1) = CDF of $CL_{c^\*,u}$.
Received power: $P_{c,u} = P_\text{tx,c} - CL_{c,u}$ [dBm], P_tx = total cell power (Tab. 7.8-1).
Noise: $N = -174 + 10\log_{10}B + NF$ [dBm] (20 MHz: −91.99 dBm; 100 MHz: −85.00 dBm).
Geometry (DL wideband SINR, all cells transmitting at full power):
$$G_u = \frac{P_{c^\*,u}}{\sum_{c\ne c^\*}P_{c,u} + N}\ \text{(with noise)},\qquad G_u^\text{SIR} = \frac{P_{c^\*,u}}{\sum_{c\ne c^\*}P_{c,u}}\ \text{(without noise)} \tag{C-2}$$
(sums in linear scale, over all C cells with the closest wrap-around images.)

### 3.3 Procedure
1. For each campaign: N_drops ≥ 20 drops (independent seeds), 10 UEs per cell (57 cells → 570 UEs/drop;
   ≥ 11 400 samples/metric). Checked: R1-165974/R1-165975 and TR 38.901 §7.8 do not fix the number of drops
   (each company chose its own), so the value above is a project decision.
2. Per drop: `deployment.place` → LOS → pathloss (UMa: draw of h_E) → O2I → shadowing (no coupled LSPs) →
   antenna gains → CL, geometry.
3. Aggregate all the samples; empirical CDF; percentiles 5, 10, 50, 90, 95.

### 3.4 Acceptance criteria (project decision)
Checked: 3GPP defines no numeric pass criterion. R1-165974/R1-165975 only overlay the CDFs of 19 companies. The
criterion below is ours.
For each metric: let $\bar F_\text{ref}^{-1}(p)$ be the mean of the company curves and $s(p)$ the spread between them
at percentile p. Accept if, for p ∈ {0.05, 0.10, 0.50, 0.90, 0.95}:
$$|F_\text{VR}^{-1}(p) - \bar F_\text{ref}^{-1}(p)| \le \max(1\ \text{dB},\ 2s(p)) \tag{C-3}$$
and the KS distance between the CDFs is ≤ 0.05. Failure at ≥ 1 percentile → report with a diagnosis (compare
sub-metrics: LOS fraction, indoor fraction, CL per state).

### 3.5 Deterministic sanity tests (before the curves)

UMa 6 GHz, outdoor LOS UE at the sector boresight azimuth, h_UT = 1.5 m, no SF/O2I, antenna of Tab. 7.8-1
(θ_ZOD = 90° + atan(23.5/d2D); G_BS from `antenna.md` (A-13)):

| d2D [m] | θ_ZOD [°] | PL_LOS [dB] | G_BS [dBi] | CL [dB] |
|---|---|---|---|---|
| 50 | 115.174 | 81.89 | −5.651 | 87.54 |
| 100 | 103.225 | 87.82 | 17.349 | 70.47 |
| 200 | 96.702 | 94.25 | 14.696 | 79.56 |
| 300 | 94.479 | 98.09 | 10.824 | 87.26 |
| 500 | 92.691 | 102.95 | 5.216 | 97.74 |

(d'_BP at 6 GHz, h_E = 1: 960 m. It illustrates the effect of the narrow vertical lobe of the 10-element column.)

Expected qualitative properties (automatic check):
- geometry with noise ≤ SIR for every UE;
- 30/70 GHz: larger CL (≈ +20log10(30/6) = +13.98 dB in the LOS pathloss for d < d'_BP) and noise-dominated geometry
  (P_tx 35 dBm and N = −85 dBm);
- fraction of UEs served per cell ≈ 1/57 (± 20 %, wrap-around working);
- mean LOS fraction (outdoor) consistent with ∫Pr_LOS over the distance distribution.

## 4. Full calibration (TR 38.901 §7.8.2, Tab. 7.8-2)

### 4.1 Configuration (in addition to Tab. 7.8-1)

| Parameter | Value |
|---|---|
| fc / bandwidth | 6 GHz / 20 MHz; 30, 60, 70 GHz / 100 MHz |
| BS power | 6 GHz: 44 dBm (UMi), 49 dBm (UMa); 30/60/70 GHz: 35 dBm (UMa/UMi); indoor 24 dBm |
| BS antenna config. 1 | M = 4, N = 4, P = 2, M_g = 1, N_g = 2, d_H = d_V = 0.5λ, d_g,H = d_g,V = 2.5λ; X-pol ±45°; metrics 1), 2), 3) |
| Mapping config. 1 | all 16 elements of each polarization of each panel → 1 CRS port; panning (0,0)°; same downtilts as Tab. 7.8-1 |
| BS antenna config. 2 | M_g = N_g = 1, M = N = 2, P = 1; each element = 1 CRS port; metrics 1), 2), 4) |
| UT antenna | M_g = N_g = 1, M = N = 1, P = 2, X-pol (0°/+90°), isotropic pattern |
| Association | RSRP (formula) of CRS port 0 |
| Polarization | model 2 (TR 36.873) = `pol_model=2` |
| UT orientation | Ω_UT,α ~ U[0°, 360°], Ω_UT,β = 90°, Ω_UT,γ = 0° (checked in Tab. 7.8-2 of V17.0.0; apply literally through the rotation of §7.1.3, without reinterpreting) |

### 4.2 Metrics (Tab. 7.8-2)
1) Coupling loss of the serving cell (C-1, but with RSRP: mean of |H|² over ports/RBs of port 0 including fading);
2) Wideband SIR before the receiver, without noise: $\sum$ of the mean powers per cell, as (C-2) without N;
3) CDF of DS and of AS (ASD, ZSD, ASA, ZSA) of the serving cell, **circular definition of TR 25.996 Annex A**
   (the one Tab. 7.8-2 requires: power-weighted rms of $\theta_{n,m}(\Delta)=\bmod(\phi_{n,m}+\Delta+\pi,2\pi)-\pi$,
   minimized over the shift Δ). This is the primary metric in `validation/calibrate_full.py`. The TR 38.901 eq. (A-1)
   form below is kept only as the diagnostic column `*_circ_*`; it over-estimates the ASA upper tail (see `docs/validation.md`).
   TR 25.996 Annex A (P_{n,m} normalized to sum 1):
$$\mu_\theta(\Delta)=\sum_{n,m}P_{n,m}\,\theta_{n,m}(\Delta),\qquad
AS=\min_{\Delta}\sqrt{\sum_{n,m}P_{n,m}\big(\bmod(\theta_{n,m}(\Delta)-\mu_\theta(\Delta)+\pi,2\pi)-\pi\big)^2} \tag{C-4}$$
   and the diagnostic forms:
$$AS_{A\text{-}1} = \sqrt{-2\ln\left|\frac{\sum_{n,m}P_{n,m}e^{j\phi_{n,m}}}{\sum_{n,m}P_{n,m}}\right|}\ [\text{rad}],\qquad
DS = \sqrt{\frac{\sum_p P_p\tau_p^2}{\sum_p P_p} - \left(\frac{\sum_p P_p\tau_p}{\sum_p P_p}\right)^2} \tag{C-4b}$$
   (P_{n,m} = ray power; in LOS it includes the LOS ray with K_R/(K_R+1) and the NLOS rays scaled by 1/(K_R+1);
   DS over the paths of (F-15/F-17) in `fading.md`.)
4) CDF (in 10log10) of the largest and smallest singular value per PRB (eigenvalues of the mean covariance matrix in
   the PRB, $\mathbf R_\text{PRB} = \frac{1}{N_{sc}}\sum_{k\in\text{PRB}}\mathbf H_k^H\mathbf H_k$), and of their
   ratio, for the serving cell, at t = 0 (config. 2: 2×4 H with an X-pol UT).

### 4.3 Procedure and acceptance
As §3.3–3.4, with `fading=stochastic_38901` and coupled LSPs (`shadowing=lsp_coupled`). Tolerance of (C-3) for DS
and AS: compare in log10 — |Δ log10| ≤ max(0.05, 2s).

## 5. Additional components (TR 38.901 §7.8.3, Tab. 7.8-3/4/5) — phase 2

| Campaign | Scenario / fc | BS antenna | Metrics |
|---|---|---|---|
| O2 absorption (Tab. 7.8-3) | UMi, 60 GHz | M=4, N=4, P=2, M_g=1, N_g=2, 0.5λ / 2.5λ | CL CDF; wideband SINR (port-0 RSRP); DS CDF |
| Large bandwidth / large array (Tab. 7.8-4) | UMi, 30 GHz, 2 GHz bandwidth | M=8, N=8, P=2, M_g=1, N_g=4, 0.5λ / 4λ; N_MPC = 40 rays | CL CDF; wideband SINR; CDF of the largest singular value per PRB |
| Spatial consistency (Tab. 7.8-5) | UMi, 30 GHz | M=4, N=4, P=2, N_g=2 | Config1 (indoor UEs, 1st floor, static, pairs per distance range 1/2/10 m): CL, SINR, correlation of the delay and AOA of the 3rd cluster, correlation of the LOS state, correlation of the response (subcarrier 1, port 0); Config2 (outdoor, 30 km/h, random direction): CL, SINR, CDFs of the mean rates of change (standard deviation per 100 ms) of the power, delay [ns] and AOA [°] of the 3rd cluster |

Correlation coefficient (Tab. 7.8-5 note 1): real
$\rho = \frac{E[XY]-E[X]E[Y]}{\sqrt{E[X^2]-E[X]^2}\sqrt{E[Y^2]-E[Y]^2}}$; complex
$\rho = \left|\frac{E[XY^\*]-E[X]E[Y]^\*}{\sqrt{E[XX^\*]-E[X]E[X]^\*}\sqrt{E[YY^\*]-E[Y]E[Y]^\*}}\right|$. (C-5)

## 6. IMT-2020 evaluation (ITU-R M.2412 / M.2410) — values checked (M.2410-0 Tab. 1 and 2; M.2412-0 Tab. 5)

Environments: `deployment.md` §3.3. System-level metrics (M.2410 §4; procedures M.2412 §7):
- Average spectral efficiency per TRxP: $SE_\text{avg} = \frac{\sum_u R_u}{N_\text{TRxP}\cdot W}$ [bit/s/Hz/TRxP] (R_u =
  bits correctly received per UE / total time).
- 5th-percentile user spectral efficiency: 5th percentile of the CDF of $R_u/W$ [bit/s/Hz].
- Area traffic capacity: $SE_\text{avg}\cdot W\cdot \rho_\text{TRxP}$ [bit/s/m²].
- M.2410 minimum requirements (full buffer), DL/UL: average InH 9 / 6.75, Dense Urban 7.8 / 5.4, Rural 3.3 / 1.6
  bit/s/Hz/TRxP; 5th percentile InH 0.3 / 0.21, Dense Urban 0.225 / 0.15, Rural 0.12 / 0.045 bit/s/Hz — checked
  (M.2410-0 §4.4 Tab. 1 and §4.5 Tab. 2). Dense Urban applies to the macro layer. The Rural 5th percentile does not
  apply to the LMLC config. The Rural average must be met in config. C (ISD 6000 m) and in one of the configs. with
  ISD 1732 m (M.2412-0 §8.4).
- Cross-reference of results: 3GPP TR 37.910 (5G NR self-evaluation for IMT-2020) — use it as a plausibility range
  (not as a pass criterion for the channel).

## 7. Test cases (of the tooling itself)

| # | Test | Expected |
|---|---|---|
| T1 | noise | B = 20 MHz, NF = 9 → N = −91.990 dBm; 100 MHz → −85.000 dBm |
| T2 | deterministic CL | table §3.5 (±0.01 dB) |
| T3 | geometry, 2-cell toy | P_serv = −60 dBm, 1 interferer −70 dBm, N = −91.99 → G = 9.973 dB; SIR = 10.000 dB |
| T4 | circular AS | 2 equal-power rays at ±10° → AS = √(−2 ln cos 10°) = 0.17498 rad = 10.026°; single ray → 0 |
| T5 | DS | 2 equal paths at 0 and 100 ns → 50 ns; normalized TDL-A → 1.0001 (unit) |
| T6 | CDF/percentiles | for U(0,1) samples of size 10⁵: p50 = 0.5 ± 0.005 |
| T7 | correlation (C-5) | X = Y → 1; independent X, Y (10⁵) → \|ρ\| < 0.01 |
| T8 | PRB singular values | H = I₂ → largest = smallest = 0 dB, ratio 0 dB; H = diag(2,1) → 6.02 dB, 0 dB, 6.02 dB |
| T9 | reproducibility | `vektor calibrate` with the same seed → identical CDFs; provenance record (resolved config, versions, seeds, hash) |

## 8. References
1. 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901 V17.0.0, 2022-04), §7.8.1–7.8.3, Tab. 7.8-1 to 7.8-5; Annex A.
2. 3GPP R1-165974, Samsung, "E-mail discussion summary of the large scale calibration", RAN1#85, Nanjing, May 2016
   (attachment `Phase1Calibration_v42_CMCC.xlsx`) — checked (the previous version of this spec said RAN1#86).
3. 3GPP R1-165975, Samsung, "E-mail discussion summary of the full scale calibration", RAN1#85, Nanjing, May 2016
   (attachments `Phase2Config1Calibration_v35_CMCC.xlsx`, `Phase2Config2Calibration_v28_CMCC.xlsx`) — checked.
4. 3GPP R1-1700990, Samsung, "e-mail discussion summary [87-35] on additional feature calibration", RAN1 NR Ad-Hoc#1,
   Spokane, Jan. 2017 (attachments `Phase3*.xlsx`: blockage, large bandwidth/large array, oxygen absorption, spatial
   consistency) — checked.
5. 3GPP TR 25.996 (circular definition of the angular spread).
6. 3GPP TR 36.873 v12.7.0 (3D dropping); TR 36.897 (virtualization).
7. ITU-R Report M.2412-0 (10/2017), "Guidelines for evaluation of radio interface technologies for IMT-2020";
   ITU-R Report M.2410-0 (11/2017), "Minimum requirements related to technical performance for IMT-2020 radio
   interface(s)" — checked.
8. 3GPP TR 37.910 V16.1.0 (ETSI TR 137 910 V16.1.0, 2020-11), "Study on self evaluation towards IMT-2020
   submission" — checked.
