# Specification — `fading` (TDL/CDL, TR 38.901 §7.5 cluster-based stochastic model, Doppler, simplified modes)

Status: specification for implementation (clean-room). Primary source: 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901
V17.0.0), §7.1, §7.5 (steps 1–12, eq. 7.5-1 to 7.5-30, Tab. 7.5-2 to 7.5-11), §7.6.3, §7.6.6, §7.7 (Tab. 7.7.1-1 to
7.7.3-2, eq. 7.7-1, 7.7.6-1/2), Annex A. Literature for the generation of Rayleigh processes (Jakes 1974; Zheng & Xiao
2003; Rappaport 2002).

## 1. Purpose

Generate the small-scale channel per link (cell c, UE u), per RB b and per slot t, in four modes:

| Mode (`name`) | Output | Use |
|---|---|---|
| `stochastic_38901` | complex `H[C,U,R,T,B]` (includes antenna patterns) | realistic MIMO/beamforming, full calibration |
| `cdl` | `H[C,U,R,T,B]` (scaled CDL-A..E) | link level / controlled studies |
| `tdl` | `g[C,U,B]` power gain per RB (SISO) or `H[C,U,R,T,B]` with i.i.d./Kronecker correlation | **fast default** for schedulers |
| `block` | `g[C,U,B]` Rayleigh/Rice in time-frequency blocks | maximum speed, large-scale DRL |
| `none` | `g = 1` | large scale only |

Pathloss, SF and O2I are **not** applied here (step 12 belongs to the engine). In `stochastic_38901`/`cdl` the antenna
gains are inside H (metadata `includes_antenna_gain=True`); in the `tdl`/`block` modes they are not (`False`) and the
engine applies the large-scale antenna gain.

## 2. Interface

`kind = "fading"`. Signature (ARCHITECTURE.md):
```
channel(links, t, rng) -> H[C,U,R,T,B]   (or g[C,U,B] in the simplified modes)
```
Details:
```
reset(dep: DeploymentResult, ls: LargeScaleState, antennas: AntennaSet, carrier: Carrier, rng) -> None
    # generates the small-scale parameters per link (steps 1–10) — once per drop/segment
channel(links: LinkSet, t: float, rng) -> FadingOutput
    # evaluates the coefficients at time t (step 11) at the RB centre frequencies
```
- `links`: mask/indices of the links to evaluate (e.g. only the "strong" cells per UE, `top_k_cells`), with
  `los[C,U]`, LOS angles (from `deployment.geometry`), velocities `ue_vel[U,3]`.
- `carrier`: fc [Hz], list of RB centre frequencies relative to fc `f_b[B]` [Hz] (SCS·12·(b − (B−1)/2)).
- `t` in s. `FadingOutput.H` (complex64) or `.gain` (float32) + metadata (`includes_antenna_gain`, `normalized=True`).
- Downlink convention (BS = tx, UE = rx); uplink: swap the arrival/departure roles (§7.5).
- Memory: H[C,U,R,T,B] can be huge; the implementation MUST support `top_k_cells` (default: the 9 strongest
  interferers + the serving cell) and evaluate in blocks of UEs.

## 3. Parameters

### 3.1 Component parameters

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `mode` | `tdl` | see §1 | — | — |
| `tdl_profile` | `auto` (A for NLOS, D for LOS) | `A`..`E`, `auto` | — | Tab. 7.7.2-1..5 |
| `ds_source` | `lsp` | `lsp`, `fixed` | — | §7.7.3 |
| `ds_desired` | 100 | 10–1000 | ns | Tab. 7.7.3-1 |
| `k_desired_db` | `lsp` or a value | — | dB | §7.7.6 |
| `n_sinusoids` | 32 | 8–256 | — | Zheng & Xiao 2003 |
| `subcarriers_per_rb_eval` | 1 | 1–12 | — | gain averaged over the RB |
| `block_time` | `auto` (T_c) | — | s | §6.4 |
| `block_rbs` | `auto` (B_c) | — | RBs | §6.4 |
| `pruning_db` | −25 | — | dB | §7.5 step 6 |
| `renormalize_after_pruning` | false | bool | — | §7.5 step 6 ("scaling factors need not be changed") |
| `polarization` | true | bool | — | §7.5 step 9/11 |
| `spatial_consistency` | false | bool | — | §7.6.3 |
| `top_k_cells` | 10 | ≥1 | — | complexity |
| `cluster_ds_default` | 3.91 | — | ns | §7.5 step 11 (c_DS N/A) |

### 3.2 LSP and cluster parameters (Tab. 7.5-6 Part 1 and 2; Tab. 7.5-7 to 7.5-10)

Notation: lgX = log10(X); DS in s; angles in degrees; fc in GHz. Frequency rules: **UMa** and **InH**: if fc < 6 GHz,
use fc = 6 in the frequency-dependent parameters (Tab. 7.5-6 note 6; Tab. 7.5-7..10 note 4); **UMi**: if fc < 2 GHz,
use fc = 2 (note 7). "L(f)" abbreviates log10(1+fc); "l(f)" abbreviates log10(fc).

**UMi-Street Canyon**

| Parameter | LOS | NLOS | O2I |
|---|---|---|---|
| µlgDS | −0.24 L(f) − 7.14 | −0.24 L(f) − 6.83 | −6.62 |
| σlgDS | 0.38 | 0.16 L(f) + 0.28 | 0.32 |
| µlgASD | −0.05 L(f) + 1.21 | −0.23 L(f) + 1.53 | 1.25 |
| σlgASD | 0.41 | 0.11 L(f) + 0.33 | 0.42 |
| µlgASA | −0.08 L(f) + 1.73 | −0.08 L(f) + 1.81 | 1.76 |
| σlgASA | 0.014 L(f) + 0.28 | 0.05 L(f) + 0.3 | 0.16 |
| µlgZSA | −0.1 L(f) + 0.73 | −0.04 L(f) + 0.92 | 1.01 |
| σlgZSA | −0.04 L(f) + 0.34 | −0.07 L(f) + 0.41 | 0.43 |
| µlgZSD (Tab. 7.5-8) | max[−0.21, −14.8 d2D/1000 + 0.01\|h_UT − h_BS\| + 0.83] | max[−0.5, −3.1 d2D/1000 + 0.01 max(h_UT − h_BS, 0) + 0.2] | per the LOS/NLOS state of the outdoor part |
| σlgZSD | 0.35 | 0.35 | same |
| µ_offset,ZOD [°] | 0 | −10^{−1.5 log10(max(10, d2D)) + 3.3} | same |
| σ_SF [dB] | Tab. 7.4.1-1 (4) | Tab. 7.4.1-1 (7.82) | 7 |
| µ_K, σ_K [dB] | 9, 5 | — | — |
| r_τ | 3 | 2.1 | 2.2 |
| µ_XPR, σ_XPR [dB] | 9, 3 | 8.0, 3 | 9, 5 |
| N clusters, M rays | 12, 20 | 19, 20 | 12, 20 |
| c_DS [ns] | 5 | 11 | 11 |
| c_ASD, c_ASA, c_ZSA [°] | 3, 17, 7 | 10, 22, 7 | 5, 8, 3 |
| ζ (per-cluster shadowing) [dB] | 3 | 3 | 4 |

**UMa**

| Parameter | LOS | NLOS | O2I |
|---|---|---|---|
| µlgDS | −6.955 − 0.0963 l(f) | −6.28 − 0.204 l(f) | −6.62 |
| σlgDS | 0.66 | 0.39 | 0.32 |
| µlgASD | 1.06 + 0.1114 l(f) | 1.5 − 0.1144 l(f) | 1.25 |
| σlgASD | 0.28 | 0.28 | 0.42 |
| µlgASA | 1.81 | 2.08 − 0.27 l(f) | 1.76 |
| σlgASA | 0.20 | 0.11 | 0.16 |
| µlgZSA | 0.95 | −0.3236 l(f) + 1.512 | 1.01 |
| σlgZSA | 0.16 | 0.16 | 0.43 |
| µlgZSD (Tab. 7.5-7) | max[−0.5, −2.1 d2D/1000 − 0.01(h_UT − 1.5) + 0.75] | max[−0.5, −2.1 d2D/1000 − 0.01(h_UT − 1.5) + 0.9] | per the outdoor part |
| σlgZSD | 0.40 | 0.49 | same |
| µ_offset,ZOD [°] | 0 | e(f) − 10^{a(f) log10(max(b(f), d2D)) + c(f) − 0.07(h_UT − 1.5)} | same |
| σ_SF [dB] | 4 | 6 | 7 |
| µ_K, σ_K [dB] | 9, 3.5 | — | — |
| r_τ | 2.5 | 2.3 | 2.2 |
| µ_XPR, σ_XPR [dB] | 8, 4 | 7, 3 | 9, 5 |
| N, M | 12, 20 | 20, 20 | 12, 20 |
| c_DS [ns] | max(0.25, 6.5622 − 3.4084 l(f)) | max(0.25, 6.5622 − 3.4084 l(f)) | 11 |
| c_ASD, c_ASA, c_ZSA [°] | 5, 11, 7 | 2, 15, 7 | 5, 8, 3 |
| ζ [dB] | 3 | 3 | 4 |

with a(f) = 0.208 l(f) − 0.782; b(f) = 25; c(f) = −0.13 l(f) + 2.03; e(f) = 7.66 l(f) − 5.96 (Tab. 7.5-7, note).

**RMa** (up to 7 GHz)

| Parameter | LOS | NLOS | O2I |
|---|---|---|---|
| µlgDS, σlgDS | −7.49, 0.55 | −7.43, 0.48 | −7.47, 0.24 |
| µlgASD, σlgASD | 0.90, 0.38 | 0.95, 0.45 | 0.67, 0.18 |
| µlgASA, σlgASA | 1.52, 0.24 | 1.52, 0.13 | 1.66, 0.21 |
| µlgZSA, σlgZSA | 0.47, 0.40 | 0.58, 0.37 | 0.93, 0.22 |
| µlgZSD (Tab. 7.5-9) | max[−1, −0.17 d2D/1000 − 0.01(h_UT − 1.5) + 0.22] | max[−1, −0.19 d2D/1000 − 0.01(h_UT − 1.5) + 0.28] | same as NLOS |
| σlgZSD | 0.34 | 0.30 | 0.30 |
| µ_offset,ZOD | 0 | arctan((35 − 3.5)/d2D) − arctan((35 − 1.5)/d2D) | same as NLOS |
| σ_SF [dB] | 4/6 (Tab. 7.4.1-1) | 8 | 8 |
| µ_K, σ_K | 7, 4 | — | — |
| r_τ | 3.8 | 1.7 | 1.7 |
| µ_XPR, σ_XPR | 12, 4 | 7, 3 | 7, 3 |
| N, M | 11, 20 | 10, 20 | 10, 20 |
| c_DS | N/A (→ 3.91 ns) | N/A | N/A |
| c_ASD, c_ASA, c_ZSA | 2, 3, 3 | 2, 3, 3 | 2, 3, 3 |
| ζ | 3 | 3 | 3 |

(RMa ZOD offset, Tab. 7.5-9: the table does not state the unit. Since φ_offset,ZOD is added to angles in degrees in
eq. (7.5-19), the arctan (in radians) is converted to degrees — checked against TR 38.901 V17.0.0.)

**InH-Office**

| Parameter | LOS | NLOS |
|---|---|---|
| µlgDS | −0.01 L(f) − 7.692 | −0.28 L(f) − 7.173 |
| σlgDS | 0.18 | 0.10 L(f) + 0.055 |
| µlgASD, σlgASD | 1.60, 0.18 | 1.62, 0.25 |
| µlgASA | −0.19 L(f) + 1.781 | −0.11 L(f) + 1.863 |
| σlgASA | 0.12 L(f) + 0.119 | 0.12 L(f) + 0.059 |
| µlgZSA | −0.26 L(f) + 1.44 | −0.15 L(f) + 1.387 |
| σlgZSA | −0.04 L(f) + 0.264 | −0.09 L(f) + 0.746 |
| µlgZSD, σlgZSD (Tab. 7.5-10) | −1.43 L(f) + 2.228, 0.13 L(f) + 0.30 | 1.08, 0.36 |
| µ_offset,ZOD | 0 | 0 |
| σ_SF | 3 | 8.03 |
| µ_K, σ_K | 7, 4 | — |
| r_τ | 3.6 | 3 |
| µ_XPR, σ_XPR | 11, 4 | 10, 4 |
| N, M | 15, 20 | 19, 20 |
| c_DS | N/A (→ 3.91 ns) | N/A |
| c_ASD, c_ASA, c_ZSA | 5, 8, 9 | 5, 11, 9 |
| ζ | 6 | 3 |

**Cross-correlations** (Tab. 7.5-6; "—" = N/A):

| Pair | UMi LOS | UMi NLOS | UMi O2I | UMa LOS | UMa NLOS | UMa O2I | RMa LOS | RMa NLOS | RMa O2I | InH LOS | InH NLOS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ASD vs DS | 0.5 | 0 | 0.4 | 0.4 | 0.4 | 0.4 | 0 | −0.4 | 0 | 0.6 | 0.4 |
| ASA vs DS | 0.8 | 0.4 | 0.4 | 0.8 | 0.6 | 0.4 | 0 | 0 | 0 | 0.8 | 0 |
| ASA vs SF | −0.4 | −0.4 | 0 | −0.5 | 0 | 0 | 0 | 0 | 0 | −0.5 | −0.4 |
| ASD vs SF | −0.5 | 0 | 0.2 | −0.5 | −0.6 | 0.2 | 0 | 0.6 | 0 | −0.4 | 0 |
| DS vs SF | −0.4 | −0.7 | −0.5 | −0.4 | −0.4 | −0.5 | −0.5 | −0.5 | 0 | −0.8 | −0.5 |
| ASD vs ASA | 0.4 | 0 | 0 | 0 | 0.4 | 0 | 0 | 0 | −0.7 | 0.4 | 0 |
| ASD vs K | −0.2 | — | — | 0 | — | — | 0 | — | — | 0 | — |
| ASA vs K | −0.3 | — | — | −0.2 | — | — | 0 | — | — | 0 | — |
| DS vs K | −0.7 | — | — | −0.4 | — | — | 0 | — | — | −0.5 | — |
| SF vs K | 0.5 | — | — | 0 | — | — | 0 | — | — | 0.5 | — |
| ZSD vs SF | 0 | 0 | 0 | 0 | 0 | 0 | 0.01 | −0.04 | 0 | 0.2 | 0 |
| ZSA vs SF | 0 | 0 | 0 | −0.8 | −0.4 | 0 | −0.17 | −0.25 | 0 | 0.3 | 0 |
| ZSD vs K | 0 | — | — | 0 | — | — | 0 | — | — | 0 | — |
| ZSA vs K | 0 | — | — | 0 | — | — | −0.02 | — | — | 0.1 | — |
| ZSD vs DS | 0 | −0.5 | −0.6 | −0.2 | −0.5 | −0.6 | −0.05 | −0.10 | 0 | 0.1 | −0.27 |
| ZSA vs DS | 0.2 | 0 | −0.2 | 0 | 0 | −0.2 | 0.27 | −0.40 | 0 | 0.2 | −0.06 |
| ZSD vs ASD | 0.5 | 0.5 | −0.2 | 0.5 | 0.5 | −0.2 | 0.73 | 0.42 | 0.66 | 0.5 | 0.35 |
| ZSA vs ASD | 0.3 | 0.5 | 0 | 0 | −0.1 | 0 | −0.14 | −0.27 | 0.47 | 0 | 0.23 |
| ZSD vs ASA | 0 | 0 | 0 | −0.3 | 0 | 0 | −0.20 | −0.18 | −0.55 | 0 | −0.08 |
| ZSA vs ASA | 0 | 0.2 | 0.5 | 0.4 | 0 | 0.5 | 0.24 | 0.26 | −0.22 | 0.5 | 0.43 |
| ZSD vs ZSA | 0 | 0 | 0.5 | 0 | 0 | 0.5 | −0.07 | −0.27 | 0 | 0 | 0.42 |

Correlation distances: see `shadowing.md` §3.2. Mandatory integrity test: the transcription of this table into the code
must reproduce the smallest eigenvalues listed in `shadowing.md` §5.2 (±1e-3).

### 3.3 Auxiliary tables

Tab. 7.5-2 (C_φ^NLOS for AOA/AOD) per number of clusters N:

| N | 4 | 5 | 8 | 10 | 11 | 12 | 14 | 15 | 16 | 19 | 20 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_φ^NLOS | 0.779 | 0.860 | 1.018 | 1.090 | 1.123 | 1.146 | 1.190 | 1.211 | 1.226 | 1.273 | 1.289 | 1.358 |

Tab. 7.5-4 (C_θ^NLOS for ZOA/ZOD):

| N | 8 | 10 | 11 | 12 | 15 | 19 | 20 | 25 |
|---|---|---|---|---|---|---|---|---|
| C_θ^NLOS | 0.889 | 0.957 | 1.031 | 1.104 | 1.1088 | 1.184 | 1.178 | 1.282 |

Tab. 7.5-3 (ray offsets α_m, spread normalized to 1): m = 1,2: ±0.0447; 3,4: ±0.1413; 5,6: ±0.2492;
7,8: ±0.3715; 9,10: ±0.5129; 11,12: ±0.6797; 13,14: ±0.8844; 15,16: ±1.1481; 17,18: ±1.5195; 19,20: ±2.1551
(odd = +, even = −).

Tab. 7.5-5 (sub-clusters of the 2 strongest clusters): R1 = {1,2,3,4,5,6,7,8,19,20}, power 10/20, offset 0;
R2 = {9,10,11,12,17,18}, 6/20, 1.28 c_DS; R3 = {13,14,15,16}, 4/20, 2.56 c_DS.

## 4. Geometric conventions (TR 38.901 §7.1)

- GCS: θ zenith (0° = +z), φ azimuth from +x. Unit vector (eq. 7.5-23/24):
  $\hat r(\theta,\phi) = [\sin\theta\cos\phi,\ \sin\theta\sin\phi,\ \cos\theta]^T$.
- LCS → GCS (orientation α bearing, β downtilt, γ slant), eq. 7.1-7/7.1-8 (angles) and 7.1-11/7.1-15 (polarization
  rotation): see `antenna.md` §4.2 — `fading` receives the patterns already in GCS through
  `AntennaSet.field_gcs(θ, φ)`.
- LOS angles (step 1c): for the BS at x_c^eff and the UE at x_u, $\mathbf d = \mathbf x_u - \mathbf x_c$;
  φ_LOS,AOD = atan2(d_y, d_x); θ_LOS,ZOD = arccos(d_z/‖d‖); φ_LOS,AOA = φ_LOS,AOD + 180°;
  θ_LOS,ZOA = 180° − θ_LOS,ZOD.

## 5. Cluster-based stochastic model (`stochastic_38901`) — §7.5

Executed per link (site, UE) for steps 1–10 (identical for co-located sectors — §7.5 "The outcome of Steps 1-9 shall
be identical for all the links from co-sited sectors to a UT"); step 11 per cell (the antenna patterns and orientation
differ per sector).

**Step 1** — scenario, positions, LOS angles, patterns/arrays and orientations, UE velocity, fc and bandwidth (§4).
Wrap-around: each site copy is a separate site (note of step 1).

**Step 2** — LOS/NLOS state (`pathloss_los.md`) and indoor/outdoor state (deployment).

**Step 3** — pathloss (`pathloss_los.md`).

**Step 4** — correlated LSPs (DS, ASD, ASA, ZSD, ZSA, K, SF) via `shadowing.md` §5.2 (eq. S-3), order
[SF, K, DS, ASD, ASA, ZSD, ZSA], Cholesky of the cross-correlation matrix; clipping ASA, ASD ≤ 104°, ZSA, ZSD ≤ 52°.

**Step 5** — cluster delays (eq. 7.5-1 to 7.5-4):
$$\tau'_n = -r_\tau\,DS\,\ln X_n,\quad X_n\sim\mathcal U(0,1),\ n=1..N \tag{F-1}$$
$$\tau_n = \mathrm{sort}(\tau'_n - \min_n \tau'_n) \tag{F-2}$$
LOS: $C_\tau = 0.7705 - 0.0433K + 0.0002K^2 + 0.000017K^3$ (K in dB) and $\tau_n^\text{LOS} = \tau_n / C_\tau$ (F-3);
$\tau_n^\text{LOS}$ is used in the impulse response, **not** in the generation of the powers.

**Step 6** — powers (eq. 7.5-5 to 7.5-8):
$$P'_n = \exp\!\left(-\tau_n\frac{r_\tau - 1}{r_\tau DS}\right)10^{-Z_n/10},\quad Z_n\sim\mathcal N(0,\zeta^2) \tag{F-4}$$
$$P_n = P'_n / \textstyle\sum_{n'} P'_{n'} \tag{F-5}$$
(F-4 uses the unscaled τ_n.) LOS: $P_{1,\text{LOS}} = K_R/(K_R+1)$ and, **only for the generation of angles** (eq. 7.5-9
and 7.5-14), $P_n^\text{ang} = \frac{1}{K_R+1}P_n + \delta(n-1)P_{1,\text{LOS}}$ (F-6). In (7.5-22) P_n from (F-5) is used.
Each ray gets P_n/M. Remove clusters with $P_n < 10^{-25/10}\max P_n$ (comparison with $P^\text{ang}$ in LOS —
decision: use the powers of (F-6) in LOS, because the criterion is "compared to the maximum cluster power"); do not
renormalize.

**Step 7** — angles.

AOA (eq. 7.5-9 to 7.5-13), wrapped Gaussian PAS:
$$\phi'_{n,\text{AOA}} = \frac{2(ASA/1.4)\sqrt{-\ln(P_n/\max P_n)}}{C_\phi} \tag{F-7}$$
$C_\phi = C_\phi^\text{NLOS}$ (Tab. 7.5-2, with N **from the parameter table**, before pruning — checked: §7.5 step 6
says that the scaling factors do not change after the elimination of clusters)
in NLOS; in LOS $C_\phi = C_\phi^\text{NLOS}(1.1035 - 0.028K - 0.002K^2 + 0.0001K^3)$.
$$\phi_{n,\text{AOA}} = X_n\phi'_{n,\text{AOA}} + Y_n + \phi_\text{LOS,AOA},\quad X_n\sim\mathcal U\{-1,1\},\ Y_n\sim\mathcal N(0,(ASA/7)^2) \tag{F-8}$$
LOS: $\phi_{n,\text{AOA}} = (X_n\phi'_{n} + Y_n) - (X_1\phi'_{1} + Y_1 - \phi_\text{LOS,AOA})$ (F-9) — forces cluster 1 in
the LOS direction. Rays: $\phi_{n,m,\text{AOA}} = \phi_{n,\text{AOA}} + c_\text{ASA}\alpha_m$ (F-10).
AOD: identical with ASD, c_ASD, φ_LOS,AOD.

ZOA (eq. 7.5-14 to 7.5-18), Laplacian PAS:
$$\theta'_{n,\text{ZOA}} = -\frac{ZSA\,\ln(P_n/\max P_n)}{C_\theta} \tag{F-11}$$
$C_\theta = C_\theta^\text{NLOS}$ (Tab. 7.5-4) in NLOS; in LOS $C_\theta^\text{NLOS}(1.3086 + 0.0339K - 0.0077K^2 + 0.0002K^3)$.
$$\theta_{n,\text{ZOA}} = X_n\theta'_{n} + Y_n + \bar\theta_\text{ZOA},\quad Y_n\sim\mathcal N(0,(ZSA/7)^2),\ \bar\theta_\text{ZOA} = 90°\ \text{(O2I)},\ \theta_\text{LOS,ZOA}\ \text{(otherwise)} \tag{F-12}$$
LOS: the analogous form (F-9) with θ_LOS,ZOA (eq. 7.5-17). Rays: $\theta_{n,m,\text{ZOA}} = \theta_{n,\text{ZOA}} + c_\text{ZSA}\alpha_m$;
if, after wrapping to [0, 360°], θ ∈ [180°, 360°], use 360° − θ (eq. 7.5-18).

ZOD (eq. 7.5-19/20): $\theta_{n,\text{ZOD}} = X_n\theta'_{n,\text{ZOD}} + Y_n + \theta_\text{LOS,ZOD} + \mu_\text{offset,ZOD}$,
$Y_n\sim\mathcal N(0,(ZSD/7)^2)$, θ'_ZOD from (F-11) with ZSD;
rays $\theta_{n,m,\text{ZOD}} = \theta_{n,\text{ZOD}} + \frac38 10^{\mu_\text{lgZSD}}\alpha_m$ (F-13). LOS: form (7.5-17)
(without offset).

**Step 8** — random coupling: for each cluster (and sub-cluster in the 2 strongest ones), independent random
permutations that pair AOD↔AOA, ZOD↔ZOA and AOD↔ZOD among the M rays.
Implementation: for each (n), indices `perm_AOA, perm_ZOA, perm_ZOD` (permutations of 0..M−1, within each R_i for
n ∈ {1,2}) applied to the α_m offsets of each domain; AOD uses the natural order.

**Step 9** — XPR per ray (eq. 7.5-21): $\kappa_{n,m} = 10^{X_{n,m}/10}$, $X_{n,m}\sim\mathcal N(\mu_\text{XPR},\sigma_\text{XPR}^2)$.

**Step 10** — initial phases $\Phi^{\theta\theta}_{n,m}, \Phi^{\theta\phi}_{n,m}, \Phi^{\phi\theta}_{n,m}, \Phi^{\phi\phi}_{n,m}\sim\mathcal U(-\pi,\pi)$.

**Step 11** — coefficients. For the N−2 weakest clusters (n = 3..N), eq. 7.5-22:
$$H^\text{NLOS}_{u,s,n}(t) = \sqrt{\frac{P_n}{M}}\sum_{m=1}^{M}
\begin{bmatrix}F_{rx,u,\theta}\\F_{rx,u,\phi}\end{bmatrix}^T\!\!(\theta_{n,m,\text{ZOA}},\phi_{n,m,\text{AOA}})
\begin{bmatrix}e^{j\Phi^{\theta\theta}_{n,m}} & \sqrt{\kappa_{n,m}^{-1}}e^{j\Phi^{\theta\phi}_{n,m}}\\ \sqrt{\kappa_{n,m}^{-1}}e^{j\Phi^{\phi\theta}_{n,m}} & e^{j\Phi^{\phi\phi}_{n,m}}\end{bmatrix}
\begin{bmatrix}F_{tx,s,\theta}\\F_{tx,s,\phi}\end{bmatrix}\!(\theta_{n,m,\text{ZOD}},\phi_{n,m,\text{AOD}})
\, e^{j2\pi\frac{\hat r_{rx,n,m}^T\mathbf d_{rx,u}}{\lambda_0}} e^{j2\pi\frac{\hat r_{tx,n,m}^T\mathbf d_{tx,s}}{\lambda_0}} e^{j2\pi\frac{\hat r_{rx,n,m}^T\bar{\mathbf v}}{\lambda_0}t} \tag{F-14}$$
with Doppler (eq. 7.5-25) $\nu_{n,m} = \hat r_{rx,n,m}^T\bar{\mathbf v}/\lambda_0$, $\bar{\mathbf v} = v[\sin\theta_v\cos\phi_v, \sin\theta_v\sin\phi_v, \cos\theta_v]^T$
(horizontal movement: θ_v = 90°). Without polarization: the 2×2 matrix → the scalar $e^{j\Phi_{n,m}}$ and only F_θ.

For the 2 strongest clusters (n = 1, 2): 3 sub-clusters with delays (eq. 7.5-26)
$\tau_{n,1} = \tau_n$, $\tau_{n,2} = \tau_n + 1.28c_\text{DS}$, $\tau_{n,3} = \tau_n + 2.56c_\text{DS}$, and
$H_{u,s,n,m}$ = term of the sum (F-14) for ray m (eq. 7.5-28). Impulse response (eq. 7.5-27):
$$H^\text{NLOS}_{u,s}(\tau,t) = \sum_{n=1}^{2}\sum_{i=1}^{3}\sum_{m\in R_i}H_{u,s,n,m}(t)\,\delta(\tau-\tau_{n,i}) + \sum_{n=3}^{N}H_{u,s,n}(t)\,\delta(\tau-\tau_n) \tag{F-15}$$
"Strongest" = largest P_n (F-5). Delays in LOS: use τ_n^LOS (F-3).

LOS (eq. 7.5-29/30):
$$H^\text{LOS}_{u,s,1}(t) = \begin{bmatrix}F_{rx,u,\theta}\\F_{rx,u,\phi}\end{bmatrix}^T\!\!(\theta_\text{LOS,ZOA},\phi_\text{LOS,AOA})\begin{bmatrix}1&0\\0&-1\end{bmatrix}\begin{bmatrix}F_{tx,s,\theta}\\F_{tx,s,\phi}\end{bmatrix}\!(\theta_\text{LOS,ZOD},\phi_\text{LOS,AOD})\,e^{-j2\pi\frac{d_\text{3D}}{\lambda_0}}e^{j2\pi\frac{\hat r_{rx,\text{LOS}}^T\mathbf d_{rx,u}}{\lambda_0}}e^{j2\pi\frac{\hat r_{tx,\text{LOS}}^T\mathbf d_{tx,s}}{\lambda_0}}e^{j2\pi\frac{\hat r_{rx,\text{LOS}}^T\bar{\mathbf v}}{\lambda_0}t} \tag{F-16}$$
$$H^\text{LOS}_{u,s}(\tau,t) = \sqrt{\frac{1}{K_R+1}}H^\text{NLOS}_{u,s}(\tau,t) + \sqrt{\frac{K_R}{K_R+1}}H^\text{LOS}_{u,s,1}(t)\,\delta(\tau-\tau_1) \tag{F-17}$$

Frequency response on RB b (relative frequency f_b):
$$H_{u,s}(f_b,t) = \sum_{\text{paths } p} h_p(t)\,e^{-j2\pi f_b\tau_p} \tag{F-18}$$
(with `subcarriers_per_rb_eval > 1`, the RB gain is the mean of |H|² over the evaluated subcarriers).

**Step 12** — apply pathloss, SF (and O2I): done by the engine: $\sqrt{10^{-(PL+L_{O2I}-SF)/10}}\,H$.

Time update (§5.1): with the parameters fixed within the segment, only the Doppler term of (F-14) evolves with t
(valid for a time-invariant Doppler; §7.6.6 eq. 7.6-31 generalizes it with $\int \hat r(\tilde t)^T\bar v(\tilde t)d\tilde t$).
When mobility signals `moved_since_ls ≥ 1 m` with `spatial_consistency=True`, apply procedure A (§7.6.3.2,
eq. 7.6-9/10: update of the cluster delays and angles) — phase 2 of the project; until then, a new segment (redraw)
every `segment_length` metres.

Recommended vectorization: arrays [L, N, M] for angles/phases (L = active links), patterns evaluated in batch, and the
contraction `einsum('lnm,lnmr,lnmt,lnmb->lrtb')` in blocks of L. Precompute the spatial terms (independent of t) once
per segment; per slot only multiply by $e^{j2\pi\nu_{n,m}t}$.

## 6. Simplified modes

### 6.1 CDL (`cdl`, §7.7.1)
Tabulated parameters (Tab. 7.7.1-1 to 7.7.1-5): CDL-A (23 clusters), CDL-B (23), CDL-C (24) NLOS; CDL-D (13 + specular
LOS) and CDL-E (14 + LOS) LOS. **Normalized delays and powers coincide with TDL-A..E** (§6.2) — with one discrepancy
in the standard itself: delay of cluster 14 of CDL-E = 20.6419 vs. tap 14 of TDL-E = 20.6519 (use the value of each
table). The cluster angles (AOD, AOA, ZOD, ZOA per cluster) must be transcribed from TR 38.901 v17.0.0
Tab. 7.7.1-1..5 (a free public document) into `channel/fading/data/cdl.py`, with a checksum test (sum of the angles per
column, recorded in the test after the transcription and checked by a second reviewer).
Per-cluster parameters:

| Model | c_ASD [°] | c_ASA [°] | c_ZSD [°] | c_ZSA [°] | XPR [dB] |
|---|---|---|---|---|---|
| CDL-A | 5 | 11 | 3 | 3 | 10 |
| CDL-B | 10 | 22 | 3 | 7 | 8 |
| CDL-C | 2 | 15 | 3 | 7 | 7 |
| CDL-D | 5 | 8 | 3 | 3 | 11 |
| CDL-E | 5 | 11 | 3 | 7 | 8 |

Procedure (§7.7.1): (1) ray angles $\phi_{n,m} = \phi_n + c_{ASA}\alpha_m$ (eq. 7.7-0a) etc.; (2) random coupling as in
step 8; (3) fixed XPR $\kappa = 10^{X/10}$ (eq. 7.7-0b); (4) steps 10–11 of §5 treating **all the clusters as "weak"**
(no sub-clusters). Delay scaling (eq. 7.7-1): $\tau_{n,\text{scaled}} = \tau_{n,\text{model}}\cdot DS_\text{desired}$.
Angular scaling (eq. 7.7-5, §7.7.5.1): $\phi_\text{scaled} = \frac{AS_\text{desired}}{AS_\text{model}}(\phi_\text{model} - \mu_{\phi,\text{model}}) + \mu_{\phi,\text{desired}}$
with AS and mean from Annex A (eq. A-1, A-2).

### 6.2 TDL (`tdl`, §7.7.2) — default

Tables (normalized delay, power [dB]); all taps Rayleigh except the LOS one:

TDL-A (23 taps): (0.0000, −13.4), (0.3819, 0), (0.4025, −2.2), (0.5868, −4), (0.4610, −6), (0.5375, −8.2),
(0.6708, −9.9), (0.5750, −10.5), (0.7618, −7.5), (1.5375, −15.9), (1.8978, −6.6), (2.2242, −16.7), (2.1718, −12.4),
(2.4942, −15.2), (2.5119, −10.8), (3.0582, −11.3), (4.0810, −12.7), (4.4579, −16.2), (4.5695, −18.3),
(4.7966, −18.9), (5.0066, −16.6), (5.3043, −19.9), (9.6586, −29.7).

TDL-B (23 taps): (0.0000, 0), (0.1072, −2.2), (0.2155, −4), (0.2095, −3.2), (0.2870, −9.8), (0.2986, −1.2),
(0.3752, −3.4), (0.5055, −5.2), (0.3681, −7.6), (0.3697, −3), (0.5700, −8.9), (0.5283, −9), (1.1021, −4.8),
(1.2756, −5.7), (1.5474, −7.5), (1.7842, −1.9), (2.0169, −7.6), (2.8294, −12.2), (3.0219, −9.8), (3.6187, −11.4),
(4.1067, −14.9), (4.2790, −9.2), (4.7834, −11.3).

TDL-C (24 taps): (0, −4.4), (0.2099, −1.2), (0.2219, −3.5), (0.2329, −5.2), (0.2176, −2.5), (0.6366, 0),
(0.6448, −2.2), (0.6560, −3.9), (0.6584, −7.4), (0.7935, −7.1), (0.8213, −10.7), (0.9336, −11.1), (1.2285, −5.1),
(1.3083, −6.8), (2.1704, −8.7), (2.7105, −13.2), (4.2589, −13.9), (4.6003, −13.9), (5.4902, −15.8), (5.6077, −17.1),
(6.3065, −16), (6.6374, −15.7), (7.0427, −21.6), (8.6523, −22.8).

TDL-D (13 taps; tap 1 = LOS + Rayleigh at the same delay): tap 1: LOS (0, −0.2) and Rayleigh (0, −13.5);
(0.035, −18.8), (0.612, −21), (1.363, −22.8), (1.405, −17.9), (1.804, −20.1), (2.596, −21.9), (1.775, −22.9),
(4.042, −27.8), (7.937, −23.6), (9.424, −24.8), (9.708, −30.0), (12.525, −27.7). Note of the standard: K of tap 1 =
13.3 dB.

TDL-E (14 taps): tap 1: LOS (0, −0.03) and Rayleigh (0, −22.03); (0.5133, −15.8), (0.5440, −18.1), (0.5630, −19.8),
(0.5440, −22.9), (0.7112, −22.4), (1.9092, −18.6), (1.9293, −20.8), (1.9589, −22.6), (2.6426, −22.3),
(3.7136, −25.6), (5.4524, −20.2), (12.0034, −29.8), (20.6519, −29.2). K of tap 1 = 22 dB.

Scaling: $\tau_l = \tau_{l,\text{model}}\,DS$ (eq. 7.7-1), DS = LSP of the link (`ds_source=lsp`, from §5 step 4 or the
median 10^{µlgDS}) or `ds_desired` (Tab. 7.7.3-1: 10, 30, 100, 300, 1000 ns).

K-factor (§7.7.6, eq. 7.7.6-1/2): $K_\text{model} = P_{1,\text{LOS}} - 10\log_{10}\sum_{n} 10^{P_{n,\text{model}}/10}$ (sum
over the Rayleigh taps); $P_{n,\text{scaled}} = P_{n,\text{model}} - K_\text{desired} + K_\text{model}$; then recompute the rms
DS and divide the delays by it (normalized DS = 1). Values: K_model(TDL-D) = 8.985 dB; K_model(TDL-E) = 9.271 dB.

Power normalization: the tables do **not** sum to 0 dB (TDL-A: +5.40 dB; B: +8.51; C: +7.69; D: +0.32; E: +0.46);
normalize $\sum_l \bar P_l = 1$ (linear) before use.

Time generation of each Rayleigh tap (Jakes spectrum, §7.7.2): sum of sinusoids of Zheng & Xiao (2003), independent
per tap (independent I/Q components; normalization chosen so that E|a_l|² = P̄_l):
$$a_l(t) = \sqrt{\frac{\bar P_l}{N_s}}\sum_{k=1}^{N_s}\Big[\cos(2\pi f_D t\cos\alpha_k + \varphi_k) + j\cos(2\pi f_D t\sin\alpha_k + \psi_k)\Big],\quad \alpha_k = \frac{2\pi k - \pi + \vartheta}{4N_s} \tag{F-19}$$
with ϑ, φ_k, ψ_k ~ U[−π, π) i.i.d. per tap and per link; f_D = v/λ0. Properties: E|a_l|² = P̄_l; autocorrelation →
P̄_l J0(2π f_D τ) when N_s → ∞ (ensemble).
LOS tap (TDL-D/E): $a_\text{LOS}(t) = \sqrt{\bar P_\text{LOS}}\,e^{j(2\pi f_S t + \varphi_0)}$, f_S = 0.7 f_D (§7.7.2).
Response per RB: $H_b(t) = \sum_l a_l(t)e^{-j2\pi f_b\tau_l}$; output `gain[c,u,b] = |H_b(t)|²`.
MIMO (§7.7.5.2): (i) i.i.d. per antenna pair (zero correlation), or (ii) Kronecker $\mathbf H_l = \mathbf R_{rx}^{1/2}\mathbf G_l\mathbf R_{tx}^{1/2}$
with exponential correlation matrices of parameter α (BS), β (UE) ∈ {0, 0.7, 0.9, 0.99} (TS 36.101/104 Annex B
method). Form checked (TS 36.101 V17.8.0 Annex B.2.3 and B.2.3A): co-polar $[\mathbf R]_{ij} = \alpha^{((i-j)/(N-1))^2}$
(**not** $\alpha^{|i-j|}$); dual polarization $\mathbf R_\text{spat} = \mathbf P(\mathbf R_\text{BS}\otimes\boldsymbol\Gamma\otimes\mathbf R_\text{UE})\mathbf P^T$,
$\boldsymbol\Gamma = \begin{bmatrix}1&0&-\gamma&0\\0&1&0&\gamma\\-\gamma&0&1&0\\0&\gamma&0&1\end{bmatrix}$, P = permutation of
B.2.3A.1. Reference values (Tab. B.2.3A.3-1): medium A α = 0.3, β = 0.6, γ = 0.2; high α = 0.9, β = 0.9, γ = 0.3.
TR 38.901 §7.7.5.2 suggests α, β ∈ {0, 0.7, 0.9, 0.99}. The $\rho^{|i-j|}$ (Loyka) model may remain as an option, but
must not be called the "TS 36.101 method".

### 6.3 Flat Rayleigh/Rice
A single tap (DS = 0): $g = |a(t)|^2$ with (F-19); Rice with K: $a = \sqrt{K/(K+1)}e^{j(2\pi f_S t+\varphi_0)} + \sqrt{1/(K+1)}\,a_\text{Ray}(t)$.

### 6.4 Block fading (`block`)
Constant gain in blocks of `block_time` × `block_rbs`, independent between blocks:
$g \sim \text{Exp}(1)$ (Rayleigh) or Rice-K (|·|² of a non-centred complex Gaussian, mean 1).
Defaults (`auto`): coherence time $T_c = 0.423/f_D$ (Rappaport 2002, eq. 5.40.c); coherence bandwidth
$B_c \approx 1/(5\,DS)$ (correlation 0.5; Rappaport 2002, eq. 5.39); `block_rbs = max(1, round(B_c / (12·SCS)))`,
`block_time = max(slot, T_c)`. E.g.: 3 km/h @ 3.5 GHz → f_D = 9.72 Hz → T_c = 43.5 ms; DS = 100 ns → B_c = 2 MHz →
SCS 30 kHz (RB = 360 kHz): 6 RBs.

## 7. Requirements and test cases

| # | Test | Expected |
|---|---|---|
| T1 | TDL normalization | after normalization, Σ P̄_l = 1 (1e-12); rms DS of the normalized tables: A 1.0001, B 1.0000, C 1.0000, D 0.9937, E 1.0002 (tol 1e-3) |
| T2 | TDL K-factor | K_model(D) = 8.985 dB, K_model(E) = 9.271 dB (±0.005); tap1 LOS vs Rayleigh = 13.3 / 22.0 dB; scaling D to K = 9 dB → power of Rayleigh tap 1 = −13.515 dB and DS before renormalization = 0.9922 |
| T3 | mean power (all modes) | E[\|H\|²] (mean over RBs, links and 200 drops, vertical isotropic antennas, no pathloss) = 1 ± 0.03 (stochastic: slightly < 1 if pruning ≥ −25 dB; with `renormalize_after_pruning` = 1 ± 0.01) |
| T4 | distribution of \|H_b\|² (TDL NLOS) | KS against Exp(1): p > 0.01 (10⁴ independent samples) |
| T5 | time correlation (Jakes) | flat Rayleigh, f_D = 10 Hz, N_s = 32, mean over 2000 realizations: ρ(1 ms) = 0.9990, ρ(10 ms) = 0.9037, ρ(24 ms) = 0.5074 (= J0(2π f_D τ)); tolerance ±0.03; f_D = 100 Hz, τ = 1 ms → 0.9037 |
| T6 | frequency correlation (TDL, DS = 100 ns) | ρ(Δf) = \|Σ P̄_l e^{−j2πΔf τ_l}\| ; empirical vs. analytic ±0.03 for Δf ∈ {0.36, 1, 2, 5} MHz |
| T7 | DS CDF (stochastic, UMa NLOS 6 GHz, 2000 links) | realized rms DS (F-15 with powers P_n/M per ray, sub-cluster delays) — median = 10^{µlgDS} = 363.9 ns ± 10 %; median of log10(DS_realized/DS_LSP) ∈ [−0.05, 0.05] |
| T8 | AS CDF (Annex A, eq. A-1) | realized ASA/ASD/ZSA/ZSD vs. LSP (isotropic element, 1500 links): median of the ratio ∈ [0.8, 1.2] in UMa NLOS (ZSD: [0.8, 1.25]); UMi NLOS: ASA/ASD/ZSD ∈ [0.8, 1.25], **ZSA ∈ [1.2, 1.5]**; UMa LOS: ASD/ZSA/ZSD ∈ [0.8, 1.2], **ASA ∈ [0.4, 0.6]** (see note T8 below) |
| T9 | LOS delay scaling | K = 9 dB → C_τ = 0.40939; C_φ LOS factor = 0.7624 (×1.146 = 0.87371 for N = 12); C_θ LOS factor = 1.1358 (×1.104 = 1.25392) |
| T10 | LOS cluster in the LOS direction | in LOS, φ_{1,AOA} = φ_LOS,AOA and θ_{1,ZOA} = θ_LOS,ZOA exactly (before the ray offsets) |
| T11 | ZOA in [0°, 180°] | all θ_{n,m} ∈ [0, 180°] after (7.5-18) |
| T12 | co-site | parameters of steps 1–9 identical for the 3 sectors of a site |
| T13 | Doppler | LOS component with v = 30 km/h, fc = 3.5 GHz, radial movement away from the BS: the phase advances −2π·97.22·t (sign per r̂_rx·v) — check through the FFT of H(t): peak at −97.22 Hz ± 1 Hz |
| T14 | form reciprocity | H[c,u,:,:,b] for R = T = 1 isotropic in NLOS has a uniform phase (Rayleigh test p > 0.01) |
| T15 | block fading | correlation between RBs of the same block = 1; between blocks \|ρ\| < 0.02; mean 1 ± 0.01 |
| T16 | pruning | no cluster kept with P_n < −25 dB from the maximum |
| T17 | reproducibility | same seed → bit-identical H (complex64) |

**Note T8 (measured bounds, `tests/test_fading_cdl_stochastic.py::test_realized_angular_spreads_t8`).**
Measured medians of the realized/LSP ratio (Annex A, eq. A-1, with C_φ/C_θ from Tab. 7.5-2/7.5-4):

| Scenario | ASA | ASD | ZSA | ZSD |
|---|---|---|---|---|
| UMa NLOS | 1.08 | 1.04 | 1.07 | 1.14 |
| UMi NLOS | 1.17 | 1.17 | **1.36** | 1.09 |
| UMa LOS | **0.51** | 0.94 | 1.00 | 0.99 |
| UMi LOS (informative) | 0.65 | 0.87 | 1.06 | 0.95 |

The two deviations from the original [0.8, 1.2] interval are properties of the §7.5 model itself, not implementation
errors:
* **UMi NLOS, ZSA ≈ 1.36×:** the intra-cluster spread c_ZSA = 7° (Tab. 7.5-6) is of the same order as the ZSA drawn
  by the LSP (median 10^µlgZSA ≈ 8° in UMi NLOS); the 20 rays of each cluster with offsets ±c_ZSA·α_m (Tab. 7.5-3) add
  to the spread between clusters and the realized ZSA stays systematically above the target. In UMa (c_ZSA = 7°,
  ZSA ≈ 18°) the effect is small (1.07).
* **LOS, ASA ≈ 0.5× (UMa) / 0.65× (UMi):** with K ≈ 9 dB the LOS ray carries ≈ 89 % of the power; the circular AS
  (eq. A-1) is dominated by it and an ASA target of ~60° is unreachable even with the C_φ(K) scaling of eq. 7.5-10
  (which only corrects the dispersion of the NLOS clusters). ASD/ZSA/ZSD have smaller targets and stay in [0.8, 1.2].

## 8. References
1. 3GPP TR 38.901 v17.0.0 (ETSI TR 138 901 V17.0.0, 2022-04): §7.1; §7.5 steps 1–12, eq. 7.5-1 to 7.5-30,
   Tab. 7.5-1 to 7.5-11; §7.6.2.2; §7.6.3 (Tab. 7.6.3.1-2, eq. 7.6-9/10); §7.6.6 (eq. 7.6-31); §7.7.1 (Tab. 7.7.1-1..5,
   eq. 7.7-0a/b); §7.7.2 (Tab. 7.7.2-1..5); §7.7.3 (eq. 7.7-1, Tab. 7.7.3-1/2); §7.7.5 (eq. 7.7-5); §7.7.6
   (eq. 7.7.6-1/2); Annex A (eq. A-1, A-2).
2. IST-WINNER II D1.1.2 v1.2 (2008), §3.3.1.
3. W. C. Jakes, *Microwave Mobile Communications*, Wiley, 1974.
4. Y. R. Zheng, C. Xiao, "Simulation models with correct statistical properties for Rayleigh fading channels",
   *IEEE Trans. Commun.*, 51(6), 2003.
5. T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2nd ed., Prentice Hall, 2002, §5.4.
6. 3GPP TS 36.101 V17.8.0 (ETSI TS 136 101 V17.8.0, 2023-01), Annex B.2.3 and B.2.3A (MIMO correlation matrices,
   including cross polarization) — checked.
