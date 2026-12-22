# Specification — `shadowing` (log-normal shadow fading with spatial correlation) and LSP generator

Status: specification for implementation (clean-room). Sources: 3GPP TR 38.901 v17.0.0 §7.4.1 (Tab. 7.4.1-1),
§7.4.4 (eq. 7.4-5), §7.5 step 4, Tab. 7.5-6 (spatial and cross correlation of the LSPs), §7.6.3 (spatial consistency,
Tab. 7.6.3.1-2); literature on the generation of Gaussian fields (Dietrich & Newsam 1997; Wood & Chan 1994).

## 1. Purpose

1. Generate the shadow fading SF [dB] per link (site, UE), Gaussian with zero mean and standard deviation σ_SF per
   scenario/state, with exponential spatial autocorrelation (eq. 7.4-5) and independence between sites.
2. Provide the **common generator of spatially correlated Gaussian fields** (`CorrelatedFieldBank`), also used
   by: the LSPs of the stochastic model (`fading.md` §5 step 4), the spatially consistent LOS state and O2I variables
   (§7.6.3.3), and the cluster/ray variables (§7.6.3.1).
3. Keep temporal consistency under mobility: the SF of a moving UE is read from the same field.

## 2. Interface

`kind = "shadowing"`. Signature (ARCHITECTURE.md):
```
sample(positions, los, rng) -> sf_db[C,U]
```
Details:
```
reset(dep: DeploymentResult, scenario, rng) -> None          # creates fields (lazily) per (site, state, floor)
sample(positions[U,3], los[C,U], rng, *, indoor[U], floor[U], cell_site[C]) -> sf_db[C,U]
sigma_db(los[C,U], indoor[U], d2d[C,U]) -> sigma[C,U]
```
- Positive `sf_db` = more received power (Tab. 7.5-6 note 2). The engine applies `PL_total = PL + O2I − SF`.
- Links of co-located sectors get the **same** SF (§7.5 step 4).
- `rng`: stream `shadowing` (SeedSequence), consumed only in `reset` (the fields are generated once per drop;
  `sample` is deterministic given the position).

Classes: `none` (SF = 0), `iid` (no spatial correlation), `spatial` (default; field by circulant embedding),
`cholesky` (exact at the positions, small U), `lsp_coupled` (SF taken from the LSP vector generated with cross
correlation — mandatory when `fading=stochastic_38901`, so that SF and DS/AS have the correlation of Tab. 7.5-6).

Public utility in `channel/shadowing/fields.py`:
```
class CorrelatedFieldBank:
    def __init__(self, area_bbox, rng, method="circulant", resolution_factor=10)
    def normal(key: tuple, dcor: float, xy[N,2]) -> z[N]     # N(0,1), autocorr exp(-d/dcor); key identifies the field
    def uniform(key, dcor, xy) -> u[N]                        # = Φ(normal(...)), U(0,1) marginal
```
`key` = (purpose, site, state, floor, index) — fields with different keys are independent; same key → same field
(cache). Fields are created on demand and derive their seed from `hash(key)` through a deterministic
`SeedSequence.spawn` (independent of the call order).

## 3. Parameters

### 3.1 Standard deviation σ_SF [dB] (Tab. 7.4.1-1; O2I: Tab. 7.5-6)

| Scenario | LOS | NLOS | O2I (Tab. 7.5-6) | Optional NLOS |
|---|---|---|---|---|
| UMa | 4 | 6 | 7 | 7.8 |
| UMi-Street Canyon | 4 | 7.82 | 7 | 8.2 |
| RMa | 4 (d2D ≤ d_BP), 6 (d2D > d_BP) | 8 | 8 | — |
| InH-Office | 3 | 8.03 | — | 8.29 |
| TR 36.873 O2I (< 6 GHz, Tab. 7.4.3-3) | — | — | 7 | — |

For an O2I UE: use σ from the O2I column (the LOS/NLOS state of the outdoor part affects the pathloss, not σ) —
decision aligned with Tab. 7.5-6, where O2I is a separate LSP column. The penetration loss σ_P
(`pathloss_los.md` §4.9) is separate.

### 3.2 Correlation distances [m] of the LSPs (Tab. 7.5-6, "Correlation distance in the horizontal plane")

| Scenario / state | DS | ASD | ASA | SF | K | ZSA | ZSD |
|---|---|---|---|---|---|---|---|
| UMi LOS | 7 | 8 | 8 | 10 | 15 | 12 | 12 |
| UMi NLOS | 10 | 10 | 9 | 13 | — | 10 | 10 |
| UMi O2I | 10 | 11 | 17 | 7 | — | 25 | 25 |
| UMa LOS | 30 | 18 | 15 | 37 | 12 | 15 | 15 |
| UMa NLOS | 40 | 50 | 50 | 50 | — | 50 | 50 |
| UMa O2I | 10 | 11 | 17 | 7 | — | 25 | 25 |
| RMa LOS | 50 | 25 | 35 | 37 | 40 | 15 | 15 |
| RMa NLOS | 36 | 30 | 40 | 120 | — | 50 | 50 |
| RMa O2I | 36 | 30 | 40 | 120 | — | 50 | 50 |
| InH LOS | 8 | 7 | 5 | 10 | 4 | 4 | 4 |
| InH NLOS | 5 | 3 | 3 | 6 | — | 4 | 4 |

### 3.3 Correlation distances for spatial consistency [m] (Tab. 7.6.3.1-2)

| Variable | RMa LOS/NLOS/O2I | UMi LOS/NLOS/O2I | UMa LOS/NLOS/O2I | Indoor |
|---|---|---|---|---|
| Cluster and ray random variables | 50 / 60 / 15 | 12 / 15 / 15 | 40 / 50 / 15 | 10 |
| LOS/NLOS state | 60 | 50 | 50 | 10 |
| Indoor/outdoor state | 50 | 50 | 50 | N/A |

§7.6.3.3: spatially consistent d2D-in = minimum of two consistent uniforms U(0,25) with d_cor = 25 m;
σ_P (penetration deviation) consistent with d_cor = 10 m; building type (low/high loss) with a consistent uniform of
d_cor = 50 m compared to P1 (low-loss probability).

### 3.4 Component parameters

| Parameter | Default | Range | Unit | Note |
|---|---|---|---|---|
| `method` | `circulant` | `circulant`, `cholesky`, `sos`, `iid` | — | §4 |
| `resolution_factor` | 10 | 4–50 | — | Δ = d_cor / resolution_factor |
| `max_grid_points` | 4·10⁶ | — | points | above this, Δ is increased and a warning is emitted |
| `padding_factor` | ≥ 3·d_cor margin | — | m | avoids spurious circular correlation |
| `inter_site_corr` | 0.0 | 0–1 | — | TR 38.901 §7.5 step 4: links of different sites uncorrelated; 0.5 between cells is the value of 3GPP TR 36.814 V9.0.0 Tab. A.2.1.1.2-3 (**corrected**: it does not come from ITU-R M.2135-1) |
| `per_floor_independent` | true | bool | — | Tab. 7.5-6 note 3 |
| `float_dtype` | float32 (fields) | — | — | memory |

## 4. Generation method — choice and rationale

**Chosen (default): circulant embedding (FFT) on a regular grid + normalized bilinear interpolation.**

Rationale:
- *Exact* on the grid for the exponential covariance $R(\Delta x)=e^{-\Delta x/d_\text{cor}}$ (eq. 7.4-5), because the
  isotropic exponential covariance is positive definite in R², and the torus embedding with a margin ≥ ~3 d_cor produces
  negligible negative eigenvalues (checked: ratio λ_min/λ_max ≈ −7·10⁻⁵ for a 400×400 grid, Δ = d_cor/10; they are
  set to zero).
- Cost O(G log G) per field (G grid points), independent of the number of UEs; O(1) queries per position — suited
  to mobility (the UE reads the same field as it moves; automatic temporal consistency).
- Two independent realizations per FFT (real and imaginary parts).
- Alternatives rejected as default: *2D filtering of white noise* (convolving noise with an exponential kernel does
  **not** produce an exponential covariance — it produces the autoconvolution of the kernel; it would require the kernel =
  spectral square root, which is exactly circulant embedding); *sum of sinusoids* (approximates the covariance only
  asymptotically in the number of sinusoids and has periodicity artefacts; kept as the `sos` option for huge/continuous
  areas); *Cholesky* (exact, but O(U³) and does not support mobility without recomputing; `cholesky` option for
  U ≤ 3000 and validation).

### 4.1 Circulant embedding (Dietrich & Newsam 1997; Wood & Chan 1994)

For a field with d_cor and bounding box [x0, x1]×[y0, y1] (drop area + mobility margin):
1. Δ = d_cor / `resolution_factor`; n_x = ⌈(x1−x0)/Δ⌉+1, n_y likewise.
2. Torus of dimensions P_x ≥ 2 n_x, P_y ≥ 2 n_y (next size with small factors; and P·Δ ≥ (n+3·d_cor/Δ)·Δ).
3. First row of the circulant block (toroidal distances):
   $$c[i,j] = \exp\!\left(-\frac{\Delta\sqrt{\min(i,P_x-i)^2 + \min(j,P_y-j)^2}}{d_\text{cor}}\right) \tag{S-1}$$
4. Eigenvalues: $\Lambda = \mathrm{Re}\,\mathrm{FFT2}(c)$; $\Lambda \leftarrow \max(\Lambda, 0)$.
5. $Z = \xi_1 + j\xi_2$, ξ ~ N(0,1) i.i.d. [P_x, P_y]; $F = \mathrm{FFT2}\big(\sqrt{\Lambda/(P_xP_y)}\odot Z\big)$.
6. Independent fields: $f_1 = \mathrm{Re}\,F[0{:}n_x, 0{:}n_y]$, $f_2 = \mathrm{Im}\,F[0{:}n_x, 0{:}n_y]$, both with
   $\mathrm{Cov}(f[p], f[q]) = c(p-q)$, variance 1.

### 4.2 Normalized bilinear interpolation (preserves unit variance)

For a point x with the 4 grid neighbours q_1..q_4 and bilinear weights w (Σw = 1):
$$z(\mathbf x) = \frac{\sum_i w_i f(q_i)}{\sqrt{\mathbf w^T \mathbf R\, \mathbf w}},\qquad R_{ik} = e^{-\|q_i-q_k\|/d_\text{cor}} \tag{S-2}$$
The denominator (exact, 4×4 with only 3 distinct distances: 0, Δ, √2Δ) corrects the variance loss of the interpolation
(at the centre of the cell with Δ = d_cor/10: wᵀRw = 0.919, i.e. −8 % without correction).

### 4.3 Cholesky (exact at the positions)
$\mathbf R_{uv} = e^{-\|\mathbf x_u - \mathbf x_v\|_{xy}/d_\text{cor}}$, $\mathbf R = \mathbf L\mathbf L^T$ (jitter 1e-10·I),
$\mathbf z = \mathbf L\boldsymbol\xi$. Used in the tests as the reference.

### 4.4 Sum of sinusoids (`sos` option)
$z(\mathbf x) = \sqrt{2/N_s}\sum_{k=1}^{N_s}\cos(\mathbf k_k\cdot\mathbf x + \phi_k)$, φ_k ~ U(0,2π), wave vectors
$\mathbf k_k$ with uniform direction and modulus sampled from the radial spectral density of the 2D exponential covariance,
$S(k) \propto d_\text{cor}^2 / (1 + (k d_\text{cor})^2)^{3/2}$ — normalized radial density $p(k) = k\,S(k)\,2\pi$,
sampled by inversion: $k = \frac{1}{d_\text{cor}}\sqrt{(1-u)^{-2} - 1}$, u ~ U(0,1). N_s ≥ 500. (Derivation: the 2D
Fourier transform of $e^{-r/d}$ ∝ $d^2/(1+k^2d^2)^{3/2}$; radial CDF $1 - (1+k^2d^2)^{-1/2}$ — derivation checked
analytically: $\int_0^\infty e^{-r/d}J_0(kr)\,r\,dr = d^2/(1+k^2d^2)^{3/2}$; test T6 checks it numerically.)

## 5. Algorithm

### 5.1 Standalone shadowing (`method=circulant`, without stochastic fading)
1. `reset`: for each site s, state e ∈ {LOS, NLOS, O2I}, floor f (if `per_floor_independent`), register the key
   `("SF", s, e, f)` with d_cor = Tab. 7.5-6 (SF column) and σ = §3.1. Fields created on demand.
2. `sample`: for each (site, UE): state e = O2I if indoor, otherwise the LOS/NLOS state of the link (the state of the
   site — shared by the sectors); `sf = σ(e) · z_{(SF,s,e,f)}(x_u)`. Broadcast to the cells of the site.
3. Correlation between sites (optional, `inter_site_corr = ρ`): $z_s = \sqrt{\rho}\,z_\text{common} + \sqrt{1-\rho}\,z_{s}^\text{own}$
   with one common field per state.

### 5.2 Generator of correlated LSPs (used by `lsp_coupled` and by `fading`)
TR 38.901 §7.5 step 4 (procedure of clause 3.3.1 of WINNER II D1.1.2 [ref. 14 of the TR]), vector in the order
$\mathbf s_M = [s_\text{SF}, s_K, s_\text{DS}, s_\text{ASD}, s_\text{ASA}, s_\text{ZSD}, s_\text{ZSA}]^T$ (K omitted in NLOS/O2I):
1. For each LSP k, an independent normal field $\xi_k(\mathbf x)$ with d_cor,k from Tab. 7.5-6 (key `("LSP", k, s, e, f)`).
2. Cross-correlation matrix $\mathbf C_{M\times M}$ from Tab. 7.5-6 (`fading.md` §3.2); $\mathbf C = \mathbf L\mathbf L^T$
   (Cholesky; all the matrices of the standard are PD — smallest eigenvalue: UMi LOS 0.0105, NLOS 0.0382, O2I 0.0155; UMa
   LOS 0.0026, NLOS 0.0162, O2I 0.0155; RMa LOS 0.2236, NLOS 0.1467, O2I 0.1653; InH LOS 0.0007, NLOS 0.103).
3. $\tilde{\mathbf s} = \mathbf L\,\boldsymbol\xi(\mathbf x_u)$ (correlated N(0,1)).
4. Transformation to the LSP domain:
   $$SF = \sigma_\text{SF}\,\tilde s_\text{SF}\ [\text{dB}],\quad K = \mu_K + \sigma_K\,\tilde s_K\ [\text{dB}],\quad
   X = 10^{\mu_{\lg X} + \sigma_{\lg X}\tilde s_X}\ (X\in\{DS[s], ASD, ASA, ZSD, ZSA\ [°]\}) \tag{S-3}$$
5. Limits (step 4): ASA, ASD ≤ 104°; ZSA, ZSD ≤ 52°.
6. Equal for co-located sectors; uncorrelated between floors (Tab. 7.5-6 note 3).

Note: mixing fields with different d_cor through $\mathbf L\boldsymbol\xi$ makes the autocorrelation of each LSP a
combination of exponentials (an approximation accepted in the WINNER/3GPP procedure).

### 5.3 Spatial consistency (§7.6.3)
- LOS state (§7.6.3.3): `u = bank.uniform(("LOS", s, f), dcor_los, x_u)`; LOS if `u < Pr_LOS(d2D-out)`.
- Indoor state: likewise with `indoor_ratio` (only if `deployment.spatially_consistent_indoor=True`).
- O2I: σ_P·`bank.normal(("O2I_P", s?), 10, x)` (per UE: use a key without site — the penetration belongs to the UE),
  building type `bank.uniform(("BLDG",), 50, x) < P1`, d2D-in = 25·min(u1, u2) with `u_i = bank.uniform(("DIN", i), 25, x)`.
- Cluster/ray variables (delays, per-cluster shadowing, offsets and signs of angles — §7.6.3.1): one key per
  (site, state, cluster n, variable), d_cor from Tab. 7.6.3.1-2; consumed by `fading` when
  `spatial_consistency=True`. Angle signs and ray coupling stay fixed during the drop (§7.6.3.1).

## 6. Test cases

| # | Test | Expected |
|---|---|---|
| T1 | mean and variance (circulant, d_cor=50, Δ=5, 20 fields 200×200) | mean 0 ± 0.05; variance 1 ± 0.05 (measured on the prototype: 0.97 — finite-sample bias due to correlation; use 50 fields or subtract the expected effect) |
| T2 | autocorrelation | ρ̂(10 m) = e^{−0.2} = 0.8187 ± 0.03; ρ̂(50 m) = e^{−1} = 0.3679 ± 0.03; ρ̂(100 m) = e^{−2} = 0.1353 ± 0.03 (d_cor=50) |
| T3 | UMa NLOS SF in pairs of UEs 10 m apart | ρ̂ = e^{−10/50} = 0.8187; UMa LOS at 10 m: e^{−10/37} = 0.7632; UMi LOS at 5 m: e^{−0.5} = 0.6065 (tol ± 0.03, 10⁴ pairs) |
| T4 | deviation per scenario | std(SF) UMa NLOS = 6.00 ± 0.1 dB; UMi NLOS = 7.82 ± 0.12; InH LOS = 3.00 ± 0.05 (samples at points far apart ≫ d_cor) |
| T5 | normalized interpolation | for 10⁵ random points, var(z) = 1 ± 0.02 (without the (S-2) normalization: ≈ 0.95); wᵀRw at the centre of the cell with Δ=d/10 = 0.9190 ± 1e-4 |
| T6 | circulant vs Cholesky | two-sample KS on the empirical ρ̂ per distance bin: differences < 0.03; `sos` method with N_s=1000: ρ̂(d_cor) = 0.368 ± 0.04 |
| T7 | independence between sites | ρ̂ between the SF of distinct sites at the same UE: \|ρ\| < 0.02 (10⁴ UEs); with inter_site_corr=0.5 → 0.5 ± 0.03 |
| T8 | co-site | the 3 sectors of the site have an identical SF (bit for bit) |
| T9 | floors | UEs at the same (x,y) on different floors: \|ρ\| < 0.03 |
| T10 | LSP cross correlation (UMa NLOS, independent points) | ρ̂(DS, SF) = −0.4 ± 0.02; ρ̂(ASD, DS) = 0.4; ρ̂(ASA, SF) = 0 ± 0.02; ρ̂(ZSD, ASD) = 0.5 (on log10 of the LSPs) |
| T11 | LSP medians (UMa NLOS, fc = 3.5 → uses fc = 6, Tab. 7.5-6 note 6) | median DS = 10^{−6.28 − 0.204·log10(6)} s = 10^{−6.43875} = 363.9 ns ± 2 %; median ASA = 10^{2.08 − 0.27·log10 6} = 10^{1.86990} = 74.1° ± 2 % (before clipping at 104°) |
| T12 | temporal consistency | UE moving 0.1 m: small \|ΔSF\|, E[ΔSF²] = 2σ²(1 − e^{−0.1/d_cor}) ± 10 % |
| T13 | consistent LOS (UMi, d_cor 50 m) | marginal P(LOS) = Pr_LOS(d) ± 0.01; two UEs 5 m apart: P(equal states) > 0.9 |
| T14 | reproducibility/order | same keys and seed → same fields, regardless of the creation order |

## 7. References
1. 3GPP TR 38.901 v17.0.0: Tab. 7.4.1-1 (σ_SF); §7.4.4 eq. 7.4-5; §7.5 step 4; Tab. 7.5-6 Part 1 and 2 (correlations,
   notes 2, 3, 6, 7); §7.6.3.1 (Tab. 7.6.3.1-2); §7.6.3.3.
2. IST-WINNER II D1.1.2 v1.2, "WINNER II Channel Models", 2008, §3.3.1 (generation of correlated LSPs).
3. C. R. Dietrich, G. N. Newsam, "Fast and exact simulation of stationary Gaussian processes through circulant
   embedding of the covariance matrix", *SIAM J. Sci. Comput.*, 18(4), 1997.
4. A. T. A. Wood, G. Chan, "Simulation of stationary Gaussian processes in [0,1]^d", *J. Comput. Graph. Stat.*, 3(4), 1994.
5. M. Gudmundson, "Correlation model for shadow fading in mobile radio systems", *Electronics Letters*, 27(23), 1991.
6. 3GPP TR 36.814 V9.0.0 (2010-03), Tab. A.2.1.1.2-3 — shadowing correlation of 0.5 between cells (corrected;
   ITU-R M.2135-1 does not fix this value).
