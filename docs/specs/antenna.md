# Specification — `antenna` and `precoder` (patterns, arrays, polarization, Type I codebook, grid of beams)

Status: specification for implementation (clean-room). Sources: 3GPP TR 38.901 v17.0.0 §7.1 (eq. 7.1-1 to 7.1-26),
§7.3 (Tab. 7.3-1, eq. 7.3-1 to 7.3-5), Tab. 7.8-1/7.8-2; 3GPP TS 38.214 v17 §5.2.2.2.1 (Type I single-panel codebook,
Tab. 5.2.2.2.1-1/-2/-3) — checked against TS 38.214 V17.5.0 (ETSI TS 138 214 V17.5.0, 2023-04); see `docs/standards_check.md`.

## 1. Purpose

1. BS element power pattern (Tab. 7.3-1) and polarized field patterns (models 1 and 2, §7.3.2).
2. Panel arrays (M_g, N_g, M, N, P) with spacings, element positions, response (steering) vector.
3. Mechanical orientation (bearing α, downtilt β, slant γ) and LCS↔GCS transformation (§7.1.3/7.1.4).
4. Electrical tilt through column weights (eq. 7.3-1) and array gain.
5. Omnidirectional (isotropic) UE with 1 or 2 polarizations.
6. Type I single-panel codebook (TS 38.214) for `precoder`/`csi`, and analog beamforming by grid of beams (optional).

## 2. Interface

`kind = "antenna"` (ARCHITECTURE.md: `gain_db(az, el) -> g` / array response):
```
class AntennaArray:
    n_elements: int                       # = Mg·Ng·M·N·P
    element_pos: ndarray[E,3]             # LCS, in wavelengths (λ)
    element_slant: ndarray[E]             # ζ [degrees] per element
    def element_gain_db(theta_lcs, phi_lcs) -> ndarray            # A'_dB (Tab. 7.3-1), broadcast
    def field_gcs(theta, phi, orientation) -> (F_theta[...,E], F_phi[...,E])   # field in GCS (√linear)
    def steering(theta, phi, orientation) -> a[...,E]             # exp(j2π r̂·d/λ), complex
    def gain_db(theta, phi, orientation, weights=None) -> g[...]  # directional gain (dBi) with port/tilt weights
    ports: PortMapping                    # element → port (CSI-RS) mapping with weights
```
- Angles in degrees, GCS (zenith θ ∈ [0,180], azimuth φ ∈ (−180,180]); `orientation = (α, β, γ)` in degrees per cell.
- `gain_db` is the one used by the large scale (coupling without fading): $G(\theta,\phi) = 10\log_{10}|\mathbf w^H(\mathbf a\odot\sqrt{\mathbf A})|^2$.
- Shapes: inputs `theta[C,U]`, `phi[C,U]` → `g[C,U]`; `steering` → `[C,U,E]`.

`kind = "precoder"`: `weights(H, csi) -> W[...,T,L]` (L layers). The `typeI_single_panel` class generates the codebook
and, given the PMI (i1, i2), returns W; `csi` chooses the PMI (§4.7).

## 3. Parameters

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `theta_3db` | 65 | 10–180 | degrees | Tab. 7.3-1 |
| `phi_3db` | 65 | 10–360 | degrees | Tab. 7.3-1 |
| `sla_v` | 30 | — | dB | Tab. 7.3-1 |
| `a_max` | 30 | — | dB | Tab. 7.3-1 |
| `g_e_max` | 8 | — | dBi | Tab. 7.3-1 |
| `(Mg, Ng, M, N, P)` | (1, 1, 4, 8, 2) | M,N ≥1; P ∈ {1,2} | — | §7.3 (project default: 64 elements) |
| `d_h`, `d_v` | 0.5, 0.5 | >0 | λ | §7.3 |
| `d_gh`, `d_gv` | N·d_h, M·d_v | — | λ | §7.3 (e.g. Tab. 7.8-2: 2.5) |
| `pol_slants` | P=1: [0]; P=2: [+45, −45] | — | degrees | §7.3.2 |
| `pol_model` | 2 | 1, 2 | — | §7.3.2 |
| `elec_tilt` (θ_etilt) | 102 (UMa/UMi), 110 (InH) | 0–180 | degrees | eq. 7.3-1; Tab. 7.8-1 |
| `orientation` (α, β, γ) | (sector azimuth, 0, 0) | — | degrees | §7.1.3 |
| `port_mapping` | `column_tilt` | `per_element`, `column_tilt`, `subarray` | — | §7.3.1; Tab. 7.8-1/7.8-2 |
| `ue_type` | `isotropic` | `isotropic`, `panel` | — | Tab. 7.8-1/7.8-2 |
| `ue_pols` | 1 (vertical) | 1, 2 (0°/+90°) | — | Tab. 7.8-1/7.8-2 |
| `codebook` | `typeI_single_panel` | — | — | TS 38.214 §5.2.2.2.1 |
| `(N1, N2)`, `(O1, O2)` | derived from the port (N, M) | Tab. 5.2.2.2.1-2 | — | TS 38.214 |
| `codebook_mode` | 1 | 1, 2 | — | TS 38.214 |
| `gob_az`, `gob_zen` | az: −60:15:60; zen: 90:6:120 | — | degrees | optional |

## 4. Equations

### 4.1 Element pattern (Tab. 7.3-1), LCS

$$A'_{\text{dB},V}(\theta') = -\min\!\left\{12\left(\frac{\theta'-90°}{\theta_{3dB}}\right)^2,\ SLA_V\right\},\quad \theta'\in[0°,180°] \tag{A-1}$$
$$A'_{\text{dB},H}(\phi') = -\min\!\left\{12\left(\frac{\phi'}{\phi_{3dB}}\right)^2,\ A_\text{max}\right\},\quad \phi'\in[-180°,180°] \tag{A-2}$$
$$A'_\text{dB}(\theta',\phi') = G_{E,\max} - \min\!\left\{-\big(A'_{\text{dB},V}(\theta') + A'_{\text{dB},H}(\phi')\big),\ A_\text{max}\right\}\quad[\text{dBi}] \tag{A-3}$$
(A-3) already includes the maximum gain G_E,max = 8 dBi (the "3D pattern" of the table is normalized to 0 dB; we add G_E,max).
Isotropic UE: $A'_\text{dB} = 0$ dBi.

### 4.2 LCS ↔ GCS (§7.1.3, eq. 7.1-7, 7.1-8, 7.1-15, 7.1-11)

Given (θ, φ) in GCS and the orientation (α, β, γ):
$$\theta' = \arccos\!\big(\cos\beta\cos\gamma\cos\theta + (\sin\beta\cos\gamma\cos(\phi-\alpha) - \sin\gamma\sin(\phi-\alpha))\sin\theta\big) \tag{A-4}$$
$$\phi' = \arg\!\big(\cos\beta\sin\theta\cos(\phi-\alpha) - \sin\beta\cos\theta + j(\cos\beta\sin\gamma\cos\theta + (\sin\beta\sin\gamma\cos(\phi-\alpha) + \cos\gamma\sin(\phi-\alpha))\sin\theta)\big) \tag{A-5}$$
$$\psi = \arg\!\big(\sin\gamma\cos\theta\sin(\phi-\alpha) + \cos\gamma(\cos\beta\sin\theta - \sin\beta\cos\theta\cos(\phi-\alpha)) + j(\sin\gamma\cos(\phi-\alpha) + \sin\beta\cos\gamma\sin(\phi-\alpha))\big) \tag{A-6}$$
$$\begin{bmatrix}F_\theta(\theta,\phi)\\F_\phi(\theta,\phi)\end{bmatrix} = \begin{bmatrix}\cos\psi & -\sin\psi\\ \sin\psi & \cos\psi\end{bmatrix}\begin{bmatrix}F'_{\theta'}(\theta',\phi')\\F'_{\phi'}(\theta',\phi')\end{bmatrix} \tag{A-7}$$
Power pattern: $A(\theta,\phi) = A'(\theta',\phi')$ (7.1-1). β > 0 tilts the boresight downwards (θ = 90° + β).
Rotation matrix (7.1-2/7.1-4) $\mathbf R = \mathbf R_Z(\alpha)\mathbf R_Y(\beta)\mathbf R_X(\gamma)$; element positions in GCS:
$\mathbf d^\text{GCS} = \mathbf R\,\mathbf d^\text{LCS}$.

### 4.3 Polarization (§7.3.2)

Model 2 (default; eq. 7.3-4/7.3-5), slant ζ:
$$F'_{\theta'} = \sqrt{A'(\theta',\phi')}\cos\zeta,\qquad F'_{\phi'} = \sqrt{A'(\theta',\phi')}\sin\zeta \tag{A-8}$$
Model 1 (eq. 7.3-3):
$$\begin{bmatrix}F'_{\theta'}\\F'_{\phi'}\end{bmatrix} = \begin{bmatrix}\cos\psi' & -\sin\psi'\\ \sin\psi' & \cos\psi'\end{bmatrix}\begin{bmatrix}\sqrt{A'(\theta',\phi')}\\0\end{bmatrix},\quad
\cos\psi' = \frac{\cos\zeta\sin\theta' + \sin\zeta\sin\phi'\cos\theta'}{\sqrt{1-(\cos\zeta\cos\theta' - \sin\zeta\sin\phi'\sin\theta')^2}},\ 
\sin\psi' = \frac{\sin\zeta\cos\phi'}{\sqrt{1-(\cos\zeta\cos\theta' - \sin\zeta\sin\phi'\sin\theta')^2}} \tag{A-9}$$
(A' in linear scale; ζ = 0 → vertical; ±45° → cross-pol.) Protect the denominator (ε = 1e-12) at the poles.

### 4.4 Panel geometry (§7.3, Fig. 7.3-1)

Element (m_g, n_g, m, n, p), m = 1..M (row, vertical), n = 1..N (column, horizontal), p = 1..P. Position in LCS
(x' towards broadside, y' horizontal with increasing column, z' vertical), in λ:
$$\mathbf d' = \big[0,\ (n-1)d_H + (n_g-1)d_{g,H},\ (m-1)d_V + (m_g-1)d_{g,V}\big] \tag{A-10}$$
Co-located elements p=1,2 occupy the same position. Index order e (contract, used in H[…,T,…]):
`e = (((p·Mg + mg)·Ng + ng)·N + n)·M + m` (0-based indices) — i.e. polarization is the slowest index.
Optional: centre the array (subtract the mean of the positions) — default is **not** to centre (the phase reference is
element (0,0,0,0)); |H|² does not depend on it.

Response (steering) vector in GCS:
$$a_e(\theta,\phi) = \exp\!\big(j2\pi\,\hat r(\theta,\phi)^T\mathbf R\,\mathbf d'_e\big),\quad \hat r = [\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta]^T \tag{A-11}$$

### 4.5 Electrical tilt and port mapping (§7.3.1, eq. 7.3-1)

Column weights (M vertical elements of the same polarization mapped to one port):
$$w_m = \frac{1}{\sqrt M}\exp\!\left(-j2\pi(m-1)\frac{d_V}{\lambda}\cos\theta_\text{etilt}\right),\quad m=1..M \tag{A-12}$$
θ_etilt ∈ [0°, 180°], 90° = perpendicular to the array. Port gain in direction (θ, φ) (LCS, without mechanical tilt):
$$G_\text{port}(\theta,\phi) = A'_\text{dB}(\theta,\phi) + 10\log_{10}\Big|\sum_{m=1}^M w_m^* \,e^{j2\pi(m-1)d_V\cos\theta}\Big|^2 \tag{A-13}$$
(with the conjugate $w_m^*$ ⇒ the peak is at θ = θ_etilt; equivalent to applying $\mathbf w^H\mathbf a$.)
Maximum array gain (matched weights, normalized power ‖w‖ = 1): $G_\max = G_{E,\max} + 10\log_{10}(N_\text{elem})$.

Mappings: `per_element` (each element = a port, T = E); `column_tilt` (each column×polarization = a port with
(A-12): T = P·N·Mg·Ng, e.g. Tab. 7.8-2 config. 1 with M=4,N=4,P=2: all 16 elements per polarization → 1 port);
`subarray` (K×1 blocks).

### 4.6 Type I single-panel codebook (TS 38.214 §5.2.2.2.1) — checked (V17.5.0)

CSI-RS ports: $P_\text{CSI-RS} = 2N_1N_2$ (dual polarization; first half = +45° slant, second = −45°).
Port index within one polarization: $i = n_1 N_2 + n_2$, n1 = 0..N1−1 (dimension 1, horizontal: N1 = N·Ng),
n2 = 0..N2−1 (dimension 2, vertical: N2 = number of vertical ports).

Supported configurations (Tab. 5.2.2.2.1-2):

| Ports | (N1, N2) | (O1, O2) |
|---|---|---|
| 4 | (2,1) | (4,1) |
| 8 | (2,2) | (4,4) |
| 8 | (4,1) | (4,1) |
| 12 | (3,2) | (4,4) |
| 12 | (6,1) | (4,1) |
| 16 | (4,2) | (4,4) |
| 16 | (8,1) | (4,1) |
| 24 | (4,3) | (4,4) |
| 24 | (6,2) | (4,4) |
| 24 | (12,1) | (4,1) |
| 32 | (4,4) | (4,4) |
| 32 | (8,2) | (4,4) |
| 32 | (16,1) | (4,1) |

DFT vectors:
$$u_m = \big[1,\ e^{j\frac{2\pi m}{O_2N_2}},\ \dots,\ e^{j\frac{2\pi m(N_2-1)}{O_2N_2}}\big]^T\ (u_m = 1\text{ if }N_2=1),\qquad
v_{l,m} = \big[u_m^T,\ e^{j\frac{2\pi l}{O_1N_1}}u_m^T,\ \dots,\ e^{j\frac{2\pi l(N_1-1)}{O_1N_1}}u_m^T\big]^T \tag{A-14}$$
$$\varphi_n = e^{j\pi n/2},\quad n\in\{0,1,2,3\} \tag{A-15}$$

1 layer, codebookMode = 1: $i_{1,1}\in\{0..N_1O_1-1\}$, $i_{1,2}\in\{0..N_2O_2-1\}$, $i_2\in\{0..3\}$; l = i11, m = i12, n = i2:
$$W^{(1)}_{l,m,n} = \frac{1}{\sqrt{P_\text{CSI-RS}}}\begin{bmatrix}v_{l,m}\\ \varphi_n v_{l,m}\end{bmatrix} \tag{A-16}$$

2 layers, codebookMode = 1: $i_2\in\{0,1\}$; $l' = l + k_1$, $m' = m + k_2$ with (k1, k2) from $i_{1,3}$ (Tab. 5.2.2.2.1-3):
$$W^{(2)}_{l,l',m,m',n} = \frac{1}{\sqrt{2P_\text{CSI-RS}}}\begin{bmatrix}v_{l,m} & v_{l',m'}\\ \varphi_n v_{l,m} & -\varphi_n v_{l',m'}\end{bmatrix} \tag{A-17}$$

Tab. 5.2.2.2.1-3 (i13 → (k1, k2)) — checked against TS 38.214 V17.5.0 (Tab. 5.2.2.2.1-1 and -2 above as well):

| i13 | N1 > N2 > 1 | N1 = N2 | N1 = 2, N2 = 1 | N1 > 2, N2 = 1 |
|---|---|---|---|---|
| 0 | (0, 0) | (0, 0) | (0, 0) | (0, 0) |
| 1 | (O1, 0) | (O1, 0) | (O1, 0) | (O1, 0) |
| 2 | (0, O2) | (0, O2) | — | (2O1, 0) |
| 3 | (2O1, 0) | (O1, O2) | — | (3O1, 0) |

Indices l' (and m') are taken modulo N1O1 (N2O2). Checked: the TS does **not** limit i11 (i11 ∈ 0..N1O1−1, and
l' = i11 + k1 may exceed N1O1−1), but v_{l,m} of (A-14) is periodic in l with period N1O1 (and in m with period N2O2),
so the modulo is exactly equivalent.

2 ports (Tab. 5.2.2.2.1-1): 1 layer, TPMI 0..3: $\frac{1}{\sqrt2}[1, 1]^T, \frac{1}{\sqrt2}[1, j]^T, \frac{1}{\sqrt2}[1, -1]^T, \frac{1}{\sqrt2}[1, -j]^T$;
2 layers, 0..1: $\frac12\begin{bmatrix}1&1\\1&-1\end{bmatrix}$, $\frac12\begin{bmatrix}1&1\\j&-j\end{bmatrix}$.

codebookMode = 2 and 3–8 layers: out of scope of phase 1 (mark as `NotImplemented`).

### 4.7 PMI/RI selection (reference for `csi`)
For each RI ∈ {1,2} and codebook W, with $\mathbf H_b$ [R×T] per RB and noise+interference σ²:
$$C(W) = \sum_{b}\log_2\det\!\Big(\mathbf I + \frac{1}{\sigma^2}\mathbf W^H\mathbf H_b^H\mathbf H_b\mathbf W\Big),\quad \text{PMI}^\* = \arg\max_W C(W) \tag{A-18}$$
(subband: sum restricted to the RBs of the subband for i2; wideband i1). Efficient implementation: for 1 layer,
$C \approx \sum_b\log_2(1 + \|\mathbf H_b\mathbf w\|^2/\sigma^2)$, evaluate all the columns with a batched matrix product.

### 4.8 Analog grid of beams (optional)
Beam k pointed at (θ_k, φ_k): $\mathbf w_k = \mathbf a(\theta_k,\phi_k)/\sqrt{E}$ (over the elements of one polarization of one
panel). Gain at the UE: $G_k(\theta,\phi) = A_\text{dB}(\theta,\phi) + 10\log_{10}|\mathbf w_k^H\mathbf a(\theta,\phi)|^2$.
Selection: $k^\* = \arg\max_k$ RSRP_k (with or without fading). Default grid: φ_k ∈ {−60, −45, …, 60}° (relative to the
boresight), θ_k ∈ {90, 96, …, 120}°.

## 5. Algorithm
1. Build the positions (A-10), slants and port mapping.
2. Per query: GCS→LCS (A-4..A-6) per cell (orientation), pattern (A-1..A-3), field (A-8/A-9), rotation (A-7).
3. `steering` (A-11) with $\mathbf R\mathbf d'$ precomputed per cell.
4. `gain_db` = pattern + array factor with the port weights (A-13) (the large scale uses port 0 / the tilt weights).
5. Codebook: generate all W matrices once per (N1,N2,O1,O2,RI) and cache them (`[n_pmi, T, L]`).

## 6. Test cases

### 6.1 Element (Tab. 7.3-1)

| (θ', φ') [°] | A'_dB [dBi] |
|---|---|
| (90, 0) | 8.000 |
| (90, 30) | 5.444 |
| (90, ±32.5) | 5.000 (−3 dB) |
| (122.5, 0) | 5.000 (−3 dB) |
| (90, 60) | −2.225 |
| (90, 90) | −15.006 |
| (90, 180) | −22.000 (floor −30 dB + 8) |
| (102, 0) | 7.591 |
| (110, 0) | 6.864 |
| (120, 0) | 5.444 |
| (150, 0) | −2.225 |
| (120, 60) | −4.781 |

### 6.2 LCS transformation (A-4..A-6) — (θ, φ; α, β, γ) → (θ', φ', ψ), A

| Case | θ' | φ' | ψ | A [dBi] |
|---|---|---|---|---|
| (90, 0; 0, 0, 0) | 90 | 0 | 0 | 8.000 |
| (100, 0; 0, 10, 0) | 90 | 0 | 0 | 8.000 (10° downtilt points to θ=100°) |
| (60, 0; 0, 10, 0) | 50 | 0 | 0 | 3.456 |
| (90, 30; 30, 0, 0) | 90 | 0 | 0 | 8.000 |
| (90, 90; 30, 0, 0) | 90 | 60 | 0 | −2.225 |
| (90, 270; 270, 0, 0) | 90 | 0 | 0 | 8.000 |
| (90, 0; 0, 0, 45) | 90 | 0 | 45 | 8.000 |
| (120, 150; 150, 12, 0) | 108 | 0 | 0 | 7.080 |
| (95, 40; 30, 10, 0) | 85.1511 | 9.9977 | 1.7341 | 7.649 |

### 6.3 Arrays
- 10-element column (Tab. 7.8-1: M=10, d_V = 0.5λ, θ_etilt = 102°), φ = 0: G(102°) = 17.591 dBi (= 8 + 10 −
  0.409); G(90°) = −10.260; G(95°) = 11.951; G(110°) = 9.145; G(120°) = 2.451; G(80°) = −8.195; G(102°, φ=60°) = 7.366.
- 8×8 URA, P=1, weights matched at boresight: 8 + 10log10(64) = 26.062 dBi; with 4×8×2 (64 elements) and weights over
  one polarization (32 elem.): 8 + 15.051 = 23.051 dBi.
- Generic maximum gain: for any (M,N) and steering direction inside the main lobe of the element,
  max G = A'_dB(direction) + 10log10(M·N) (tolerance 1e-9 dB).
- The weights of (A-12) have ‖w‖ = 1.
- Polarization: model 2 with ζ = ±45° → |F_θ|² + |F_φ|² = A (eq. 7.3-2) in any direction (1e-12); same for model 1.
- Dual polarization ±45°: correlation ⟨F^{(+45)}, F^{(−45)}⟩ = 0 at boresight.

### 6.4 Codebook
- N1=4, N2=1, O1=4, O2=1 (8 ports): i11=0, i2=0 → W = (1/√8)·**1**₈; i11=4, i2=1 → v = [1, j, −1, −j],
  W = (1/√8)[v; j·v].
- ‖W‖_F² = 1 for all matrices (1 and 2 layers); 2 layers: $W^HW = \frac12 I_2$ (orthogonal columns) for every
  i13 and i2 (with i13 = 0 the orthogonality comes from the ±φ_n sign).
- Number of 1-layer PMIs = N1O1·N2O2·4: (4,1,4,1) → 64; (4,2,4,4) → 512.
- Beamforming gain: single-polarization channel h_i = e^{j2π l₀ i/(O1N1)} (N1 = 4, O1 = 4, l₀ = 5): exhaustive search
  returns i11 = 5 and |v^H h|²/N1 = N1 = 4 (6.02 dB).
- 2 ports: matrices exactly as in the table; selection (A-18) with H = [1, j] (R=1) → TPMI = 3 (w = [1, −j]/√2, |Hw|² = 2; TPMI 1 gives 0).

## 7. References
1. 3GPP TR 38.901 v17.0.0: §7.1.1–7.1.4 (eq. 7.1-1 to 7.1-26), §7.3 (Tab. 7.3-1, Fig. 7.3-1, eq. 7.3-1 to 7.3-5),
   Tab. 7.8-1 and 7.8-2.
2. 3GPP TS 38.214 V17.5.0 (ETSI TS 138 214 V17.5.0, 2023-04), "NR; Physical layer procedures for data", §5.2.2.2.1,
   Tab. 5.2.2.2.1-1, -2, -3 — checked.
3. 3GPP TR 36.897 v13.0.0 (port virtualization/DFT, cited in Tab. 7.8-1).
