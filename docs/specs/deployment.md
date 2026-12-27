# Specification — `deployment` (layouts, scenarios and UE placement)

Status: specification for implementation (clean-room, from 3GPP TR 38.901 v17.0.0, 3GPP TR 36.873 and ITU-R
M.2412-0). The items previously marked CONFERIR have been checked; see `docs/standards_check.md`.

## 1. Purpose

Generate, at every *drop* (`reset(seed)`), the geometry of the simulation:

- 3D positions of the cells (sectors) and their boresight azimuths/downtilts;
- 3D positions of the UEs, indoor/outdoor/in-car state, floor, indoor distance `d2D-in`, building type (O2I low/high loss);
- the *wrap-around* displacement vectors (for the distance computation in `channel/`).

Supported layouts: (a) hexagonal grid of sites with 1 or 3 sectors (19 sites / 7 sites / N rings), with wrap-around;
(b) indoor office (InH) 120 m × 50 m with 12 sites; (c) PPP (Poisson point process) of sites in a rectangle;
(d) explicit positions (user list).

## 2. Interface

`kind = "deployment"`. Signature from `core/interfaces/` (ARCHITECTURE.md):

```
place(cfg, rng) -> (cell_pos[C,3], cell_azimuth[C], ue_pos[U,3], indoor[U])
```

Besides the tuple above, the implementation MUST return a `DeploymentResult` object (dataclass) accessible through
the `last_result` attribute or through `place_full(cfg, rng)`, with the extra fields below (all NumPy arrays, SoA):

| Field | Shape | Type / unit | Description |
|---|---|---|---|
| `cell_pos` | `[C,3]` | float64, m | position (x, y, z=h_BS) of the sector antenna |
| `cell_azimuth` | `[C]` | float64, degrees, GCS | boresight bearing α (0° = +x axis, counter-clockwise) |
| `cell_downtilt` | `[C]` | float64, degrees | mechanical downtilt β (positive = downwards; TR 38.901 §7.1.3) |
| `cell_site` | `[C]` | int32 | site index (co-located sectors share LSPs — TR 38.901 §7.5 step 4) |
| `site_pos` | `[S,3]` | float64, m | site position |
| `ue_pos` | `[U,3]` | float64, m | UE position; z = h_UT |
| `indoor` | `[U]` | bool | UE inside a building (O2I building) |
| `in_car` | `[U]` | bool | UE in a vehicle (O2I car, TR 38.901 §7.4.3.2) |
| `ue_floor` | `[U]` | int16 | n_fl (1 = ground floor); 1 for outdoor |
| `d2d_in` | `[U]` | float64, m | 2D indoor distance (0 if outdoor) |
| `o2i_high_loss` | `[U]` | bool | high-loss building (TR 38.901 Tab. 7.4.3-2) |
| `wrap_offsets` | `[W,2]` | float64, m | image offsets (W=7 for 19 sites with wrap; W=1 without wrap; row 0 = (0,0)) |
| `area_polygon` | `[V,2]` | float64, m | outline of the drop area (for mobility and shadowing maps) |
| `cell_channel_site` | `[C]` | int32, optional | key of the channel draws (LOS, shadowing / LSPs, pathloss h_E, clusters, TDL delay spread); default `cell_site`. The `tr38901` deployment sets it per sector with `channel_site: sector` (opt-in, deviates from §7.5 step 4); `cell_site` stays the physical site |
| `link_d2d_in_m` | `[C,U]` | float, optional | O2I depth d2D-in per link; default `None` (`ue_d2d_in_m` per UE, TR 38.901 §7.4.3). The `tr38901` deployment sets it with `o2i_draw: link` (opt-in, deviates from §7.4.3): one draw per key of `channel_site()` and UE, same distribution and d2D bound as the per-UE draw, drawn after every other draw of the drop; `Layout.d2d_in_m(cols)` returns the one in use |

Conventions: GCS of TR 38.901 §7.1 (z up; azimuth φ measured from +x, counter-clockwise; zenith θ from +z).
Cell indices: `c = s·n_sectors + k` (site `s`, sector `k`).

`d2d_in`, `indoor`, `in_car`, `o2i_high_loss` are **per UE** (TR 38.901 §7.4.3: "UT-specifically generated") and equal
for all the links of the UE (§7.5 step 2: "all the links from a UT have the same indoor/outdoor state").

## 3. Parameters

### 3.1 General parameters (`DeploymentConfig`, pydantic)

| Parameter | Default | Range | Unit | Source |
|---|---|---|---|---|
| `layout` | `hex` | `hex`, `inh_office`, `ppp`, `explicit` | — | — |
| `n_rings` | 2 (=19 sites) | 0..4 | — | TR 38.901 Tab. 7.2-1 (19 sites) |
| `isd` | per scenario | 10–10000 | m | Tab. 7.2-1/7.2-3 |
| `n_sectors` | 3 | 1, 3 | — | Tab. 7.2-1 |
| `sector_azimuths` | [30, 150, 270] | — | degrees | TR 38.901 Tab. 7.8-1 |
| `mech_downtilt` | 0 | 0–30 | degrees | (the electrical tilt lives in `antenna`) |
| `h_bs` | per scenario | 1–150 | m | Tab. 7.2-1/7.2-2/7.2-3 |
| `ue_per_cell` | 10 | ≥0 | UEs/cell | ITU-R M.2412-0 Tab. 5 (10 UEs/TRxP in all environments; in mMTC/URLLC only for the SINR CDF) — checked |
| `ue_drop` | `per_cell` | `per_cell`, `uniform_area` | — | TR 36.873 / TR 38.901 Tab. 7.2-1 ("Uniform") |
| `min_d2d` | per scenario | ≥0 | m | Tab. 7.2-1/7.2-2/7.2-3 |
| `indoor_ratio` | per scenario | 0–1 | — | Tab. 7.2-1 (80 %) |
| `in_car_ratio` | per scenario | 0–1 | — | Tab. 7.2-3 (RMa: 50 % in car) |
| `o2i_high_loss_ratio` | 0.5 | 0–1 | — | TR 38.901 Tab. 7.8-1 ("50% low loss and 50% high loss") |
| `ue_height_model` | per scenario | `fixed`, `tr36873_floors` | — | TR 36.873 V12.7.0 Tab. 6-1 — checked |
| `n_fl_min`, `n_fl_max` | 4, 8 | 1–30 | floors | TR 36.873 V12.7.0 Tab. 6-1 (N_fl ~ U{4..8}) — checked |
| `d2d_in_max` | 25 (UMa/UMi), 10 (RMa) | ≥0 | m | TR 38.901 Tab. 7.4.3-2 |
| `wrap_around` | true (hex with 19 sites) | bool | — | TR 38.901 Tab. 7.8-1 |
| `ppp_density` | — | >0 | sites/km² | — |
| `ppp_area` | — | — | m×m | — |

### 3.2 Scenario parameters (catalog presets)

TR 38.901 Tab. 7.2-1 (UMi-Street Canyon and UMa), Tab. 7.2-2 (InH), Tab. 7.2-3 (RMa):

| Preset | Layout | ISD [m] | h_BS [m] | h_UT | Indoor | Mobility | min d2D [m] | Distribution |
|---|---|---|---|---|---|---|---|---|
| `uma` | hex 19 sites × 3 sectors | 500 | 25 | outdoor 1.5 m; indoor 3(n_fl−1)+1.5 (TR 36.873 3D-UMa) | 80 % | 3 km/h | 35 | uniform |
| `umi` | hex 19 sites × 3 sectors | 200 | 10 | same (TR 36.873 3D-UMi) | 80 % | 3 km/h | 10 | uniform |
| `rma` | hex 19 sites × 3 sectors | 1732 or 5000 | 35 | 1.5 m | 50 % indoor, 50 % in car | — (Tab. 7.2-3 does not specify; M.2412-0 Tab. 5c: 3 km/h indoor, 120 km/h in car) | 35 | uniform |
| `inh_open` / `inh_mixed` | 12 sites in 120×50×3 m, ISD 20 m | 20 | 3 (ceiling) | 1 m (Tab. 7.2-2) | 100 % (indoor, no O2I) | 3 km/h | 0 | uniform |

Remarks:
- Tab. 7.2-2 says h_UT = 1 m for InH; the pathloss model was derived assuming the BS at 3 m (note of Tab. 7.4.2-1).
  M.2412-0 Tab. 5a uses 1.5 m for InH (checked) — expose it as a parameter.
- RMa is valid for fc ≤ 7 GHz (Tab. 7.2-3 and §7.5 step 1a); the RMa pathloss up to 30 GHz (Tab. 7.4.1-1 note 5).
- For RMa, only the *low-loss* O2I model applies (§7.4.3.1) → `o2i_high_loss_ratio = 0`.
- Indoor distance: RMa `d2d_in_max = 10 m`; UMa/UMi 25 m.

### 3.3 ITU-R M.2412 test environments (`imt2020_*` presets) — checked against M.2412-0 Tab. 5

| Preset | 38.901 base | ISD [m] | h_BS [m] | Indoor/outdoor UEs | O2I high loss | Speeds | UEs/TRxP | fc (configs) | UE / BS NF |
|---|---|---|---|---|---|---|---|---|---|
| `imt2020_inh_embb` | InH | 20 (12 TRxP in 120×50 m) | 3 | 100 % indoor | — | 3 km/h | 10 | A 4 / B 30 / C 70 GHz | 7 / 10 / 10 dB; 5 / 7 / 7 dB |
| `imt2020_dense_urban_embb` | UMa (macro) | 200 | 25 | 80 % indoor, 20 % in car | **20 %** | 3 km/h indoor, 30 km/h in car | 10 | A 4 / B 30 GHz | 7 / 10 dB; 5 / 7 dB |
| `imt2020_rural_embb` | RMa | 1732 (A, B), 6000 (C, LMLC) | 35 | A, B: 50 % indoor, 50 % in car; C: 40 % indoor, 40 % outdoor pedestrian, 20 % in car | 0 % (100 % low loss) | A, B: 3 km/h indoor, 120 km/h in car (500 km/h in the high-speed case); C: 3 / 3 / 30 km/h | 10 | A 0.7 / B 4 / C 0.7 GHz | 7 dB; 5 dB |
| `imt2020_uma_mmtc` | UMa | 500 (A), 1732 (B) | 25 | 80 % indoor, 20 % outdoor | 20 % | 3 km/h | 10 (only for the SINR CDF) | 0.7 GHz | 7 dB; 5 dB |
| `imt2020_uma_urllc` | UMa | 500 | 25 | **20 % indoor, 80 % outdoor** | 0 % | 3 km/h indoor, **30 km/h outdoor** | 10 (only for the SINR CDF) | A 4 / B 0.7 GHz | 7 dB; 5 dB |

(Source: ITU-R M.2412-0 (10/2017) §8.3–8.4, Table 5 a)–e). The text of the report cites "Table 8-2/8-3/8-4", but the
printed tables are numbered 5a–5e. **Corrected** relative to the previous version: URLLC is 80 % outdoor and 30 km/h
outdoor (it said 80 % indoor and 3 km/h); Dense Urban and mMTC have 20 % high-loss buildings (not 50 %); mMTC uses
10 UEs/TRxP; O2I and NF columns added.)

## 4. Equations

### 4.1 Hexagonal grid of sites

Lattice basis (neighbouring site at distance ISD = D):

$$\mathbf a_1 = D\,(1,\,0),\qquad \mathbf a_2 = D\,(\tfrac12,\,\tfrac{\sqrt3}{2}) \tag{D-1}$$

Sites in axial coordinates (q, r) with |q|, |r|, |q+r| ≤ n_rings; position `p = q·a1 + r·a2`.
Number of sites: `S = 1 + 3·n_rings·(n_rings+1)` (n_rings=1 → 7, n_rings=2 → 19).
Canonical order: site 0 = centre; then ring 1 counter-clockwise starting at angle 0°, then ring 2, etc. (fixed order for
reproducibility).

Cell (Voronoi) of a site: "pointy-top" hexagon with circumradius `R = D/√3`, vertices at angles 30°+60°k.
With 3 sectors of boresight 30°, 150°, 270° (Tab. 7.8-1), sector k is the rhombus formed by the site centre and the
vertices at angles `az_k − 60°`, `az_k`, `az_k + 60°` (area = 1/3 of the hexagon, see (D-2)).

$$A_\text{site} = \frac{\sqrt3}{2} D^2,\qquad A_\text{sector} = \frac{A_\text{site}}{3} = \frac{\sqrt3}{6} D^2 \tag{D-2}$$

### 4.2 Wrap-around (19 sites)

The 19-site cluster tiles the plane with translations of the lattice of index N = i² + ij + j² = 19 (i=3, j=2):

$$\mathbf w_1 = 3\mathbf a_1 + 2\mathbf a_2 = D\,(4,\ \sqrt3),\qquad \mathbf w_k = R(60°\,(k-1))\,\mathbf w_1,\ k=1..6 \tag{D-3}$$

`|w_k| = √19 · D`. `wrap_offsets = [(0,0), w_1, …, w_6]` (W=7). For 7 sites (n_rings=1): N=7, i=2, j=1,
`w_1 = 2a_1 + a_2 = D(2.5, √3/2)`, `|w_1| = √7 D`. For other n_rings: N = 3n²+3n+1 with i=n+1, j=n.

Distance with wrap-around (geographic, mandatory in Tab. 7.8-1): for each pair (cell c, UE u)

$$k^\* = \arg\min_k \big\| \mathbf x_u - (\mathbf x_c + \mathbf w_k) \big\|_2 ,\qquad
\mathbf x_c^\text{eff} = \mathbf x_c + \mathbf w_{k^\*} \tag{D-4}$$

and all link quantities (d2D, d3D, LOS angles, AOD/ZOD) use `x_c^eff` (§7.5 step 1, note: "each wrapping copy of a BS
or site should be treated as a separate BS/site"). The utility function
`effective_cell_positions(cell_pos, ue_pos, wrap_offsets) -> (pos_eff[C,U,3], k_star[C,U])` lives in
`deployment/geometry.py` and is used by `channel/`.

### 4.3 Distances (TR 38.901 Fig. 7.4.1-1/2, eq. 7.4-1)

$$d_\text{2D} = \|\mathbf x_u^{xy} - \mathbf x_c^{\text{eff},xy}\|,\quad
d_\text{3D} = \sqrt{d_\text{2D}^2 + (h_\text{BS}-h_\text{UT})^2} \tag{D-5}$$

For an indoor UE: `d2D-out = d2D − d2D-in` and `d3D-out + d3D-in = sqrt((d2D-out + d2D-in)² + (h_BS − h_UT)²)` (7.4-1).
This spec only provides `d2d_in`; the computation lives in `pathloss_los.md` §4.1.

### 4.4 UE height (TR 36.873 Tab. 6-1, referenced by TR 38.901 Tab. 7.2-1) — checked (TR 36.873 V12.7.0 Tab. 6-1; same formula in M.2412-0 Tab. 5b)

$$h_\text{UT} = 3\,(n_\text{fl} - 1) + 1.5\ \text{m},\quad n_\text{fl} \sim \mathcal U\{1,\dots,N_\text{fl}\},\quad N_\text{fl} \sim \mathcal U\{4,\dots,8\} \tag{D-6}$$

for indoor UEs (N_fl drawn per building; as there are no explicit buildings, draw it per UE). Outdoor and in-car UEs:
h_UT = 1.5 m. Result: h_UT ∈ {1.5, 4.5, …, 22.5} m, consistent with the range 1.5 ≤ h_UT ≤ 22.5 m of Tab. 7.4.1-1.

Resulting (marginal) distribution of n_fl: P(n_fl = n) = (1/5)·Σ_{N=max(n,4)}^{8} 1/N for n ≤ 8.
E.g.: P(1) = (1/5)(1/4+1/5+1/6+1/7+1/8) = 0.17690; P(8) = (1/5)(1/8) = 0.025.

### 4.5 Indoor distance and building type (TR 38.901 Tab. 7.4.3-2)

$$d_\text{2D-in} = \min(U_1, U_2),\quad U_{1,2} \sim \mathcal U(0, d_\text{in,max}) \tag{D-7}$$

`o2i_high_loss ~ Bernoulli(o2i_high_loss_ratio)` per indoor UE. For table 7.4.3-3 (<6 GHz, TR 36.873 compatibility)
a single `d2D-in ~ U(0,25)` (not the minimum of two) — option `o2i_model="tr36873"`.

Geometric constraint: enforce `d2D-in ≤ d2D` for all links (if violated for the closest cell, redraw d2D-in;
implementation decision, the standard is silent).

### 4.6 UE drop

`per_cell` (TR 36.873 "3D dropping"; Tab. 7.8-1): for each cell c, `ue_per_cell` uniform UEs in the sector rhombus
(or in the site hexagon if n_sectors=1), by rejection sampling:
1. sample a uniform point in the bounding box of the rhombus; accept if inside (point-in-polygon test);
2. reject if `d2D < min_d2d` relative to the **site** of the sector;
3. repeat until accepted.

Direct sampling in the rhombus (more efficient, preferred): with vertices O (site), P1, P2, P3 (P2 = tip),
`x = O + u·(P1−O) + v·(P3−O)`, u, v ~ U(0,1) — uniform because the rhombus is a parallelogram.

`uniform_area`: U = C·ue_per_cell uniform UEs in the union of the hexagons, with rejection by `min_d2d` from **all**
sites.

Then, per UE: `indoor ~ Bernoulli(indoor_ratio)`; if not indoor, `in_car ~ Bernoulli(in_car_ratio/(1−indoor_ratio))`
(global fraction equal to `in_car_ratio`); height (D-6); `d2d_in` (D-7); `o2i_high_loss`.

### 4.7 InH-Office (TR 38.901 Tab. 7.2-2, Fig. 7.2-1)

Area x ∈ [−60, 60] m, y ∈ [−25, 25] m, height 3 m. 12 sites in a 6×2 grid with ISD 20 m:

$$x_s \in \{-50,-30,-10,10,30,50\},\quad y_s \in \{-10, 10\},\quad h_\text{BS} = 3\ \text{m} \tag{D-8}$$

Uniform UEs in the room (min d2D = 0), h_UT = 1 m, `indoor=False` (the UEs are already "indoor" in the InH model; O2I
does not apply). Sectorization: Tab. 7.8-1 lists 3 sectors (30°,150°,270°) also for the indoor office in the
large-scale calibration; default `n_sectors=3` with 110° electrical downtilt in `antenna` (Tab. 7.8-1). No
wrap-around. Drop: `per_cell` with the cell area = rectangular 20×25 m Voronoi cell of the site, split into 3 angular
sectors (simple alternative: `uniform_area` drop of U = 12·n_sectors·ue_per_cell UEs in the room — the default for
InH).

### 4.8 PPP

Number of sites `S ~ Poisson(λ·A)` (λ in sites/m², A area of the rectangle); i.i.d. uniform positions;
sector azimuths: `θ_0 ~ U(0,360°)` per site + {0, 120°, 240°} (or fixed 30/150/270 if `random_orientation=False`).
Ensure S ≥ 1 (if 0, redraw; log it). Optional rectangular toroidal wrap-around: `wrap_offsets` =
{(i·Lx, j·Ly) : i, j ∈ {−1,0,1}} (W=9). UEs: `uniform_area` in the rectangle, or a PPP of UEs with density λ_UE.

## 5. Algorithm (`place`)

1. Validate the config (pydantic) and resolve the preset.
2. Generate the sites (§4.1/4.7/4.8/explicit); generate the cells: `cell_pos = site_pos` repeated per sector with
   z = h_BS; `cell_azimuth`, `cell_downtilt`, `cell_site`.
3. Compute `wrap_offsets` (§4.2) if `wrap_around`.
4. UE drop (§4.6) using a dedicated `rng` (`rng = rngs["deployment"]`), in this order: xy positions → indoor/in_car →
   floor/height → d2d_in → building type. The order of the draws is part of the contract (reproducibility).
5. Build the `DeploymentResult` and return the tuple.

Complexity: O(C·ue_per_cell) with rejection; no Python loop per UE in the hot path (vectorize the rejection in
batches).

## 6. Test cases (contract tests `testing/deployment.py`)

| # | Test | Expected |
|---|---|---|
| T1 | hex n_rings=2, n_sectors=3 | S=19, C=57; site 0 at (0,0); `cell_azimuth[0:3] = [30,150,270]` |
| T2 | distances between neighbouring sites (ISD=500) | minimum of ‖p_i − p_j‖ = 500.000 m (tol 1e-9); 6 neighbours of site 0 |
| T3 | farthest site (n_rings=2) | max ‖p_s‖ = 2·D = 1000 m (ring 2 in direction a1); second type of ring 2: √3·D = 866.03 m |
| T4 | wrap offsets (ISD 500) | ‖w_k‖ = √19·500 = 2179.45 m, angle of w_1 = atan2(√3,4) = 23.413°; Σ w_k = 0 |
| T5 | tiling | for 10⁴ uniform points in a disc of radius 3D, the closest image by (D-4) falls inside the union of the 19 hexagons (100 %) |
| T6 | wrap invariance | a UE at (x,y) and at (x,y)+w_1 produce the same minimum d2D per cell (tol 1e-9) |
| T7 | sector area | fraction of 10⁶ uniform points in the site hexagon falling in each rhombus = 1/3 ± 0.002 |
| T8 | `min_d2d` | no UE with d2D to the site < 35 m (UMa) / 10 m (UMi) |
| T9 | indoor ratio | U = 57·10·50 (28 500): indoor fraction = 0.80 ± 0.008 (≈3σ) |
| T10 | heights (D-6) | set of values ⊂ {1.5, 4.5, …, 22.5}; P(h=1.5 \| indoor) = 0.1769 ± 0.01; P(h=22.5 \| indoor) = 0.025 ± 0.005; E[h \| indoor] = 9.0 m ± 0.15 (see note) |
| T11 | d2D-in (D-7), d_max=25 | E[min(U1,U2)] = d_max/3 = 8.333 m ± 0.15; P(d2D-in ≤ 12.5) = 1 − 0.25 = 0.75 ± 0.01 |
| T12 | InH | 12 sites exactly at the positions (D-8); all UEs in [−60,60]×[−25,25], z=1 m |
| T13 | PPP | mean of S over 2000 drops = λA ± 3·sqrt(λA/2000); dispersion test (variance/mean ≈ 1 ± 0.1) |
| T14 | reproducibility | same seed → bit-identical arrays; different seeds → different positions |
| T15 | uniformity in the sector | χ² test on a 10×10 grid over the (u,v) coordinates of the rhombus, p > 0.001 |

Note T10: E[n_fl] = E_N[(N+1)/2] with N ~ U{4..8} → E[N] = 6 → E[n_fl] = 3.5, so E[h_UT | indoor] = 3·2.5 + 1.5 =
9.0 m. (The row above must use 9.0 m ± 0.15; the value 6.75 is incorrect and is struck out.) P(h=1.5) = 0.17690 as in
§4.4.

## 7. References

1. 3GPP TR 38.901 v17.0.0 (2022-03), "Study on channel model for frequencies from 0.5 to 100 GHz", §7.1, §7.2
   (Tab. 7.2-1, 7.2-2, 7.2-3), §7.4.3 (Tab. 7.4.3-2, 7.4.3-3), §7.5 steps 1–2, §7.8 (Tab. 7.8-1).
2. 3GPP TR 36.873 v12.7.0, "Study on 3D channel model for LTE", Tab. 6-1 (indoor UE height, 3D dropping) — checked.
3. ITU-R Report M.2412-0 (10/2017), "Guidelines for evaluation of radio interface technologies for IMT-2020", §8.3–8.4, Tab. 5a–5e — checked.
4. M. Haenggi, *Stochastic Geometry for Wireless Networks*, Cambridge Univ. Press, 2012, ch. 2 (PPP).
