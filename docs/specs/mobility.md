# Specification — `mobility` (static, linear, random walk, random direction, Gauss-Markov)

Status: specification for implementation (clean-room). Sources: 3GPP TR 38.901 v17.0.0 §7.5 step 1f, §7.6.3.2,
Tab. 7.2-1/7.8-5; literature on mobility models (Camp et al. 2002; Royer et al. 2001; Liang & Haas 1999).

## 1. Purpose

Update the positions and velocities of the UEs at each time step `dt` (typically 1 slot), keeping them inside the
simulation area, and provide the engine with (a) the velocity vector of each UE for the Doppler term of `fading`
(TR 38.901 eq. 7.5-25) and (b) the distance accumulated since the last large-scale update.

Movement is **only in the horizontal plane** (TR 38.901 Tab. 7.2-1: "UT mobility (horizontal plane only)"); z = h_UT
stays constant. The indoor/outdoor state and the floor do not change during the drop (TR 38.901 §7.6.3.3: the model
does not support indoor/outdoor transitions).

## 2. Interface

`kind = "mobility"`. Signature (ARCHITECTURE.md):

```
update(ue_pos[U,3], ue_vel[U,3], dt, rng) -> ue_pos[U,3]
```

Additional contract:
- `ue_vel` (m/s, GCS) is **updated in place** (it is the `state.ue_vel` column); `ue_vel[:,2] = 0` always.
- `reset(ue_pos, area, rng) -> ue_vel[U,3]`: initializes the velocities (called after `deployment.place`).
- Attribute `moved_since_ls[U]` (m): distance travelled since `mark_large_scale_updated(mask)`; the engine recomputes
  the large scale (pathloss/shadowing/LSPs) of the UEs with `moved_since_ls > ls_update_distance`.
- `area`: polygon (`DeploymentResult.area_polygon`) + `wrap_offsets` (for `boundary="wrap"`).
- `dt` in seconds; positions in metres.
- Loop vectorized over UEs (no Python object per UE).

## 3. Parameters

| Parameter | Default | Range | Unit | Source / note |
|---|---|---|---|---|
| `model` | `static` | `static`, `linear`, `random_walk`, `random_direction`, `gauss_markov` | — | — |
| `speed` | 3.0 | 0–500 | km/h | TR 38.901 Tab. 7.2-1/7.2-2 (3 km/h) |
| `speed_dist` | `fixed` | `fixed`, `uniform(vmin,vmax)`, `per_class` | — | — |
| `speed_indoor`, `speed_outdoor` | 3, 30 | ≥0 | km/h | ITU-R M.2412-0 Tab. 5b Dense Urban-eMBB (3 km/h indoor, 30 km/h in car) — checked |
| `direction_dist` | `uniform` | `uniform`, `fixed(φ)` | degrees | TR 38.901 Tab. 7.8-5 (Config2: "random direction and fixed speed") |
| `epoch_time` | 1.0 | >0 | s | random walk: duration of each leg |
| `epoch_dist` | `fixed` | `fixed`, `exponential` | — | — |
| `pause_time` | 0 | ≥0 | s | random direction (Royer 2001) |
| `gm_alpha` | 0.9 | [0,1] | — | Gauss-Markov memory per `gm_step` |
| `gm_step` | 0.1 | >0 | s | Gauss-Markov update period |
| `boundary` | `wrap` (hex with wrap) / `reflect` | `wrap`, `reflect`, `redrop` | — | — |
| `ls_update_distance` | 1.0 | >0 | m | TR 38.901 §7.6.3.2 Procedure A (update limited to 1 m) |

Conversion: v [m/s] = v [km/h] / 3.6.

## 4. Models and equations

Notation: `p_u(t) ∈ R²` horizontal position, `v_u(t) ∈ R²` velocity, `s_u = ‖v_u‖`, `φ_u` direction (GCS azimuth).

### 4.1 Static
$$\mathbf p_u(t+\Delta t) = \mathbf p_u(t),\qquad \mathbf v_u = \mathbf 0 \ \text{(or a "virtual" } \mathbf v_u \text{ for Doppler)} \tag{M-1}$$

Option `virtual_velocity=True` (default **True**): fixed positions, but `ue_vel` = s·(cos φ, sin φ) with φ ~ U(0, 2π)
and s = `speed`, so that fading has Doppler (usual practice in system-level simulation with "quasi-static" UEs;
TR 38.901 §7.5 step 1f requires a speed and direction even for drops). Document it in the ComponentCard.

### 4.2 Linear (constant velocity)
$$\mathbf p_u(t+\Delta t) = \mathbf p_u(t) + \mathbf v_u\,\Delta t \tag{M-2}$$
with v_u drawn in `reset`: φ_u ~ U[0, 2π), s_u according to `speed_dist`. Boundary as in §4.6.

### 4.3 Random walk (legs of fixed or exponential duration)
Each UE has a timer τ_u. At each step:
1. `p ← p + v·dt`; `τ_u ← τ_u − dt`.
2. For UEs with τ_u ≤ 0: new direction φ ~ U[0,2π), new speed s ~ `speed_dist`, new τ_u = `epoch_time`
   (or ~ Exp(mean `epoch_time`)).

Property (test): with independent legs of length L = s·T and uniform direction, after n legs
$$\mathbb E\,\|\mathbf p(nT) - \mathbf p(0)\|^2 = n\,L^2 \tag{M-3}$$
(sum of n i.i.d. vectors of modulus L and zero mean, without boundaries).

### 4.4 Random direction (Royer, Melliar-Smith, Moser 2001)
1. Choose φ ~ U[0,2π) and s; move in a straight line until reaching the boundary of the area.
2. At the boundary: pause for `pause_time`; choose a new direction uniformly in the half-plane pointing inwards
   (φ_new = φ_n + U(−π/2, π/2), φ_n = inward normal).
3. Repeat.

Unlike *random waypoint*, the stationary distribution of positions is uniform (Royer 2001; Bettstetter 2003) —
that is why it is the recommended model when the uniform UE density required by the 3GPP scenarios must be kept.

### 4.5 Gauss-Markov (Liang & Haas 1999)
Updated every `gm_step` (Δ):
$$s_n = \alpha s_{n-1} + (1-\alpha)\bar s + \sqrt{1-\alpha^2}\,\sigma_s\,w_n,\qquad
\varphi_n = \alpha \varphi_{n-1} + (1-\alpha)\bar\varphi + \sqrt{1-\alpha^2}\,\sigma_\varphi\,w'_n \tag{M-4}$$
w, w' ~ N(0,1) i.i.d.; `σ_s` (m/s) and `σ_φ` (rad) are parameters; `s_n = max(s_n, 0)`. φ̄ uniform per UE; near the
boundary, φ̄ points to the centre of the area (Liang & Haas). Stationary speed: mean s̄, variance σ_s² (before
truncation).

### 4.6 Boundaries
- `wrap` (hexagonal layouts with wrap-around): if the UE leaves the area (union of the hexagons), reposition it with
  `p ← p − w_k*`, where `w_k*` is the wrap offset that brings p back inside (the k that minimizes ‖p − w_k‖ among
  interior points). For rectangles: modulo in x and y. Keeps a uniform density; channel continuity at the edge is not
  guaranteed (acceptable; document it).
- `reflect`: reflect the normal component of the velocity and the position with respect to the crossed edge.
- `redrop`: redraw the UE uniformly in its original sector (discontinuity; useful for long-term statistics).
- `min_d2d` constraint: if after the step d2D < `min_d2d` to the closest site, apply `reflect` with respect to the
  circle of radius `min_d2d` (simple implementation: invert the radial component of the velocity and project the
  position onto the circle).

### 4.7 Signalling for the large scale
`moved_since_ls += s_u·dt`. TR 38.901 §7.6.3.2 (Procedure A) limits the spatially consistent channel update to 1 m of
displacement; the engine recomputes the large scale (and, with spatial consistency, the cluster parameters) when
`moved_since_ls ≥ ls_update_distance`. Without spatial consistency, the large scale is recomputed per segment (drop) and
mobility only affects the Doppler (practice of drop-based models, §7.5 Note "drop-based evaluations").

## 5. `update` algorithm
1. `p_xy ← p_xy + v_xy·dt` (vectorized).
2. Detect UEs outside the area (vectorized point-in-polygon; for hexagons use axial coordinates).
3. Apply the boundary rule.
4. Update the velocities according to the model (timers / GM).
5. `moved_since_ls += ‖v‖·dt`; return `p`.

RNG: use only the received `rng` (stream `mobility`), draws in the order: directions → speeds → durations.

## 6. Test cases

| # | Test | Expected |
|---|---|---|
| T1 | `static`, 1000 steps | bit-identical positions; constant `ue_vel`; ‖v‖ = 3/3.6 = 0.8333 m/s (virtual) |
| T2 | `linear`, v = 3 km/h, φ = 0, dt = 1 ms, 1000 steps, no boundary | Δx = 0.83333 m (tol 1e-9), Δy = 0 |
| T3 | `linear`, 30 km/h, φ = 90°, 0.5 s | Δy = 4.16667 m |
| T4 | horizontal velocity | `ue_vel[:,2] == 0` and z unchanged in all models |
| T5 | uniform directions (10⁵ UEs) | Rayleigh test: \|mean(e^{jφ})\| < 0.01; 36-bin histogram χ² p > 0.001 |
| T6 | random walk without boundary, s = 1 m/s, T = 1 s, n = 100 legs, 10⁴ UEs | E‖Δp‖² = 100 m² ± 3 % (M-3) |
| T7 | random walk, `epoch_dist=exponential` | mean of the durations = `epoch_time` ± 2 % |
| T8 | random direction in a 100×100 m square, 10⁴ UEs, 10⁴ s | uniform spatial distribution: χ² on a 10×10 grid, p > 0.001 |
| T9 | hexagonal `wrap` (19 sites, ISD 500) | after 10⁴ steps all UEs inside the union of the hexagons; density per site = 1/19 ± 0.01 |
| T10 | `reflect` in a rectangle | no UE outside; kinetic energy (‖v‖) conserved |
| T11 | Gauss-Markov α=0.9, s̄=10 m/s, σ_s=1 | mean of s = 10 ± 0.05; lag-1 autocorrelation of (s−s̄) = 0.9 ± 0.01 |
| T12 | `moved_since_ls` | after 1.2 s at 3 km/h: 1.0 m; update flag triggered from 1.2 s on (1/0.8333 = 1.2 s) |
| T13 | reproducibility | same seed → identical trajectories |
| T14 | coherent Doppler | f_D = s·fc/c: 3 km/h @ 3.5 GHz → 9.722 Hz; 30 km/h @ 3.5 GHz → 97.22 Hz; 120 km/h @ 0.7 GHz → 77.78 Hz (used by `fading`) |

## 7. References
1. 3GPP TR 38.901 v17.0.0, Tab. 7.2-1/7.2-2 (3 km/h, horizontal plane), §7.5 step 1f, eq. 7.5-25, §7.6.3.2,
   §7.6.3.3, Tab. 7.8-5.
2. T. Camp, J. Boleng, V. Davies, "A survey of mobility models for ad hoc network research", *Wireless Commun. Mobile
   Comput.*, 2(5), 2002.
3. E. M. Royer, P. M. Melliar-Smith, L. E. Moser, "An analysis of the optimum node density for ad hoc mobile networks",
   *IEEE ICC*, 2001 (random direction).
4. B. Liang, Z. J. Haas, "Predictive distance-based mobility management for PCS networks", *IEEE INFOCOM*, 1999
   (Gauss-Markov).
5. C. Bettstetter, G. Resta, P. Santi, "The node distribution of the random waypoint mobility model for wireless ad hoc
   networks", *IEEE Trans. Mobile Comput.*, 2(3), 2003.
6. ITU-R Report M.2412-0 (10/2017), §8.4, Tab. 5a–5e (speeds per test environment: InH 3 km/h; Dense Urban
   3 / 30 km/h; Rural 3 / 120 km/h, 500 km/h in the high-speed case, LMLC 3 / 3 / 30 km/h; UMa-URLLC 3 / 30 km/h;
   UMa-mMTC 3 km/h) — checked.
