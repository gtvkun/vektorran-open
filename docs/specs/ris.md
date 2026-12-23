# Spec: Reconfigurable intelligent surfaces (RIS)

> Kind: `ris_control` (new in interfaces v1.8). Scenario section: `ris:`. RL action: `ris_phase`.
> Modules: `ris/geometry.py`, `ris/model.py`, `ris/control.py`, `ris/path.py`, `ris/rl_action.py`,
> `testing/contracts/ris.py`.
> Dependencies: [pathloss_los](pathloss_los.md) (direct link), [antenna](antenna.md) (BS gain towards a panel),
> [fading](fading.md) (small scale), [rl](rl.md) (environment).
> Clean-room: ETSI GR RIS-001/002/003, 3GPP TR 38.901, and the papers in §8.

## 1. Scope

A RIS is a planar array of passive elements. Each element reflects the incident wave with a controllable phase.
ETSI GR RIS-001 lists coverage extension and capacity enhancement as the main use cases. GR RIS-003 describes
the communication and channel models. 3GPP has not standardized RIS up to Release 19. The closest standardized
element is the network-controlled repeater (NCR, TR 38.867, Release 18). RIS is one of the candidate
technologies discussed for 6G (Release 20 studies). No normative 3GPP RIS channel model exists yet, so this
module uses a peer-reviewed physical model on top of the TR 38.901 direct link.

What is modelled:

- any number of panels (`N_h × N_v` elements, spacing `d_x × d_y`, any position and orientation), each controlled
  by one cell;
- the cascaded BS→RIS→UE path of **every** cell–UE pair. The RIS also reflects the signals of the other cells,
  so it changes the interference as well as the useful signal;
- the large scale (far-field path gain) and the small scale (a Rician RIS component mixed with the direct-link
  fading);
- phase-control policies as plug-in components (kind `ris_control`), including an external hook for DRL agents;
- downlink and uplink. The uplink path reads the same `links.coupling_db`, and the model is reciprocal.

What is **not** modelled (see §3.5): near-field operation, multiple bounces between panels, beam squint over the
band, mutual coupling and phase-dependent amplitude of the elements, control-channel overhead and CSI acquisition
cost (`aligned`/`codebook` assume ideal CSI).

## 2. Geometry

### 2.1 Panel

A panel centred at `c` has azimuth `α` (GCS, from +x, counter-clockwise) and downward tilt `β` of its normal:

    n   = (cos α cos β, sin α cos β, −sin β)
    u_h = (−sin α, cos α, 0),      u_v = n × u_h
    p_n = (i_h − (N_h−1)/2)·d_x·u_h + (i_v − (N_v−1)/2)·d_y·u_v,      n = i_h·N_v + i_v

Spacings are given in wavelengths (`spacing_h_wl`, `spacing_v_wl`, default λ/2). A source or destination in the
unit direction `r` seen from the centre has the plane-wave phase `exp(j k r·p_n)` on element `n`, with `k = 2π/λ`.
The incident phases of cell `c` are `a_{c,n}` and the outgoing phases towards UE `u` are `b_{u,n}`. A point is
**visible** from the panel only in its front half-space (`r·n > 0`).

### 2.2 Automatic placement (`ris.auto`)

`ris.auto` places one panel per listed cell (`cells: all` or a list):

- the centre is at `distance_m` from the BS, at `angle_deg` from the boresight, at height `height_m`;
- the normal bisects the directions from the panel to the BS and to the boresight point at `face_distance_m`.
  This keeps the BS and the cell-edge area in front of the panel.

The cell becomes the panel's controller. With explicit `panels`, `cell: null` picks the cell with the strongest
BS→RIS hop.

With a TR 38.901 panel antenna (vertical beamwidth of a few degrees, electrical tilt), the panel must lie inside
the vertical main beam of its BS. Otherwise the BS→RIS hop loses tens of dB. Example: at 12° tilt and 25 m BS
height, a panel 120 m away at 5 m height sees the BS 2.5° off the beam peak.

## 3. Channel model

### 3.1 Cascaded far-field power

Tang et al. (2021, Theorem 1) give the free-space received power through an RIS as a sum over elements, with the
distances and pattern of each element. In the far field of each element, the element distances can be replaced by
the centre distances `d_1` (BS–RIS) and `d_2` (RIS–UE). The patterns are then evaluated at the centre angles, and
the model becomes

    G_ris[c,u] = G_t[c] G_r · G d_x d_y λ² / (64 π³) · F(θ_in) F(θ_out) · A² / (d_1² d_2²) · |AF[c,u]|²
    AF[c,u]    = Σ_n a_{c,n} b_{u,n} e^{jθ_n}

with

- `G_t[c]` the gain of the scenario `antenna` component towards the panel;
- `G_r = 1` (0 dBi UE, as for the engine's direct link);
- `F(θ) = cos^q θ` the element power pattern (`element_pattern_q`, default 1; 0 behind the panel);
- `G` the element gain (`element_gain_db`, default `4π d_x d_y / λ²`, the aperture gain of one element);
- `A` the reflection amplitude (`reflection_amplitude`, default 1);
- `θ_n` the element phases set by the policy (§4).

`hop_excess: umi_los` multiplies each hop by the excess loss of TR 38.901 UMi-LOS (Table 7.4.1-1) over free space
(ITU-R P.525-4), clipped at 0 dB. Both hops are assumed LOS. Indoor UEs get no RIS path unless `indoor_loss_db`
is given (a fixed penetration loss on the RIS→UE hop). The RIS path has no shadowing.

The array factor of all cells and all UEs of a panel is one matrix product, `AF = A · (B ∘ W)ᵀ`. It costs
`O(C·U·N)` and runs only when the configuration or the geometry changes.

### 3.2 Coherent gain, N² law, random and quantized phases

- **Coherent phases**, `θ_n = −arg(a_{c,n} b_{u,n})`, give `|AF|² = N²`. With `q = 1`, `G = 4π d_x d_y/λ²` and
  `A = 1`, §3.1 becomes the physical-optics plate result (Özdogan et al. 2020)

      G_ris = G_t G_r · S² cos θ_in cos θ_out / (16 π² d_1² d_2²),      S = N d_x d_y.

  The received power therefore grows as `N²`: +6 dB each time `N` doubles, +12 dB each time the panel side
  doubles at fixed spacing.
- **I.i.d. uniform phases** give `E|AF|² = N`. A non-configured surface scatters like a diffuse object, and its
  power grows only as `N`.
- **b-bit uniform quantization** of coherent phases multiplies the coherent gain by about
  `(2^b/π · sin(π/2^b))²` (Wu & Zhang 2020): −3.9 dB at 1 bit, −0.9 dB at 2 bits. `phase_bits` applies the
  quantization to every policy.

### 3.3 Combination with the direct link

The RIS path is added **in power** to the TR 38.901 coupling (antenna gain − pathloss + shadowing) of each
cell–UE pair, summed over the panels:

    G_tot[c,u] = G_dir[c,u] + Σ_p G_ris,p[c,u]

The relative phase of the direct and reflected paths is not tracked. The direct link is a stochastic
(drop-based) channel without a deterministic phase, so the power sum is the mean over that phase. As a result,
every consumer of `links.coupling_db` / `links.rx_rb_mw` sees the RIS with no change: association, handover,
CSI, per-RB SINR with the actual interference, link adaptation, HARQ, schedulers, uplink power control and
metrics.

### 3.4 Small scale

In the SISO path, the per-RB fading gain `g` of a link (mean 1) becomes

    g' = (1 − s)·g + s,      s = η · K/(K+1),      η = G_ris / G_tot

Here `η` is the RIS share of the link power. With K-factor `K` (`rician_k_db`, default ∞), the RIS path is a
Rician component: its LOS part is deterministic, and its diffuse part follows the direct-link realization. The
mean power is preserved, and the spread shrinks as the RIS share grows. `small_scale: shared` disables the mixing:
the RIS path then fades like the direct link. Sparse fading outputs are mixed on their detailed links (the
background gain is kept). In the MIMO path, the RIS power is in the large scale only, and the channel matrices of
the direct link scale it.

### 3.5 Validity

- **Far field.** The model needs `d_1, d_2 > 2D²/λ`, where `D` is the panel diagonal. Examples at 3.5 GHz:
  `D` = 1.9 m and 88 m for 32×32 at λ/2; 3.9 m and 355 m for 64×64. Closer UEs get an over-estimated coherent
  gain, because in the near field the gain saturates instead of growing as `N²`. The engine warns once when the
  controller BS or more than 10 % of the visible UEs are closer than this distance.
- No wrap-around for the RIS hops (plain Euclidean geometry from the panel), no panel-to-panel bounces, and a
  frequency-flat array factor (narrowband, no beam squint).
- The per-UE policies (`aligned`, `codebook: best`) assume that the panel is re-configured for each UE it serves
  (ideal time sharing) with ideal CSI. They are upper bounds.

## 4. Phase control (kind `ris_control`)

`configure(slot, view, rng) -> list | None` returns one array per panel, or `None` (no change):

- `[N_p]`: one configuration, seen by every UE;
- `[U, N_p]`: one configuration per UE (the configuration that UE sees when it is served).

The engine calls it at reset and at the start of every slot, before the handover step and the fading. Only the UE
columns whose phases changed are recomputed. `RisView` gives:

- `panels`, `k`, `controller` [P];
- `serving` [U] (before the first association: the strongest direct link);
- `visible[p]` [U];
- `incident(p)` [C,N], `outgoing(p, ues)` [n,N], `cascade(p, ues) = a_{ctrl}·b_u`, `targets(p)` (UEs of the
  controller cell that the panel can reach);
- `version`, which changes with the geometry and the serving cells.

| name | rule | shape |
|---|---|---|
| `random` | `θ_n ~ U[0,2π)`, optionally re-drawn every `redraw_slots` | `[N]` |
| `aligned` (default) | `θ_{u,n} = −arg(a_{ctrl,n} b_{u,n})` for the targets; the other UEs see a fixed random (or zero) configuration | `[U,N]` |
| `codebook` | 2-D DFT beams `θ = −2π(m_h i_h/M_h + m_v i_v/M_v)`, `M = O·N` per axis. `best`: per-target beam with the largest `|AF|`, from one oversampled FFT per UE (exhaustive beam training). `sweep`: beam `⌊slot/dwell⌋ mod O²N` for all | `[U,N]` / `[N]` |
| `external` | phases commanded from outside: `set_phases(panel, θ)`, `set_beam(panel, index)`; they take effect at the **next slot** (one-slot control latency) | `[N]` |

The fixed random configuration of the non-target UEs models what they see on average: a configuration aimed at
someone else (`E|AF|² ≈ N`).

## 5. Engine integration and cost

`Simulator.ris` is a `RisPath` when the scenario has a `ris:` section, otherwise `None`. With `None`, the engine
executes only `if self.ris is not None` tests, so every existing scenario is **bit-exact** (§7.3). The hooks are:

1. `update_large_scale`: `coupling = ris.combine(cols, coupling)`;
2. `begin_slot`, after mobility and the large-scale refresh, before the handover step: `ris.begin_slot(slot)`;
3. SISO fading: `fo = ris.fading(fo)`.

A configuration change costs `O(P·C·U·N)` multiply-adds, which on `6g_ris_uma` (21 panels of 1024 elements,
21 cells, 210 UEs) takes about 0.25 s when every column is recomputed (one CPU). Per-UE configurations use `O(P·U·N)` memory. A
static scenario with `aligned` re-configures only when the serving cells change. Results: `ris.serving_gain_db()`
[U], `ris.ris_lin` / `ris.direct_lin` [C,U], `ris.reconfigurations`.

## 6. RL: action `ris_phase`

`Dict({"sched": <inner action>, "ris": ...})`. The `sched` part goes unchanged to the inner action mode (default
`scores`). The `ris` part commands the panels of the agent cell through `ris_control/external`:

- `mode: phases`: `Box(−1, 1, (P_max, N_max))` with `θ = π·a`;
- `mode: beam`: `MultiDiscrete([n_beams]·P_max)`.

The neutral action is the inner neutral action with zero phases. The command applies at the next slot. Catalog
scenario: `6g_ris_drl` (drl_small + a 16×16 RIS in cell 0).

## 7. Validation

| check | where | result |
|---|---|---|
| plate-scattering closed form (§3.2) for 8², 16², 32² elements | `tests/test_ris.py::test_aligned_matches_plate_scattering_closed_form` | rel. error < 1e-9 |
| N² law: RIS power ×16 per doubling of the side, SNR gain increasing | `test_coherent_gain_grows_as_n_squared` | exact (1e-9) |
| N² law at system level, `6g_ris_uma`, median RIS/direct ratio of the target UEs | study below | −24.5 / −12.4 / −0.4 dB for 8² / 16² / 32²: +12.0 dB per doubling |
| random phases `E|AF|² = N` | `test_random_phases_give_about_n` | within 15 % (400 draws) |
| 1-bit quantization loss ≈ −3.9 dB | `test_one_bit_quantization_loss` | within 0.3 dB |
| codebook `best` = argmax over the codebook, ≤ `N²`; aligned ≥ codebook > random | `test_codebook_*`, `test_policies_order_*` | pass |
| disabled / invisible RIS is bit-exact (minimal, drl_small) | `test_invisible_ris_is_bit_exact` + golden KPI tests | identical |
| external control: one-slot latency, revert restores the links exactly | `test_external_control_*` | pass |
| contracts of every `ris_control` and of `ris_phase` | `test_ris_control_contracts`, `tests/test_ris_rl.py` | pass |

System-level study on `6g_ris_uma` (seed 1, 300 slots, PF, full buffer):

| case | RIS gain on the serving link p90 | mean / p5 / p50 UE throughput [Mbit/s] | median wideband SINR [dB] |
|---|---:|---|---:|
| no RIS (`ris: null`) | — | 3.83 / 0.80 / 3.08 | 8.4 |
| `random` | 0.0 dB | 3.80 / 0.77 / 3.06 | 8.2 |
| `codebook` (best, O = 1) | 6.8 dB | 3.88 / 0.85 / 3.38 | 10.0 |
| `aligned`, 1-bit | 5.3 dB | 3.88 / 0.89 / 3.45 | 9.6 |
| `aligned`, 2-bit | 7.6 dB | 3.90 / 0.89 / 3.52 | 10.4 |
| `aligned` (continuous) | 8.4 dB | 3.91 / 0.91 / 3.56 | 10.5 |

A non-configured (`random`) surface adds interference without coherent gain and is slightly worse than no RIS. A
configured one helps the UEs near the panels: they gain in SINR, and through PF the median and the 5th percentile
improve.

## 8. References

- ETSI GR RIS-001 V1.1.1 (2023), *Reconfigurable Intelligent Surfaces (RIS); Use Cases, Deployment Scenarios and
  Requirements*.
- ETSI GR RIS-002 V1.1.1 (2023), *Technological challenges, architecture and impact on standardization*.
- ETSI GR RIS-003 V1.1.1 (2023), *Communication Models, Channel Models, Channel Estimation and Evaluation
  Methodology*.
- 3GPP TR 38.867, *Study on NR network-controlled repeaters* (Release 18).
- 3GPP TR 38.901 V17.0.0, Table 7.4.1-1 (UMi-LOS pathloss, `hop_excess`); ITU-R P.525-4, eq. (4) (free space).
- W. Tang et al., "Wireless communications with reconfigurable intelligent surface: path loss modeling and
  experimental measurement", *IEEE Trans. Wireless Commun.*, 20(1), 2021.
- Ö. Özdogan, E. Björnson, E. G. Larsson, "Intelligent reflecting surfaces: physics, propagation, and pathloss
  modeling", *IEEE Wireless Commun. Lett.*, 9(5), 2020.
- Q. Wu, R. Zhang, "Intelligent reflecting surface enhanced wireless network via joint active and passive
  beamforming", *IEEE Trans. Wireless Commun.*, 18(11), 2019.
- Q. Wu, R. Zhang, "Beamforming optimization for wireless network aided by intelligent reflecting surface with
  discrete phase shifts", *IEEE Trans. Commun.*, 68(3), 2020.
- C. Huang, R. Mo, C. Yuen, "Reconfigurable intelligent surface assisted multiuser MISO systems exploiting deep
  reinforcement learning", *IEEE J. Sel. Areas Commun.*, 38(8), 2020.
