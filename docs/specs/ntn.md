# Spec: Non-Terrestrial Networks (NTN)

> Kinds: existing ones only (`deployment`, `antenna`, `los`, `pathloss`, `shadowing`, `fading`, `mobility`, `harq`,
> `csi`). Package: `vektorran.ntn`. Scenarios: `ntn_leo600`, `ntn_geo`.
> Dependencies: `deployment.md`, `pathloss_los.md`, `shadowing.md`, `fading.md`, `csi_harq_la.md`.
> Clean-room: 3GPP TR 38.811 V15.4.0 (NTN channel), TR 38.821 V16.2.0 (NTN solutions, system-level calibration),
> TS 38.300 §16.14 and TS 38.213 §9.2.3 (timing with K_offset), TS 38.321 §5.3.2 (HARQ feedback disabled).

## 1. Scope

One satellite (LEO-600, LEO-1200 or GEO) serves a grid of beams. Each beam is a cell of the engine. The support is
built from plugin components of the existing kinds, so no interface changes (interfaces stay at v1.7) and every
terrestrial scenario stays bit-exact. Downlink and uplink both work: the UL path uses the same channel and the HARQ
component also delays UL retransmissions.

| Component | Kind | What it models |
|---|---|---|
| `ntn_beams` | deployment | hexagonal beam grid (UV plane or ground), satellite elevation, UE drop per beam footprint |
| `ntn_satellite` | antenna | Bessel pattern of the satellite aperture (TR 38.811 §6.4.1), handheld/VSAT UE gain |
| `ntn_38811` | los | LOS probability per elevation (TR 38.811 Table 6.6.1-1) |
| `ntn_38811` | pathloss | FSPL on the slant range + NLOS clutter loss + gaseous absorption + scintillation/fixed margins |
| `ntn_38811` | shadowing | log-normal SF with σ per elevation and LOS state (TR 38.811 Tables 6.6.2-1..3) |
| `ntn_tdl` | fading | NTN-TDL-A..D (TR 38.811 §6.9.2) on the TDL engine, optional residual satellite Doppler |
| `ntn_earth_moving` | mobility | Earth-moving beams: ground drift at the ground-track speed in the satellite frame |
| `nr_ntn` | harq | HARQ-ACK at K1 + K_offset, PUSCH retx at K2 + K_offset, HARQ feedback disabled per process |
| `ntn_delayed` | csi | wraps a CSI model, reports aged by K_offset |

Not modelled: several satellites and inter-satellite handover, Earth rotation, the time variation of the satellite
elevation during a run (Earth-fixed beams are a snapshot), frequency reuse inside the engine (it is only evaluated in
the calibration helper, §7), the feeder link as a radio link (only its delay), polarisation as a vector quantity
(a fixed loss can be given).

## 2. Geometry

The Earth is a sphere of radius R_E = 6371 km (TR 38.821 §4.2). The simulation plane is the **azimuthal equidistant
projection centred on the satellite nadir**, which is at the origin. A point at great-circle distance `s` and azimuth
`φ` from the nadir has plane coordinates `s·(cos φ, sin φ)`. Every beam is a cell at the satellite position
`(0, 0, h_sat)`. The planar cell→UE distance that the engine computes is then the exact ground distance from the nadir,
and every NTN component recovers the exact geometry from it (`vektorran.ntn.geometry`). With the central angle
γ = s / R_E, r_s = R_E + h_sat and r_u = R_E + h_ut:

    slant range      d = sqrt(r_s² + r_u² − 2 r_s r_u cos γ)
    elevation        sin ε = (r_s cos γ − r_u) / d
    nadir angle      cos η = (r_s − r_u cos γ) / d
    d from ε         d(ε) = −R_E sin ε + sqrt(R_E² sin² ε + h² + 2 h R_E)      (TR 38.821 §4.2)

Radial distances and azimuths seen from the nadir are exact. Local distances are shrunk tangentially by sin γ / γ
(0.4 % at 950 km, the ground range of LEO-600 at 30° elevation), which only affects UE mobility and spatial
correlation lengths.

Doppler of the service link (circular orbit, speed `v = sqrt(GM / r_s)`, heading `ĥ`, Earth rotation ignored):
`f_D = f_c / c · (U − P)·V / |U − P|`. For a UE in the orbital plane this is
`f_c / c · v · R_E / (R_E + h) · cos ε` (checked in `tests/test_ntn.py`). Delay: `τ = d / c`.

## 3. Deployment `ntn_beams`

Satellite presets (`orbit`, `param_set`, `band`) come from TR 38.821 Tables 6.1.1.1-1 (set-1) and 6.1.1.1-2 (set-2):

| orbit / set / band | EIRP density [dBW/MHz] | G_max [dBi] | HPBW [°] | aperture [m] | beam diameter [km] |
|---|---:|---:|---:|---:|---:|
| LEO-600 set-1 S | 34 | 30 | 4.4127 | 2 | 50 |
| LEO-1200 set-1 S | 40 | 30 | 4.4127 | 2 | 90 |
| GEO set-1 S | 59 | 51 | 0.4011 | 22 | 250 |
| LEO-600 set-2 S | 28 | 24 | 8.8259 | 1 | 90 |
| LEO-1200 set-2 S | 34 | 24 | 8.8259 | 1 | 180 |
| GEO set-2 S | 53.5 | 45.5 | 0.7353 | 12 | 450 |
| LEO-600 / LEO-1200 / GEO set-1 Ka | 4 / 10 / 40 | 38.5 / 38.5 / 58.5 | 1.7647 / 1.7647 / 0.1765 | 0.5 / 0.5 / 5 | 20 / 40 / 110 |

Ka-band set-2 is not tabulated in the code. Give `eirp_dbw_per_mhz` and `g_max_dbi` (and the antenna `aperture_m`)
explicitly for it.

* **Reference point and elevation.** The centre of the central beam sees the satellite at `elevation_deg` (90° =
  nadir, the calibration case). It lies on the +x axis, at the ground distance `R_E (90° − ε − η)`.
* **Beam grid.** With `grid: uv` (default, as in TR 38.821 §6.1.1.1) the beam centres form a hexagonal grid of spacing
  Δuv in the direction-cosine plane (u, v) of an antenna frame whose boresight points at the reference point.
  Δuv is 0.0668 (set-1) or 0.1334 (set-2) for the LEO S-band sets (Table 6.1.1.1-6), and `sin(HPBW)·√3/2` otherwise:
  adjacent beams cross at the 3 dB contour. Each footprint is the ground image of its hexagonal Voronoi cell, so
  footprints stretch at low elevation. With `grid: ground` the centres are on a ground hexagonal grid of spacing
  `beam_diameter·√3/2`. The grid has `n_tiers` tiers around the central beam (1 + 3t(t+1) beams: 7, 19, 37, 61, 127).
* **Cells.** All beams are at `(0, 0, h_sat)`, with `cell_site = 0` (one satellite: shared LOS state and shadowing).
  `cell_azimuth_deg` / `cell_downtilt_deg` encode the boresight towards the footprint centre (azimuth from +x,
  downtilt below the local horizontal at the satellite).
* **Power.** The conducted power per beam is `EIRP density + 10 log10(bandwidth_mhz) + 30 − G_max` [dBm]
  (48.77 dBm for LEO-600 set-1 S-band over 30 MHz). `bandwidth_mhz` must equal `carrier.bandwidth_mhz`. The engine
  spreads it uniformly over the `n_rb` RBs.
* **UEs.** `ue_per_beam` UEs are dropped uniformly on the ground inside each footprint (rejection sampling in the grid
  plane), in the beams of the first `ue_tiers` tiers (`None`: every beam). The UEs are outdoor at `ue_height_m`.

## 4. Antenna `ntn_satellite`

TR 38.811 §6.4.1 circular aperture of radius `a`, normalised to the peak gain of the preset:

    G(ψ) = G_max · 4 |J1(k a sin ψ) / (k a sin ψ)|²,   k = 2π f_c / c

ψ is the angle between the beam boresight and the satellite→UE direction. The half-power point is
`k a sin ψ = 1.6163`, which gives back the beamwidths of the presets within 0.2 % (4.420° vs 4.4127° for a 2 m
aperture at 2 GHz). The pattern has true nulls, so the gain is floored at `G_max − floor_db` (80 dB). The floor also
applies beyond 90° and below the horizon. The component inverts the flat GCS angles of the engine: φ is the azimuth
from the nadir and `s = (h_sat − h_ut) / tan(θ − 90°)`. It then evaluates ψ on the sphere.

UE antenna (TR 38.821 Table 6.1.1.1-3): `handheld` 0 dBi, NF 7 dB (set `carrier.ue_noise_figure_db: 7`) or `vsat`
39.7 dBi, NF 1.2 dB. The VSAT points at the satellite, so the gain is the same on every beam and is added as a
constant. The VSAT antenna temperature (150 K) is not modelled: the engine noise is kT₀B·NF at 290 K.

## 5. Large scale (TR 38.811 §6.6)

    PL = FSPL(d, f_c) + CL(ε, f_c)·[NLOS] + A_zenith(f_c) / sin ε + PL_s + L_extra,     SF ~ N(0, σ_SF(ε)²)

* **FSPL** = 32.45 + 20 log10(f_c/GHz) + 20 log10(d/m) on the exact slant range (154.03 dB at the nadir of LEO-600,
  2 GHz).
* **LOS probability** (`los/ntn_38811`) and **σ_SF / clutter loss** (`shadowing/ntn_38811`, `pathloss/ntn_38811`):
  Tables 6.6.1-1 and 6.6.2-1 (dense urban), 6.6.2-2 (urban), 6.6.2-3 (suburban/rural). The S-band columns are used
  below 6 GHz, the Ka-band ones above (or set `band`). The tables are given at 10°, 20°, …, 90°. Between those values
  the code interpolates linearly (`interp: nearest` picks the closest row). Below 10° the 10° value is used. The
  clutter loss applies only to NLOS links.
* **LOS draw.** One counter-based uniform per (satellite, UE): `LOS ⇔ u < p_LOS(ε)`. All beams of the satellite share
  it. A UE that drifts (Earth-moving beams) keeps its state until p_LOS crosses its `u`, so there is no independent
  redraw.
* **Shadow fading.** `σ_SF(ε, state) · z` with one z per (satellite, UE, state). It is fixed in the drop and shared by
  the beams. There is no spatial correlation: the correlation distances of TR 38.811 are far below a beam.
* **Gaseous absorption** (§6.6.4) is `A_zenith / sin ε`, valid for ε ≥ 10°. `gas_zenith_db: null` uses a coarse
  reading of the ITU-R P.676 standard atmosphere, which is a few hundredths of a dB in S-band and 0.3–0.5 dB around
  20 GHz. Give the value explicitly when it matters.
* **Scintillation** (§6.6.6) is a constant margin `scintillation_db`, as in the TR 38.821 link budgets. The time series
  is not modelled. `extra_loss_db` holds the other fixed losses (e.g. 3 dB polarisation mismatch of a linearly
  polarised handheld).

## 6. Small scale, mobility and timing

**Fading `ntn_tdl`.** NTN-TDL-A/B (NLOS) and C/D (LOS: K = 10.224 dB and 11.707 dB, specular tap at delay 0) from
TR 38.811 Tables 6.9.2-1..4. They run on the `fading/tdl` engine: DS scaling `ds_desired_ns`, optional K rescaling,
Zheng–Xiao Doppler from the UE speed, top-k detailed beams. `sat_doppler_residual` adds a fraction of the satellite
Doppler of the UE to its Doppler spread. It models the part that the UE pre-compensation (TS 38.300 §16.14.1) leaves
uncompensated, which makes the CSI age faster. The default 0 means perfect pre-compensation.

**Earth-fixed and Earth-moving beams.** Earth-fixed beams are the snapshot of `ntn_beams`. With Earth-moving beams
(`mobility/ntn_earth_moving`) every ground point drifts in the satellite frame at the ground-track speed
`v·R_E/(R_E + h)` (6.9 km/s for LEO-600), opposite to `heading_deg`. This drift is added on top of an inner UE
mobility. The returned velocity is the UE's own one: the satellite Doppler is a common shift, not a fading spread. UEs
that leave the dropped area along the track re-enter on the other side. Set `simulation.ls_update_distance_m` to tens
of metres: the UEs move about 3.5 m per slot.

**Timing (`harq/nr_ntn`, `csi/ntn_delayed`).** The cell-specific offset K_offset ≥ RTT (TS 38.300 §16.14.2) extends
every DL→UL timing relation:

* the HARQ-ACK of a PDSCH in slot `t` reaches the gNB in `t + K1 + K_offset` (TS 38.213 §9.2.3; with TDD, the first UL
  slot from there), and the process is reusable `gnb_proc_slots` later;
* a PUSCH retransmission is granted with `K2 + K_offset` (TS 38.214 §6.1.2.1);
* a CSI report reaches the gNB K_offset slots later than with the wrapped model, so its age grows by K_offset.

`k_offset_slots: null` computes `⌈RTT_max / T_slot⌉` from the layout: the largest service-link slant range of the
dropped UEs, plus the feeder link for a transparent payload (gateway at `feeder_elevation_deg` = 10°, or
`feeder_length_km`). The worst cases of TR 38.821 §5.3.2 are reproduced by `geometry.rtt_s`: 25.77 ms for LEO-600
transparent (12.89 ms regenerative), 41.77 ms for LEO-1200 and 541.46 ms for GEO. `ntn_leo600` gets K_offset = 17
slots (nadir, μ = 0).

**HARQ feedback disabled** (TS 38.321 §5.3.2, TR 38.821 §6.2.1.1/§7.2.1.1): `feedback_disabled: all` or a list of
process ids. Such a process has a single transmission. Its outcome is final in the decoding slot, and the residual
error goes to `on_max_tx_failure`, so `requeue` acts like RLC ARQ. It gives no ACK/NACK to the link adaptation, so OLLA
does not move, and it is free in the next slot. `n_processes: 32` is the Rel-17 NTN extension.

## 7. Reduced calibration (TR 38.821 §6.1.1)

`vektorran.ntn.calibration.run(orbit, param_set, reuse, n_drops)` reproduces the downlink calibration set-up of
TR 38.821 §6.1.1 (Tables 6.1.1.1-4/-5, cases SC9/SC10/SC14/SC15 of Table 6.1.1.1-9):

* S-band 2 GHz, 30 MHz, handheld UEs (0 dBi, NF 7 dB), satellite at 90° elevation;
* 19 metric beams with 10 UEs each, plus 2 extra tiers (61 beams) for reuse 1 or 4 extra tiers (127 beams) for
  reuse 3, UV grid;
* LOS channel with gaseous absorption, no shadowing, scintillation, clutter or extra loss; RSRP association;
* coupling loss = −(antenna gains − PL + SF) of the serving beam; geometry SINR = full-load wideband SINR. For reuse 3
  only the beams of the serving colour interfere.

Only the engine reset is needed (no slot is simulated), so one drop takes about 0.3 s. Results (5 drops, 950 UEs):

| case | coupling loss 5 / 50 / 95 % [dB], ours (TR) | geometry SINR 5 / 50 / 95 % [dB], ours (TR) |
|---|---|---|
| LEO-600 set-1, reuse 1 (SC9) | 124.3 / 125.3 / 126.5 (123.7 / 125.3 / 127.0) | −3.1 / −1.2 / 0.9 (−3.1 / −1.1 / 1.0) |
| LEO-600 set-1, reuse 3 (SC10) | 124.3 / 125.3 / 126.5 (123.7 / 125.3 / 127.0) | 7.4 / 8.2 / 8.4 (7.3 / 8.2 / 8.5) |
| LEO-1200 set-1, reuse 1 (SC14) | 130.3 / 131.4 / 132.6 (129.8 / 131.3 / 133.0) | −3.1 / −1.2 / 0.9 (−3.1 / −1.1 / 1.0) |
| LEO-1200 set-1, reuse 3 (SC15) | 130.3 / 131.4 / 132.6 (129.8 / 131.4 / 133.0) | 7.4 / 8.2 / 8.4 (7.3 / 8.2 / 8.5) |
| LEO-600 set-2, reuse 1 (SC24) | 130.5 / 131.5 / 132.9 (129.8 / 131.5 / 133.3) | −3.3 / −1.4 / 0.7 (−3.3 / −1.4 / 0.7) |
| LEO-600 set-2, reuse 3 (SC25) | 130.5 / 131.5 / 132.9 (129.8 / 131.5 / 133.3) | 5.3 / 6.3 / 6.7 (5.0 / 6.2 / 6.9) |

Reference: TR 38.821 V16.2.0 Table 6.1.1.2-1 (DL calibration results, mean of the companies), in parentheses.
The median coupling loss matches within 0.1 dB and every geometry-SINR percentile within 0.3 dB. The coupling-loss
spread is about 0.5 dB narrower at each tail, because the reduced setup simulates a single satellite at exactly 90°
elevation without per-UE scintillation. `tests/test_ntn.py::test_reduced_calibration_tr38821_cases` (marked `slow`)
checks these six cases (median coupling loss ±0.3 dB, its 5/95 % ±0.8 dB, geometry SINR ±0.5 dB).

A one-drop version runs in the default test suite.

## 8. Validation summary

| Check | Test |
|---|---|
| contracts of the 9 components (defaults and card examples) | `test_ntn_contracts` |
| slant range / elevation closed forms, inverse | `test_slant_range_closed_form_and_inverse` |
| TR 38.821 worst-case RTTs (transparent / regenerative) | `test_round_trip_times_of_tr38821` |
| Doppler in the orbital plane | `test_doppler_closed_form_in_orbital_plane` |
| FSPL against the closed form, clutter / gas / margins | `test_free_space_pathloss_matches_closed_form`, `test_clutter_gas_and_margins` |
| table values, σ_SF statistics | `test_tables_at_tabulated_points`, `test_shadowing_sigma_per_elevation` |
| Bessel HPBW vs the preset tables, peak at beam centre | `test_bessel_beamwidth_matches_tr38821_tables`, `test_antenna_peak_at_beam_centre_and_ue_gain` |
| UE drop inside each footprint, configured elevation, reuse colours | `test_beam_grid_and_drop`, `test_beam_colors_never_adjacent` |
| K_offset HARQ timing, feedback disabling, auto K_offset, CSI age | `test_harq_ack_waits_k1_plus_k_offset`, `test_harq_feedback_disabled`, `test_auto_k_offset_from_layout`, `test_csi_age_grows_by_k_offset`, `test_engine_harq_events_respect_k_offset` |
| Earth-moving drift and wrap | `test_earth_moving_drift_and_wrap` |
| reduced calibration | `test_reduced_calibration_quick`, `test_reduced_calibration_tr38821_cases` (slow) |
