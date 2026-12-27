# Interfaces v1 (v1.11)

`vektorran.core.interfaces.INTERFACE_VERSION = "1.11"` (also stored in the results
provenance as `interface_version`). This page is the contract that component authors
follow; the source of truth is `src/vektorran/core/interfaces/` and the executable
contracts are in `vektorran.testing.contracts` (`vektor test <kind> <name>`).

v1 is an **additive** extension of v0: new fields and methods have defaults wherever
possible. Changes that break a component are only made with a major version bump.
v1.1 (additive, see [Changes in v1.1](#changes-in-v11)) adds the propagation scenario, per-UE
keys for random large-scale parts, serving cell/positions in `LinkState`, a first-class RL
action, optional extras, HARQ/traffic keywords, QoS groups and a sparse `FadingOutput`.
v1.2 (additive, see [Changes in v1.2](#changes-in-v12)) adds the MIMO path: `fading.matrix`
(`ChannelMatrix` H[K,R,T,B]), the BS port layout `SystemInfo.ports`, whitened channels for CSI,
precoder/receiver conventions and MU-MIMO `rb_users`.
v1.3 (additive, see [Changes in v1.3](#changes-in-v13)) defines the RL kinds `observation`,
`action`, `reward` (package `vektorran.rl`), the scenario `rl:` section and the `onnx` scheduler.
v1.4 (additive, see [Changes in v1.4](#changes-in-v14)) adds the uplink (PUSCH): the kinds
`ul_power_control`, `duplex`, `bsr`, the scenario keys `link` / `uplink:` and the UL fields of
`SlotContext` (spec [uplink](specs/uplink.md)), plus the CSI-prediction kind `csi_predictor`
and the `csi/predictive` wrapper (spec [csi_prediction](specs/csi_prediction.md)).
v1.5 (see [Changes in v1.5](#changes-in-v15)) makes the engine **check the `Allocation` contract**
(missing `modcod` derived from the MCS table, TBS/MCS/layers/retransmissions validated) and adds
`FadingOutput.selection_version`.
v1.6 (additive, see [Changes in v1.6](#changes-in-v16)) groups the UL-only context fields in
`SlotContext.ul` (`UlInfo`), moves the engine's MIMO and uplink paths out of `core`
(`vektorran.phy.mimo_path`, `vektorran.uplink.path`; the old modules are deprecated shims) and
runs both links through one shared TB pipeline (`vektorran.core.tb_pipeline`).
v1.7 (additive, see [Changes in v1.7](#changes-in-v17)) lets a component card declare the minimum
`interface_version` it needs and the optional keywords it takes (`capabilities`), and makes the
registry lazy (one source of truth for the built-ins, `Registry` class).
v1.8 (additive, see [Changes in v1.8](#changes-in-v18)) adds reconfigurable intelligent surfaces: the kind
`ris_control` and the optional scenario section `ris:` (spec [ris](specs/ris.md)).
v1.9 (additive, see [Changes in v1.9](#changes-in-v19)) adds carrier aggregation (`SlotContext.ca`, section
`carriers:`), RAN slicing (kind `slice_allocator`, section `slicing:`, `MetricScheduler.rb_allowed`) and FR2 beam
management (kind `beam_scheduler`, section `beam_management:`) (specs [carrier_aggregation](specs/carrier_aggregation.md),
[slicing](specs/slicing.md), [beam_management](specs/beam_management.md)).
v1.10 (additive, see [Changes in v1.10](#changes-in-v110)) adds an O-RAN-style near-RT RIC: the kind `xapp`
(`XAppProtocol`), `Simulator.ric`, the optional scenario section `oran:` and the scheduler flags
`supports_ue_weight` / `runtime_params` (spec [oran](specs/oran.md)).
v1.11 (additive, see [Changes in v1.11](#changes-in-v111)) adds one E2 node per gNB (`oran.node_scope`) and a
policy for xApps that control the same target (`oran.conflict`) (spec [oran](specs/oran.md)).

## Conventions

| Symbol | Meaning |
|---|---|
| `C` | cells (sectors), `S` sites, `U` UEs, `B` resource blocks (RBs), `L` layers, `K` transport blocks (TBs) of the slot |
| distances | metres (`_m`); heights `h_bs_m [C]`, `h_ut_m [U]` |
| angles | degrees; GCS zenith `theta_deg` (90 = horizon) and azimuth `phi_deg`, TR 38.901 §7.1 |
| powers | `_dbm`, `_db` (log) or `_mw`, `_lin` (linear) — the suffix is the unit |
| data | **bits** everywhere inside the engine (`_bits`, `_bps`); specs that use bytes are converted at the edge (`ctx.buffer_bytes` is a convenience view) |
| time | `slot` (int), `t_s` seconds, `dt_s` slot duration |
| RNG | components receive a `numpy.random.Generator`; never create your own |
| missing | `nan` for "no value" in float arrays (e.g. effective SINR of an unscheduled UE), `-1` for "none" in index arrays |

Every component derives from `vektorran.core.component.Component`:
`reset(info: SystemInfo)`, optional `bind(layout: Layout)` (called **before** `reset`,
gives `self.layout`), `observe(report: SlotReport)` (≡ `on_slot_end` in the specs),
`state_dict()` / `load_state_dict()`.

## Shared data structures

| Type | Fields (shape, unit) |
|---|---|
| `SystemInfo` | `n_cells, n_ues, n_rb, n_sites, fc_hz, bandwidth_hz, numerology, scs_hz, slot_duration_s, bs_tx_power_dbm, noise_figure_db, n_tx, n_rx, max_layers, symbols_per_slot, subcarriers_per_rb, n_re_per_rb (=132)`, `scenario` (v1.1: `uma`/`umi`/`rma`/`inh_office` or `None`); v1.2: `ports: PortLayout \| None`, `receiver` (`mmse`/`zf`/`mrc`), `mimo` (bool, engine MIMO path on); properties `rb_bandwidth_hz, fc_ghz, noise_power_rb_dbm` |
| `PortLayout` (v1.2) | `n1, n2, o1, o2, n_pol` (TS 38.214 Tab. 5.2.2.2.1-2); `n_ports = n_pol·n1·n2 = n_tx`; **port order** `t = pol·n1·n2 + i1·n2 + i2` (+45° slant first) |
| `Layout` (`DeploymentResult`) | `cell_pos_m [C,3], cell_azimuth_deg [C], cell_site [C], ue_pos_m [U,3], ue_indoor [U]`; optional `ue_cell_hint, cell_tx_power_dbm, cell_downtilt_deg [C], site_pos_m [S,3], ue_in_car, ue_floor, ue_d2d_in_m, ue_o2i_high_loss [U], wrap_offsets_m [W,2], area_polygon_m, cell_channel_site [C], link_d2d_in_m [C,U]`; `cell_orientation_deg() -> [C,3]` (α, β, γ), `channel_site() -> [C]`, `d2d_in_m(cols) -> [C,U'] or [U']` |
| `LinkState` (`LinkSet`) | `[C,U]`: `d2d_m, d3d_m, az_rel_deg, el_deg, theta_deg, phi_deg, los, pathloss_db, shadowing_db, antenna_gain_db, coupling_db, rx_rb_mw`; `ue_vel_mps [U,3]`; v1.1: `serving_cell [U]`, `ue_pos_m [U,3]`; `version` bumped on every large-scale **or serving-cell** change. Wrap-around picks the closest image (`link_geometry(..., wrap_offsets_m)`) |
| `FadingOutput` | `gain [C,U,B]` (or broadcastable, e.g. `[1,1,1]` = flat) **or** `H [C,U,Nr,Nt,B]`; `includes_antenna_gain`, `normalized`; v1.1 sparse form: `cells [K], ues [K]` + `gain [K,B]` (or `[K,1]`), every other link has gain `background` (= 1); `dense(C,U,B)` converts; v1.5: optional `selection_version` (int) of the detailed-link set |
| `ChannelMatrix` (v1.2) | `cells [K], ues [K], H [K,R,T,B']` complex (`E‖H_b‖²_F = R·T`, no large scale), `gain [K,B']?` (= `‖H_b‖²_F/(R·T)`), `background` (white mean gain of the other links); `siso_gain()` |
| `SinrMeasurement` | `slot, sinr_rb_lin [U,B], interference ("previous_slot" \| "full_load"), sinr_layer_lin [U,B,L]?`; v1.2: `h_white [U,B,R,T]?` (whitened serving channel, MIMO path), `measured [U]?` (rows actually evaluated; `None` = all) |
| `CsiReport` | `ri [U], age_slots [U], valid [U]`, optional `cqi_wb [U], cqi_sb [U,Nsb], pmi [U], sinr_eff_db [U], sinr_rb_lin [U,B], subband_size_rb` |
| `RbEstimate` | `sinr_db, mcs, bits` — each `[U,B]` (may be stride-0 broadcast views: do not write) |
| `LaDecision` | `mcs [U], tbs_bits [U], modcod [U]` |
| `RetxList` | `[K]`: `ue, proc, tb_id, tbs_bits, mcs, modcod, layers, n_rb, rv, n_tx, t_first_tx`; `rbs [K,B]`; `RetxList.empty(n_rb)` |
| `HarqEvents` | `acked_* / failed_* / requeue_*` (`ue, tb, bits`), `fb_ue, fb_ack, fb_first_tx` (feedback for LA/OLLA); v1.1 optional `acked_tx_slot [K]` |
| `QosArrays` | `[U]`: `five_qi, priority, pdb_s, per, gbr_bps, is_gbr, is_rt`; v1.1 optional `pdb_slots` (RAN PDB in slots, ceil) and `group` (traffic group, 0 if none); `QosArrays.default(U)` = 5QI 9, group 0 |
| `HoEvents` | `ue, source, target, t_trigger, t_exec, kind` |
| `Allocation` | `rb_owner [C,B]` (UE id or -1), `mcs, layers, tbs_bits, is_retx [U]`; optional `modcod` (v1.5: omitted = `-1`, **derived by the engine** as `link_adaptation.modcod(mcs)` — never a copy of `mcs`), `harq_proc, tb_id [U]`, `rb_users, power_frac, precoder, debug`; v1.2: `rb_users [C,B,K]` = MU-MIMO co-scheduled UEs (`-1` empty, `[...,0] == rb_owner`), honoured by `ue_rb_mask`/`n_rb`; v1.5: contract checked in `end_slot`, see [Changes in v1.5](#changes-in-v15) |
| `SlotContext` | see below |
| `SlotReport` | `slot, t_s, ue{...}, cell{...}, allocation, extra{harq_events, ho_events}`; v1.1: `ue["group"]` (from `qos.group`) |

### `SlotContext` (what a scheduler / RL agent sees)

| Field | Shape | Unit / meaning |
|---|---|---|
| `slot, t_s, info` | | |
| `serving_cell` | `[U]` int32 | |
| `eligible_base` | `[U]` bool | not interrupted by handover |
| `csi` | `CsiReport` | the report **available** at this slot (delay/periodicity applied) |
| `sinr_est_db, mcs_rb, bits_per_rb` | `[U,B]` | LA estimates from `csi` (`mcs_rb = -1` when the LA has no table) |
| `rate_rb_bps` | `[U,B]` | `bits_per_rb / slot_duration_s` |
| `avg_tput_bps` | `[U]` | EWMA maintained **by the framework** (`mac.tc_slots`, `mac.average_on`), not by PF |
| `wideband_sinr_db` | `[U]` | geometry (large-scale) SINR of the serving link |
| `buffer_bits` | `[U]` | queued bits (new data; retransmissions are in `retx`) |
| `hol_delay_s, deadline_remaining_s` | `[U]` | head-of-line delay; PDB − HOL (`inf` if none) |
| `qos` | `QosArrays` | |
| `harq_free` | `[U]` bool | a HARQ process is free for new data |
| `retx` | `RetxList` | pending retransmissions (serve them first) |
| `rng` | `Generator` | scheduler stream |
| `link_adaptation, link_abstraction` | components | |
| `action` | any | v1.1: first-class external decision (RL agent / LLM) for this slot, `None` = none; `score` reads scores `[U]`/`[U,B]`, `weighted` reads weights `[F]`/`[U,F]` (both fall back to `extra` for compatibility). Set it between `begin_slot()` and `allocate`, or use `Simulator.step(action=...)` |
| `extra` | dict | **reserved for plugins**; the framework never puts first-class data here |
| `link` | str | v1.4: `"dl"` or `"ul"` |
| `ul` | `UlInfo \| None` | v1.6: UL-only fields, `None` in DL: `phr_db [U]` (reported power headroom), `bsr_bits [U]` (last usable BSR). The flat `phr_db` / `bsr_bits` fields (v1.4) stay as aliases |
| `ca` | `CaInfo \| None` | v1.9: carrier-aggregation fields, `None` without `carriers:`: `cc` (0 = PCell), `n_cc`, `configured [U]`, `policy`, `avg_tput_cc_bps [U]`, `avg_tput_agg_bps [U]`, `granted_bits [U]` (new data already granted on lower-index CCs this slot), `fc_hz` |

Helpers: `eligible()` = `eligible_base & (buffer_bits > 0) & harq_free`, `cell_ues()`,
`buffer_bytes`, `csi_sinr_lin`, `est_rate_rb_bps()` (alias of `rate_rb_bps`).

CSI is measured with the interference of the **previous slot's** allocation
(`phy.csi_interference: previous_slot`, slot 0 = full load) or always at full load
(`full_load`). Large-scale parameters of a UE are recomputed after it moves
`simulation.ls_update_distance_m` (default 1 m) — `Simulator.update_large_scale(ue_idx)`
and `LargeScalePolicy.due()` are the hooks.

## Kinds

| Kind | Signature (v1) | Shapes / units | Spec | Minimal component |
|---|---|---|---|---|
| `deployment` | `place(rng) -> Layout` | see `Layout` | [deployment](specs/deployment.md) | `hex_simple` |
| `mobility` | `init_velocity(ue_pos_m, rng) -> [U,3]` (v1.1: called **after** `reset`); `update(ue_pos_m, ue_vel_mps, dt_s, rng) -> (pos [U,3], vel [U,3])`; optional `mark_large_scale_updated(mask)` | m, m/s | [mobility](specs/mobility.md) | `static` (virtual 3 km/h velocity by default) |
| `los` | `p_los(d2d_m, h_bs_m, h_ut_m, indoor) -> [C,U]`; optional `sample(prob, rng, cell_site) -> bool [C,U]` (site-shared draw) | probability | [pathloss_los](specs/pathloss_los.md) | `always_los` |
| `pathloss` | `compute(d2d_m, d3d_m, h_bs_m, h_ut_m, fc_ghz, los, *, rng=None, indoor=None, d2d_in_m=None, o2i_high_loss=None, in_car=None, ue_idx=None, cell_site=None) -> [C,U]` (v1.1: `ue_idx [U]` global UE columns, `cell_site [C]`); optional `sigma_sf_db(d2d, los, indoor)` | dB > 0, includes O2I | [pathloss_los](specs/pathloss_los.md) | `free_space` |
| `shadowing` | `sample(ue_pos_m [U',3], los [C,U'], rng, *, ue_idx=None, indoor=None, floor=None, cell_site=None) -> [C,U']` | dB, **positive = gain** (engine uses `PL − SF`) | [shadowing](specs/shadowing.md) | `none` |
| `fading` | `channel(links, t_s, rng) -> FadingOutput`; optional v1.2 `matrix(links, t_s, rng) -> ChannelMatrix` (MIMO path) | linear power gain or `H` | [fading](specs/fading.md) | `flat` |
| `antenna` | `gain_db(theta_deg [C,U], phi_deg [C,U], orientation_deg [C,3]) -> [C,U]` | dBi, GCS angles | [antenna](specs/antenna.md) | `omni`, `sector_simple` |
| `precoder` | `weights(H, csi) -> W`; v1.2 SU call `weights(H [K,B,R,T], csi, ues=, layers=) -> W [K,B',T,L]`; MU call `weights(Heff [G,N,T], csi) -> [G,T,N]` | unit-norm columns (‖W‖²_F = L) | [antenna](specs/antenna.md) §4.6 | `type1`, `svd`, `zf`, `rzf` |
| `csi` | `measure(slot, meas: SinrMeasurement[, rng=]) -> None` (v1.1: `rng` = `"csi"` stream, if accepted); `available(slot) -> CsiReport` | delay/periodicity in slots | [csi_harq_la](specs/csi_harq_la.md) | `ideal` (`delay_slots`, `period_slots`) |
| `csi_predictor` | `update(ue, t_meas, x[K,F]) -> None`; `predict(ue, t_target) -> [K,F]`; `forget(ue) -> None` | slots; x real (dB/CQI) or complex | [csi_prediction](specs/csi_prediction.md) | `none` (bypassed by `csi/predictive`) |
| `link_abstraction` | `effective_sinr(sinr_layer_lin [K,B,L], mask [K,B,L], modcod [K]) -> [K] dB` (nan if empty); `bler(sinr_eff_db [K], modcod, n_re [K], harq_state=None, *, tbs_bits=None, layers=None) -> [K]`; `decode(p [K], rng) -> ack [K]` | BLER in [0,1], non-increasing in SINR | [link_abstraction](specs/link_abstraction.md) | `shannon` (outage BLER) |
| `link_adaptation` | `rb_estimates(csi, layers) -> RbEstimate`; `select(csi, rbs [U,B], layers) -> mcs [U]`; `sinr_estimate_db(csi, rbs)`; `tbs(mcs, rbs, layers, csi) -> bits [U]`; `modcod(mcs)`; `update(ue, ack, first_tx)` (OLLA); `decide(csi, rbs, layers) -> LaDecision`; optional `reset_offset(ue)` (v1.1: called for UEs that change serving cell) | bits | [csi_harq_la](specs/csi_harq_la.md), [phy_tables](specs/phy_tables.md) | `shannon` (base: `phy/la_base.py`) |
| `harq` | `free_process(slot) -> [U]`; `pending_retx(slot) -> RetxList`; `register_tx(slot, ue, proc, tb_id, tbs_bits, payload_bits, mcs, rbs, layers, is_new[, modcod=]) -> proc [K]`; `combine(ue, proc, sinr_eff_db) -> [K] dB`; `feedback(slot, ue, proc, ack) -> HarqEvents` | K1 / RV inside the component | [csi_harq_la](specs/csi_harq_la.md) | `none` |
| `scheduler` | `allocate(ctx: SlotContext) -> Allocation` | | [schedulers](specs/schedulers.md) | `round_robin`, `proportional_fair` (on `mac.base.MetricScheduler`) |
| `traffic` | `arrive(slot, t_s, dt_s, rng)`; `buffer_bits() -> [U]`; `hol_delay_s(t_s)`; `deadline_remaining_s(t_s)`; `qos() -> QosArrays`; `pull(bits [U], slot, tb_id [U]) -> payload [U]`; `delivered(ue, tb_id, bits, slot[, tx_slot=])`; `lost(ue, tb_id, bits, slot, reason)`; `requeue(ue, tb_id, bits, slot)`; `stats() -> {arrived_bits, delivered_bits, dropped_bits, in_flight_bits}` | bits, s | [traffic_qos](specs/traffic_qos.md) | `full_buffer` |
| `association` | `associate(rsrp_dbm [C,U], sinr_wb_db [C,U] or None, cell_bias_db, rng) -> serving [U]` | dBm per RE | [rrm](specs/rrm.md) | `max_rx_power` |
| `handover` | `start(serving, rsrp_dbm)`; `step(slot, rsrp_dbm, sinr_serv_db) -> HoEvents`; attributes `serving [U]`, `interrupted [U]` | | [rrm](specs/rrm.md) | `a3` |
| `metric` | `on_slot(report)`; `summary() -> dict[str, float]` | | [calibration](specs/calibration.md) | `throughput`, `sinr`, `jain` |
| `observation` | `space(info)`; `observe(ctx, last_report, *, view=None)` (v1.3) | gymnasium space of **one** agent cell; values in [0,1] | [rl](specs/rl.md) | `ue_features` |
| `action` | `space(info)`; `mask(ctx, *, view=None)`; `to_scheduler(action, ctx, *, view=None) -> Decision` (v1.3) | see Changes in v1.3 | [rl](specs/rl.md) | `scores` |
| `reward` | `reward(report, prev, ctx, *, view=None, data=None) -> float` (v1.3) | per cell | [rl](specs/rl.md) | `throughput` |
| `ul_power_control` | `psd_dbm(pl_db [U]) -> [U]`; `tx_power_dbm(pl_db, n_rb [U]) -> [U]` (NaN if `n_rb = 0`, ≤ P_CMAX); `headroom_db(pl_db, n_rb) -> [U]`; `tpc(ue [K], sinr_db [K])` (v1.4) | dBm per PRB, dBm, dB | [uplink](specs/uplink.md) | `fractional` |
| `duplex` | `slot_type(slot) -> "D" \| "U" \| "S" \| "F"`; `dl_active(slot)`; `ul_active(slot)` (v1.4) | | [uplink](specs/uplink.md) | `fdd`, `tdd` |
| `bsr` | `update(slot, buffer_bits [U])`; `known_bits(slot) -> [U]`; `granted(ue [K], bits [K])` (v1.4) | bits (`inf` = unbounded) | [uplink](specs/uplink.md) | `ideal`, `periodic` |
| `ris_control` | `configure(slot, view: RisView, rng) -> list[[N_p] \| [U,N_p]] \| None` (v1.8) | radians; `None` = keep | [ris](specs/ris.md) | `random`, `aligned`, `codebook`, `external` |
| `beam_scheduler` | `select(slot, view: BeamView, rng) -> [C,K]` (v1.9) | beam indices, `K` = RF chains, `-1` = unused | [beam_management](specs/beam_management.md) | `round_robin`, `max_weight`, `external` |
| `slice_allocator` | `budgets(slot, state: SliceState, rng) -> SliceBudget` (v1.9) | integer PRBs `quota`, `cap`, `dedicated` [C,S], `0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb`, `Σ quota ≤ n_rb` | [slicing](specs/slicing.md) | `static`, `rrm_policy`, `sla_dynamic`, `external` |
| `xapp` | `start(node: E2NodeInfo) -> [KpmSubscription]`, `on_indication(report)`, `control() -> [RcControl]` | controls pass `RcControl.check` on the node; report periods within 10 ms to 1 s | [oran](specs/oran.md) | `slice_delay_balancer`, `pf_fairness_tuner` |

### `MetricScheduler` (base of most schedulers)

`metric(ctx) -> [U,B]` (larger wins) is the only required method. `allocate` then:
(1) places `ctx.retx` first (`retx_priority`, `retx_mode: adaptive | non_adaptive`),
(2) runs per-cell argmax passes over `ctx.eligible()` (`max_passes`),
(3) trims RBs beyond each UE's buffer (`buffer_aware`, `trim`) and gives them to others,
(4) `complete()` calls `la.decide`; UEs with TBS 0 lose their RBs, (5) `post_allocate`.
`MetricScheduler.finalize(ctx, rb_owner)` builds a full `Allocation` from an external
decision (RL agents).
v1.9: `rb_allowed` (`[C,B]` bool or `None`, default) restricts the new-data passes (and the MILP scheduler)
to a PRB set; the sliced scheduler uses it for the slice regions.

## Slot pipeline

`reset()`: build components → `deployment.place` → `bind(layout)` → `reset(info)` →
`mobility.init_velocity` → large scale → association.

`begin_slot()`: mobility → large scale for UEs that moved ≥ N m (re-association if no
handover) → `handover.step` → `fading.channel` → `traffic.arrive` → `csi.measure` with
previous-slot interference → `csi.available` → `la.rb_estimates` → `SlotContext`.

Whenever the serving cell of a UE changes (association after a large-scale refresh, or
`handover.step`), the engine updates `links.serving_cell`, bumps `links.version` and calls
`link_adaptation.reset_offset(changed_ues)` if the component has it.

`end_slot(alloc)`: allocation contract (`validate_allocation`, v1.5) → actual SINR → new TB ids, `traffic.pull` → `harq.register_tx` →
`link.effective_sinr` → `harq.combine` → `link.bler` → `link.decode` →
`harq.feedback` → `traffic.delivered / lost / requeue`, `la.update` → EWMA
`avg_tput_bps` → metrics/observers. `report.ue["served_bits"]` is the ACKed payload.

## Deviations from the specs (deliberate)

* **Handover**: `start(serving, rsrp)` instead of `reset(...)` (the component `reset(info)` is the framework hook).
* **HARQ**: `register_tx` also receives `tb_id` and `payload_bits` (payload vs. TBS for traffic accounting); `combine` returns the combined effective SINR in **dB**.
* **Link adaptation** adds `rb_estimates`, `tbs`, `modcod` and `decide` (vectorized helpers the scheduler and engine need).
* **Traffic** is keyed by `tb_id` and counted in bits (specs in bytes are converted at the edge).
* **Shadowing**: positive value = gain (TR 38.901 sign).
* **Antenna**: GCS `θ/φ` plus per-cell orientation `[C,3]` instead of relative azimuth/elevation.
* **Component hook** `observe(report)` is the `on_slot_end` of the specs.

## Changes in v1.1

All additions are optional for component authors: the engine passes a new keyword only to
components whose signature accepts it (`inspect.signature`, `**kwargs` counts), and every new
data field defaults to `None`.

| Area | Addition |
|---|---|
| Scenario | `SystemInfo.scenario` from `channel.scenario` in the YAML (or inferred from the deployment name: `uma`, `umi`, `rma`, `inh_office`, `imt2020_*`). Channel components with a `scenario` parameter (`shadowing/spatial`, `shadowing/iid`, `fading/tdl`, `los/tr38901`, `pathloss/tr38901`) use it when their parameter is `None`; the parameter stays as an override. Helper: `vektorran.channel.scenario.resolve(param, info)`. |
| Pathloss keys | `compute(..., ue_idx=, cell_site=)`. TR 38.901 models draw h_E per (site, UE) and the O2I N(0,σ²) per UE with a stateless hash RNG keyed by (seed, site, `ue_idx`), so partial large-scale updates keep them fixed. |
| `LinkState` | `serving_cell [U]`, `ue_pos_m [U,3]`; the TDL `top_k_cells` selection always contains the serving cell. |
| Engine | `mobility.init_velocity` after `reset`; `la.reset_offset(ue)` on serving-cell change; CSI gets the `"csi"` stream (`measure(..., rng=)`). |
| RL action | `SlotContext.action`; `Simulator.step(action=...)`. |
| Extras | `ComponentCard.requires_extra` (e.g. `"optim"`); `registry.create` raises `MissingExtraError` (an `ImportError`) when it is missing; the pytest plugin and `vektor test` skip such components. `registry.missing_extra(extra)` lists the missing modules. |
| HARQ | `register_tx(..., modcod=None)`: Qm is taken from the unified modcod table when given; `HarqEvents.acked_tx_slot`. |
| Traffic | `delivered(..., tx_slot=None)`: packet delay ends at the slot of the successful transmission (not at the HARQ feedback). `QosArrays.pdb_slots`, `QosArrays.group`; `SlotReport.ue["group"]`. |
| Fading | Sparse `FadingOutput(cells, ues, gain[K,B])`. The engine computes the interference as `bg·rxᵀa + S·(Δ∘a[cells])` (S one-hot [U,K], Δ = rx·(g − bg)) without a dense float64 [C,U,B] array (`vektorran.core.engine.RxPower`). `fading/tdl` returns it when fewer than C·U links are detailed (`output: auto|dense|sparse`). Measured on `3gpp_uma` (57 cells, 570 UEs, top-8): +6 % slots/s at 20 MHz (51 PRB), +14 % at 100 MHz (273 PRB), and ~10 MB instead of ~71 MB per slot for the channel at 100 MHz. |
| Defaults | `bler_interp = "probit"` (`miesm`/`eesm`, `olla`, `cqi`); `mobility/static` `virtual_velocity = True`; `round_robin` and `proportional_fair` are `tested`. `MetricScheduler.skip_zero_rate = True` (an RB with a 0-bit estimate is never given to a UE for new data). |

## Changes in v1.2

MIMO (SU-MIMO with Type I codebook / SVD precoding, basic MU-MIMO). All additions are optional:
the SISO path (`phy.mimo.mode: auto` with `n_tx = n_rx = max_layers = 1`) is unchanged.

| Area | Addition |
|---|---|
| Config | `phy.mimo`: `mode` (`auto`/`siso`/`mimo`; auto = MIMO when `phy.max_layers>1` or `carrier.n_tx>1` or `carrier.n_rx>1`), `receiver` (`mmse` default, `zf`, `mrc`), `n1, n2, o1, o2` (port layout; `None` = first row of TS 38.214 Tab. 5.2.2.2.1-2 for `n_tx`), `mu_precoder` (`rzf`), fallback parameters (`top_k_cells`, `tx_corr`, `rx_corr`, `coherence_rb`, `update_slots`). `phy.precoder` defaults to `type1` in the MIMO path. |
| `SystemInfo` | `ports: PortLayout` (None for 1 port), `receiver`, `mimo`. |
| `fading.matrix` | `matrix(links, t_s, rng) -> ChannelMatrix(cells[K], ues[K], H[K,R,T,B'], gain=None, background=1)`. Same selection/time/rng semantics as `channel` (sparse detailed links incl. every serving link; others spatially white with power gain `background`). R = `info.n_rx`, T = `info.n_tx`, port order of `PortLayout`, `E‖H_b‖²_F = R·T`, no pathloss/shadowing/antenna gain (the engine applies `links.rx_rb_mw`, whose `antenna_gain_db` is the gain of **one port**). Called *instead of* `channel` in the MIMO path. Without it the engine uses `SpatialFallback`: per-RB gains of `channel` (SISO-equivalent power, kept exactly) × a Kronecker-correlated spatial signature (exponential correlation `tx_corr`/`rx_corr`, DFT phase from the link angles, cross-polarized ports uncorrelated, AR(1) Jakes time evolution, linear interpolation over `coherence_rb`). |
| CSI input | `SinrMeasurement.h_white [U,B,R,T]`: serving channel whitened by the measured noise + interference (spatially white, previous-slot or full load); `sinr_rb_lin = ‖h_white‖²_F / T`. |
| CSI output | `CsiReport.ri` (1..4), `pmi` [U] or [U,S] (flat index into the Type I codebook of rank `ri`, `vektorran.antenna.codebook.TypeICodebook`), CQI/`sinr_rb_lin` per layer (capacity-equivalent over the RI layers). Component `csi/mimo`. |
| Precoder | SU: `weights(H, csi, ues=, layers=)` → `[K,B',T,L_max]` (unit-norm columns, zero beyond `layers`). MU: `weights(Heff[G,N,T]) → [G,T,N]`. Components `type1` (PMI), `svd` (eigen-beamforming on the slot channel = ideal CSIT), `zf`, `rzf`. |
| Engine | Per-RB, per-layer post-receiver SINR `[U,B,L]` (MMSE/ZF/MRC) with inter-cell interference of the **actual** allocations through their precoders (`H_c,u W_c`) for the detailed links and white power for the others; intra-cell MU streams as interference. TBS uses `layers`; `link_abstraction.effective_sinr` receives `[K,B,L]` with the layer mask. RB power split equally over all layers of all co-scheduled UEs. |
| MU-MIMO | `Allocation.rb_users [C,B,K]`; scheduler wrapper `mu_sus` (`mac/mumimo.py`, semi-orthogonal user selection on the reported PMI beams, Yoo & Goldsmith 2006); paired UEs are rank 1 and their TBS is recomputed with a power-split back-off. |
| RRM hooks | Optional keywords passed when accepted: `los.sample(prob, rng, cell_site, ue_idx=, ue_pos_m=)`, `handover.start(..., rng=)` / `handover.step(..., rng=)` (`"handover"` stream). Optional `mobility.init_position(ue_pos_m [U,3], rng) -> [U,3]` (after `reset`, before `init_velocity`). On every serving-cell change the engine flushes HARQ (`harq.flush(ue) -> (ue, tb_id, payload_bits)`, then `traffic.requeue` for `rrm.harq_on_ho = "drop"` (default), `traffic.lost(..., "handover")` for `"lose"`, nothing for `"keep"`) and calls `csi.invalidate(ue)` (report invalid until a later measurement arrives). Retransmissions of interrupted UEs are removed from `ctx.retx`; `report.ue["interrupted"]` [U] bool. |
| Performance (engine) | The MIMO path evaluates channel matrices **lazily per link** (`vektorran.phy.mimo_path.LinkChannels`, formerly `vektorran.core.mimo`): only the serving links of the measuring/scheduled UEs and, for the interference, only the (link, RB) pairs of the allocated RBs. When the CSI component has `measuring(slot)` (all `csi/cqi`-based models), `h_white`/`sinr_rb_lin` are computed only for those UEs (other rows NaN, `measured` marks the valid rows) — a CSI model with a report schedule must read only the rows of `measuring(slot)`. Geometry-dependent state (link selection, sort order, DFT phases, sparse maps) is cached per `links.version`, so static UEs never recompute it. Results are bit-identical to the eager evaluation (`MimoPath.eager = True`, `tests/test_mimo_perf.py`). |
| `phy.mimo.matrix_top_k` | Optional: only the `k` strongest detailed links of each UE (+ serving) carry a channel matrix; the other detailed links of the fading output interfere as spatially white with their per-RB SISO gain (`LinkChannels.white`). `None` (default) = every detailed link. |
| Mobility | `mobility/trajectory` implements `init_position` (UEs start on their trace at t = 0; `initial: deployment` restores the old behaviour). |
| Traffic | `traffic/rlc_am` parameter `groups`: with a `mix` inner model only the named traffic groups use RLC AM, the others behave as UM (HARQ failures are lost). |
| Link adaptation | `olla` anti-windup (`anti_windup: true`): the last MCS given by `decide` is stored per UE (`last_mcs`); no up-step while it is the top MCS, no down-step at MCS 0. |

## Changes in v1.3

Reinforcement-learning building blocks (`src/vektorran/rl/`, spec [rl](specs/rl.md)). All additions are
optional; the engine is unchanged.

| Area | Addition |
|---|---|
| Config | `ScenarioConfig.rl: dict` — defaults of the RL environment (`action`, `observation`, `reward`, `agent_cells`, `decision_period`, `episode_slots`, `warmup_slots`, `u_max`, `default_scheduler`); ignored by the engine, keyword arguments of the environment override it. `drl_small` ships one. |
| Registry | `BUILTIN_MODULES` += `vektorran.rl.{observations,actions,rewards,onnx_scheduler}` (NumPy only: `gymnasium` is imported lazily by `space()`; cards of observation/action set `requires_extra="rl"`). `EXTRA_MODULES["onnx"] = ("onnxruntime",)`; new extra `[onnx]` in `pyproject.toml`. |
| RL views | `vektorran.rl.view.CellView(cell, ues [U_max] (-1 = padding), valid [U_max], overflow)`; `cell_view(serving, cell, u_max)`: the UEs of the cell ordered by global index fill the first slots; UEs beyond `U_max` get the neutral action. Default `U_max = max(4, ceil(2·U/C))`. RL components take `params.u_max` and `params.cell` (used when no `view` is given). |
| `action` | `to_scheduler` returns `vektorran.rl.materialize.Decision(view, ues, metric [n,B\|1] \| owner [B] (-1 empty, -2 fallback) \| rule (scheduler component), la_offset_db [n], invalid)`. `Materializer.allocate_decisions(ctx, decisions, base)` (a `MetricScheduler`) materializes them through the normal pipeline (retx first, eligibility, skip of 0-bit RBs, trimming for metric decisions, `complete`) and merges them row by row into the default scheduler's allocation `base` (`merge_rows`). Extra methods: `neutral()`, `from_allocation(alloc, ctx, view, scheduler)`. `la_offset` adds Δ to `link_adaptation.offset_db` only during `complete` (restored afterwards). |
| `reward` | Keyword `data: StepData(hol_delay_s [U] after the slot, invalid {cell: n})`; `ctx` = context of the decision (state before), `report` = slot report (after). `RewardSet` = weighted sum + vector (`reward_vec`) + CMDP costs (`delay`, `drop`, `gbr`). |
| Scheduler `onnx` | `vektorran.rl.onnx_scheduler.OnnxScheduler` (`requires_extra="onnx"`): runs an ONNX actor exported by `vektorran.rl.export.to_onnx` (JSON sidecar `<model>.onnx.json` with observation/action/`u_max`) without torch; proportional fair without a model; `inference_stats()` vs `inference_budget_us` (default 0.2·slot). |
| Contracts | `observation_in_space`, `action_materializes`, `reward_is_finite` (`vektorran.testing.contracts`). |
| Card aliases | `ComponentCard.aliases` (e.g. `scheduler/proportional_fair`: `pf`; `round_robin`: `rr`; `max_ci`: `maxci`, `max_c/i`, `max_rate`; `mlwdf`: `m-lwdf`; `exp_pf`: `exp/pf`), case-insensitive, not inherited by child cards. `registry.get/create` accept them, `registry.canonical_name(kind, name)` and `registry.aliases(kind)` expose them; a config stores the canonical name. |
| Config | `ScenarioConfig.resolved()` (provenance, `--show-config`) reloads with `load_scenario(dict)`: the derived `simulation.slot_duration_s` is accepted (must match the numerology) and the stored `lineage` is kept. `apply_overrides` / `with_overrides` apply shorter paths first and read a string for a component section as `{name: ...}`, so `{"x": "name", "x.params.p": v}` works in any order. `find_scenario`: a bare name is looked up in the declaring file's folder, the search paths, the catalog and only then the CWD (`./name.yaml` or `name.yaml` = explicit path, CWD first); `extends:` never resolves to the declaring file itself. |
| Results | static coordinate `cell_azimuth_deg [cell]` (sector boresight) next to `cell_x_m`, `cell_y_m`. |
| RL tooling | `vektorran.rl.sb3` (`load_model`, `make_model`, `train`), `vektorran.rl.make_vec_env` / `make_env_fns` (parallel training envs), CLI `vektor rl train / evaluate / record-dataset / bench`; catalog scenario `drl_fullbuffer` (DRL benchmark). |

## Changes in v1.4

Uplink (PUSCH), spec [uplink](specs/uplink.md). All additions are optional: a scenario without
`link` / `uplink:` runs the downlink exactly as in v1.3 (bit-exact, `tests/test_uplink.py`).

| Area | Addition |
|---|---|
| Config | `ScenarioConfig.link`: `dl` (default), `ul`, `both`. `ScenarioConfig.uplink` (`UplinkConfig`, filled with defaults when `link` is not `dl`): `duplex`, `power_control`, `bsr`, `csi` (default `ideal` with `delay_slots: 2`), optional `link_adaptation`, `link_abstraction`, `harq`, `scheduler`, `traffic` (`None` = the DL choice: the same instance with `link: ul`, a separate one with `link: both`), `gnb_noise_figure_db` (5), `ue_antenna_gain_db` (0), `bandwidth_mhz` (FDD UL carrier with `link: both`), `phr_aware`, `mcs_backoff`. `resolved()` omits `link`/`uplink` when unused. |
| Kinds | `ul_power_control` (`fractional`), `duplex` (`fdd`, `tdd`), `bsr` (`ideal`, `periodic`); contracts `ul_power_capped_monotone`, `duplex_flags_consistent`, `bsr_known_buffer`. |
| `SlotContext` | `link` (`"dl"`/`"ul"`), `phr_db [U]` (reported 1-PRB power headroom, UL only), `bsr_bits [U]` (last usable BSR, UL only). In a UL context `buffer_bits` is the BSR capped by the power headroom (`uplink.phr_aware`). |
| Engine | `link: ul`: `begin_slot`/`end_slot` work on the UL (`vektorran.uplink.path.UplinkPath`, formerly `vektorran.core.uplink`); `Simulator.scheduler`, `traffic`, `harq`, `la`, `link`, `csi` point to the UL instances. `link: both`: `begin_slot` returns the DL context, `Simulator.ul_ctx` is the UL one; `end_slot(alloc, ul_allocation=None)`, `step(..., ul_allocation=, ul_action=)`; the UL report is `report.extra["ul_report"]`. A `uplink.duplex` TDD pattern blanks the link that does not own a slot (`Simulator.dl_active(slot)`). New RNG streams `ul_traffic`, `ul_csi`, `ul_link`, `ul_scheduler`. SISO path only. |
| UL report | `extra["link"] = "ul"`, `extra["ul_active"]`; `ue`: `tx_power_dbm`, `psd_dbm`, `phr_db` (type-1, virtual without PUSCH), `pathloss_db`, `bsr_bits`; `cell`: `iot_db`. |
| Tables | MCS table 4 = TS 38.214 Table 6.1.4.1-1 (PUSCH with transform precoding, q = 2) in `vektorran.phy.tables`; `link_adaptation/olla` accepts `mcs_table: 4`. |
| Metric / RL | metric `uplink` (UL throughput, spectral efficiency, PUSCH SINR, Tx power and PHR distributions, UL BLER); observation `ul_ue_features` (`ue_features` + `phr` + `bsr`). |
| CSI prediction | kind `csi_predictor` (`update(ue, t_meas, x)`, `predict(ue, t_target)`, `forget(ue)`; `none`, `last_value`, `linear`, `ar`, `wiener`, `kalman`, `nn`; base class `vektorran.phy.prediction.CsiPredictorBase`) and the wrapper `csi/predictive` (base CSI model + predictor; `predictor: none` is bit-exact with the base model). Contracts `csi_predictor_shapes_deterministic`, `csi_predictor_forget_and_scalar_target`, `csi_predictor_constant_and_fresh`; observation `ue_features_csi`; CLI `vektor csi dataset / train / evaluate`; optional extra `ml` (PyTorch/ONNX, training only); catalog scenario `3gpp_uma_mobility_pred`. Spec [csi_prediction](specs/csi_prediction.md). |

## Changes in v1.5

Allocation contract (review findings COR-01, COR-02, COR-06). Every built-in scheduler already
satisfied it: the catalog scenarios run **bit-exact** with v1.4. Only allocations built by hand,
by an RL agent or by an external optimiser can behave differently.

| Area | Change |
|---|---|
| `Allocation.modcod` | Optional as before, but an omitted `modcod` is now `-1` ("unknown") and the engine derives it in `end_slot` as `link_adaptation.modcod(mcs)` for every scheduled UE with `mcs >= 0`. Up to v1.4 it silently became a **copy of `mcs`**, which is the wrong BLER curve for every MCS table (MCS 0 of table 1 is modcod 6; only table 3 starts at 0): in `drl_small`, seed 3, the same PF allocation gave a mean BLER of 0.106 with `modcod` and 0.035 without it. The caller's object is never modified; `report.allocation` is the allocation actually simulated. |
| Checks | `vektorran.core.engine.validate_allocation(alloc, info, serving, la, csi, retx, mode)` runs at the start of `end_slot`. Always: shapes (`rb_owner [C,B]`; `mcs, layers, tbs_bits, is_retx, modcod, harq_proc, tb_id [U]`), index ranges, serving cell, `mcs >= -1`, `tbs_bits >= 0`, and `1 <= layers <= info.max_layers` for scheduled UEs. Unless `off`, for every **new** TB: `mcs` inside the LA's MCS table (`la.modcod(mcs) >= 0`; reserved rows rejected; an LA without a table, such as `shannon`, maps every MCS to itself and is not range-checked), a given `modcod == la.modcod(mcs)`, and, when `mcs >= 0`, `tbs_bits <= la.tbs(mcs, rbs, layers, csi)` (TS 38.214 §5.1.3.2 for `olla`; a **smaller** TBS is allowed, a larger one would let a scheduler claim bits the MCS cannot carry; a TB without an MCS — `mcs = -1`, `shannon` LA — has its TBS as the rate decision itself, which an RL `la_offset` may bias, and the abstraction resolves its modcod from the TBS, so it is not bounded); `tbs_bits == 0` for unscheduled UEs; each retransmission (`is_retx`) matches a pending `ctx.retx` entry (same UE, `tb_id` when given, same `tbs_bits`). |
| Policy | `Simulator.allocation_check`: `"strict"` (default) raises `AllocationError` (a `ValueError`); `"clamp"` lowers an inflated TBS to the reference, replaces a wrong `modcod` and zeroes the TBS of unscheduled UEs, and reports the counts in `report.extra["allocation_fixes"]`; what cannot be fixed without guessing the intent (shapes, layers, MCS outside the table, retransmissions) still raises; `"off"` keeps only the structural checks and the `modcod` derivation (the v1.4 trust, for debugging). A future `simulation.validate_allocations` key is read when present. A rejected allocation leaves the slot open: `end_slot` can be called again with a corrected one. |
| Why raise by default | A silent clamp hides scheduler bugs and biases results; an RL agent that should be forgiven sets `"clamp"` explicitly, and the action layers of `vektorran.rl` build allocations through the LA, so they never trip the checks. |
| `FadingOutput` | Optional `selection_version: int`. The engine's sparse-link cache was keyed on `id(fo.cells)`, which the garbage collector may recycle; it now keys on `selection_version` when given, otherwise on the identity of `fo.cells` with a reference kept (so the id cannot be reused). A fading component that re-selects links **in place** must bump `selection_version`. |
| Scope | Downlink `end_slot`. The uplink path (`vektorran.uplink.path`) has its own checks; it can call `validate_allocation` with the UL components. |

## Changes in v1.6

Layering of the engine (review findings ARQ-01, ARQ-04, ARQ-05, QUA-04, COR-09). No component
interface changes: every catalog scenario runs **bit-exact** with v1.5.

| Area | Change |
|---|---|
| `SlotContext.ul` | New optional `UlInfo(phr_db, bsr_bits)` (`vektorran.core.interfaces.UlInfo`), `None` in a DL context. The flat `phr_db` / `bsr_bits` fields stay as aliases: either form given at construction fills the other. New code should read `ctx.ul`. |
| Module paths | The MIMO path is `vektorran.phy.mimo_path` (`MimoPath`, `SpatialFallback`, `LinkChannels`, `is_mimo`, new `port_layout_for`); the uplink path is `vektorran.uplink.path` (`UplinkPath`, `UlGain`, `quantize_phr`, `PHR_RANGE_DB`). `vektorran.core.mimo` and `vektorran.core.uplink` re-export them and emit a `DeprecationWarning`; they will be removed in a later minor version. The propagation-scenario names are `vektorran.core.scenarios` (re-exported unchanged by `vektorran.channel.scenario`). `is_mimo` lives in `vektorran.core.config`. |
| TB pipeline | `vektorran.core.tb_pipeline.TbPipeline(harq, link, la, traffic, n_re_per_rb).run(slot, alloc, mask, layer_sinr, rng, on_new=, on_effective=)` is steps 8–9 of a slot for one link: new TB ids → `traffic.pull` → `harq.register_tx` → `effective_sinr` → (`on_effective`, UL TPC) → `harq.combine` → `bler` → `decode` → `harq.feedback` → `traffic.delivered/lost/requeue` → `la.update`. The DL (`Simulator._tb`) and the UL (`UplinkPath.tb`) each own one; the paths only supply the per-RB SINR (`layer_sinr(k) -> (sinr [K,B,L], mask [K,B,L])`). Shared helpers: `ewma_throughput`, `qos_group`, `ue_report_fields`, `pending_retx`, `flush_on_handover`. |
| Optional keywords | `vektorran.core.component.accepts(fn, name)` is the single signature check (also importable from `vektorran.core.engine`). |
| Imports | `core/` imports no leaf package at module level; a SISO downlink run never loads the MIMO or uplink physics. |
| LOS under mobility | When a partial (mobility) large-scale refresh re-draws a random LOS state independently (a LOS model without `sample`, or `draw: rng`), the engine warns once (`UserWarning`): no spatial consistency (TR 38.901 §7.6.3.3). The built-in `los/*` models default to `draw: hash`, which is consistent; the default is unchanged. |

## Changes in v1.7

Registry and versioned interfaces (review findings ARQ-02, ARQ-03, ARQ-07, PERF-06). Additive:
components that declare nothing behave exactly as in v1.6, and every catalog scenario runs
**bit-exact**.

| Area | Change |
|---|---|
| `ComponentCard.interface_version` | Optional minimum interface version (`"1.7"`). At registration, another major version raises `InterfaceVersionError`; a newer minor version only warns (the engine ignores the optional features it does not know). Inherited by child cards. |
| `ComponentCard.capabilities` | Optional list of the optional keywords the component takes, as `"method.keyword"` (the table `vektorran.core.component.OPTIONAL_KEYWORDS`: `compute.ue_idx`, `compute.cell_site`, `sample.ue_idx`, `sample.ue_pos_m`, `measure.rng`, `register_tx.modcod`, `delivered.tx_slot`, `start.rng`, `step.rng`, `weights.ues`, `weights.layers`, `allocate.cells`). When declared, `accepts(fn, name)` answers from the list instead of the signature, so a `**kwargs` method no longer receives every keyword. Registration checks each entry: a method that does not take the keyword raises `TypeError` (no silent typo); an unknown entry warns. `None` (default) keeps the signature check. Not inherited. `capabilities_of(cls)` gives the effective set (shown on the catalog pages). |
| Built-in index | The `@register` decorators are the single source of truth. `scripts/gen_cards.py` writes `vektorran/core/_builtin_index.py` (`kind/name → module:Class`, aliases); the built-ins are no longer `vektorran.<kind>` entry points of VektorRAN itself (external packages are unchanged). `BUILTIN_MODULES` is derived from the index. Built-in names and aliases are reserved even before their module is imported. |
| Lazy loading | `get` / `create` / `canonical_name` import only the module of the component asked for; entry points are read from the metadata and imported only for a name that is not built in (the group of that kind first), or by `catalog` / `aliases` / `load_plugins`, which load everything. `import vektorran` no longer imports the engine (PEP 562 `__getattr__`). |
| `Registry` | `vektorran.core.registry.Registry(builtins=, builtin_aliases=, entry_points=)` holds the state; the module functions use the default instance (`default_registry()`). An isolated `Registry()` resolves the built-ins and the entry points without touching the default one. |

## Changes in v1.8

Reconfigurable intelligent surfaces (spec [ris](specs/ris.md)). Additive: a scenario without a `ris:` section runs
exactly as in v1.7 (bit-exact; no module of `vektorran.ris` is imported).

| Area | Addition |
|---|---|
| Config | `ScenarioConfig.ris` (`RisConfig`, default `None`): `panels` (`RisPanelConfig`: `position_m`, `azimuth_deg`, `tilt_deg`, `n_h`, `n_v`, `spacing_h_wl`, `spacing_v_wl`, `cell`), `auto` (`RisAutoPlacement`, one panel per cell), `control` (component of kind `ris_control`, default `aligned`), `reflection_amplitude`, `element_pattern_q`, `element_gain_db`, `phase_bits`, `hop_excess`, `indoor_loss_db`, `small_scale`, `rician_k_db`. `resolved()` omits `ris` when unused. |
| Kind | `ris_control` (`RisControl` Protocol): `configure(slot, view, rng)`; built-ins `random`, `aligned`, `codebook`, `external`; contracts `ris_control_shapes_finite`, `ris_control_deterministic`, `ris_control_idle_when_unchanged`. |
| Engine | `Simulator.ris` (`vektorran.ris.path.RisPath` or `None`). Hooks: the cascaded power is added to `links.coupling_db` / `links.rx_rb_mw` in `update_large_scale`; `ris.begin_slot(slot)` before the handover step (re-configuration, only the changed UE columns, `links.version` bumped); `ris.fading(fo)` on the SISO fading output. New RNG stream `ris`. |
| RL | Action `ris_phase` (`Dict(sched, ris)`), needs `ris.control: external`; catalog scenarios `6g_ris_uma`, `6g_ris_drl`. |

## Changes in v1.9

Carrier aggregation, RAN slicing and FR2 beam management (specs [carrier_aggregation](specs/carrier_aggregation.md),
[slicing](specs/slicing.md), [beam_management](specs/beam_management.md)). Additive: a scenario without `carriers:`,
`slicing:` or `beam_management:` runs exactly as in v1.8 (bit-exact; goldens unchanged). The three sections cannot
be combined with one another yet (rejected at validation).

| Area | Addition |
|---|---|
| Context | `SlotContext.ca` (`CaInfo`, default `None`), exported by `vektorran.core.interfaces`; one context per component carrier. |
| Config | `ScenarioConfig.carriers` (`CarrierAggregationConfig`: secondary CCs, `max_ccs_per_ue`, `capable_fraction`, `policy: independent \| cross_cc_pf`, `power_split: per_cc \| shared`); `vektorran.core.config.tabulated_n_rb`. `ScenarioConfig.slicing` (`SlicingConfig`: `slices` [`SliceConfig`], `allocator`, `period_slots`, `default_slice`). `ScenarioConfig.beam_management` (codebook, UE beams, P1/P2/P3, reports, beam failure, blockage, `scheduler`). `resolved()` and config dumps omit the sections when unused. |
| Kinds | `beam_scheduler` (`BeamScheduler`: `select(slot, view, rng)`; contracts `beam_scheduler_shapes`, `_deterministic`, `_serves_demand`, recommended `_idle_without_demand`, `_no_starvation`). `slice_allocator` (`SliceAllocator`: `budgets(slot, state, rng)`; contracts `slice_budget_valid`, `slice_budget_deterministic`). |
| MAC | `MetricScheduler.rb_allowed` (`[C,B]` bool or `None`) restricts `_assign_new` and the MILP scheduler to a PRB set. New scheduler `sliced` (two-level). |
| Engine | `Simulator.ca` (`CarrierAggregationPath`: `contexts()`, `set_allocation(k, alloc)`, `clear_allocation(k)`, `configured`, `infos()`); `Simulator.bm` (`BeamPath` or `None`); `Simulator.reset` wraps `mac.scheduler` into `scheduler/sliced` when `slicing:` is set. New RNG streams `slicing` and `beam`. |
| Report | With CA: per-CC keys `ue.cc_served_bits`, `ue.cc_n_rb`, `ue.cc_tbs_bits`, `ue.cc_sinr_eff_db`, `cell.cc_rb_used`, `cell.cc_served_bits`, `extra["cc_reports"]`; the additive fields are aggregated over the CCs; the results dataset can have a `cc` dimension. With slicing: `extra["slicing"]` (`SliceSlotStats`). With beam management: `ue.serving_beam`, `ue.beam_misalignment_db`, `ue.beam_recovery`, `extra["beam"]` and beam KPIs in `Simulator.summary()`. |
| RL | Actions `slice_shares` and `beam_select`, observations `slice_features` and `beam_features`, reward `slice_sla`; the RL core rejects a scheduling action without `slice_aware = True` on a slicing scenario. |

## Changes in v1.10

O-RAN-style near-RT RIC (spec [oran](specs/oran.md), tutorial
[17](tutorials/17-oran-xapp.md)). Additive: a scenario without `oran:` runs exactly as in v1.9 (bit-exact;
`vektorran.oran` is not imported), and so does a run whose xApps send no controls.

| Area | Addition |
|---|---|
| Kinds | `xapp` (`XAppProtocol`: `start(node) -> [KpmSubscription]`, `on_indication(report)`, `control() -> [RcControl]`; base class `vektorran.oran.XApp`; contracts `xapp_controls_valid`, `xapp_deterministic`, recommended `xapp_period_near_rt`). Built-ins `slice_delay_balancer`, `pf_fairness_tuner`. |
| Config | `ScenarioConfig.oran` (`OranConfig`: `enabled`, `xapps` [component specs of kind `xapp`], `control_delay_slots`, `near_rt_bounds`, `on_invalid: raise \| drop`); omitted from dumps when unused. Catalog scenario `oran_slicing`. |
| Engine | `Simulator.ric` (`NearRtRic` or `None`): created at `reset` from the `oran:` section, or attached with `NearRtRic.attach(sim, xapps)`; called at the end of every slot after the observers; controls are applied through `Simulator.events`. New RNG stream `oran` (one per xApp). |
| MAC | Class attributes `MetricScheduler.supports_ue_weight` (default `False`) and `MetricScheduler.runtime_params` (default empty), set on the built-in schedulers that honour per-UE weights and runtime parameter changes; constant `vektorran.mac.base.RUNTIME_BASE`. They change no scheduling decision. |
| RL | `vektorran.oran.env.XAppEnv` (Gymnasium; one step = one control period; extra `[rl]`). |

## Changes in v1.11

O-RAN node scope and conflict policy (spec [oran](specs/oran.md) §2.1, §5.1, §5.2, §12). Additive: with the
defaults `node_scope: ran` and `conflict: last_wins` every run is bit-exact with v1.10.

| Area | Addition |
|---|---|
| Config | `OranConfig.node_scope: ran \| per_gnb`, `OranConfig.conflict: last_wins \| reject \| priority`, `OranConfig.claim_ttl_slots` (claim lifetime, default the xApp's report period), `OranConfig.max_log` (conflict and release records kept, default 10 000). |
| xApps | Parameters `nodes` (`None`, an id or a list of ids) and `priority` (int, default 0) in `XApp.Params`; `XApp.start` stores the scoped view in `self.node`. `nodes` is strict (`True`, `1.0` and `"1"` are rejected). The built-in `pf_fairness_tuner` refuses a partial scope (it changes a RAN-wide parameter). |
| Data model | `KpmSubscription.node`; `E2NodeInfo.node_scope`, `node`, `cells`, `node_ids`, `node_cells()`, `select()`, `scope_cells`, `full_scope`, `in_scope()`; `KpmReport.node`, `cells`, `ue_mask`; `RcControl.claims()`; constants `NODE_SCOPES`, `RAN_WIDE_CONTROLS`. |
| RIC | `NearRtRic(node_scope=, conflict=, claim_ttl_slots=, max_log=)`, `NearRtRic.conflicts` (`ConflictRecord`, with `n_targets`), `released`, `n_conflicts`, `n_released`, `scopes`, `priorities`, `view()`, `log(max_rows, tail=)`, `nodes()`; `ControlRecord.to_dict()`, `ConflictRecord.to_dict()`; `CONFLICT_POLICIES`, `MAX_TARGET_LABELS`, `DEFAULT_MAX_LOG`; `vektorran.oran.e2node.node_table()`; `vektorran.oran.service` (incl. `run_oran_job`). |
| MCP / GUI | Tools `list_xapps`, `describe_e2_nodes`, `run_oran`; O-RAN card and RIC log in the Run tab. |
