# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[PEP 440](https://peps.python.org/pep-0440/) / semantic versioning once 1.0 is reached.

[Português (pt-BR)](https://gtvkun.github.io/vektorran-open/pt/release-notes/): a summary of each
release is in the release notes page of the documentation.

## [Unreleased]

### Added
- Cross-simulator comparison with Simu5G 1.9.0 (OMNeT++ 6.5.0 / INET 4.7.0) on a 21-cell TR 38.901 UMa scenario
  at 2 GHz with the UEs at the same positions in both simulators (docs/cross_sim_simu5g.md):
  `scripts/cross_sim_simu5g.py` (`gen` writes the Simu5G case from `validation/reference/simu5g/`, `run` the
  VektorRAN side, `parse` the exported Simu5G scalars, `compare` percentiles / KS / paired differences), per-UE data
  in `validation/results/cross_sim_simu5g/`. With a deterministic channel the per-UE SINR agrees to 0.0004 dB for
  all 630 UEs; with random LOS / shadowing the SINR CDFs agree within 0.1–1.1 dB (KS D = 0.079, p = 0.036), with
  per-RB Jakes fading within 0.3–0.7 dB. Throughput differs by the link abstraction: +18–20 % VektorRAN with
  proportional fair without fading, +4 % with max-C/I (16 HARQ processes on both sides). Simu5G's full-band
  allocation on a static faded channel and its deficit round robin are documented as not comparable. No engine
  change: the serving-link fading of the comparison is registered by the script.
- Brazilian Portuguese texts for the catalog: component cards take `summary_pt` and parameters
  `json_schema_extra={"description_pt": ...}`; scenario files take `description_pt`. The GUI catalog and scenario
  list, the editor's parameter tooltips (in PT-BR) and the generated `docs/catalog/*.pt.md` pages show them, falling
  back to English when absent; the GUI catalog search also matches them. Every built-in card, parameter and catalog
  scenario has its PT-BR text (checked by `tests/test_pt_descriptions.py`). A card whose `summary` overrides its
  parent's does not inherit the parent's `summary_pt`, and a scenario layer (`extends`, override or GUI child) that
  sets `description` without `description_pt` drops the inherited `description_pt`. The `params_schema` of
  `vektor show --json` and MCP `show_component` omits `description_pt` (it is in the `params` table).

### Changed
- GUI: new light theme (no dark theme). Design tokens as CSS variables and per-widget stylesheets
  (`vektorran.gui.app.theme.VektorDesign`), both scoped to the app root: `pn.config.design` is not changed, so other
  Panel objects of the process (notebooks, tests) keep their look, and the page background CSS is set only under a
  server session. A 56 px header with the workspace chip (folder name, full path
  as tooltip) and a segmented `EN | PT-BR` pill (still `?lang=` links), content centred up to 1440 px, tabs with an
  underline, buttons at their natural size (one primary action per tab, the others outlined; Cancel neutral while
  disabled), coloured status chips in the catalog filter, softer status badges and cards (class path labelled),
  cleaner tables (zebra rows, no vertical borders), a compact accordion in the scenario editor, a monospaced RIC
  log with a coloured stripe per event and at most 240 px tall, and empty states in Run, Compare and Results (new
  i18n keys in EN and PT-BR).
- GUI plots: `vektorran.gui.plotstyle.style_figure` (UI font, light grid, no outline, transparent legend that hides
  a series on click, toolbar on hover) and an Okabe-Ito based categorical `PALETTE` in a fixed order;
  `series_style(i)` changes the line dash instead of silently repeating a colour, and `stable_styles` colours a
  series by entity (e.g. its position among all registered schedulers), so removing or failing a series does not
  repaint the others. Plots sit in bordered cards. The layout plot draws cells in dark grey, boresights in vermillion
  and UEs in blue. No change to the simulation results.
- The `gui` extra now requires `panel>=1.11,<2` (was `panel>=1.3`): the stylesheets target Panel / Bokeh internal
  classes validated on Panel 1.11.

## [0.2.0] — 2026-12-27

### Added
- Deployment option `channel_site: site | sector` of the `tr38901` hexagonal deployment (default `site`, unchanged,
  bit-exact) and the optional `Layout.cell_channel_site` / `Layout.channel_site()` (key of the channel draws):
  with `sector` (deviates from TR 38.901, for cross-simulator comparisons), the LOS state, shadowing / large-scale
  parameters, the pathloss h_E draw, the fading clusters and the TDL delay spread are drawn independently for
  co-sited sectors, as ns-3 / 5G-LENA do; the O2I depth d2D-in and σ_P stay per UE. `Layout.cell_site`,
  `SystemInfo.n_sites` and the O-RAN per-gNB nodes stay physical.
- `scripts/cross_sim_5glena.py`: options `--o2i-loss {tr36873,38901}`, `--channel-site {sector,site}` and
  `--sf-sigma {ns3,38901}` that reproduce the large-scale choices of the ns-3 propagation models (TR 38.901
  Tab. 7.4.3-3 O2I loss, channel state per sector, σ_SF = 7 dB on every UMa link below 6 GHz).
- Deployment option `o2i_draw: ue | link` of the `tr38901` hexagonal deployment (default `ue`, unchanged, bit-exact)
  and the optional `Layout.link_d2d_in_m` [C,U] / `Layout.d2d_in_m(cols)`: with `link` (deviates from TR 38.901
  §7.4.3, for cross-simulator comparisons) the O2I depth d2D-in is drawn per key of `Layout.channel_site()` and UE
  (per sector with `channel_site: sector`), as ns-3 / 5G-LENA draw it per gNB-UE link; the extra numbers are drawn
  after every other draw of the drop, and the engine, the CA path and `o2i_loss_db` accept the [C,U] depth.
- LOS parameter `indoor_plos_distance: d2d_out | d2d` of every TR 38.901 LOS component (default `d2d_out`, unchanged,
  bit-exact): with `d2d` the engine evaluates the LOS probability of indoor UEs with the full 2D distance, as ns-3
  `ThreeGppUmaChannelConditionModel::ComputePlos` does. Note: resolved scenario dumps now include the parameters
  `indoor_plos_distance` (LOS) and `o2i_draw` (hexagonal deployments).
- `scripts/cross_sim_5glena.py`: options `--plos-distance {d2d,d2d_out}`, `--o2i-draw {link,ue}` and
  `--cqi0 {lowest_mcs,ineligible}` (defaults follow ns-3 / 5G-LENA: full-d2D LOS probability, d2D-in per link,
  CQI-0 UEs scheduled at MCS 0 through the OLLA `cqi0_policy`); `compare` reports the rows without a value
  (never-scheduled UEs). DenseA `cellscan` / `mimo_dft` campaigns re-run (8 drops, same seeds), with a step-by-step
  breakdown; the previous files are kept as `*_sfns3.csv`. The two ns-3 choices do not close the upper-tail gap
  (p95 3.6 / 4.7 dB below 5G-LENA); with the CQI-0 UEs in the sample the medians agree within 0.3–0.4 dB and the
  lower tail falls to about the level of the saturated-traffic 5G-LENA runs on the (a)–(c) tree; the traffic
  explanation of the remaining lower-tail difference is untested (docs/cross_sim_5glena.md §5.2, §5.4, §6).
- O-RAN-style RIC: opt-in E2 node per gNB and a conflict policy for xApps (docs/specs/oran.md §2.1, §5.1, §5.2).
  `oran.node_scope: per_gnb` makes every gNB (site) an E2 node: the xApp parameter `nodes` (or
  `KpmSubscription.node`) picks one node or several, reports are masked to the cells in scope and to the UEs served
  there (UEs move with handover, `KpmReport.ue_mask`), and controls aimed at another node's cells or UEs, or
  RAN-wide controls from a partial scope, are rejected. `oran.conflict: last_wins | reject | priority` (with the
  xApp parameter `priority`) resolves controls of different xApps on the same target; every conflict is logged in
  `NearRtRic.conflicts`. A claim lapses after `oran.claim_ttl_slots` (default: the holder's report period); per-UE
  controls are re-checked when applied, and a UE that leaves an xApp's scope is released (weight back to 1,
  `NearRtRic.released`). The conflict log is bounded (`oran.max_log`, 16 target labels per record, long vectors
  summarized). `NearRtRic.log()` / `nodes()` give the RIC log as plain data. The defaults (`ran`, `last_wins`) are
  bit-exact with the previous behaviour. Interfaces v1.11 (additive). Note: every xApp's resolved parameters now
  include `nodes: null` and `priority: 0`, so dumps of resolved scenarios change.
- MCP tools `list_xapps`, `describe_e2_nodes` and `run_oran` (one seed with the RIC, returns the summary and the RIC
  log; built-in components run as a job of the pool with provenance, workspace plugins only in the sandbox, with the
  time measured by the server and the output re-checked and marked `untrusted`) (docs/mcp.md).
- GUI: an O-RAN card in the Run tab (xApps with their parameters, node scope, conflict policy, control delay) and
  the RIC log after a run (counts and a table of applied, rejected and conflicting controls), in English and
  Brazilian Portuguese.

- O-RAN-style (E2-inspired) interface, package `vektorran.oran` (docs/specs/oran.md, tutorial 17): an
  `E2Node` view of the simulated cells and gNBs; KPM-style subscriptions and reports per cell, slice and UE (PRB
  usage, throughput, buffer, HOL delay, CQI, SINR, BLER, active UEs) with report and granularity periods in slots;
  RC-style controls validated against the configuration (slice PRB quotas and weights, scheduler parameters, per-UE
  weights, A3 handover offsets); an `XApp` base class and the new component kind `xapp` with contracts; an
  in-process `NearRtRic` that applies controls after `control_delay_slots` through the engine event queue and checks
  the near-RT range (10 ms to 1 s); built-in xApps `slice_delay_balancer` and `pf_fairness_tuner`; the Gymnasium
  wrapper `vektorran.oran.env.XAppEnv` (the DRL agent is the xApp); the optional scenario section `oran:` and the
  catalog scenario `oran_slicing`; examples `examples/17_oran/`. Without an `oran:` section nothing changes
  (`Simulator.ric` is `None`, goldens unchanged). No conformance with the O-RAN specifications is claimed.
  Interfaces v1.10 (additive): kind `xapp`, `Simulator.ric`, section `oran:`, and the opt-in scheduler flags
  `MetricScheduler.supports_ue_weight` / `runtime_params`, which decide which schedulers accept the `ue_weight` and
  `scheduler_params` controls.
- Bilingual GUI (English by default, Brazilian Portuguese): `vektor gui --lang en|pt`, the `VEKTOR_LANG`
  environment variable, the URL query `?lang=` and an `EN | PT-BR` selector in the header. Translations live in
  `vektorran.gui.i18n` (plain Python dictionaries, missing Portuguese keys fall back to English); `build_app` /
  `serve` take `lang=`, and the user-facing backend messages accept `lang=`. Config keys, component names and saved
  files are unchanged.
- Cross-simulator comparison with 5G-LENA (ns-3 `nr` v5.4) on its DenseA calibration scenario
  (docs/cross_sim_5glena.md): `scripts/cross_sim_5glena.py` (VektorRAN runs with the `cellscan`, `mimo_dft` and
  `analog_grid` beam models, per-UE CSV, `compare` with percentiles, KS statistic and CDF plot),
  `scripts/5glena/` (runner of the 5G-LENA example and SQLite-to-CSV exporter) and the per-UE data of both
  simulators in `validation/results/cross_sim_5glena/`. Like-for-like median per-UE DL SINR: 5G-LENA 19.3 dB,
  VektorRAN 21.2 dB (`cellscan`).
- Options used by that comparison (all opt-in, defaults unchanged): deployment `ue_drop: sector_hexagon`,
  `site_rotation_deg` (rotated "cloverleaf" site lattice on which the sector hexagons tile) and
  `ground_floor_outdoor`; association `dropped_cell`; `phy.mimo.n_pol: 1` (single-polarized port layouts);
  precoders `dft_grid` (best oversampled DFT beam on the actual channel) and `cellscan_grid` (32-beam cell scan,
  held per period); CSI `beam_cqi` (CQI on the best-beam SINR); `beam_management.enforce_ssb_l_max`. `dft_grid`,
  `cellscan_grid` and `beam_cqi` also accept dual-polarized port layouts (each beam co-phased on both
  polarizations, `antenna.codebook.copol_grid`).
- IMT-2020 downlink spectral-efficiency evaluation (docs/imt2020.md): `scripts/imt2020_eval.py` runs full-buffer
  drops of the ITU-R M.2412-0 Table 5 configuration-A eMBB environments (Dense Urban 4 GHz / ISD 200 m, Indoor
  Hotspot 4 GHz, Rural 700 MHz / ISD 1732 m; FDD 10 MHz). It reports the average and 5th-percentile user spectral
  efficiency of M.2412-0 §7.1.1-7.1.2, applies the TR 37.910 Table B.3.1.1-2 (OH1) overhead, and compares with the
  M.2410-0 requirements and the TR 37.910 NR FDD results. Smoke test `tests/test_imt2020_eval.py`.
- Interfaces v1.9 (additive): `SlotContext.ca` (`CaInfo`), new kinds `beam_scheduler` and `slice_allocator`,
  `MetricScheduler.rb_allowed`, new optional scenario sections `carriers:`, `slicing:` and `beam_management:` and
  their report keys. Scenarios without these sections are bit-exact (goldens unchanged).
- Carrier aggregation, downlink (docs/specs/carrier_aggregation.md): optional section `carriers:` with up to 15
  secondary component carriers (frequency, bandwidth / `n_rb`, BS power, UE noise figure, per-CC fading, CSI, link
  adaptation, link abstraction, HARQ and scheduler), UE capability (`max_ccs_per_ue`, `capable_fraction`), static
  SCell activation and `carriers.power_split: per_cc | shared`. Each SCell has its own pathloss at the CC
  frequency, fading, CSI, OLLA, HARQ entity, scheduler and TB pipeline; all CCs share one traffic buffer per UE.
  Validation rejects overlapping channels, duplicate CC names, `n_rb` above TS 38.101-1/-2 Table 5.3.2-1 and
  out-of-range powers. Cross-CC policies `carriers.policy: independent | cross_cc_pf` (PF on the aggregated
  throughput, Wang et al., IEEE TWC 2010) and `SlotContext.ca`; `Simulator.ca` (`CarrierAggregationPath`).
  Per-CC report fields (`ue.cc_*`, `cell.cc_*`, `extra["cc_reports"]`), a `cc` dimension in the results dataset,
  Parquet export (`ue_cc.parquet`, `cell_cc.parquet`), metric `carrier_aggregation` (alias `ca`) and catalog
  scenario `3gpp_uma_ca` (UMa, n78 3.5 GHz + n41 2.6 GHz, 20 MHz each). Dual connectivity: design only (spec §9).
- RAN slicing, downlink (docs/specs/slicing.md, tutorial 16): optional section `slicing:` (S-NSSAI-like identity
  with TS 23.501 SST values, UE mapping by UE index / traffic group / 5QI, per-slice scheduler, TS 28.541 RRM
  policy ratios, SLA targets). New kind `slice_allocator` (`static`, `rrm_policy`, `sla_dynamic`, `external`) with
  contracts `slice_budget_valid` and `slice_budget_deterministic`; two-level scheduler `scheduler/sliced`
  (contiguous PRB regions, one intra-slice metric scheduler per slice, retransmissions inside the slice budget,
  sharing of unused PRBs by priority and weight; one slice with every PRB is bit-exact with the plain scheduler).
  Per-slice KPIs (`report.extra["slicing"]`, metric `slicing`); RL action `slice_shares`, observation
  `slice_features`, reward `slice_sla`; catalog scenarios `slicing_embb_urllc` and `drl_slicing`.
- Beam management for FR2 analog beamforming (docs/specs/beam_management.md, package `vektorran.beam`): optional
  section `beam_management:` with a grid of analog beams on the `tr38901_panel` antenna (≤ 64 SSB beams, `L_max`
  by carrier frequency, TS 38.213 §4.1), optional UE beams, SSB P1 sweeping, optional CSI-RS P2/P3 refinement,
  quantized and delayed L1-RSRP reports (TS 38.214 §5.2.1.4), the analog constraint (one beam per RF chain and
  slot), beam-aware per-RB SINR and CSI, beam failure detection and recovery (TS 38.213 §6, TS 38.321 §5.17) with
  radio link failure and re-establishment, and a two-state Markov blockage. New kind `beam_scheduler`
  (`round_robin`, `max_weight`, `external`) with contract tests; RL action `beam_select` (also a continuous
  `beam_space: box`) and observation `beam_features`; beam KPIs in `Simulator.summary()` (`beam_switch_rate_hz`,
  `beam_failure_rate_hz`, `beam_outage_frac`, `beam_misalignment_db`, ...) and per-UE report fields
  (`serving_beam`, `beam_misalignment_db`, `beam_recovery`); catalog scenario `3gpp_umi_fr2` (UMi, 28 GHz,
  100 MHz, μ = 3).
- `MetricScheduler.rb_allowed`: optional `[C,B]` mask of the PRBs that `_assign_new` and the MILP scheduler may
  give (default `None`: unchanged).
- Link abstraction: the analytic implementation gap Δ = 1 dB is validated against NR LDPC reference points
  simulated with Sionna 2.2.1 (28 cases, 12 modcods of MCS tables 1–3, 1/4/16 PRB): fitted Δ 0.72–1.22 dB (mean
  0.96), SNR error at BLER 10 % within ±0.28 dB (spec §6.5). New `scripts/gen_reference_bler_sionna.py`,
  `validation/link_abstraction_check.py`, reference data in `validation/results/link_abstraction_sionna/` and
  helper `vektorran.phy.abstraction.analytic.snr_at_bler`. No default change.
- Sensitivity studies for the MU-MIMO SUS ε (`validation/sus_epsilon_study.py`) and the NOMA FTPA α_F
  (`validation/noma_ftpa_study.py`); the defaults 0.4 / 0.4 are kept and documented as tunable.
- TR 38.901 §7.8.2 full calibration: all 24 campaigns of 3GPP R1-165975 (UMa, UMi, InH × 6/30/60/70 GHz × BS
  configs 1 and 2); results in docs/validation.md §2. `validation/calibrate_full.py`: InH and 60/70 GHz in the
  default campaign list, `--report VARIANT` (pass/fail matrix), about 2× faster drops, new drop cache layout
  (older caches are ignored); fast tests and slow regression tests for 60/70 GHz and InH.
- `table_version: "2016"` of `shadowing/lsp_coupled` and `fading/stochastic_38901` now also carries the
  InH-Office column of 3GPP TR 38.900 V14.0.0 (2016-06): LSP statistics, frequency-dependent K-factor, ZSD,
  cross-correlations, cluster count / r_τ / XPR / cluster ASD/ASA/ZSA, ZSA/ZSD correlation distance 3 m. The
  default `"v17"` is unchanged. `lognormal_params` and `zsd_params` take an optional `version`; new
  `k_factor_db(scenario, fc_ghz, version)`; `lsp_dcor_m` takes an optional `version`.
- InH calibration: with `--variant 2016_sf_indep` InH coupling gain, SIR, DS, ASD and ASA pass C-3 at
  6/30/70 GHz and ZSD at 6/30 GHz; ZSA stays 0.04–0.07 dex low (open). docs/validation.md §2.1 item 7.
- §7.8.2 follow-up (docs/validation.md §2.1 item 11): `validation/calibrate_full.py --sigma-report VARIANT`
  and `ks_one_sigma` express a KS miss in across-company standard deviations of R1-165975. With
  `2016_sf_indep`, the UMi ZSA misses are 0.91–1.15 standard deviations and the InH DS 60 GHz, ZSD 60/70 GHz
  and config-2 σ2 and σ1/σ2 misses 1.05–1.84 (marginal: consistent with the spread of the reference companies,
  not proven; σ2 also depends on the reading of Ω_UT,β). UMa/UMi config 2 was run with `2016_sf_indep` (all pass except UMa 6 GHz σ2, KS 0.056).
- Calibration probe `los_zenith_scaling` of `fading/stochastic_38901` (default `true` = standard; `false` uses
  C_θ^NLOS for LOS links) and variant `2016_sf_indep_cnlos`. Tested for the InH ZSA offset and rejected (it
  breaks ZSD). Simulations are unchanged.
- Parallel DRL training environments: `vektorran.rl.make_vec_env` / `make_env_fns` (`vektorran/rl/vec.py`)
  build N scheduling environments as gymnasium `AsyncVectorEnv`/`SyncVectorEnv` or SB3
  `SubprocVecEnv`/`DummyVecEnv`: picklable factories (Windows `spawn`), disjoint per-environment training-seed
  shards from `SeedSequence(seed)` (repeated seeds rejected, evaluation-range seeds warn), optional `seed_pool`
  with per-environment post-warm-up snapshots, BLAS threads capped to 1 per worker, worker exceptions re-raised
  as `VecEnvWorkerError` / `VecEnvAttributeError` with environment index, scenario, episode seed and traceback
  (pipes stay in sync after an error), clean `close()`; the SB3 backend's workers do not import PyTorch.
- `vektor rl bench --n-envs 1,2,4,8` (environment steps/s scaling table), `vektor rl train --n-envs N` and
  `vektorran.rl.sb3.train(..., n_envs=N)` (off-policy algorithms default to `gradient_steps=-1`; episodes in
  `monitor.csv` via `VecMonitor`). The `vektor new drl-scheduler` template takes `train.py --n-envs N`;
  `ckpt.json` stores per-environment episode counters and `n_envs`, and a resume with another `--n-envs` is
  refused. The `[rl]` extra adds `threadpoolctl>=3.1`. Tutorial 10: "Train with N parallel environments".
- `channel.fading.params.update_period_slots` (TDL, CDL, `stochastic_38901`): opt-in block fading. The
  small-scale channel is re-evaluated every N slots and held in between; the hold ends at once on a
  large-scale or serving-cell change (handover). Off by default (1 = exact). On `3gpp_uma`, N = 4 gives 1.36×
  (paired runs; about 1.7× for a lone simulator) and 1.61× together with `top_k_cells: 4`, with KPI changes
  well inside the fading-realization noise (docs/performance.md).
- `benchmarks/perf/`: throughput benchmark (`bench.py`), paired A/B comparison (`ab_compare.py`),
  bit-exactness check of the default path (`check_bitexact.py` and reference digests: 9 scenarios including
  `3gpp_uma_mobility`, RL step of `drl_small` / `drl_slicing`), speed/KPI-error table of the speed options
  (`approx_error.py`), parallel-environment throughput (`parallel_envs.py`).
- docs/performance.md (EN + pt-BR): speed options for DRL training and their measured error.
### Changed
- Cross-simulator comparison with 5G-LENA (docs/cross_sim_5glena.md): the 5G-LENA example computes the pathloss at
  0.5 GHz (default `Frequency` of the propagation-loss model, never set by the example; 18 dB too little loss on
  every link). The reference 5G-LENA campaign is re-run with the frequency set (new local change (d), file
  `lena_densea_like4like_plfreq.csv`), and the VektorRAN side now defaults to the ns-3 large-scale choices (new
  `vektorran_densea_cellscan.csv` / `vektorran_densea_mimo_dft.csv`; the previous files are kept as `*_38901.csv`).
  The upper-tail gap at the p95 falls from 7.5 dB to 3.1 dB (`cellscan`); the breakdown is in §5.4. The median gap
  is 1.9 / 1.3 dB (`cellscan` / `mimo_dft`), KS D 0.076 / 0.069.
- Faster default path (1.00–1.09× depending on the scenario) with bit-identical results (golden tests and the
  SHA-256 of every slot report unchanged): sparse `RxPower` builds `delta` in one buffer, converts the fading
  gains to float64 lazily, reuses `delta` while the read-only fading output is unchanged and skips the `[K,B]`
  gather when every cell transmits on every RB; MI/BLER-curve lookups use `fmax`/`fmin` instead of
  `nan_to_num` + `clip` (`vektorran.phy._fastnp.uclip`). `RxPower.gk` is now a lazy property (it raises
  `AttributeError` outside the sparse form) and the sparse `RxPower.delta` is read-only; writable
  `FadingOutput.gain` buffers may still be updated in place.
- macOS is no longer a supported platform and is no longer tested in CI (Linux and Windows only).
- The `bler` metric, the `bler` reward and the RL episode statistics count the transport blocks of every
  component carrier; single-carrier results are unchanged.
- `pathloss` (TR 38.901 kinds): `o2i_sigma_from_lsp` now defaults to `true`, so `sigma_sf_db` reports the
  Tab. 7.5-6 O2I σ_SF (7 dB UMa/UMi, 8 dB RMa; InH excluded); the `tr36873` branch applies to UMa/UMi only. The
  engine does not call this helper: simulation results are unchanged.
- Standards check: 83 items, 58 confirmed, 23 corrected, 2 open (O-RAN loop timing documents).

### Fixed
- GUI: component and scenario cards rendered without their border and badges, because the page-level `<style>`
  did not reach Panel's shadow DOM; the HTML panes now carry the stylesheet.
- `examples/17_oran/drl_xapp.py`: a docstring line over the line-length limit (ruff E501).
- The engine passes a copy of the traffic buffer in `SlotContext.buffer_bits` and in the slot report (`ue["buffer_bits"]`), and the beam and uplink paths copy it too. Traffic models may return their live
  buffer, so a component or observer holding it saw values change during the slot. Results are unchanged.
- `validation/calibrate_full.py` applies the Tab. 7.8-2 UE array orientation Ω_UT,β = 90° (it used 0°;
  `--ue-beta` restores the old value). This changes the config-2 singular values (InH σ2 median −25.3 → −21.6 dB,
  reference −19.0 dB). Calibration script only.
- The schedulers spec gives the SUS ε as 0.4, like the code (it said 0.3).
- Calibration spec (docs/specs/calibration.md §4.2): (C-4) is now the TR 25.996 Annex A angle spread that
  Tab. 7.8-2 asks for; the eq. A-1 form is (C-4b), diagnostic only.

### Known issues
- Carrier aggregation: downlink and SISO only, one numerology for all CCs, static SCell activation, co-located
  CCs, independent fading per CC, no PDCCH capacity model or cross-carrier scheduling; the RL agent acts on the
  PCell only (docs/specs/carrier_aggregation.md §10).
- Slicing: downlink only; contiguous PRB regions in configuration order; intra-slice schedulers must be metric
  schedulers (`mu_sus`, `onnx` rejected); SLA checks use EWMA throughput and HOL delay (docs/specs/slicing.md).
- Beam management: geometric (LOS) beam directions without angular spread; SISO and downlink only; the
  handover-failure check assumes best-beam interferers; RRC re-establishment delay not modelled
  (docs/specs/beam_management.md §11).
- Carrier aggregation, slicing and beam management cannot be combined with one another yet, and carrier
  aggregation and beam management also reject `ris:` (all rejected at validation).
- TR 38.901 §7.8.2: with the default V17 tables the InH angle spreads do not pass; the TR 38.900 V14.0.0 InH
  set (`2016_sf_indep`) explains DS/ASD/ASA/ZSD, but InH ZSA stays 0.04–0.07 dex low (1.32–2.20
  across-company standard deviations; cause not identified) and InH 6 GHz config-2 σ1 misses KS (2.13). The
  InH DS 60 GHz, ZSD 60/70 GHz and config-2 σ2, σ1/σ2 KS misses are marginal (1.05–1.84). Most campaigns use
  10 drops (KS values near 0.05 are within sampling noise).
- Link-abstraction validation does not cover code rates below 1/5 (the Sionna 2.2.1 LDPC encoder rejects them)
  nor sizes of 32 PRB or more.

## [0.1.0] — 2026-12-23

First public release, **pre-alpha / work in progress**. The APIs, defaults and results can still
change between minor versions until 1.0, and several models are still being validated (see the
*Known issues* below, `docs/faq.md` and `docs/validation.md`).

### Highlights
- **Channel:** TR 38.901 deployments (UMa / UMi / RMa / InH, M.2412 presets), LOS, pathloss,
  O2I, spatially correlated shadowing and coupled LSPs, TDL / CDL-A..E and the full §7.5
  stochastic cluster channel.
- **PHY:** TS 38.214 CQI / MCS / TBS tables, MIESM / EESM link abstraction with BLER curves
  generated by our own scripts, delayed CSI, OLLA, NR HARQ (Chase / IR).
- **MAC schedulers:** 15 schedulers (RR, PF, GPF, α-fair, Max C/I, BET, M-LWDF, EXP/PF, EXP
  rule, LOG rule, FLS, MU-MIMO SUS, per-slot MILP, and the DRL-facing `score` / `weighted`).
- **MIMO:** SU-MIMO with the Type I single-panel codebook (RI / PMI / CQI), MU-MIMO,
  MMSE / ZF / MRC receivers, type1 / SVD / ZF / RZF precoders.
- **Uplink (PUSCH) and TDD:** UL power control, per-PRB UL SINR, SRS CSI, BSR / SR, UL HARQ,
  FDD and TDD slot patterns (interfaces v1.4).
- **CSI prediction:** kind `csi_predictor` and the `csi/predictive` wrapper against CSI aging.
- **DRL toolkit:** Gymnasium / PettingZoo environments, composable observations / actions /
  rewards, `vektor new drl-scheduler`, `vektor rl train | evaluate`, benchmark v2 protocol with
  baselines and paired CIs, ONNX export.
- **MCP server** for LLM clients and a **graphical interface** (Panel).
- **Calibration and validation:** TR 38.901 §7.8.1 large-scale calibration (9 of 9 campaigns
  pass) and the §7.8.2 full calibration against 3GPP R1-165975 (documented, with the remaining
  gaps explained).

The detailed list follows, grouped by development phase.

### Added
- LLM-assisted design loops (`vektorran.llm`, CLI `vektor llm`, docs/specs/llm_design.md, tutorial 15):
  `evolve-scheduler` evolves a scheduling metric `metric(v)` in the spirit of FunSearch (Romera-Paredes et al.,
  Nature 2024) — top-k "best-shot" prompts, mutation/crossover, static check + contract tests + paired short runs
  vs PF in the subprocess sandbox, SQLite program database with lineage and resume, export of the best program
  as a `vektor new`-style component (`--export`, `vektor llm export`); `design-reward` designs `CellRewardTerm`
  rewards in the spirit of Eureka (Ma et al., ICLR 2024) — short sandboxed trainings with the scaffold's
  TorchDDPG or SB3, fitness on human-chosen KPIs vs PF, text reward reflection fed back to the LLM. Providers:
  `LLMClient` protocol with `anthropic` (new extra `[llm]`, default `claude-opus-5-6`), OpenAI-compatible
  (OpenAI, Ollama, vLLM via `--base-url`) and a deterministic offline `mock`; budgets (`--max-calls`,
  `--max-tokens`, `--max-wall-s`); keys from environment variables only. Generated code runs only through
  `mcp/sandbox.py` (new sandbox operation `llm_reward`; `vektorran.llm.*` except `vektorran.llm.program` is denied
  to generated code).
- Reconfigurable intelligent surfaces (interfaces v1.8, docs/specs/ris.md): optional scenario section `ris:`
  (explicit or per-cell panels), new kind `ris_control` (`random`, `aligned`, `codebook`, `external`), far-field
  cascaded BS→RIS→UE path (Tang et al. 2021) added in power to the TR 38.901 link plus Rician small-scale mixing;
  scenarios without `ris:` are bit-exact. RL action `ris_phase` (scheduling action + RIS phases/beam), catalog
  scenarios `6g_ris_uma` and `6g_ris_drl`, tutorial 13.
- Non-terrestrial networks (`vektorran.ntn`, docs/specs/ntn.md): beam-grid deployment (`ntn_beams`), Bessel
  satellite antenna (`ntn_satellite`), TR 38.811 LOS/pathloss/shadowing (`ntn_38811`), NTN-TDL fading
  (`ntn_tdl`), Earth-moving beams (`ntn_earth_moving`), K_offset HARQ with feedback disabling (`harq/nr_ntn`),
  K_offset-delayed CSI (`csi/ntn_delayed`); scenarios `ntn_leo600` and `ntn_geo`; reduced TR 38.821 §6.1.1
  calibration (`vektorran.ntn.calibration`); tutorial 14.
- Optional `interface_version` and `capabilities` fields on component cards, checked at
  registration and used by the engine to decide which optional keywords a method accepts.
- A one-time warning when mobility re-draws the LOS state independently (LOS model without
  `sample`, or `draw: rng`).
#### Phase 0 — Foundation
- Component registry with `ComponentCard` (parameters with units and bounds, references,
  status, version, lineage); entry-point plugins (`vektorran.<kind>`).
- Typed YAML scenarios (pydantic) with `extends:` inheritance, `plugins:`, dotted overrides.
- Per-purpose random streams (common random numbers), struct-of-arrays state, step engine
  (`reset` / `step` / `run`, `begin_slot` / `end_slot`), observers.
- Results as xarray Dataset (NetCDF / Parquet) with full provenance.
- Interfaces v1.1 (`SlotContext.action`), contract tests per kind, pytest plugin.
- `vektor` CLI: `catalog`, `show`, `scenarios`, `run`, `compare`, `test`, `new`.
- Implementation specs from 3GPP / ITU documents (`docs/specs/`).

#### Phase 1 — Standard models
- TR 38.901 deployments (UMa, UMi, RMa, InH, M.2412 presets), PPP and explicit layouts;
  LOS, pathloss (incl. optional models), O2I, spatially correlated shadowing, TDL / block
  fading, 38.901 antenna element and panel.
- TS 38.214 CQI / MCS / TBS, BICM mutual information, MIESM / EESM abstraction with
  BLER curves generated by our own scripts, CQI CSI with delay, OLLA, NR HARQ (Chase / IR).
- Traffic and QoS: full buffer, CBR, FTP model 3, VoIP, NGMN video, XR, mixtures with 5QI.
- Schedulers: RR, PF, GPF, Max C/I, α-fair, BET, M-LWDF, EXP/PF, EXP rule, LOG rule, FLS,
  `score` / `weighted` (DRL hooks), per-slot MILP (`[optim]`).
- Catalog scenarios `3gpp_uma`, `3gpp_umi`, `3gpp_rma`, `qos_mix`, `drl_small`.

#### Phase 2 — Realism
- Interfaces v1.2: MIMO (port layout, channel matrices, precoders, MU-MIMO), handover and
  LOS-consistency hooks.
- SU-MIMO with the Type I single-panel codebook, RI / PMI / CQI CSI, MMSE / ZF / MRC
  receivers, type1 / SVD / ZF / RZF precoders, SUS MU-MIMO.
- CDL-A..E and the full TR 38.901 §7.5 stochastic cluster channel with coupled LSPs.
- RRM: L3 filtering, A3 handover with TTT and interruption, RLF, MRO counters, spatially
  consistent LOS; Gauss-Markov and trajectory mobility.
- RLC AM retransmissions; OLLA anti-windup.
- Large-scale calibration against 3GPP R1-165974 (UMa / UMi / InH at 6 / 30 / 70 GHz):
  9 of 9 campaigns pass.
- Catalog scenarios `3gpp_inh`, `3gpp_uma_cdl`, `3gpp_uma_mimo`, `3gpp_uma_mobility`.

#### Phase 3 — Tooling and documentation
- Interfaces v1.3: RL kinds `observation`, `action`, `reward`, scenario `rl:` section,
  `onnx` scheduler, contracts `observation_in_space` / `action_materializes` /
  `reward_is_finite`.
- Reinforcement learning `[rl]`: Gymnasium env `VektorRAN/Scheduling-v0` and PettingZoo
  parallel env; actions `scores`, `rb_discrete`, `rule_choice`, `metric_weights`,
  `la_offset`, `hierarchical` (all materialized through the normal scheduler pipeline);
  observations `ue_features`, `ue_rb_tensor`, `graph`; 11 reward terms with CMDP costs and a
  Lagrangian wrapper; paired evaluation with bootstrap CIs; offline datasets; ONNX export and
  the torch-free `onnx` scheduler (`[onnx]` extra). `vektor rl train | evaluate |
  record-dataset` (Stable-Baselines3). Catalog scenario `drl_fullbuffer` (DRL benchmark).
- Graphical interface `[gui]` (Panel): scenario editor with validation, live run with
  layout map and KPIs, comparisons, saved results (`vektor gui --workspace DIR`).
- Multi-seed studies with paired confidence intervals (`vektor run --seeds`,
  `vektor compare --seeds`, `vektor sweep`), `vektor new scenario`, study API
  `vektorran.studies`.
- MCP server for LLM clients `[mcp]` (`vektor mcp serve`, `vektor mcp config`): catalog,
  scenario validation / creation, async jobs, compare / sweep, sandboxed component tests,
  budgets; the Markdown docs ship inside the wheel (`vektorran/_docs`) for its resources.
- Component aliases on the cards (`pf`, `rr`, `maxci`, `m-lwdf`, `exp/pf`), resolved by the
  registry everywhere (YAML, CLI, MCP, RL baselines); the config stores the canonical name.
- Config: the resolved configuration (provenance, `--show-config`) reloads as is (the
  derived `simulation.slot_duration_s` is accepted and checked); `with_overrides` accepts a
  component name and its params in the same call (`{"x": "name", "x.params.p": v}`); a bare
  scenario name is looked up in the search paths and the catalog before the current
  directory (use `./name.yaml` for a local file); a file may `extends:` the catalog scenario
  of the same name.
- Results store `cell_azimuth_deg` (sector boresights) as a coordinate.
- `rich` is a declared dependency.
- Documentation: README (en / pt-BR), 9 tutorials with runnable examples, how-to guides
  (components, plugins, reproducibility, performance, xarray analysis), benchmarks, FAQ
  with the list of items still to be confirmed against the standards; example plugin
  package; `tests/test_examples.py`; CITATION.cff; issue and PR templates.

#### Phase 4 — Uplink, CSI prediction, DRL toolkit, full calibration
- Interfaces v1.4: kinds `ul_power_control`, `duplex`, `bsr` and `csi_predictor`.
- Uplink (PUSCH): open-loop fractional power control with optional closed-loop TPC and the
  P_CMAX cap, power headroom (TS 38.213 §7.1.1, §7.7); per-PRB UL SINR with the interference of
  the UEs actually scheduled in the other cells; SRS-based or ideal UL CSI; UL MCS tables
  (TS 38.214 §6.1.4.1); UL HARQ; BSR and SR; FDD and TDD (`DDDSU`-style patterns); scenario
  keys `link: dl | ul | both` and `uplink:`; UL observations for RL. Catalog scenarios
  `3gpp_uma_ul`, `3gpp_uma_tdd`. Tutorial 11.
- CSI prediction at the time of use: predictors `none`, `last_value`, `linear`, `ar`, `wiener`,
  `kalman` and `nn` (NumPy GRU in the core; PyTorch / ONNX training with the `[ml]` extra),
  the `csi/predictive` wrapper (`predictor: none` is bit-exact with the base CSI model), three
  `csi_predictor` contracts, observation `ue_features_csi`, `vektor csi dataset | train |
  evaluate`, catalog scenario `3gpp_uma_mobility_pred`. Tutorial 12.
- DRL toolkit: `vektor new drl-scheduler` generates a project (environment, observation,
  reward, action, agent, training with checkpoints, validation against PF, resume and a live
  monitor, evaluation, ONNX export); base classes for per-UE observations, cell reward terms and
  PF-modulation actions; DRL benchmark v2 (`bench_*_v2`: reference protocol with RR / PF / GPF /
  Max C/I baselines, cached, paired bootstrap CIs, `report.md` / `paired.csv`, bring your own
  agent); `vektor rl evaluate --bench`. Tutorial 10.
- TR 38.901 §7.8.2 full calibration against 3GPP R1-165975 (UMa / UMi, 6 and 30 GHz,
  `validation/calibrate_full.py`, resumable and parallel): coupling gain, SIR, ASD, ZSD and the
  singular-value metrics pass; the DS / ASA / ZSA gaps are explained by the 2016 parameter set
  (`--variant 2016_sf_indep`).
- Bilingual documentation (English and Brazilian Portuguese, language switcher), 12 tutorials,
  glossary, standards check, validation report and release notes.
- Community files: code of conduct, contributing guide (en / pt-BR), security policy, issue and
  pull-request templates, release guide.

### Changed
- Engine layering (interfaces v1.6): the DL and UL paths share one TB pipeline
  (`vektorran.core.tb_pipeline.TbPipeline`: TB → HARQ → abstraction → ACK → traffic/OLLA); the
  MIMO path moved to `vektorran.phy.mimo_path` and the uplink path to `vektorran.uplink.path`
  (`vektorran.core.mimo` / `vektorran.core.uplink` remain as deprecated shims); `core/` no longer
  imports leaf packages at module level. Results are bit-exact with the previous version.
- `SlotContext.ul` (`UlInfo`) groups the UL-only fields; `phr_db` / `bsr_bits` stay as aliases.
- Component registry (interfaces v1.7): the `@register` decorator is the single source of truth
  (generated index `core/_builtin_index.py`; built-in entry points removed from `pyproject.toml`);
  components and third-party plugins are imported lazily, so `import vektorran` takes ~10 ms
  instead of ~1.2 s; a `Registry` class backs the module-level functions.
#### Standards alignment (docs/standards_check.md)
- CQI CSI (`csi/cqi`, `csi/mimo`): default `delay_slots` is now 4·2^μ slots (4 ms, TS 38.214
  §5.2.2.5) instead of 4 slots; `3gpp_uma` and the scenarios that extend it use 8 slots at μ = 1.
- EXP rule / LOG rule: a_u = a_coeff/τ_u without the 0.99 factor; EXP default `a_coeff` = 6
  (Sadiq, Madan, Sampath 2009; Piro et al. 2011).
- A3 handover: default `prep_delay_ms` and `interruption_ms` 30 → 40 ms (TR 36.839 Tab. 5.2.4.1);
  `3gpp_uma_mobility` uses 10/40/40 ms.
- `imt2020_dense_urban`: 20 % high-loss O2I (M.2412-0 Tab. 5b); M.2412 table references fixed.
- `[optim]` extra requires `cvxpy>=1.6`.
- CONFERIR markers of confirmed values replaced by their sources.
- DRL benchmark v1 scenarios pin the old CSI delay (4 slots) and HO delays (30/30 ms) so that
  their definition does not change.

#### Validation
- `validation/compare_reference.py` is generic: it exports the
  comparison setups (`--export-setups`) and reads plain CSVs of any external reference simulator
  from `--reference DIR` / `VEKTORRAN_REFERENCE_DATA`. Reference data is no longer distributed;
  only aggregate comparison results are (docs/validation.md §1). Tests that need the reference
  data are skipped without it.

### Fixed
Fixes from the pre-release architecture review:
- Allocation contract: a missing `Allocation.modcod` is derived from the link-adaptation MCS
  table instead of being copied from `mcs` (wrong BLER curve for hand-built or DRL
  allocations); the engine checks the MCS range, the number of layers and the TBS of external
  allocations (TS 38.214 §5.1.3.2); fading caches are keyed by an explicit `selection_version`.
- Uplink FDD uses its own small-scale fading realization (reciprocity only in TDD,
  TR 38.901 §7.6); the UL back-off no longer modifies the caller's `Allocation`; the TPC
  timing is documented (TS 38.213 §7.1.1).
- TDD: HARQ feedback waits for the first slot that can carry it (TS 38.213 §9.2.3) and DL CSI
  is measured only in slots with DL symbols.
- RL: an action held over `decision_period > 1` keeps the UE mapping of the decision slot;
  episode semantics are documented; the `metric_weights` action space is symmetric in [−1, 1];
  checkpoints are loaded with `torch.load(weights_only=True)`.
- MCP: tighter import allowlist for generated code, and workspace components run in an isolated
  subprocess; the threat model is documented (`docs/mcp.md`).
- Packaging: the default `csi_predictor/nn` GRU model ships in the wheel; SPDX license metadata,
  classifiers, absolute README links for PyPI, project URLs, `all` extra; release workflow with
  PyPI Trusted Publishing.
- CI: the extras (RL, GUI, MCP, ONNX) are installed and tested, slow tests are marked, and a
  `package` job builds the wheel and tests it in a clean environment.

### Known issues
- The sandboxed evaluation of the LLM design loops fails on macOS CI runners; the two end-to-end
  tests are skipped on macOS until it is diagnosed (Linux and Windows pass).
- TR 38.901 §7.8.2: with the default (V17) parameters the DS / ASA / ZSA distributions deviate from
  the calibration curves; the optional `table_version: "2016"` with independent shadow fading passes
  every metric except UMi ZSA (marginal). 60 / 70 GHz and InH are not run yet.
- The project is a work in progress: several values are still marked *to be confirmed* against
  the standards (list in `docs/faq.md`).
- PyTorch 2.15 + Stable-Baselines3 2.9: `<Algo>.load()` fails on SB3 checkpoints
  ("checkpoint file is corrupted"); use `vektorran.rl.load_model` (used by `vektor rl`).

[Unreleased]: https://github.com/gtvkun/vektorran-open/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/gtvkun/vektorran-open/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/gtvkun/vektorran-open/releases/tag/v0.1.0
