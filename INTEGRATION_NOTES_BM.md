# Integration notes — WP-BM (beam management, FR2)

## CHANGELOG lines (Keep a Changelog, section "Added" of the next release)

```markdown
### Added
- Beam management for FR2 analog beamforming (`docs/specs/beam_management.md`): optional scenario section
  `beam_management:` with a grid of fixed analog beams on the `tr38901_panel` antenna (≤ 64 SSB beams,
  `L_max` 4/8/64 by carrier frequency, TS 38.213 §4.1), optional UE beams, SSB-based P1 sweeping, optional CSI-RS P2/P3 refinement, periodic L1-RSRP
  reports of up to 4 beams with 7+4-bit quantization and delay (TS 38.214 §5.2.1.4/§5.2.1.4.3), the analog
  constraint (one beam per RF chain and slot), beam-aware per-RB SINR and CSI (actual serving and interfering
  beams), beam failure detection and recovery (TS 38.213 §6, TS 38.321 §5.17) and a simplified two-state Markov
  blockage; radio link failure and re-establishment when `beamFailureRecoveryTimer` expires without a candidate;
  geometry SINR with the expected interferer beams. Package `vektorran.beam`.
- New component kind `beam_scheduler` (`round_robin`, `max_weight`, `external`) with contract tests.
- RL action `beam_select` (scheduling action + beams of the agent cell; needs `beam_management.scheduler: external`;
  `beam_space: box` = continuous per-beam scores for DDPG/TD3/SAC) and RL observation `beam_features` (serving and
  pointed beams, L1-RSRP reports, recovery state).
- Beam KPIs in `Simulator.summary()`: `beam_switch_rate_hz`, `beam_failure_rate_hz`,
  `beam_coverage_failure_rate_hz`, `beam_recoveries`,
  `beam_recovery_failures`, `beam_outage_frac`, `beam_blocked_frac`, `beam_misalignment_db`,
  `beam_misalignment_sched_db`; per-UE report fields `serving_beam`, `beam_misalignment_db`, `beam_recovery`.
- Catalog scenario `3gpp_umi_fr2` (TR 38.901 UMi, 28 GHz, 100 MHz, μ = 3, beam management on).
```

(The items below fixed the first review of the branch before its release; they are not separate CHANGELOG entries
unless the branch was already released. Listed for the reviewer.)

- UEs no longer stay in beam failure recovery forever: RLF + re-establishment at `beamFailureRecoveryTimer` expiry;
  a BFD crossing on the best beam is a coverage failure (no recovery).
- After a serving-cell change the target is re-measured and the old cell's pending reports are dropped.
- Geometry SINR (`wideband_sinr_db`, association matrix) uses the expected interferer beam gain.
- SSB `L_max` and SCS validated against the carrier; `recovery_timer_ms` restricted to the RRC values.
- L1-RSRP differential reference = largest measured value; saturation edges tested.
- P2 (CSI-RS) measurements no longer overwrite the SSB measurement table; P3 is optional (`p3`); UE element
  pattern (`ue_beams.element`) and `orientation: motion`.
- BFD runs before the beam scheduling; beam-scheduler demand masked by eligibility; external commands validated;
  float RL beam actions rounded; `from_allocation` fills the beam part.
- `ScenarioConfig.model_dump` / `with_overrides` no longer emit `beam_management: null` (field `exclude_if`); `beam_management` + `carriers` / slicing rejected.
- Slot cost reduced (scaled copies of the beam-less `RxPower`, no cache rebuild; vectorized round robin).

## mkdocs nav entries

`scripts/gen_cards.py` regenerates the catalog part of the nav (it adds the `beam_scheduler` kind pages); I reverted
that change to `mkdocs.yml` because the work package must not edit the file. Re-run `python scripts/gen_cards.py`
after the merge, or add by hand:

```yaml
# inside "  # BEGIN catalog" … "  # END catalog" (exactly what gen_cards.py generates):
#   scenarios, after 3gpp_umi:
          - 3gpp_umi_fr2: catalog/scenario__3gpp_umi_fr2.md
#   action, first entry:
              - beam_select: catalog/action__beam_select.md
#   observation, alphabetical:
              - beam_features: catalog/observation__beam_features.md
#   after the ris_control block:
          - beam_scheduler:
              - external: catalog/beam_scheduler__external.md
              - max_weight: catalog/beam_scheduler__max_weight.md
              - round_robin: catalog/beam_scheduler__round_robin.md
# Specs (alphabetical, after "antenna"):
      - beam_management: specs/beam_management.md
```

PT `nav_translations` (plugin `i18n`, language `pt`), optional; the spec names are not translated in the existing
nav:

```yaml
            beam_management: gestão de feixes
            beam_scheduler: beam_scheduler
```

## Interface version

A bump is needed: **minor** (e.g. 1.8 → 1.9), additive only.

- New kind `beam_scheduler` (`KIND_PROTOCOLS`, `KINDS`, `core/_kinds.py`) and its Protocol `BeamScheduler`.
- New optional scenario section `beam_management:` (`ScenarioConfig.beam_management`, default `None`, omitted from
  `resolved()` when `None`), new component path `beam_management.scheduler`.
- New optional `SlotReport.ue` keys and `report.extra["beam"]` only when the section is set.
- Nothing changes for existing components or scenarios. The new cards declare no `interface_version`, so they load
  with v1.8. After the bump, `interface_version="1.9"` could be added to the cards of `vektorran/beam/*`, and
  docs/INTERFACES.md needs a "Changes in v1.9" paragraph (I did not edit it, to avoid conflicts with the other work
  packages).

## Files touched in shared code (merge hot spots)

- `src/vektorran/core/engine.py`: six guarded hooks, each `if self.bm is not None:` — `reset` (build `BeamPath`
  after the RIS block), `update_large_scale` (antenna gain), `begin_slot` (after `traffic.arrive`: beams of the slot
  and eligibility; `eligible_base=` and `pending_retx(...)` now use the local `elig`), `end_slot` (`on_allocation`
  before the SINR, `end_slot(report)` before `_finish`), `summary`.
- `src/vektorran/core/config.py`: block `BEGIN/END BEAM MANAGEMENT` (section models), a `COMPONENT_FIELDS` entry, the
  `ScenarioConfig.beam_management` field and its `resolved()` pop.
- `core/interfaces/protocols.py`, `kinds.py`, `__init__.py`, `core/_kinds.py`: the new kind (the tuple order of
  `KIND_NAMES` must match `KIND_PROTOCOLS`; other packages adding kinds will conflict on these lines).
- `testing/contracts/__init__.py`: import block of `contracts/beam.py`.
- `core/engine.py` (geometry SINR): `sinr_wb_matrix_db` and `_update_geometry_sinr` take a guarded branch through
  `bm.interference_rx`.
- `core/config.py` / `core/engine.py` after merging main (carrier aggregation): the BM and CA blocks sit side by
  side (BM first). After merging main e28888a (slicing, calibration): the kind lists keep `beam_scheduler`
  before `slice_allocator`; `ScenarioConfig._resolve` rejects `beam_management` with `carriers:`, `slicing:` or
  `mac.scheduler: sliced` (`BeamPath` also rejects `carriers:`).
- `core/_builtin_index.py`: regenerated (`beam_scheduler` kind, `action/beam_select`, `observation/beam_features`).
- New config fields since the first delivery: `beam_management.ssb_scs_khz`, `p3`, `ue_beams.element`,
  `ue_beams.orientation: motion`; `beam_failure.recovery_timer_ms` restricted to 10/20/40/60/80/100/150/200.

## New scenarios

- `3gpp_umi_fr2` (catalog): 21 cells, 210 UEs, 28 GHz / 100 MHz / μ = 3 (66 PRB), 8 × 4 beams, UE beams, P1/P2/P3,
  BFR, LOS blockage. About 25–28 ms per slot on one CPU with the
  benchmark settings (+20–25 % vs the same scenario without `beam_management:`, was +59 % before the review fixes;
  measured 28.32 → 25.23 ms with BM, 17.78 / 20.55 ms without — the machine is noisy, compare the ratio).

## Known limitations and open points

- Beam gains use the geometric (LOS) direction of each link: no angular spread, so the NLOS array gain and the
  misalignment loss are optimistic/pessimistic. A cluster-level model is future work.
- Association and the handover measurements use the best-beam coupling; the geometry SINR uses the expected
  interferer beams, but the handover-failure check in `rrm/handover.py` still assumes best-beam interferers
  (pessimistic). Blockage does not trigger a handover and is beam-agnostic (KPI inflation, spec §4).
- SISO path only (an error is raised with the MIMO path), downlink only (error with `link: ul/both`), not combined
  with `ris:`, `carriers:` or `slicing:` / `mac.scheduler: sliced` (error in `ScenarioConfig` validation).
- Radio link failure after `beamFailureRecoveryTimer`: re-establishment on the strongest cell (no handover
  component) or the serving cell (with one); the RRC re-establishment delay is not modelled.On `3gpp_umi_fr2`
  every BFD crossing is on the best beam (coverage failure), so the beam outage is now 0 (was 3.4 % of UE-slots).
- The 1.88 GHz `L_max` threshold of TS 38.213 for unpaired case C is not applied; CSI report periodicities are not
  restricted to the RRC values.
- "To be confirmed" values (listed in the spec §11): Q_out as −8 dB SINR, 10 ms recovery delay, −110 dBm candidate
  threshold, the L1-RSRP interval edges of TS 38.133 §10.1.6.1, the SSB limits between FR1 and FR2, and the TR 38.901 30 GHz calibration values
  of the catalog scenario (35 dBm, 13 dB noise figure, 4×8×2 panel).
- `max_weight` is greedy and can starve beams (it declares `starvation_free = False`, so the
  recommended `beam_scheduler_no_starvation` contract is skipped for it).

## Test-suite note (worktree environment)

In this worktree `PYTHONPATH=src` is needed (the editable install points to the main checkout). Since an unset
`beam_management` is no longer dumped, the `tests/test_llm.py` sandbox tests pass here too.
`tests/test_mcp.py::test_workspace_components_never_run_in_the_server` fails here and on the base commit too
(sandbox read access to the worktree path); re-run it after integration.
