# Integration notes — WP-BM (beam management, FR2)

## CHANGELOG lines (Keep a Changelog, section "Added" of the next release)

```markdown
### Added
- Beam management for FR2 analog beamforming (`docs/specs/beam_management.md`): optional scenario section
  `beam_management:` with a grid of fixed analog beams on the `tr38901_panel` antenna (≤ 64 SSB beams,
  TS 38.213 §4.1), optional UE beams, SSB-based P1 sweeping, optional CSI-RS P2/P3 refinement, periodic L1-RSRP
  reports of up to 4 beams with 7+4-bit quantization and delay (TS 38.214 §5.2.1.4/§5.2.1.4.3), the analog
  constraint (one beam per RF chain and slot), beam-aware per-RB SINR and CSI (actual serving and interfering
  beams), beam failure detection and recovery (TS 38.213 §6, TS 38.321 §5.17) and a simplified two-state Markov
  blockage. Package `vektorran.beam`.
- New component kind `beam_scheduler` (`round_robin`, `max_weight`, `external`) with contract tests.
- RL action `beam_select` (scheduling action + beams of the agent cell; needs `beam_management.scheduler: external`).
- Beam KPIs in `Simulator.summary()`: `beam_switch_rate_hz`, `beam_failure_rate_hz`, `beam_recoveries`,
  `beam_recovery_failures`, `beam_outage_frac`, `beam_blocked_frac`, `beam_misalignment_db`,
  `beam_misalignment_sched_db`; per-UE report fields `serving_beam`, `beam_misalignment_db`, `beam_recovery`.
- Catalog scenario `3gpp_umi_fr2` (TR 38.901 UMi, 28 GHz, 100 MHz, μ = 3, beam management on).
```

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
- `core/_builtin_index.py`: regenerated (`beam_scheduler` kind, `action/beam_select`).

## New scenarios

- `3gpp_umi_fr2` (catalog): 21 cells, 210 UEs, 28 GHz / 100 MHz / μ = 3 (66 PRB), 8 × 4 beams, UE beams, P1/P2/P3,
  BFR, LOS blockage. About 75 ms per slot on one CPU (2000 slots ≈ 2.5 min).

## Known limitations and open points

- Beam gains use the geometric (LOS) direction of each link: no angular spread, so the NLOS array gain and the
  misalignment loss are optimistic/pessimistic. A cluster-level model is future work.
- Association, handover and the wideband geometry SINR use the ideal best-beam coupling; blockage does not trigger
  a handover.
- SISO path only (an error is raised with the MIMO path), downlink only (error with `link: ul/both`), not combined
  with `ris:` (error).
- After a failed recovery the UE keeps searching; radio link failure and re-establishment are not modelled. On
  `3gpp_umi_fr2` about 3.4 % of the UE-slots are in outage (UEs, mostly indoor, without a candidate above
  −110 dBm stay in recovery); an RLF/re-establishment model would bound this.
- "To be confirmed" values (listed in the spec §11): Q_out as −8 dB SINR, 10 ms recovery delay, −110 dBm candidate
  threshold, the L1-RSRP rounding and the TS 38.133 §10.1.6 table edges, and the TR 38.901 30 GHz calibration values
  of the catalog scenario (35 dBm, 13 dB noise figure, 4×8×2 panel).
- `max_weight` is greedy and can starve beams (it declares `starvation_free = False`, so the
  recommended `beam_scheduler_no_starvation` contract is skipped for it).

## Test-suite note (worktree environment)

In this worktree `PYTHONPATH=src` is needed (the editable install points to the main checkout). The subprocess
sandbox drops `PYTHONPATH`, so its child imports the main checkout: `tests/test_llm.py::test_one_iteration_end_to_end_and_export`
and `::test_cli_evolve_show_export` fail here (the old child config rejects the new `beam_management` key), and
`tests/test_mcp.py::test_workspace_components_never_run_in_the_server` fails here and on the base commit too
(sandbox read access to the worktree path). All three should pass once the branch is installed/merged; re-run them
after integration.
