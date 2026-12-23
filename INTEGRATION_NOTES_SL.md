# Integration notes — WP-SL (RAN slicing)

## CHANGELOG lines (EN, section "Unreleased" / "Added")

- RAN slicing (`docs/specs/slicing.md`): optional scenario section `slicing:` (slices with S-NSSAI-like
  identity — TS 23.501 §5.15 SST values —, UE mapping by UE index / traffic group / 5QI, per-slice scheduler,
  TS 28.541 RRM policy ratios and SLA targets: throughput per UE / per slice, delay budget, priority, weight).
- New component kind `slice_allocator` (`SliceAllocator` Protocol, `budgets(slot, state, rng) -> SliceBudget`)
  with `static`, `rrm_policy` (TS 28.541 `rRMPolicyMin/Max/DedicatedRatio`), `sla_dynamic` (SLA-aware heuristic,
  weight-over-average rule of NVS) and `external` (agent-controlled); contracts `slice_budget_valid`,
  `slice_budget_deterministic`.
- Two-level scheduler `scheduler/sliced`: per-cell contiguous PRB regions from the allocator, one intra-slice
  metric scheduler per slice, retransmissions inside the slice budget (with a per-slot PRB loan so that no HARQ
  process starves), sharing of unused PRBs by priority and weight up to each slice's cap (unused dedicated PRBs
  stay idle). One slice with every PRB is bit-exact with the plain scheduler.
- `MetricScheduler.rb_allowed`: optional `[C,B]` mask of the PRBs that `_assign_new` (and the MILP scheduler)
  may give (default `None`: unchanged).
- Per-slice KPIs: `report.extra["slicing"]` (`SliceSlotStats`) and metric `slicing` (throughput, PRB
  utilization, quota utilization, HOL delay, SLA violation rate, isolation ratio).
- RL: action `slice_shares` (continuous shares per slice per agent cell, for DDPG/TD3/SAC), observation
  `slice_features`, reward `slice_sla`.
- Catalog scenarios `slicing_embb_urllc` (eMBB/URLLC with `sla_dynamic`) and `drl_slicing` (agent-controlled
  shares in cell 0). Tutorial 16 (RAN slicing).

## mkdocs.yml

`scripts/gen_cards.py` rewrites the generated catalog block (new pages for `scheduler/sliced`,
`slice_allocator/*`, `metric/slicing`, `action/slice_shares`, `observation/slice_features`, `reward/slice_sla`
and the scenarios `slicing_embb_urllc`, `drl_slicing`). I reverted that hunk of `mkdocs.yml` on this branch, as
asked; re-run `python scripts/gen_cards.py` after merging.

Hand-written nav entries:

```yaml
nav:
  # under "Tutorials", after "15. LLM-assisted design: tutorials/15-llm-design.md"
      - 16. RAN slicing: tutorials/16-slicing.md
  # under "Specs", after "ris: specs/ris.md" (alphabetical: after rrm, before schedulers, or as the list is ordered)
      - slicing: specs/slicing.md
```

`nav_translations` (PT plugin section):

```yaml
            16. RAN slicing: 16. Fatiamento da RAN
            slicing: fatiamento (slicing)
```

The pages are also linked from `docs/tutorials/index.md` / `index.pt.md` (row 16), so `mkdocs build --strict`
passes without the nav entries (they are only reported at INFO level as not in the nav).

## Interface version

A bump to **v1.9** (additive) is warranted when this is merged: a new kind (`slice_allocator`), a new optional
scenario section (`slicing:`), a new `SlotReport.extra` key (`"slicing"`) and new RL components. Nothing existing
changes: scenarios without `slicing:` are bit-exact (golden tests unchanged), no existing signature changes. I did
not edit `INTERFACE_VERSION` nor `docs/INTERFACES.md`. Suggested "Changes in v1.9" row:

| Area | Addition |
|---|---|
| Config | `ScenarioConfig.slicing` (`SlicingConfig`: `slices` [`SliceConfig`], `allocator` (kind `slice_allocator`, default `static`), `period_slots`, `default_slice`); `resolved()` omits it when unused; rejected with `link: ul` or `mac.scheduler: sliced` |
| Kind | `slice_allocator`: `budgets(slot, state: SliceState, rng) -> SliceBudget` (`quota`, `cap`, `dedicated` [C,S] int, `0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb`, `Σ quota ≤ n_rb`) |
| Engine | `Simulator.reset` wraps `mac.scheduler` into `scheduler/sliced` when `slicing:` is set, or completes a direct `mac.scheduler: sliced` (`vektorran.slicing.hook.wrap_scheduler`); new random stream `"slicing"` |
| MAC | `MetricScheduler.rb_allowed` (`[C,B]` bool or `None`) restricts `_assign_new` / MILP to a PRB set |
| RL | the RL core rejects a scheduling action without `slice_aware = True` on a slicing scenario |
| Report | `report.extra["slicing"]`: `SliceSlotStats` (written by `scheduler/sliced.observe`) |
| RL | action `slice_shares`, observation `slice_features`, reward `slice_sla`; catalog `slicing_embb_urllc`, `drl_slicing` |

If the integrator bumps to 1.9, the cards of the new components may add `interface_version="1.9"`.

## Files touched in shared areas (merge carefully, all additive)

- `src/vektorran/core/_kinds.py`, `core/interfaces/kinds.py`, `core/interfaces/protocols.py`,
  `core/interfaces/__init__.py`: new kind `slice_allocator` appended after `ris_control`.
- `src/vektorran/core/config.py`: `SLICE_SST`, `SliceConfig`, `SlicingConfig` (between the RIS block and
  `DEFAULT_UE_FIELDS`), `COMPONENT_FIELDS` += `("slicing.allocator", "slice_allocator")`, field
  `ScenarioConfig.slicing`, checks in `_resolve`, `resolved()` pop.
- `src/vektorran/core/engine.py`: 5 lines in `Simulator.reset` right after the component loop (also run for a
  direct `mac.scheduler: sliced`).
- `src/vektorran/mac/base.py`: class attribute `rb_allowed = None` and 2 lines in `_assign_new` (metric masked to
  `-inf` outside the allowed PRBs). `src/vektorran/mac/optim/milp.py`: the `free` mask honours it.
- `src/vektorran/rl/core.py`: `_setup_components` raises for a non-slice action on a slicing scenario.
- `src/vektorran/studies/runner.py`: `_job_config` drops `slicing: null` from job configs;
  `src/vektorran/studies/names.py`: override paths under an unset optional root section (e.g. `slicing`) are
  accepted.
- `src/vektorran/testing/contracts/__init__.py`: import/export of the two slicing contracts.
- `src/vektorran/core/_builtin_index.py`: regenerated (re-run `gen_cards.py` after merging other WPs).

## New scenarios

- `slicing_embb_urllc` (extends `drl_small`): 21 cells, 84 UEs, FTP3 eMBB overload (75 %) + URLLC CBR 200 B / 2 ms,
  5QI 85, PDB 5 ms (25 %); `sla_dynamic`; PF / M-LWDF; metric `slicing`.
- `drl_slicing` (extends `slicing_embb_urllc`): `slicing.allocator: external`, RL action `slice_shares`,
  observation `slice_features`, reward `slice_sla + 0.5·throughput`, agent cell 0, decision period 5.

## Known limitations

- Downlink only (`link: ul` rejected; with `link: both` the UL is not sliced). No per-slice numerology / BWP; slices
  share power and interference.
- Regions are contiguous PRB blocks in configuration order (no frequency-selective region choice between slices).
- Intra-slice schedulers must be metric schedulers that do not override `allocate` (`mu_sus`, `onnx` rejected);
  no MU-MIMO pairing inside slices.
- A retransmission larger than its slice's quota borrows PRBs for that slot (from free PRBs, then from other
  slices, dedicated PRBs last); the KPIs show the effective budget. Non-adaptive retransmissions keep their
  original PRBs wherever these lie.
- SLA checks use the framework EWMA throughput and the HOL delay at scheduling time (not packet delays); EWMAs
  need a warm-up.
- Slicing together with carrier aggregation (`carriers:`) is rejected at load time (both `slicing:` and a direct
  `mac.scheduler: sliced`): the hook wraps only the PCell scheduler, and per-CC budgets are not specified yet.
- An RB kept by a metric pass and trimmed later is not re-offered by the base `MetricScheduler`; inside a small
  region this leaves a PRB idle in rare slots (same behaviour as the plain scheduler restricted to those PRBs).
- TS 28.541 / TS 23.003 section numbers are marked "to be confirmed" in the docs and cards.

## Open questions

- Should `report.extra["slicing"]` become a first-class `SlotReport` field (and a results-recorder field) in
  v1.9?
- Should the regions be chosen channel-aware (e.g. best sub-bands per slice) as an allocator option?
- S-NSSAI: when several slices share an SST without `sd`, `sd` is auto-assigned from the slice position
  (`000001`, ...). Is a hard error preferred?
