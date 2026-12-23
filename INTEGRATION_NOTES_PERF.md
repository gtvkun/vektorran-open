# Integration notes — WP-PERF (CPU speed for DRL training)

PT-BR: Notas de integração — WP-PERF (velocidade em CPU para treino de DRL). Este arquivo é só para o
integrador e pode ser apagado depois do merge.

## mkdocs.yml (nav)

Add under the how-to / reference section, next to `howto/performance.md`:

```yaml
      - Speed for DRL training: performance.md
```

The `.pt.md` twin (`docs/performance.pt.md`) is picked up by the i18n plugin as usual.

## CHANGELOG.md (Unreleased)

```markdown
### Added
- `channel.fading.params.update_period_slots` (TDL, CDL, `stochastic_38901`): opt-in block fading — the
  small-scale channel is re-evaluated every N slots and held in between. Off by default (1 = exact).
  1.36× (paired runs; ~1.7× for a lone simulator) on `3gpp_uma` at N = 4, 1.61× together with
  `top_k_cells: 4`, with KPI changes far inside the realization noise
  (docs/performance.md).
- `benchmarks/perf/`: throughput benchmark (`bench.py`), bit-exactness check of the default path
  (`check_bitexact.py` + reference digests), speed/KPI-error table of the speed knobs (`approx_error.py`).
- docs/performance.md (EN + pt-BR): speed options for DRL training and their measured error.

### Changed
- Faster default path (1.00–1.09× depending on the scenario), bit-identical results (golden tests unchanged; SHA-256 of every slot report of 8
  scenarios + the RL step path unchanged): sparse `RxPower` builds `delta` in one buffer, converts the
  fading gains to float64 lazily, reuses `delta` while the fading output object is unchanged, and skips the
  `[K,B]` gather when every cell transmits on every RB; MI/BLER-curve lookups use `fmax`/`fmin` instead of
  `nan_to_num` + `clip` and call the `clip` ufunc directly (`vektorran.phy._fastnp.uclip`).
```

## Interface notes

- No interface change. `INTERFACE_VERSION` untouched.
- `RxPower.gk` is now a property (lazy float64 copy of the gains); `RxPower.__dict__` copies (as in
  `beam.path._scaled`) keep working. `RxPower.delta` of the sparse form is now read-only (it can be shared
  between slots); code that wants to modify it must copy it first (the in-repo users do not modify it).
- New config fields are component parameters only (`TdlFading.Params.update_period_slots`,
  `RayFadingParams.update_period_slots`); `scripts/gen_cards.py --check` is current (no index change).

## Not done here (owned by other work packages)

- `vektorran.rl`: the RL step of `3gpp_uma` costs ~20 % more than a plain `Simulator.step` because the
  agent cells and the other cells run link adaptation (`complete` -> `la.decide`) in two calls; merging them
  would remove most of that overhead.
- `reuse_large_scale` between RL episodes was evaluated and not added: `Simulator.reset` of `3gpp_uma`
  costs ~0.37 s (shadowing fields ~0.3 s), < 1 % of a 1000-slot episode plus the 100-slot warm-up.
