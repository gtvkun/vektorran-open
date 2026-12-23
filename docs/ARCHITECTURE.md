# VektorRAN (open) — Architecture

System-level simulator for 5G/6G mobile networks in Python, **open source (Apache-2.0)**, aimed
at radio-resource-management research — especially **schedulers (classic, optimization-based
and DRL)** — and extensible through plugins.

## Clean-room rule (mandatory for every contributor/agent)
This project is written **from standards (3GPP/ITU) and the literature**.
- It is FORBIDDEN to copy or transliterate code, class/function/attribute names, comments,
  numeric tables or data files from simulators with restrictive licenses (or from their
  derivatives). Always implement from the standard/spec with this project's own structure (the
  one in `docs/INTERFACES.md`). Numeric values come from the standard.
- Maintainers: folder-specific local rules live in `CLEANROOM.local.md` at the root (a local
  file, outside git). Read it if it exists.
Code from compatible open-source projects (Apache-2.0, MIT, BSD) may only be used as a
dependency, never copied. Every formula must cite the standard/paper (section/equation/table).

## Principles
1. **State in arrays (struct-of-arrays)**: cells, UEs and links are NumPy columns; models work
   in batch over all links/RBs. No Python object per UE in the hot loop.
2. **Everything is a catalog component**: each model is a registered class with a *card*
   (`ComponentCard`) and is tested by the *contract tests* of its kind.
3. **Typed, inheritable configuration**: YAML scenarios validated by pydantic; `extends:`
   inherits from another catalog scenario and overrides only what changes.
4. **Step-by-step engine**: `reset(seed)` / `step()` / `run(n)`; metric observers.
5. **Common random numbers**: one `numpy.random.Generator` per component/purpose (derived via
   `SeedSequence`), independent of the scheduler's decisions.
6. **Light core**: heavy dependencies (torch, panel, cvxpy, sionna, mcp) only as extras.
7. **Reproducibility/provenance**: every result stores the resolved config, components and
   versions, seeds and code hash.

## Package (`src/vektorran/`)
| Subpackage | Content |
|---|---|
| `core/` | `config.py` (pydantic, `extends`), `registry.py` (registry + `ComponentCard`), `rng.py`, `state.py` (SoA), `engine.py` (`Simulator`), `tb_pipeline.py` (TB → HARQ → abstraction → ACK, shared by DL and UL), `events.py`, `results.py` (xarray + provenance), `interfaces/` (data classes and Protocols of every kind; `static`, `phy`, `mac`, `protocols`, `kinds`), `scenarios.py` (propagation-scenario names) |
| `deployment/` | layouts (hexagonal with wrap-around, PPP, user-given positions), heights, indoor/outdoor |
| `mobility/` | static, random walk/direction, trajectories |
| `channel/` | `pathloss/` (TR 38.901 §7.4), `los/`, `shadowing/` (spatial correlation), `fading/` (TDL/CDL, §7.5 stochastic model) |
| `antenna/` | patterns and arrays (TR 38.901 §7.3), beamforming/codebooks (TS 38.214 Type I) |
| `phy/` | CQI/MCS and TBS tables (TS 38.214), link abstraction (EESM/MIESM), BLER curves, HARQ, OLLA, delayed CSI reports; `mimo_path.py` (the engine's MIMO path: channel matrices, precoded interference, receiver SINR) |
| `uplink/` | PUSCH power control, FDD/TDD duplexing, BSR, UL metrics; `path.py` (the engine's uplink path, `UplinkPath`) |
| `mac/` | scheduling framework (`MetricScheduler`), RR, PF, α-fair, BET, Max C/I, M-LWDF, EXP/PF, EXP-Rule, LOG-Rule, FLS; `optim/` (CVXPY, extra) |
| `traffic/` | per-packet queue, 5QI (TS 23.501), full buffer, CBR, FTP model 3, VoIP, video, mixture |
| `rrm/` | cell association, A3 handover (TS 38.331) |
| `metrics/` | throughput, p5, Jain, delay, loss, BLER, SINR; observers |
| `rl/` (extra) | Gymnasium/PettingZoo, actions, observations, rewards, datasets |
| `gui/` (extra) | Panel: catalog, scenario editor, execution, results, comparison |
| `cli/` | `vektor catalog|show|new|test|compare|run` (typer) |
| `mcp/` (extra) | MCP server: tools for LLMs to run studies |
| `testing/` | contract tests per component kind |
| `catalog/` | ready-made YAML scenarios |

## Component kinds (registry keys) and Protocols
Defined in the `core/interfaces/` package (`vektorran.core.interfaces`). Array shapes: `C` cells (sectors), `U` UEs, `B` RBs,
`R`/`T` rx/tx antennas.

| kind | Responsibility (conceptual signature) |
|---|---|
| `deployment` | `place(cfg, rng) -> (cell_pos[C,3], cell_azimuth[C], ue_pos[U,3], indoor[U])` |
| `mobility` | `update(ue_pos, ue_vel, dt, rng) -> ue_pos` |
| `los` | `p_los(d2d[C,U], h_ut[U], ...) -> prob[C,U]` |
| `pathloss` | `compute(d2d, d3d, h_bs, h_ut, fc_ghz, los[C,U]) -> pl_db[C,U]` |
| `shadowing` | `sample(positions, los, rng) -> sf_db[C,U]` (with spatial correlation) |
| `fading` | `channel(links, t, rng) -> H[C,U,R,T,B]` (or a gain per RB in the simplified modes) |
| `antenna` | `gain_db(az, el) -> g` / array response |
| `precoder` | `weights(H, csi) -> W` |
| `csi` | CQI/PMI/RI reports with configurable delay |
| `csi_predictor` | `update(ue, t_meas, x)` / `predict(ue, t_target)` / `forget(ue)`: CSI at the time of use (used by `csi/predictive`, [csi_prediction](specs/csi_prediction.md)) |
| `link_abstraction` | `effective_sinr(sinr_rb[...], mcs) -> sinr_eff`; `bler(sinr_eff, mcs) -> p` |
| `harq` | processes, RV, combining, ACK/NACK delay |
| `link_adaptation` | MCS choice + OLLA |
| `scheduler` | `allocate(ctx: SlotContext) -> Allocation` (`rb_owner[C,B]`, `mcs[U]`, `layers[U]`) |
| `traffic` | per-UE arrivals, per-packet queue, HOL, deadline, discard, QoS statistics |
| `association` / `handover` | serving cell / A3 events |
| `metric` | observer that accumulates metrics per slot |
| `reward` / `observation` / `action` | RL environment blocks (extra) |
| `ul_power_control` / `duplex` / `bsr` | uplink (v1.4): PUSCH power control and headroom, FDD/TDD slot ownership, buffer status at the gNB ([uplink](specs/uplink.md)) |

`MetricScheduler`: base class where the subclass only implements `metric(ctx) -> [U, B]`; the
base does eligibility (queue, HARQ), per-RB allocation, MCS through link adaptation and
assembly of the `Allocation`.

## Layering (interfaces v1.6)
- Dependencies point inwards: leaf packages (`channel/`, `antenna/`, `phy/`, `uplink/`, `mac/`, ...)
  import `core/`; `core/` imports no leaf package at module level. The engine imports the physics
  paths it needs only when a run uses them (`phy.mimo_path` for MIMO, `uplink.path` for
  `link: ul | both`, `uplink.duplex` at reset), so a SISO downlink run never loads them.
- `core/` holds no physics: the per-link physics (how the per-RB SINR of the actual allocation is
  computed, UL power control, BSR, TPC) lives in the paths; steps 8–9 below are one
  `core.tb_pipeline.TbPipeline` instance per link, with hooks for the UL-only steps (BSR grant
  before the payload is pulled, TPC between the effective SINR and the HARQ combining).
- `vektorran.core.mimo` and `vektorran.core.uplink` are deprecated shims (`DeprecationWarning`)
  that re-export `vektorran.phy.mimo_path` and `vektorran.uplink.path`.

## Slot order (`Simulator.step`)
1. mobility → 2. large scale (per segment / when the position changes) → 3. fading →
4. traffic arrivals and deadline discard → 5. available CSI (with delay) →
6. scheduling → 7. SINR per RB with the actual interference of the allocations →
8. link abstraction → BLER → ACK/NACK → 9. HARQ/OLLA (8–9: `TbPipeline`) → 10. metrics/observers.
`step()` returns a `SlotReport` (dict of per-UE/per-cell arrays) — the basis of the RL
environment and of the GUI.

## Catalog, inheritance and contribution
- `ComponentCard`: `name, kind, summary, params` (pydantic model: type, default, range,
  unit), `references`, `status` (`validated|tested|experimental`), `version`, `author`, `examples`,
  `aliases`, `requires_extra`, `interface_version` (minimum interface version) and `capabilities`
  (optional keywords taken, `"method.keyword"`).
- `@register(kind, name, card=...)` is the single declaration of a built-in (indexed lazily in
  `core/_builtin_index.py` by `scripts/gen_cards.py`); external plugins via `vektorran.<kind>`
  entry points. The registry (`core.registry.Registry`) imports a component's module only when it
  is asked for.
- YAML scenario with `extends: <name>`; the result records the inheritance chain.
- `vektor new <kind> --from <name>` generates a folder with base code, card, tests and a
  comparison example.
- `vektor test <name>` runs the contract tests of the kind; passed → `tested`.

## Extras (pyproject)
`[gui]` panel · `[rl]` gymnasium, pettingzoo, stable-baselines3, torch · `[optim]` cvxpy,
highspy · `[bler]` sionna (BLER curve generation) · `[mcp]` mcp · `[dev]` pytest, ruff, mypy,
mkdocs-material, mkdocs-static-i18n.
