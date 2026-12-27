# Getting started

## Installation

```bash
pip install -e .[dev]          # core + test/lint/docs tools
pip install -e .[rl]           # Gymnasium/PettingZoo/SB3/torch (optional)
pip install -e .[gui,mcp,onnx] # Panel GUI, MCP server, ONNX export / scheduler (optional)
```

Python ≥ 3.10. Core dependencies: numpy, scipy, pydantic 2, pyyaml, rich, typer, xarray.

## Command line

```bash
vektor scenarios                                  # built-in scenarios
vektor catalog [kind]                             # registered components
vektor show pathloss free_space                   # card of a component
vektor run minimal --slots 500 --out results/     # run, save NetCDF + provenance
vektor run minimal --set mac.scheduler=round_robin --show-config
vektor compare --scenario minimal_dense --schedulers round_robin,proportional_fair
vektor test scheduler proportional_fair           # contract tests
vektor rl train --scenario drl_fullbuffer         # [rl] train + evaluate a DDPG scheduler
vektor gui --workspace my_ws                      # [gui] browser interface
vektor mcp config                                 # [mcp] snippet for LLM clients
```

Component names accept the aliases listed on their cards (`pf`, `rr`, `maxci`, ...).

`vektor run` writes `summary.json`, `provenance.json` and `results.nc` (add
`--format netcdf,parquet` for Parquet tables).

### GUI language

The browser interface (`vektor gui`) is available in English (default) and Brazilian Portuguese:

- `vektor gui --lang pt` (or `--lang en`; `pt-BR` and `pt_BR` are accepted too);
- the environment variable `VEKTOR_LANG=pt`;
- the URL query `?lang=pt`, e.g. `http://localhost:5006/?lang=pt`, which takes precedence over the two above;
- the `EN | PT-BR` selector in the header, which reloads the page with `?lang=`.

Only the interface text is translated: component names, config keys and the YAML files written by the editor stay
the same in both languages.

## Python

```python
from vektorran import Simulator, load_scenario

cfg = load_scenario("minimal_dense", overrides={"mac.scheduler": "round_robin"})
sim = Simulator(cfg, seed=7)
report = sim.step()                 # one slot -> SlotReport
print(report.ue["served_bits"].sum(), report.cell["rb_used"])

results = sim.run(1000)             # continues from the current slot
results.dataset                     # xarray.Dataset (slot, ue, cell)
results.summary                     # metrics
results.provenance                  # config, lineage, components, seeds, versions, git
results.save("out/")
```

### Driving the scheduler from an agent (DRL)

```python
ctx = sim.begin_slot()              # steps 1-5: channel, traffic, CSI -> SlotContext
alloc = my_agent(ctx)               # any Allocation (rb_owner [C,B], mcs, tbs ...)
report = sim.end_slot(alloc)        # steps 7-10: SINR, BLER, HARQ, metrics -> SlotReport
```

Or keep the configured scheduler and pass only an *action* (interfaces v1.1,
`SlotContext.action`). With `mac.scheduler: score` (the default of the `drl_small`
scenario) the action is a score per UE `[U]` or per UE and RB `[U,B]` in `[-1, 1]` that
modulates proportional fair (`0` = exactly PF):

```python
sim = Simulator("drl_small")
report = sim.step(action=scores)    # scores: np.ndarray [U] or [U,B]
```

`vektorran.mac.base.MetricScheduler.finalize(ctx, rb_owner)` turns an RB ownership
matrix into a complete `Allocation` using the configured link adaptation.

## Scenarios

Built-in scenarios (`vektor scenarios`, details in the [catalog](catalog/index.md)):

| Name | What |
|---|---|
| `minimal`, `minimal_dense` | reference components only (free space, no fading, Shannon PHY) — smoke tests |
| `3gpp_uma` | TR 38.901 UMa, 19 sites × 3 sectors, ISD 500 m, 3.5 GHz, 20 MHz μ=1, 10 UEs/sector (80 % indoor), TDL fading, 38.901 panel, CQI CSI, MIESM, OLLA, NR HARQ, PF, full buffer |
| `3gpp_umi`, `3gpp_rma` | the same for UMi-Street Canyon (ISD 200 m) and RMa (ISD 1732 m, 700 MHz) |
| `3gpp_inh` | TR 38.901 InH-Office: 120 × 50 m room, 12 ceiling sites × 3 sectors, 6 GHz, 24 dBm, **open-office** LOS (Tab. 7.8-1) |
| `3gpp_uma_cdl` | `3gpp_uma` with the full §7.5 stochastic cluster channel (`fading/stochastic_38901`) and coupled LSPs (`shadowing/lsp_coupled`) |
| `3gpp_uma_mimo` | `3gpp_uma` with 4T2R SU-MIMO (Type I codebook, rank ≤ 2, LMMSE), RI/PMI/CQI CSI; `--set mac.scheduler=mu_sus` for MU-MIMO |
| `3gpp_uma_mobility` | `3gpp_uma` with 30/60/120 km/h UEs, A3 handover, RLF and handover statistics |
| `qos_mix` | `3gpp_uma` with a VoIP / video / FTP3 mix (5QI 1/2/9) and M-LWDF; FTP over RLC AM (`traffic/rlc_am`) |
| `drl_small` | 7 sites, 84 UEs, 10 MHz, FTP3 over RLC AM, `score` scheduler — fast episodes for RL |
| `drl_fullbuffer` | `drl_small` with full-buffer traffic and the `rl:` setting of the DDPG benchmark ([tutorial 8](tutorials/08-rl.md)) |

Typical speed on one laptop core (NumPy, 200 slots after a 10-slot warm-up, no recording,
measured for 0.1.0.dev0; see [benchmarks](benchmarks.md)): `minimal` ≈ 500 slots/s,
`drl_small` / `drl_fullbuffer` ≈ 90–100 slots/s, `3gpp_uma` ≈ 22 slots/s, `3gpp_uma_cdl`
≈ 20 slots/s, `3gpp_uma_mimo` ≈ 12 slots/s.

```bash
vektor run 3gpp_uma --slots 1000
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci,mlwdf --slots 300
```

Your own scenarios inherit from them:

```yaml
# my_scenario.yaml
extends: minimal              # catalog name or path
name: my_scenario
simulation: {n_slots: 2000, seed: 3}
carrier: {bandwidth_mhz: 20}  # n_rb derived (TS 38.101-1 Table 5.3.2-1)
mac:
  scheduler:
    name: proportional_fair
    params: {alpha: 1.0, beta: 1.0}
  tc_slots: 50  # EWMA window of avg_tput_bps (framework)
```

Traces: `mobility: {name: trajectory, params: {path: my_trace.csv}}` (columns
`t_s,ue,x_m,y_m[,z_m]`) starts every traced UE on its trace at t = 0 (`init_position` hook;
`initial: deployment` keeps the deployment position until the first update).

Every component section is `{name, params}` (or just the name); parameters are validated
against the component's card. Run `vektor run my_scenario.yaml --show-config` to see the
fully resolved configuration, including the inheritance chain (`lineage`).
