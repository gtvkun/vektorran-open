<p align="center"><img src="https://raw.githubusercontent.com/gtvkun/vektorran-open/main/docs/assets/logo.png" alt="VektorRAN" width="260"></p>

<p align="center">
  <a href="https://github.com/gtvkun/vektorran-open/actions/workflows/ci.yml"><img src="https://github.com/gtvkun/vektorran-open/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/gtvkun/vektorran-open/actions/workflows/docs.yml"><img src="https://github.com/gtvkun/vektorran-open/actions/workflows/docs.yml/badge.svg?branch=main" alt="docs"></a>
  <a href="https://gtvkun.github.io/vektorran-open/"><img src="https://img.shields.io/badge/docs-EN%20%7C%20PT--BR-blue" alt="documentation"></a>
  <a href="https://github.com/gtvkun/vektorran-open/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.10-3.13">
  <!-- Uncomment after the first PyPI release / Zenodo DOI (see RELEASING.md):
  <a href="https://pypi.org/project/vektorran/"><img src="https://img.shields.io/pypi/v/vektorran" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg" alt="DOI"></a>
  -->
</p>

# VektorRAN

> [!WARNING]
> **🚧 Under construction.** VektorRAN is a work in progress (pre-alpha). APIs, defaults,
> results and documentation change often, and several models are still being validated.
> Do not rely on it for published results yet without checking the
> [FAQ](https://gtvkun.github.io/vektorran-open/faq/) (items still *to be confirmed* against the standards) and the
> [validation report](https://gtvkun.github.io/vektorran-open/validation/).

**Open-source, vectorized system-level simulator for 5G/6G radio access networks, in pure
Python.** It is built for radio-resource-management research, especially **schedulers**:
classic, QoS-aware, optimization-based and **deep-reinforcement-learning** (DDPG/TD3/SAC/PPO)
schedulers, all evaluated on 3GPP-style multi-cell scenarios. No MATLAB and no license
server. NumPy is the only heavy dependency.

[Português (pt-BR)](https://github.com/gtvkun/vektorran-open/blob/main/README.pt-BR.md) · [Documentation](https://gtvkun.github.io/vektorran-open/) · [Tutorials](https://gtvkun.github.io/vektorran-open/tutorials/) · [Catalog](https://gtvkun.github.io/vektorran-open/catalog/) · [Glossary](https://gtvkun.github.io/vektorran-open/glossary/)

> **Status: pre-alpha (0.1.0.dev0).** The APIs can still change. The large-scale channel
> passes the TR 38.901 §7.8.1 calibration against 3GPP R1-165974 (9 of 9 campaigns). The
> §7.8.2 full calibration against R1-165975 (UMa/UMi, 6 and 30 GHz) has been run: coupling
> gain, SIR, ASD, ZSD and the singular-value metrics pass, and the remaining DS/ASA/ZSA gaps are
> explained and documented ([validation](https://gtvkun.github.io/vektorran-open/validation/),
> [calibration reference](https://gtvkun.github.io/vektorran-open/calibration_reference/)).

## Why VektorRAN

* **Vectorized.** Cells, UEs and links are NumPy columns (struct-of-arrays). Every model works
  on all links and RBs at once, so a 57-cell, 570-UE TR 38.901 UMa network runs at about
  10–25 slots/s on one laptop core (see [benchmarks](https://gtvkun.github.io/vektorran-open/benchmarks/)).
* **Built for scheduler research.** Each slot exposes a typed `SlotContext` (CSI, rate per
  RB, EWMA throughput, buffers, HOL delay, QoS, HARQ state). You can use any `Allocation`,
  or pass only an *action* to the `score` / `weighted` schedulers (PF modulated by the
  agent). `begin_slot()` / `end_slot()` is the RL hook.
* **Catalog and inheritance.** Every model is a registered *component* with a card
  (parameters, units, references, status) and *contract tests*. You write a new scheduler by
  subclassing an existing one (`vektor new scheduler --from proportional_fair`). You write a
  new scenario by `extends:`-ing a catalog scenario and changing only what differs.
* **Reproducible.** There is one random stream per purpose, so all schedulers see the same
  deployment, channel and traffic (common random numbers). Every result stores the resolved
  config, the component versions, the seeds and the git hash.
* **Clean-room and Apache-2.0.** It is written from 3GPP/ITU documents and the literature.
  Every formula cites its source.

## Features (implemented)

| Area | Components |
|---|---|
| Deployment | TR 38.901 UMa / UMi / RMa / InH-Office (hex grid with wrap-around, indoor/floors, O2I), ITU-R M.2412 presets, PPP, explicit positions |
| Channel | TR 38.901 LOS probability (incl. spatially consistent), pathloss (incl. optional models), spatially correlated shadowing and coupled LSPs, TDL-A..E, CDL-A..E, full §7.5 stochastic cluster model, block/flat fading |
| Antennas / MIMO | 38.901 element and panel (tilt), SU-MIMO with the TS 38.214 Type I codebook (RI/PMI/CQI), MU-MIMO (SUS user selection), ZF / RZF / SVD precoders, LMMSE/ZF/MRC receivers |
| PHY | TS 38.214 CQI/MCS/TBS tables, MIESM/EESM link abstraction with BLER curves, OLLA link adaptation, NR HARQ (chase/IR, K1 delay), periodic and delayed CSI |
| MAC schedulers | 15 schedulers, see the table below |
| Traffic / QoS | full buffer, CBR, FTP model 3, VoIP, NGMN video, XR (TR 38.838), mixtures with 5QI (TS 23.501), RLC AM (ARQ), packet delays and PDB |
| Mobility / RRM | static, linear, random walk/direction, Gauss-Markov, CSV trajectories, max-RSRP association, A3 handover with L3 filter, TTT, RLF and MRO statistics |
| Metrics / output | throughput (mean, 5 %, 50 %, 95 %), Jain, SINR, BLER, handover; xarray/NetCDF and Parquet output with provenance |
| Tooling | `vektor` CLI (run, compare with confidence intervals, sweep, new, test, catalog), contract tests, plugin entry points |
| Extras | RL `[rl]` (Gymnasium / PettingZoo envs, SB3 training via `vektor rl`, CI-based evaluation, offline datasets, ONNX export `[onnx]`), graphical interface `[gui]` (`vektor gui`), MCP server for LLM clients `[mcp]` (`vektor mcp serve`), MILP reference scheduler `[optim]` |

### Schedulers

| name | rule | typical use |
|---|---|---|
| `round_robin` | longest-waiting eligible UE gets the slot | baseline |
| `proportional_fair` | r / R̄ (α, β exponents) | reference |
| `gpf`, `alpha_fair` | rᵅ / R̄ᵝ, α-fair utility gradient | fairness trade-off |
| `max_ci` | max rate | throughput upper bound |
| `bet` | blind equal throughput | max-min fairness |
| `mlwdf`, `exp_pf`, `exp_rule`, `log_rule` | delay-aware QoS rules | VoIP / video |
| `fls` | frame-level scheduler (RT quotas + PF) | QoS |
| `mu_sus` | MU-MIMO semi-orthogonal user selection on top of any scheduler | MIMO |
| `optim_milp_slot` | per-slot MILP (HiGHS), `[optim]` extra | upper-bound reference |
| `score` | PF modulated by external scores per UE or (UE, RB) | **DRL action** (DDPG/TD3/SAC) |
| `weighted` | log-linear metric of features with external weights | DRL / LLM tuning |

## Install

Python ≥ 3.10 (tested on 3.10–3.13, Linux / Windows / macOS). VektorRAN is not on PyPI yet
during pre-alpha, so install it from GitHub:

```bash
pip install "vektorran @ git+https://github.com/gtvkun/vektorran-open"            # core only
pip install "vektorran[rl,gui] @ git+https://github.com/gtvkun/vektorran-open"     # with extras
```

After the first release on PyPI the same is `pip install vektorran` / `pip install "vektorran[rl,gui]"`.

| extra | adds | for |
|---|---|---|
| *(core)* | numpy, scipy, pydantic, pyyaml, rich, typer, xarray | simulator, CLI, catalog, `csi_predictor/nn` (NumPy GRU) |
| `rl` | gymnasium, pettingzoo, stable-baselines3, torch | Gymnasium / PettingZoo envs, `vektor rl` |
| `onnx` | onnx, onnxruntime | ONNX export and the `onnx` scheduler |
| `gui` | panel | `vektor gui` |
| `mcp` | mcp | `vektor mcp serve` (LLM clients) |
| `optim` | cvxpy, highspy | `optim_milp_slot` reference scheduler |
| `io` | pandas, pyarrow, h5netcdf | Parquet / NetCDF output |
| `bler` | sionna | link-level BLER curves (heavy: TensorFlow) |
| `all` | every extra above except `bler` | |

For a CPU-only PyTorch (much smaller download), install it first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

To develop on VektorRAN itself:

```bash
git clone https://github.com/gtvkun/vektorran-open && cd vektorran-open
pip install -e ".[dev,all]"            # or ".[dev]" for the light core
pytest -q -m "not slow" -n auto        # slow tests: pytest -m slow
ruff check . && ruff format --check .
python scripts/gen_cards.py && mkdocs build --strict
```

## 30-second quickstart

```bash
vektor scenarios                                 # built-in scenarios
vektor run 3gpp_uma --slots 300                  # TR 38.901 UMa, 57 cells, 570 UEs
vektor compare --scenario 3gpp_uma --schedulers round_robin,proportional_fair,max_ci --slots 200 --seeds 3
vektor new scheduler --from proportional_fair --name my_sched --dir .
vektor rl train --scenario drl_fullbuffer --algo ddpg --steps 5000   # [rl]: DDPG vs RR/PF/Max C/I with CIs
vektor gui                                       # [gui]: browser interface
vektor mcp config                                # [mcp]: snippet for Claude Code / Desktop
```

```python
from vektorran import Simulator

sim = Simulator("3gpp_uma", seed=1, overrides={"mac.scheduler": "mlwdf"})
res = sim.run(300)                    # Results: .summary (dict), .dataset (xarray), .provenance
print(res.summary["mean_ue_tput_mbps"], res.summary["p5_ue_tput_mbps"])

# DRL hook: observe, decide, apply
sim = Simulator("drl_small")
ctx = sim.begin_slot()                # SlotContext: rate_rb_bps [U,B], avg_tput_bps [U], buffers, QoS...
report = sim.end_slot(sim.scheduler.allocate(ctx))   # or: sim.step(action=scores)
```

Next: the [tutorials](https://gtvkun.github.io/vektorran-open/tutorials/). They cover comparing schedulers, extending a
scenario, writing a scheduler, QoS, MIMO, mobility, calibration, RL schedulers and LLM
assistants over MCP. Each one has a runnable
script in [`examples/`](https://github.com/gtvkun/vektorran-open/tree/main/examples/).

## Documentation

The documentation is bilingual (English and Brazilian Portuguese, with a language switcher on the
site). `pip install -e ".[dev]" && mkdocs serve`, then open <http://127.0.0.1:8000> (Portuguese at
<http://127.0.0.1:8000/pt/>). The main pages are:
[getting started](https://gtvkun.github.io/vektorran-open/getting-started/), [tutorials](https://gtvkun.github.io/vektorran-open/tutorials/),
[how-to guides](https://gtvkun.github.io/vektorran-open/howto/), [extending](https://gtvkun.github.io/vektorran-open/extending/),
[interfaces](https://gtvkun.github.io/vektorran-open/INTERFACES/), [catalog](https://gtvkun.github.io/vektorran-open/catalog/), [FAQ](https://gtvkun.github.io/vektorran-open/faq/),
[glossary](https://gtvkun.github.io/vektorran-open/glossary/).

## Citing

If you use VektorRAN in academic work, please cite it. The metadata is in
[CITATION.cff](https://github.com/gtvkun/vektorran-open/blob/main/CITATION.cff), and GitHub shows a "Cite this repository" button. A Zenodo DOI per release will be added with the
first tagged version.

```bibtex
@software{vektorran,
  title   = {VektorRAN: an open-source vectorized system-level simulator for 5G/6G RANs},
  author  = {Domingos, Gustavo and {The VektorRAN contributors}},
  year    = {2026},
  version = {0.1.0.dev0},
  url     = {https://github.com/gtvkun/vektorran-open},
  license = {Apache-2.0}
}
```

## Contributing

Contributions are welcome: components, scenarios, calibration data and bug reports. Please
read [CONTRIBUTING.md](https://github.com/gtvkun/vektorran-open/blob/main/CONTRIBUTING.md) first, especially the **clean-room rule**: implement
only from standards and papers, and never copy from simulators with restrictive licenses.

## License

Apache License 2.0. See [LICENSE](https://github.com/gtvkun/vektorran-open/blob/main/LICENSE) and [NOTICE](https://github.com/gtvkun/vektorran-open/blob/main/NOTICE).
