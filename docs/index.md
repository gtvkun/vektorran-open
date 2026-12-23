# VektorRAN

<p>
  <a href="https://github.com/gtvkun/vektorran-open/actions/workflows/ci.yml"><img src="https://github.com/gtvkun/vektorran-open/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/gtvkun/vektorran-open/actions/workflows/docs.yml"><img src="https://github.com/gtvkun/vektorran-open/actions/workflows/docs.yml/badge.svg?branch=main" alt="docs"></a>
  <a href="https://github.com/gtvkun/vektorran-open/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.10-3.13">
  <a href="https://github.com/gtvkun/vektorran-open"><img src="https://img.shields.io/badge/GitHub-gtvkun%2Fvektorran--open-black" alt="GitHub"></a>
  <!-- Uncomment after the first PyPI release / Zenodo DOI (see RELEASING.md):
  <a href="https://pypi.org/project/vektorran/"><img src="https://img.shields.io/pypi/v/vektorran" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg" alt="DOI"></a>
  -->
</p>

!!! warning "Under construction"
    VektorRAN is a work in progress (pre-alpha). APIs, defaults, results and
    documentation change often, and several models are still being validated.

VektorRAN is an open-source (Apache-2.0) **system-level simulator for 5G/6G radio access
networks**, written in Python. It is built for radio-resource-management research,
especially **scheduling** with classic, QoS-aware, optimization and
deep-reinforcement-learning methods.

* **Vectorized.** Cells, UEs and links are NumPy columns (struct-of-arrays). Every model
  works on all links and RBs at once.
* **Everything is a catalog component.** Each component has a *card* and *contract tests*.
  You derive new components by inheritance (`vektor new ... --from ...`).
* **Typed, inheritable scenarios.** Scenarios are YAML validated by pydantic, and
  `extends:` lets one scenario inherit from another.
* **Step-by-step engine.** It has `reset` / `step` / `run`, and `begin_slot` / `end_slot`
  for RL agents.
* **Reproducible.** There is one random stream per purpose, so different schedulers see the
  same random numbers. Every result stores its full provenance.

!!! warning "Pre-alpha"
    The APIs can still change. The large-scale channel passes the TR 38.901 §7.8.1
    calibration ([calibration reference](calibration_reference.md)). The full system-level
    calibration is pending. The RL, GUI and MCP extras are under active development.

## Install

Python ≥ 3.10 (tested on 3.10–3.13, Linux / Windows / macOS). Until the first release is on
PyPI, install from GitHub:

```bash
pip install "vektorran @ git+https://github.com/gtvkun/vektorran-open"            # core only
pip install "vektorran[rl,gui] @ git+https://github.com/gtvkun/vektorran-open"     # with extras
```

After the release on PyPI the same is `pip install vektorran` / `pip install "vektorran[rl,gui]"`.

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

To develop on VektorRAN itself, see the
[contributing guide](https://github.com/gtvkun/vektorran-open/blob/main/CONTRIBUTING.md). What
changed in each version is in the [release notes](release-notes.md).

## Where to start

| I want to... | Go to |
|---|---|
| install and run a first scenario | [Getting started](getting-started.md) |
| compare schedulers on a 3GPP scenario | [Tutorial 1](tutorials/01-compare-schedulers.md) |
| build my own scenario | [Tutorial 2](tutorials/02-extend-scenario.md) |
| write a new scheduler | [Tutorial 3](tutorials/03-new-scheduler.md), [How-to: add a component](howto/add-component.md) |
| study QoS, MIMO or mobility | [Tutorials 4–6](tutorials/index.md) |
| check the models against 3GPP | [Tutorial 7](tutorials/07-calibration.md), [Calibration reference](calibration_reference.md) |
| train a DRL scheduler | [Tutorial 8](tutorials/08-rl.md) |
| ship components in my own package | [How-to: plugins](howto/plugins.md) |
| analyse results | [How-to: xarray analysis](howto/analyze-results.md) |
| know what is implemented and how fast it is | [Catalog](catalog/index.md), [Benchmarks](benchmarks.md), [FAQ](faq.md) |

The design is described in [Architecture](ARCHITECTURE.md) and
[Interfaces](INTERFACES.md). The [Specs](specs/antenna.md) section has the
standard-by-standard implementation notes. The whole site is available in English and
Brazilian Portuguese (language switcher in the header); the [glossary](glossary.md) lists the
terms used in both languages.
