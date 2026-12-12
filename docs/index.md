# VektorRAN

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
