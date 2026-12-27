# Tutorials

Each tutorial has a runnable script in [`examples/`](https://github.com/gtvkun/vektorran-open/tree/main/examples).
Every script takes a `--quick` flag that runs a reduced version in a few seconds. The CI runs
these quick versions (`tests/test_examples.py`). The numbers on these pages come from the
full runs on one laptop core, seed 1, with VektorRAN 0.1.0.dev0. Your numbers should match
exactly with the same version and seed.

| # | Tutorial | Script | Full run |
|---|---|---|---|
| 1 | [Run and compare schedulers](01-compare-schedulers.md) | `examples/01_compare_schedulers.py` | ~2 min |
| 2 | [Create a scenario by extending one](02-extend-scenario.md) | `examples/02_extend_scenario/` | ~1 min |
| 3 | [Write a new scheduler from PF](03-new-scheduler.md) | `examples/03_new_scheduler/` | ~4 min |
| 4 | [QoS study: traffic mix and delay CDF](04-qos-study.md) | `examples/04_qos/` | ~3 min |
| 5 | [MIMO study](05-mimo.md) | `examples/05_mimo_study.py` | ~1 min |
| 6 | [Mobility and handover](06-mobility-handover.md) | `examples/06_mobility_handover.py` | ~4 min |
| 7 | [Calibration against 3GPP](07-calibration.md) | `examples/07_calibration_plot.py` | ~20 s per campaign |
| 8 | [Reinforcement-learning schedulers](08-rl.md) | `examples/rl/`, `vektor rl` | ~3 min (DDPG, 5000 steps) + ~3 min evaluation |
| 9 | [LLM assistants and the MCP server](09-llm-mcp.md) | an MCP client (`vektor mcp serve`) | ~3 min (5-seed compare) |
| 10 | [Build your DRL scheduler from scratch](10-drl-from-scratch.md) | `vektor new drl-scheduler` | ~2 min (quick run); hours for a real training |
| 11 | [Uplink (PUSCH): power control and TDD](11-uplink.md) | `examples/11_uplink.py` | ~20 min (13-point sweep, 2 processes) |
| 12 | [CSI prediction (AR, Kalman, GRU)](12-csi-prediction.md) | `examples/12_csi_prediction.py`, `vektor csi` | ~40 min (dataset + evaluation grid, 2 processes) |
| 13 | [Reconfigurable intelligent surfaces (RIS)](13-ris.md) | `6g_ris_uma`, `6g_ris_drl` | ~1 min (6 runs of 300 slots) |
| 14 | [Non-terrestrial networks (NTN)](14-ntn.md) | `ntn_leo600`, `ntn_geo` | ~2 min |
| 15 | [LLM-assisted design: evolved schedulers and rewards](15-llm-design.md) | `vektor llm` (offline mock) | ~1.5 min (evolve) + ~2 min (reward design) |
| 16 | [RAN slicing](16-slicing.md) | `slicing_embb_urllc`, `drl_slicing` | ~3 min (4 runs of 600 slots + 9 runs of 300 slots) |
| 17 | [O-RAN-style xApps on a near-RT RIC](17-oran-xapp.md) | `examples/17_oran/`, `oran_slicing` | ~1.5 min (3 runs of 2000 slots) + ~1 min (DRL skeleton) |

Run every script from the repository root (`python examples/...`) after
`pip install -e ".[dev]"`. Plots need matplotlib (`pip install matplotlib`).
