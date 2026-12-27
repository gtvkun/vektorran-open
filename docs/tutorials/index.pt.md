# Tutoriais

Cada tutorial tem um script executável em [`examples/`](https://github.com/gtvkun/vektorran-open/tree/main/examples).
Todo script aceita a opção `--quick`, que roda uma versão reduzida em poucos segundos. A CI roda
essas versões rápidas (`tests/test_examples.py`). Os números destas páginas vêm das execuções
completas em um núcleo de notebook, semente 1, com o VektorRAN 0.1.0.dev0. Seus números devem
bater exatamente com a mesma versão e a mesma semente.

| # | Tutorial | Script | Execução completa |
|---|---|---|---|
| 1 | [Executar e comparar escalonadores](01-compare-schedulers.md) | `examples/01_compare_schedulers.py` | ~2 min |
| 2 | [Criar um cenário estendendo outro](02-extend-scenario.md) | `examples/02_extend_scenario/` | ~1 min |
| 3 | [Escrever um escalonador novo a partir do PF](03-new-scheduler.md) | `examples/03_new_scheduler/` | ~4 min |
| 4 | [Estudo de QoS: mistura de tráfego e CDF de atraso](04-qos-study.md) | `examples/04_qos/` | ~3 min |
| 5 | [Estudo de MIMO](05-mimo.md) | `examples/05_mimo_study.py` | ~1 min |
| 6 | [Mobilidade e handover](06-mobility-handover.md) | `examples/06_mobility_handover.py` | ~4 min |
| 7 | [Calibração contra o 3GPP](07-calibration.md) | `examples/07_calibration_plot.py` | ~20 s por campanha |
| 8 | [Escalonadores com aprendizado por reforço](08-rl.md) | `examples/rl/`, `vektor rl` | ~3 min (DDPG, 5000 passos) + ~3 min de avaliação |
| 9 | [Assistentes LLM e o servidor MCP](09-llm-mcp.md) | um cliente MCP (`vektor mcp serve`) | ~3 min (comparação com 5 sementes) |
| 10 | [Criar seu escalonador DRL do zero](10-drl-from-scratch.md) | `vektor new drl-scheduler` | ~2 min (execução rápida); horas para um treino de verdade |
| 11 | [Uplink (PUSCH): controle de potência e TDD](11-uplink.md) | `examples/11_uplink.py` | ~20 min (varredura de 13 pontos, 2 processos) |
| 12 | [Predição de CSI (AR, Kalman, GRU)](12-csi-prediction.md) | `examples/12_csi_prediction.py`, `vektor csi` | ~40 min (dataset + grade de avaliação, 2 processos) |
| 13 | [Superfícies inteligentes reconfiguráveis (RIS)](13-ris.md) | `6g_ris_uma`, `6g_ris_drl` | ~1 min (6 execuções de 300 slots) |
| 14 | [Redes não terrestres (NTN)](14-ntn.md) | `ntn_leo600`, `ntn_geo` | ~2 min |
| 15 | [Projeto assistido por LLM: escalonadores e recompensas evoluídos](15-llm-design.md) | `vektor llm` (mock offline) | ~1,5 min (evolução) + ~2 min (projeto de recompensa) |
| 16 | [Fatiamento da RAN](16-slicing.md) | `slicing_embb_urllc`, `drl_slicing` | ~3 min (4 execuções de 600 slots + 9 execuções de 300 slots) |
| 17 | [xApps no estilo O-RAN num RIC near-RT](17-oran-xapp.pt.md) | `examples/17_oran/`, `oran_slicing` | ~1,5 min (3 execuções de 2000 slots) + ~1 min (esqueleto de DRL) |

Rode cada script a partir da raiz do repositório (`python examples/...`) depois de
`pip install -e ".[dev]"`. Os gráficos precisam do matplotlib (`pip install matplotlib`).
