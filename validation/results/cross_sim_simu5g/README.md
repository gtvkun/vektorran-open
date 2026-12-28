# Cross-simulator comparison with Simu5G: data / Comparação com o Simu5G: dados

Analysis: `docs/cross_sim_simu5g.md` (PT: `docs/cross_sim_simu5g.pt.md`). Scenario: 21-cell TR 38.901 UMa, 2 GHz,
52 RBs, 105 UEs at the same positions in both simulators, 6 drops x 2 s (0.2 s warm-up).

| file | content |
|---|---|
| `vr_<run>.csv` / `.json` | VektorRAN per-UE results / run summary (runtime), `scripts/cross_sim_simu5g.py run` |
| `simu5g_<config>.csv` | Simu5G 1.9.0 per-UE results, `scripts/cross_sim_simu5g.py parse` from the `opp_scavetool export -F CSV-R` scalar files |
| `compare_<config>.json` | percentiles, KS statistic and paired (same drop, UE and cell) differences, `compare --json --paired` |
| `cdf_<config>.png` | CDFs of the wideband SINR, received SINR, UE and cell throughput (the `PF_FLAT` one is `docs/assets/cross_sim_simu5g_pf_flat.png`) |
| `summary.json` | per pair: comparison, sum throughput per drop, mean first-transmission BLER |
| `simu5g_runtime.csv` | wall-clock seconds and peak RSS of every Simu5G run (WSL 2; `PF_DET`, `PF_ROBUST` and `MAXCI*` one at a time, the others 3 or 2 in parallel) |
| `case/` | `case.json` (the values filled into the templates) and `layout_drop<d>.csv` (gNB / UE positions of each drop; `vr_cell` = VektorRAN serving cell with random LOS / shadowing) |

Pairs (Simu5G config ↔ VektorRAN run): `PF_DET` ↔ `vr_pf_det` (all LOS, no shadowing, no fading, 0.5 s),
`PF_FLAT` ↔ `vr_pf_flat`, `PF` ↔ `vr_pf`, `PF_ROBUST` ↔ `vr_pf_subband`, `MAXCI_FLAT` ↔ `vr_maxci_flat`,
`DRR_FLAT` ↔ `vr_rr_flat`, `MAXCI_ROBUST` ↔ `vr_maxci_subband`, `DRR_ROBUST` ↔ `vr_rr_subband`. The Simu5G runs of
`PF_DET`, `PF_ROBUST`, `MAXCI_FLAT` and `MAXCI_ROBUST` use `harqProcesses = 16` (as VektorRAN); `PF_FLAT`, `PF`,
`DRR_FLAT` and `DRR_ROBUST` were run with the Simu5G default of 5 (with 16, the `PF_FLAT` throughput of drop 0
changes by 0.06 %; `PF` and `DRR*` are not used as throughput evidence).

Columns: `wb_sinr_db` (dB mean over the RBs of the per-RB SINR, averaged over the CQI reports), `rx_sinr_db` (dB
mean over the allocated RBs of the received TBs), `throughput_mbps` (MAC), `bler_1st`, `cell`, `x_m`, `y_m`;
VektorRAN adds `geometry_sinr_db`, `n_tb`, `mean_rb_per_tb` (and `mcs_mean`, the mean MCS of the first
transmissions, in the newer runs); Simu5G adds `cqi_mean`, `app_throughput_mbps`, `cell_ambiguous`, `vr_cell`
(VektorRAN cell of the UE with random LOS / shadowing; -1 for `PF_DET`, where the cells are compared with
`compare --paired` against `vr_pf_det.csv`).

PT-BR: Análise em `docs/cross_sim_simu5g.pt.md`. Cenário: UMa do TR 38.901 com 21 células, 2 GHz, 52 RBs, 105 UEs
nas mesmas posições nos dois simuladores, 6 realizações x 2 s (0,2 s de aquecimento). Os arquivos `vr_*` são do
VektorRAN (`run`), os `simu5g_*` do Simu5G 1.9.0 (`parse` dos escalares exportados), os `compare_*` e `summary.json`
são a comparação (percentis, KS, diferenças pareadas), `cdf_*.png` os gráficos, `simu5g_runtime.csv` os tempos e a
memória de cada execução do Simu5G, e `case/` os valores do caso e as posições de cada realização. Os pares e as
colunas estão descritos acima. As execuções do Simu5G de `PF_DET`, `PF_ROBUST`, `MAXCI_FLAT` e
`MAXCI_ROBUST` usam `harqProcesses = 16` (como o VektorRAN); `PF_FLAT`, `PF`, `DRR_FLAT` e `DRR_ROBUST` usaram o
padrão de 5 do Simu5G (com 16, a vazão de `PF_FLAT` da realização 0 muda 0,06 %; `PF` e `DRR*` não são usadas como
evidência de vazão). Em `simu5g_pf_det.csv`, `vr_cell` vale -1.
