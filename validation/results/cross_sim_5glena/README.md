# Cross-simulator comparison with 5G-LENA: DenseA data

Per-UE mean downlink SINR of the predefined calibration scenario `DenseA` of the 5G-LENA example
`cttc-nr-3gpp-calibration-user` (TR 38.901 UMa, 4 GHz, 7 sites x 3 sectors without wrap-around, ISD 200 m,
10 UEs per sector, FDD 10 MHz at 15 kHz, round robin; 5G-LENA traffic preset `trafficScenario=0`, a 20 ms
burst per UE that then drains, i.e. not full buffer) and of its VektorRAN reproduction (full buffer). The
method, the configuration mapping and the results are in [docs/cross_sim_5glena.md](../../../docs/cross_sim_5glena.md).

Per-UE value: linear mean over the UE's received downlink transport blocks of the TB SINR (linear mean over its
data RBs), in dB.

## 5G-LENA files

Produced with ns-3.49 and the nr module tag `v5.4` (commit d69b728d), Release build (cmake + ninja), on
Ubuntu 26.04 under WSL2, with `scripts/5glena/run_densea.sh` (options
`--configurationType=calibrationConf --technology=NR --simulator=5GLENA --operationMode=FDD
--nrConfigurationScenario=DenseA --numRings=1 --ueNumPergNb=10 --trafficScenario=0`) and exported with
`scripts/5glena/export_sinr.py` (columns `run, cell, rnti, n_tb, mean_dl_sinr_db`; `run` = `RngRun`).

| file | 5G-LENA tree | runs | traffic generation |
|---|---|---|---|
| `lena_densea_asshipped.csv` | unmodified | 1 (RngRun 1) | 200 ms |
| `lena_densea_stock_sectorfix.csv` | change (a) only: sector orientation fix | 8 (RngRun 1-8) | 20 ms |
| `lena_densea_like4like.csv` | changes (a) + (b) 1x1 gNB ports + (c) boresight-relative CellScan grid | 8 (RngRun 1-8) | 20 ms |
| `lena_densea_like4like_saturated.csv` | like-for-like tree (a)+(b)+(c), with the example's traffic settings changed locally to a 5000-byte packet every 1 ms per UE (saturating; diagnostic campaign) | 8 (RngRun 1-8) | 20 ms |
| `lena_densea_like4like_plfreq.csv` | changes (a) + (b) + (c) + (d) pathloss model at the carrier frequency (the reference of the comparison) | 8 (RngRun 1-8) | 20 ms |

The four local changes are described in docs/cross_sim_5glena.md §4; no ns-3 / 5G-LENA source or patch is
distributed here. All files except `lena_densea_like4like_plfreq.csv` were produced without change (d), i.e.
with the pathloss of every link computed at 0.5 GHz. In the like-for-like runs every UE received at least 28 TBs
(saturated runs: 219; `plfreq` runs: 28).

## VektorRAN files

Written by `python scripts/cross_sim_5glena.py run ...` (columns `drop, seed, ue, cell, drop_cell, indoor,
height_m, n_tb, [geometry_sinr_db], mean_dl_sinr_db, [mean_dl_sinr_20ms_db], throughput_mbps`), 8 drops (seeds
1-8) x 1000 measured slots after 50 warm-up slots unless noted, on the cloverleaf site lattice
(`site_rotation_deg: 30`, ring-1 sites at 30/90/.../330 deg as in 5G-LENA); UEs that were never scheduled have an
empty (NaN) SINR. `log_*.txt` are the run logs (each campaign ran as 2- or 4-drop chunks in parallel,
concatenated).

The large-scale options of the script default to the ns-3 propagation-model choices (`--o2i-loss tr36873
--channel-site sector --sf-sigma ns3`, docs §2); these deviate from TR 38.901 on purpose, and the VektorRAN engine
defaults are unchanged. The files marked "38901" below were produced before these
options existed, i.e. with `--o2i-loss 38901 --channel-site site --sf-sigma 38901`.

| file | variant |
|---|---|
| `vektorran_densea_cellscan.csv` | `--beamforming cellscan` (32-beam cell scan through the TR 38.901 cluster channel), defaults |
| `vektorran_densea_mimo_dft.csv` | `--beamforming mimo_dft` (best of 128 oversampled DFT beams, same channel), defaults |
| `vektorran_densea_cellscan_38901.csv` | cellscan, 38901 (the previous reference file) |
| `vektorran_densea_cellscan_o2i36873.csv` | cellscan, `--o2i-loss tr36873 --channel-site site --sf-sigma 38901` (breakdown, docs §5.4) |
| `vektorran_densea_cellscan_sector.csv` | cellscan, `--o2i-loss tr36873 --channel-site sector --sf-sigma 38901` (breakdown, docs §5.4) |
| `vektorran_densea_mimo_dft_38901.csv` | mimo_dft, 38901 (the previous file) |
| `vektorran_densea.csv` | `--beamforming analog_grid` (beam gains from the LOS direction, TDL fading), 38901 |
| `vektorran_densea_maxrsrp.csv` | analog_grid with `--association max_rsrp`, 38901 |
| `vektorran_densea_o2i_indoorflag.csv` | analog_grid with `--o2i indoor_flag`, 38901 |
| `vektorran_densea_cellscan_topk_all.csv` | cellscan, `--top-k-cells all`, seeds 1-2, 38901 |
| `vektorran_densea_cellscan_antnorm_mean.csv` | cellscan, `--antenna-normalization mean`, seeds 1-2, 38901 |

---

**PT-BR.** Dados da comparação com o 5G-LENA no cenário `DenseA` (SINR média de DL por UE). Os arquivos `lena_*`
vêm do ns-3.49 + nr `v5.4` (commit d69b728d), gerados com `scripts/5glena/run_densea.sh` e exportados com
`scripts/5glena/export_sinr.py`, com o preset de tráfego `trafficScenario=0` (rajada de 20 ms por UE que depois se
esvazia; não é buffer cheio): `asshipped` = árvore sem modificação (1 execução, 200 ms de tráfego);
`stock_sectorfix` = só a correção (a) da orientação dos setores (8 execuções, 20 ms); `like4like` = correções (a),
(b) portas 1x1 no gNB e (c) grade do CellScan relativa ao apontamento (8 execuções, 20 ms);
`like4like_saturated` = a mesma árvore com as configurações de tráfego do exemplo mudadas localmente para um pacote
de 5000 bytes a cada 1 ms por UE (tráfego saturado; campanha de diagnóstico, 8 execuções);
`like4like_plfreq` = correções (a)–(c) mais (d) modelo de perda de percurso na frequência da portadora (8
execuções, 20 ms; é a referência da comparação). Todos os arquivos `lena_*`, exceto `like4like_plfreq`, foram
gerados sem a correção (d), isto é, com a perda de percurso de todo enlace calculada em 0,5 GHz. As mudanças estão
descritas em docs/cross_sim_5glena.pt.md §4; nenhum código ou patch do ns-3 / 5G-LENA é distribuído aqui. Os
arquivos `vektorran_*` vêm de `scripts/cross_sim_5glena.py` (8 drops x 1000 slots medidos, salvo indicação, buffer
cheio, na rede cloverleaf `site_rotation_deg: 30`), com as variantes da tabela acima. As opções de larga escala do
script têm como padrão as escolhas dos modelos de propagação do ns-3 (`--o2i-loss tr36873 --channel-site sector
--sf-sigma ns3`), que se afastam de propósito da TR 38.901; os padrões do motor do VektorRAN não mudam. Os arquivos
marcados "38901" foram gerados antes dessas opções existirem, isto é, com
`--o2i-loss 38901 --channel-site site --sf-sigma 38901`.
