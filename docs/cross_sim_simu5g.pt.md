# Comparação entre simuladores com o Simu5G (TR 38.901 UMa, 21 células)

Esta página compara o VektorRAN com um segundo simulador sistêmico independente e de código aberto, o Simu5G 1.9.0
(um modelo do 5G NR em OMNeT++ / INET, LGPL), num cenário que ambos conseguem representar: uma implantação Urban
Macro do TR 38.901 com 21 células, em 2 GHz e 10 MHz (52 RBs) por célula, cinco UEs estáticos por setor **nas
mesmas posições nos dois simuladores**, o mesmo diagrama de antena e o mesmo balanço de enlace. Comparam-se três
grandezas por UE ao longo de 6 realizações (630 UEs): a SINR de banda larga no enlace de descida, a SINR dos blocos
de transporte recebidos e a vazão de MAC, com escalonamento proportional fair, max-C/I e round robin.

**Resposta curta.** Com as mesmas posições e um canal determinístico (todo enlace LOS, sem sombreamento, sem
desvanecimento), os dois simuladores dão a mesma SINR por UE, com diferença de até 0,0004 dB nos 630 UEs, e as
mesmas células servidoras: a perda de percurso UMa do TR 38.901, o diagrama de antena, o ruído e a soma da
interferência coincidem exatamente. Com estados LOS e sombreamento aleatórios (sorteados de forma independente por
cada simulador), as CDFs da SINR coincidem dentro de 0,1 a 1,1 dB (KS D = 0,079), cerca da variação entre conjuntos
de 6 realizações de um mesmo simulador; com desvanecimento de Jakes por RB, dentro de 0,3 a 0,7 dB (KS D = 0,051,
p = 0,38). A vazão difere pela abstração de enlace: sem desvanecimento, o VektorRAN entrega 18 % mais com
proportional fair (KS D = 0,22) e 11 % mais com max-C/I; com desvanecimento e um CQI para a banda, o modelo de erro
do Simu5G (produto das BLERs por RB) faz quase toda primeira transmissão falhar, e sua vazão cai para um quarto da
do VektorRAN. O deficit round robin do Simu5G serve apenas algumas centenas de bytes por UE e TTI com estas
configurações e não é comparável. Nenhuma mudança no motor do VektorRAN foi necessária.

## 1. Objetivo e escopo

A comparação com o 5G-LENA ([Entre simuladores (5G-LENA)](cross_sim_5glena.pt.md)) verifica a SINR num cenário
denso em 4 GHz com canal estocástico 3D. O Simu5G modela o canal de rádio com outro nível de detalhe (perda de
percurso, estado LOS, sombreamento log-normal e um ganho de desvanecimento rápido de Jakes por RB, sem canal
espacial) e tem abstração de enlace, AMC e escalonadores próprios; por isso testa outras partes do VektorRAN: o
modelo de larga escala, a contabilidade da SINR com interferência em carga plena e o modo como a adaptação de
enlace e o escalonamento convertem SINR em vazão. Todos os scripts e modelos de configuração estão neste
repositório; nada do Simu5G é redistribuído.

## 2. Configuração

| item | valor |
|---|---|
| simuladores | VektorRAN (este repositório); Simu5G 1.9.0 sobre OMNeT++ 6.5.0 e INET 4.7.0, Cmdenv, WSL 2 (Ubuntu) |
| lado VektorRAN | `scripts/cross_sim_simu5g.py run` (cenário de catálogo `3gpp_uma` com sobrescritas) |
| lado Simu5G | `scripts/cross_sim_simu5g.py gen` grava o caso (rede `VrHexNetwork.ned`, um ini por realização a partir de `validation/reference/simu5g/base.ini`), `run_cases.sh` o executa e `parse` lê os escalares exportados |
| comparação | `scripts/cross_sim_simu5g.py compare`: percentis 5/10/50/90/95, média e a estatística de Kolmogorov-Smirnov de duas amostras dos valores por UE de todas as realizações |
| realizações | 6 (sementes 1–6 do VektorRAN, `seed-set` 0–5 do Simu5G), 105 UEs cada |
| duração | 2 s por realização, dos quais os primeiros 0,2 s são aquecimento (VektorRAN: 2000 slots, 200 de aquecimento) |
| dados | `validation/results/cross_sim_simu5g/` (CSVs por UE dos dois simuladores, JSONs da comparação, gráficos de CDF) |

Comandos de reprodução e versões: `validation/reference/simu5g/README.md`.

### Grandezas

* **SINR de banda larga** (`wb_sinr_db`): a média em dB, sobre os 52 RBs, da SINR por RB com todas as células
  transmitindo, promediada sobre os relatórios de CQI do UE. Simu5G: `measuredSinrDl:mean` do receptor do UE
  (calculada junto com o CQI, a cada 6 ms, contra a interferência de todos os outros gNBs). VektorRAN: a mesma
  média em dB da SINR por RB com todas as células ativas, amostrada a cada 6 slots.
* **SINR recebida** (`rx_sinr_db`): a média em dB sobre os RBs alocados de um bloco de transporte recebido,
  promediada sobre os TBs. Simu5G: `rcvdSinrDl:mean`. VektorRAN: o mesmo sobre os RBs de cada TB escalonado.
* **Vazão** (`throughput_mbps`): bytes de MAC entregues à camada superior após o aquecimento, divididos pelo tempo
  medido. Simu5G: `sentPacketToUpperLayer:sum(packetBytes)` do MAC do UE; VektorRAN: os bits servidos do relatório
  de slot. Compara-se também a soma por célula (`cell_throughput_mbps`).
* **BLER da primeira transmissão** (`bler_1st`): Simu5G `harqErrorRate_1st_Dl:mean`; VektorRAN: NACKs sobre as
  primeiras transmissões.

Usa-se nos dois lados a média de valores em dB porque é isso que o Simu5G registra; ela é menor que o valor em dB
da média linear.

## 3. Mapeamento de parâmetros

Situação: **igual** = mesmo modelo e valores; **parcial** = mesma intenção, detalhe de implementação diferente;
**diferente** = outro modelo.

| grandeza | configuração no Simu5G | configuração no VektorRAN | situação |
|---|---|---|---|
| leiaute | 21 `gNodeB` nas posições gravadas por `gen` (7 sítios x 3 setores, ISD 500 m, altura 25 m), as células de um sítio compartilham `site`, `txAngle` = apontamento 30/150/270° | `deployment: hex_38901`, `n_rings: 1`, `isd_m: 500`, `h_bs_m: 25`, sem wrap-around | igual |
| UEs | 105 `NrUe` nas posições do VektorRAN para a realização, 1,5 m, externos; `LinearMobility` a 1 mm/s (a estatística `distance` só é registrada numa atualização de mobilidade), ou seja, no máximo 2 mm de deriva | 5 UEs por setor, `ue_drop: per_cell`, distância 2D mínima de 35 m, `h_ut_m: 1.5`, `indoor_ratio: 0`, estáticos | igual |
| portadora | numerologia 0, 2 GHz, 52 RBs | `numerology: 0`, `fc_ghz: 2`, `bandwidth_mhz: 10` (52 RBs) | igual |
| perda de percurso / LOS | modelo de canal `Tr38901`, `URBAN_MACROCELL`, `dynamicLos = true` (o padrão é todo enlace NLOS) | `pathloss: tr38901`, `los: tr38901` (UMa) | igual |
| estado LOS e sombreamento | sorteados por sítio e UE (compartilhados pelos setores de um sítio), i.i.d. entre enlaces, σ 4 / 6 dB | `shadowing: iid` (por sítio e UE), σ 4 / 6 dB | igual, realizações diferentes |
| antena da BS | `ANISOTROPIC`: horizontal 12(φ/65°)² e vertical 12((θ−90°)/65°)² dB, cada uma limitada a 30 dB, soma limitada a 30 dB, sem inclinação, ganho 8 dBi (o padrão é 18 dBi) | `antenna: tr38901_element`, 65° / 65°, SLA 30 dB, A_max 30 dB, 8 dBi, `mech_downtilt_deg: 0` | igual |
| antena / perdas do UE | 0 dBi, `cableLoss = 0` (o padrão é 2 dB), figura de ruído 7 dB | isotrópica, sem perdas, `ue_noise_figure_db: 7` | igual |
| potência de transmissão | `eNodeBTxPower = 46dBm`, dividida igualmente entre os RBs | `bs_tx_power_dbm: 46` / 52 RBs | igual |
| ruído | `thermalNoise` fixado em −174 dBm/Hz sobre 52 x 180 kHz = −104,29 dBm (o padrão é −104,5 dBm), mais a figura de ruído | −174 dBm/Hz + 10 log10(180 kHz) + NF por RB | igual |
| interferência | `downlinkInterference = true`: todo outro gNB que transmite no RB (todos, quando toda célula tem fila e usa a banda inteira), só perda de percurso + sombreamento | toda célula em todo RB | igual em `PF*` / `MAXCI*` com `AVG_CQI`; parcial nos demais casos (§5.3, §5.5) |
| desvanecimento rápido | Jakes, 6 percursos, um ganho por RB e enlace, congelado em velocidade nula; os interferentes não sofrem desvanecimento | componente local do script `cross_sim_serving_rb_iid`: o mesmo ganho de 6 fasores por RB, sorteado uma vez, só no enlace servidor; interferentes sem desvanecimento | igual (execuções `*`); `_FLAT` / `--fading none`: sem desvanecimento nos dois lados |
| associação | maior potência recebida no início (`dynamicCellAssociation`), sem handover | `rrm.association: max_rx_power` | igual, mas as realizações do sombreamento diferem, e 35–37 % dos UEs são servidos por outra célula |
| realimentação de CQI | a cada 6 ms, atraso de 1 ms, todas as bandas; `pilotMode = AVG_CQI` (um CQI para a banda toda) ou `ROBUST_CQI` (o padrão: a média inteira dos CQIs por banda, e só as bandas iguais ou acima dela podem ser usadas) | `phy.csi: cqi`, período 6, atraso 1, `report_subband: false` (banda larga), ou `true` para a comparação `ROBUST` | parcial |
| tabelas de MCS / CQI | AMC do NR, tabelas 256QAM | `cqi_table: 2`, `mcs_table: 2` | igual |
| abstração de enlace | curvas de BLER do LTE por CQI, as BLERs por RB multiplicadas sobre os RBs alocados, CQI escolhido para BLER 0,01 | SINR efetiva MIESM sobre o TB, tabelas do NR, OLLA visando BLER 0,1 na primeira transmissão | **diferente** |
| HARQ | 5 processos, até 3 retransmissões; a BLER de uma retransmissão é a da primeira transmissão x 0,2 por retransmissão | HARQ do NR com redundância incremental, até 4 transmissões | diferente |
| PF | `LtePf`: métrica = bytes por bloco / taxa passada, o melhor UE recebe todos os seus blocos utilizáveis; `pfAlpha = 0.01` (média sobre ~100 TTIs; o padrão 0,95 fica próximo do max-C/I) | `proportional_fair`, `tc_slots: 100` | parcial |
| max-C/I, RR | `MAXCI`, `DRR` (deficit round robin) | `max_ci`, `round_robin` | parcial |
| tráfego | CBR, 4000 B a cada 1,07 ms (30 Mbit/s por UE; 60 Mbit/s nas configs `MAXCI*`), nunca atingido: todo UE permanece com fila | `traffic: full_buffer` | parcial |

Mudanças no VektorRAN para esta comparação: **nenhuma** no motor. O desvanecimento do enlace servidor é um
componente registrado pelo próprio script; todas as demais configurações são opções já existentes.

## 4. Configurações

| config do Simu5G | execução do VektorRAN | o que testa |
|---|---|---|
| `PF_DET` | `--deterministic` (`los: always_los`, `shadowing: none`, sem desvanecimento) | só o balanço de enlace: o mesmo canal nos dois lados, comparado UE a UE |
| `PF_FLAT`, `MAXCI_FLAT`, `DRR_FLAT` | `--fading none` | modelo de larga escala e SINR com LOS / sombreamento aleatórios; um CQI para a banda |
| `PF` | `--fading jakes6` | o mesmo mais desvanecimento rápido por RB; um CQI para a banda |
| `PF_ROBUST`, `MAXCI_ROBUST`, `DRR_ROBUST` | `--fading jakes6 --subband` | a seleção de bandas padrão do Simu5G contra o CQI por sub-banda do VektorRAN |

## 5. Resultados

Todos os números: 6 realizações x 105 UEs (630 UEs, 126 amostras de célula), valores por UE após o aquecimento.
"S5G / VR" = Simu5G / VektorRAN; KS D é a estatística de Kolmogorov-Smirnov de duas amostras, com seu p-valor
assintótico. Os CSVs por UE, os JSONs da comparação (`compare_<config>.json`, com as diferenças pareadas) e os
gráficos de CDF estão em `validation/results/cross_sim_simu5g/`.

### 5.1 Balanço de enlace determinístico (`PF_DET`)

Todo enlace LOS, sem sombreamento e sem desvanecimento rápido: os dois simuladores veem o mesmo canal, e os UEs
podem ser comparados um a um. Os 630 UEs são servidos pela mesma célula nos dois simuladores, e a SINR de banda
larga por UE coincide em **0,0004 dB** (o arredondamento dos arquivos CSV) para todo UE: a perda de percurso LOS
UMa do TR 38.901, o diagrama de antena, a geometria 3D, o ruído e a soma da interferência em carga plena são os
mesmos. A vazão dos mesmos UEs difere apenas pela abstração de enlace: o VektorRAN fica 0,38 Mbit/s acima em média
(razão mediana por UE de 1,29), com BLER média da primeira transmissão de 0,092 no Simu5G e 0,086 no VektorRAN,
obtidas de modos diferentes (Simu5G: 0 para a maioria dos UEs e até 0,76 na borda da célula; VektorRAN: 0,03 a
0,12 para todo UE, via OLLA).

### 5.2 LOS e sombreamento aleatórios, sem desvanecimento rápido (`PF_FLAT`)

![CDF da SINR de banda larga, da SINR recebida e da vazão por UE e por célula (PF_FLAT)](assets/cross_sim_simu5g_pf_flat.png)

Os estados LOS e o sombreamento são sorteados de forma independente por cada simulador, então a comparação é
distribucional; 37 % dos UEs ficam em outra célula. As CDFs da SINR coincidem dentro de 0,1 a 0,2 dB em p90 / p95
e dentro de 0,7 a 1,1 dB de p5 a p50 (KS D = 0,079, p = 0,036). A própria amostra de 6 realizações varia nessa
ordem: quatro outros conjuntos de 6 realizações do VektorRAN (sementes 101, 201, 301, 401) dão medianas de 7,1 a
7,7 dB e médias de 8,7 a 9,1 dB, contra 7,95 / 9,41 dB das sementes 1 a 6 usadas aqui e 6,87 / 8,61 dB do Simu5G.
A diferença restante é, portanto, de cerca de 0,3 a 0,6 dB, no limite da variação amostral. O VektorRAN entrega
18 % mais vazão (média de 3,75 contra 3,17 Mbit/s por UE, 394 contra 333 Mbit/s por realização), sobretudo na
metade inferior das células (p5 por célula 9,1 contra 5,2 Mbit/s, p95 igual): o Simu5G escolhe o CQI para BLER
0,01 e atinge BLER média de 0,049 na primeira transmissão, enquanto o OLLA do VektorRAN visa 0,1 (atinge 0,093).

### 5.3 Com desvanecimento rápido (`PF`, `PF_ROBUST`)

**SINR.** Com um ganho de Jakes por RB no enlace servidor, a SINR de banda larga (média em dB sobre os RBs)
coincide em 0,3 a 0,7 dB em todo percentil (KS D = 0,051, p = 0,38): a média em dB de um ganho de Jakes de 6
fasores é a mesma nos dois.

**Vazão com um CQI para a banda (`PF`).** O Simu5G colapsa: BLER da primeira transmissão de 0,996, 85 Mbit/s por
realização contra 322 Mbit/s no VektorRAN. O Simu5G atribui a um TB o produto das probabilidades de sucesso por RB
das curvas do LTE no CQI da banda inteira; com 52 RBs sob desvanecimento independente, algum RB está sempre num
vale profundo, de modo que a primeira transmissão quase sempre falha e os dados só passam nas retransmissões (cuja
BLER é reduzida por 0,2 a cada retransmissão). O VektorRAN mapeia as SINRs por RB numa SINR efetiva (MIESM), que é
a abstração usual em nível de sistema para um TB espalhado num canal seletivo em frequência. Trata-se de uma
propriedade do modelo de erro do Simu5G nesta configuração, não de uma diferença de canal.

**Seleção de bandas padrão do Simu5G (`PF_ROBUST` contra o CQI por sub-banda do VektorRAN).** O Simu5G restringe
um UE às bandas iguais ou acima do seu CQI médio e deixa blocos sem uso, então suas células não ficam em carga
plena. O Simu5G considera interferentes num RB apenas as células que transmitiram nele (sua SINR de banda larga em
`DRR_FLAT`, §5.5, chega a 54 dB), de modo que a mediana da sua SINR de banda larga fica 1,9 dB acima do valor de
`PF`, enquanto a SINR de banda larga do VektorRAN é, por definição, a de carga plena. A SINR recebida coincide
dentro de −1,6 a +1,7 dB (KS D = 0,076, p = 0,05); 23 UEs do Simu5G nunca receberam um TB. Vazão: 223 contra
380 Mbit/s por realização, BLER do Simu5G de 0,23 (de 0 a 0,99 entre UEs) contra 0,10.

### 5.4 Max-C/I (`MAXCI_FLAT`)

Mesma amostra de SINR que `PF_FLAT` (os sorteios do Simu5G dependem só da semente da realização). A vazão por
célula é próxima na mediana (36,2 contra 37,9 Mbit/s) e o VektorRAN fica 11 % acima no total (751 contra
676 Mbit/s por realização). Nos dois, a maioria dos UEs não recebe nada (p50 = 0), mas o VektorRAN serve
exatamente um UE por célula (126 de 630) e o Simu5G cerca de dois (282 de 630), de modo que a SINR recebida é 6 dB
menor na mediana no Simu5G (14,6 contra 20,9 dB). Por que o Simu5G dá blocos a um segundo UE enquanto o melhor
ainda tem fila não foi investigado (candidatos: o limite de processos HARQ, a segmentação das SDUs de 4000 bytes).

### 5.5 Round robin (`DRR_FLAT`, `DRR_ROBUST`)

Não comparável. O escalonador DRR do Simu5G serve apenas algumas centenas de bytes por UE e TTI com estas
configurações (seu quantum é derivado de valores internos fixos, não de um parâmetro do ini): 0,67 Mbit/s por UE e
70 Mbit/s por realização contra 394 Mbit/s no VektorRAN. A maioria dos RBs fica vazia, então a SINR de banda larga
medida fica próxima do valor sem interferência (mediana de 26,8 dB, até 54 dB), o CQI é otimista para os TTIs em
que os vizinhos transmitem e a BLER chega a 0,47. O `round_robin` do VektorRAN dá a banda inteira a um UE por
slot, em rodízio. `DRR_ROBUST` se comporta do mesmo modo (61 contra 322 Mbit/s por realização, BLER do Simu5G de
0,73).

### 5.6 Todas as configurações

Percentis e média dos valores por UE (por célula em `cell_throughput_mbps`), em dB ou Mbit/s.

| config do Simu5G | execução do VektorRAN | métrica | p5 S5G / VR | p50 S5G / VR | p95 S5G / VR | média S5G / VR | KS D (p) |
|---|---|---|---|---|---|---|---|
| `PF_FLAT` | `vr_pf_flat` | wb_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `PF_FLAT` | `vr_pf_flat` | rx_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `PF_FLAT` | `vr_pf_flat` | throughput_mbps | 0.23 / 0.55 | 1.93 / 2.64 | 9.23 / 10.34 | 3.17 / 3.75 | 0.219 (9.7e-14) |
| `PF_FLAT` | `vr_pf_flat` | cell_throughput_mbps | 5.16 / 9.08 | 14.87 / 18.33 | 31.26 / 31.05 | 15.86 / 18.77 | 0.222 (0.0032) |
| `PF` | `vr_pf` | wb_sinr_db | -3.87 / -3.38 | 5.24 / 5.53 | 22.17 / 22.75 | 6.50 / 7.07 | 0.051 (0.38) |
| `PF` | `vr_pf` | rx_sinr_db | -3.87 / -3.38 | 5.24 / 5.53 | 22.17 / 22.75 | 6.50 / 7.07 | 0.051 (0.38) |
| `PF` | `vr_pf` | throughput_mbps | 0.00 / 0.43 | 0.28 / 2.15 | 3.29 / 8.72 | 0.81 / 3.06 | 0.495 (1.7e-68) |
| `PF` | `vr_pf` | cell_throughput_mbps | 0.51 / 7.16 | 3.39 / 14.75 | 9.07 / 25.41 | 4.04 / 15.31 | 0.833 (1e-39) |
| `PF_ROBUST` | `vr_pf_subband` | wb_sinr_db | -2.95 / -3.38 | 7.15 / 5.53 | 23.84 / 22.75 | 8.31 / 7.07 | 0.067 (0.12) |
| `PF_ROBUST` | `vr_pf_subband` | rx_sinr_db | -2.15 / -1.20 | 9.72 / 8.12 | 25.56 / 24.36 | 10.44 / 9.46 | 0.076 (0.051) |
| `PF_ROBUST` | `vr_pf_subband` | throughput_mbps | 0.04 / 0.56 | 1.16 / 2.64 | 6.91 / 10.04 | 2.12 / 3.62 | 0.337 (7.5e-32) |
| `PF_ROBUST` | `vr_pf_subband` | cell_throughput_mbps | 3.67 / 8.99 | 10.08 / 17.43 | 20.10 / 28.92 | 10.62 / 18.11 | 0.516 (1.8e-15) |
| `MAXCI_FLAT` | `vr_maxci_flat` | wb_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `MAXCI_FLAT` | `vr_maxci_flat` | rx_sinr_db | 2.56 / 9.39 | 14.65 / 20.94 | 25.73 / 26.23 | 14.61 / 19.53 | 0.299 (2.2e-07) |
| `MAXCI_FLAT` | `vr_maxci_flat` | throughput_mbps | 0.00 / 0.00 | 0.00 / 0.00 | 38.49 / 44.51 | 6.44 / 7.16 | 0.248 (1.9e-17) |
| `MAXCI_FLAT` | `vr_maxci_flat` | cell_throughput_mbps | 10.88 / 16.07 | 36.20 / 37.89 | 46.19 / 51.22 | 32.19 / 35.78 | 0.230 (0.002) |
| `DRR_FLAT` | `vr_rr_flat` | wb_sinr_db | 1.04 / -1.13 | 26.75 / 7.95 | 54.20 / 25.16 | 26.45 / 9.41 | 0.516 (2.8e-74) |
| `DRR_FLAT` | `vr_rr_flat` | rx_sinr_db | 0.23 / -1.13 | 10.32 / 7.95 | 27.10 / 25.16 | 11.84 / 9.41 | 0.111 (0.00075) |
| `DRR_FLAT` | `vr_rr_flat` | throughput_mbps | 0.47 / 0.56 | 0.61 / 2.67 | 1.05 / 10.29 | 0.67 / 3.75 | 0.811 (5.3e-183) |
| `DRR_FLAT` | `vr_rr_flat` | cell_throughput_mbps | 1.64 / 9.08 | 3.16 / 18.15 | 5.29 / 30.99 | 3.34 / 18.76 | 0.984 (3.2e-55) |
| `DRR_ROBUST` | `vr_rr_subband` | wb_sinr_db | 15.64 / -3.38 | 28.09 / 5.53 | 50.02 / 22.75 | 29.97 / 7.07 | 0.781 (1.1e-169) |
| `DRR_ROBUST` | `vr_rr_subband` | rx_sinr_db | -0.13 / -3.38 | 11.05 / 5.53 | 36.32 / 22.75 | 13.36 / 7.07 | 0.246 (3.2e-17) |
| `DRR_ROBUST` | `vr_rr_subband` | throughput_mbps | 0.47 / 0.44 | 0.53 / 2.16 | 0.84 / 8.68 | 0.58 / 3.06 | 0.741 (6.5e-153) |
| `DRR_ROBUST` | `vr_rr_subband` | cell_throughput_mbps | 1.46 / 7.20 | 2.68 / 14.73 | 5.16 / 25.37 | 2.90 / 15.32 | 0.952 (9.5e-52) |
| `PF_DET` | `vr_pf_det` | wb_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | rx_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | throughput_mbps | 0.25 / 0.47 | 1.36 / 1.56 | 5.35 / 5.58 | 1.87 / 2.25 | 0.306 (1.8e-26) |
| `PF_DET` | `vr_pf_det` | cell_throughput_mbps | 2.36 / 4.60 | 8.32 / 10.15 | 20.40 / 21.28 | 9.35 / 11.23 | 0.198 (0.012) |

| config do Simu5G | execução do VektorRAN | vazão somada por realização S5G / VR [Mbit/s] | BLER média da 1ª transmissão S5G / VR |
|---|---|---|---|
| `PF_FLAT` | `vr_pf_flat` | 333.1 / 394.1 | 0.049 / 0.093 |
| `PF` | `vr_pf` | 84.8 / 321.5 | 0.996 / 0.099 |
| `PF_ROBUST` | `vr_pf_subband` | 223.0 / 380.2 | 0.234 / 0.100 |
| `MAXCI_FLAT` | `vr_maxci_flat` | 675.9 / 751.4 | 0.011 / 0.076 |
| `DRR_FLAT` | `vr_rr_flat` | 70.1 / 393.9 | 0.472 / 0.092 |
| `DRR_ROBUST` | `vr_rr_subband` | 61.0 / 321.7 | 0.729 / 0.098 |
| `PF_DET` | `vr_pf_det` | 196.3 / 235.7 | 0.092 / 0.086 |

### 5.7 Tempo de execução

Simu5G (Cmdenv, modo expresso, 3 execuções em paralelo numa VM WSL 2 de 3,7 GB, num host sob pressão de memória;
portanto, limites superiores): 180 a 300 s por realização de 2 s em `PF*` / `DRR*` (90 a 150 s por segundo
simulado), 960 s em `MAXCI_FLAT` (as filas dos fluxos CBR de 60 Mbit/s crescem sem limite; 1,2 GB por execução),
39 s na realização de 0,5 s de `PF_DET`; de 350 a 1190 MB por execução. VektorRAN (um processo no host Windows,
backend NumPy): 8,6 a 11,5 s por segundo simulado (17 a 23 s por realização), mais 4 s de construção. Os tempos
por execução estão em `simu5g_runtime.csv` e `vr_<execução>.json`.

## 6. Diferenças que permanecem

| diferença | efeito aqui |
|---|---|
| abstração de enlace (curvas de BLER do LTE, produto das BLERs por RB, CQI para BLER 0,01; MIESM + OLLA 0,1) | +18 % de vazão no VektorRAN sem desvanecimento; o Simu5G colapsa com desvanecimento e CQI de banda larga (§5.3) |
| HARQ (5 processos, BLER x 0,2 por retransmissão; IR do NR, 4 transmissões) | parte da diferença de vazão; não separada |
| interferência das células que transmitem no RB (Simu5G) contra toda célula em todo RB (SINR de banda larga do VektorRAN) | idênticas quando todas as células têm fila e usam a banda inteira (`PF*`, `MAXCI*` com `AVG_CQI`); diferem em `ROBUST` e `DRR` |
| realizações independentes de LOS / sombreamento | comparação apenas distribucional; 35 a 37 % dos UEs em outra célula |
| o max-C/I serve ~2 UEs por célula no Simu5G e 1 no VektorRAN | SINR recebida 6 dB menor no Simu5G |
| quantum do DRR (Simu5G) | round robin não comparável |
| CBR de 30 / 60 Mbit/s (Simu5G) contra fila cheia | nenhum nas taxas (nenhum UE atinge 90 % da taxa oferecida); a memória e o tempo do Simu5G crescem com as filas |
| deriva de 1 mm/s dos UEs (Simu5G) | nenhum (≤ 2 mm) |

## 7. Limitações

* 6 realizações; a variação amostral da mediana da SINR entre conjuntos de 6 realizações é de cerca de 0,8 dB
  (§5.2).
* `MAXCI_ROBUST` não foi executada: três execuções de 1,2 GB do Simu5G não couberam na memória da máquina de teste.
* Só enlace de descida, uma portadora, sem MIMO, sem mobilidade; só o canal de perda de percurso / sombreamento /
  Jakes do Simu5G.
* A célula servidora de um UE do Simu5G é inferida pela distância registrada (sítio) e pelo apontamento mais
  próximo do azimute do UE (setor); nenhuma inferência foi ambígua.
* Enlace de subida, handover, QoS e os escalonadores multibanda do Simu5G não foram comparados.
