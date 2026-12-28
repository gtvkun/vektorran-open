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
cada simulador), as CDFs da SINR coincidem dentro de 0,1 a 1,1 dB, cerca da variação entre conjuntos de 6
realizações de um mesmo simulador, embora o teste KS ainda rejeite a igualdade a 5 % (D = 0,079, p = 0,036); com
desvanecimento de Jakes por RB, dentro de 0,3 a 0,7 dB (KS D = 0,051). A vazão difere pela abstração de enlace: o
VektorRAN entrega de 18 a 20 % mais com proportional fair sem desvanecimento (o Simu5G usa 18 % mais elementos de
recurso por RB, mas um CQI bem mais conservador) e 4 % mais com max-C/I (KS D = 0,046 na vazão por UE); com
desvanecimento, a seleção de bandas padrão do Simu5G contra o CQI por sub-banda do VektorRAN dá 219 contra
380 Mbit/s por realização. Dois casos do Simu5G são documentados, mas não usados como evidência: alocação da banda
inteira num canal estático com desvanecimento, em que o modelo de erro do Simu5G perde a maioria dos TBs em toda
tentativa, e o seu deficit round robin, cujo quantum fixo de 160 bytes deixa a maioria dos RBs vazia. Nenhuma
mudança no motor do VektorRAN foi necessária.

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
| interferência | `downlinkInterference = true`: todo outro gNB que transmite no RB (todos, quando toda célula tem fila e usa a banda inteira), só perda de percurso + sombreamento | toda célula em todo RB | igual quando toda célula ocupa a banda (todas as configs aqui, exceto `DRR*`); parcial nos demais casos (§5.5) |
| desvanecimento rápido | Jakes, 6 percursos, um ganho por RB e enlace, congelado em velocidade nula; os interferentes não sofrem desvanecimento | componente local do script `cross_sim_serving_rb_iid`: o mesmo ganho de 6 fasores por RB, sorteado uma vez, só no enlace servidor; interferentes sem desvanecimento | igual (execuções `*`); `_FLAT` / `--fading none`: sem desvanecimento nos dois lados |
| associação | maior potência recebida no início (`dynamicCellAssociation`), sem handover | `rrm.association: max_rx_power` | igual, mas as realizações do sombreamento diferem, e 35–37 % dos UEs são servidos por outra célula |
| realimentação de CQI | a cada 6 ms, atraso de 1 ms, todas as bandas; `pilotMode = AVG_CQI` (um CQI para a banda toda) ou `ROBUST_CQI` (o padrão: a média inteira dos CQIs por banda, e só as bandas iguais ou acima dela podem ser usadas) | `phy.csi: cqi`, período 6, atraso 1, `report_subband: false` (banda larga), ou `true` para a comparação `ROBUST` | parcial |
| tabelas de MCS / CQI | AMC do NR, tabelas 256QAM | `cqi_table: 2`, `mcs_table: 2` | igual |
| abstração de enlace | curvas de BLER do LTE indexadas pelo CQI; as BLERs por RB são multiplicadas sobre os RBs alocados; o CQI é o maior com BLER por RB ≤ 0,001 (`targetBler` da PHY do gNB, padrão; o `targetBler` do modelo de canal não é usado), ou seja, cerca de 5 % para um TB de 52 RBs; o índice de CQI é então usado nas tabelas 256QAM do NR; se algum RB alocado fica abaixo das curvas, o TB é perdido em toda tentativa | SINR efetiva MIESM sobre o TB, tabelas do NR, OLLA visando BLER 0,1 na primeira transmissão | **diferente** |
| elementos de recurso por RB | 156 (`NrAmc`: 12 x 14 − 1 = 167, limitado a 156) | 132 (`n_re_per_rb`: 12 x 12 menos 12 de DMRS, TS 38.214 §5.1.3.2) | diferente (favorece o Simu5G em 18 %) |
| HARQ | `harqProcesses = 16` (o padrão do NR no Simu5G é 5), até 3 retransmissões; a BLER de uma retransmissão é a da primeira transmissão x 0,2 por retransmissão (não para um TB perdido pela regra acima) | 16 processos, HARQ do NR com redundância incremental, até 4 transmissões | processos iguais; combinação diferente |
| PF | `LtePf`: métrica = bytes por bloco / taxa passada, o melhor UE recebe todos os seus blocos utilizáveis; `pfAlpha = 0.01` (média sobre ~100 TTIs; o padrão 0,95 fica próximo do max-C/I) | `proportional_fair`, `tc_slots: 100` | parcial |
| max-C/I, RR | `MAXCI` (taxa a partir do CQI inteiro); `DRR` (deficit round robin com quantum fixo de 160 bytes) | `max_ci`, `round_robin` | parcial (max-C/I); diferente (RR) |
| tráfego | CBR, 4000 B a cada 1,07 ms (30 Mbit/s por UE; 60 Mbit/s nas configs `MAXCI*`), nunca atingido: todo UE permanece com fila | `traffic: full_buffer` | parcial |

Mudanças no VektorRAN para esta comparação: **nenhuma** no motor. O desvanecimento do enlace servidor é um
componente registrado pelo próprio script; todas as demais configurações são opções já existentes.

## 4. Configurações

| config do Simu5G | execução do VektorRAN | o que testa |
|---|---|---|
| `PF_DET` | `--deterministic` (`los: always_los`, `shadowing: none`, sem desvanecimento) | só o balanço de enlace: o mesmo canal nos dois lados, comparado UE a UE |
| `PF_FLAT`, `MAXCI_FLAT`, `DRR_FLAT` | `--fading none` | modelo de larga escala e SINR com LOS / sombreamento aleatórios; um CQI para a banda |
| `PF` | `--fading jakes6` | o mesmo mais desvanecimento rápido por RB, um CQI para a banda: só a SINR (a vazão do Simu5G é patológica, §5.3) |
| `PF_ROBUST`, `MAXCI_ROBUST`, `DRR_ROBUST` | `--fading jakes6 --subband` | a seleção de bandas padrão do Simu5G contra o CQI por sub-banda do VektorRAN (o par principal com desvanecimento) |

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
mesmos.

A vazão dos mesmos UEs difere apenas pela abstração de enlace: o VektorRAN entrega 236 contra 196 Mbit/s por
realização (razão mediana por UE de 1,28, de 0,97 a 2,82 entre p5 e p95). A BLER média da primeira transmissão é
0,091 (Simu5G) e 0,086 (VektorRAN), obtida de modos diferentes: no Simu5G ela é 0 para a maioria dos UEs (mediana 0),
0,77 no p95 e chega a 1,0 (43 UEs acima de 0,5, todos com SINR baixa); no VektorRAN fica entre 0,033 e 0,118 de p5 a
p95 (OLLA), com um UE em 1,0 (a −7 dB) e um em 0,41. A diferença se decompõe em dois efeitos opostos:

* **Elementos de recurso**: o Simu5G calcula o bloco de transporte sobre 156 RE por RB, o VektorRAN sobre 132 (12 RE
  de DMRS por RB descontados), o que favorece o Simu5G em 18 % no mesmo MCS.
* **Seleção do CQI**: o Simu5G escolhe o maior CQI cuja curva de BLER do LTE dá BLER por RB ≤ 0,001 (≈ 5 % para
  52 RBs) e usa esse índice nas tabelas 256QAM do NR, enquanto o OLLA do VektorRAN visa BLER de 0,1 por TB na tabela
  de MCS do NR. A tabela mostra o resultado por faixa de SINR: na mesma SINR, o Simu5G usa uma eficiência espectral
  20 a 60 % menor (mais em SINR baixa), o que supera a vantagem de RE; a combinação do HARQ quase não conta aqui (BLER
  da primeira transmissão ≈ 0 para a maioria dos UEs do Simu5G).

| faixa de SINR [dB] | UEs | CQI médio do Simu5G (efic.) | MCS médio do VR (efic.) | vazão S5G / VR [Mbit/s] | BLER S5G / VR |
|---|---|---|---|---|---|
| -10 a 0 | 148 | 1.0 (0.15) | 1.3 (0.38) | 0.28 / 0.59 | 0.356 / 0.065 |
| 0 a 3 | 138 | 1.9 (0.38) | 3.0 (0.88) | 0.59 / 1.11 | 0.015 / 0.084 |
| 3 a 6 | 97 | 3.0 (0.88) | 4.8 (1.48) | 1.37 / 1.75 | 0.001 / 0.087 |
| 6 a 10 | 91 | 4.5 (1.91) | 8.7 (2.41) | 2.63 / 2.83 | 0.003 / 0.101 |
| 10 a 14 | 93 | 6.1 (2.41) | 13.2 (3.32) | 3.70 / 4.19 | 0.018 / 0.100 |
| 14 a 30 | 63 | 8.2 (3.32) | 17.2 (4.52) | 5.38 / 5.68 | 0.008 / 0.100 |

(Índice médio de CQI / MCS dos UEs da faixa; entre parênteses a eficiência espectral Qm·R [bit/RE] do índice médio
arredondado na tabela de CQI 2 / tabela de MCS 2 da 38.214, de `vektorran.phy.tables`. Simu5G: `averageCqiDl`;
VektorRAN: o MCS médio das primeiras transmissões, coluna `mcs_mean` de `vr_pf_det.csv`.)

### 5.2 LOS e sombreamento aleatórios, sem desvanecimento rápido (`PF_FLAT`)

![CDF da SINR de banda larga, da SINR recebida e da vazão por UE e por célula (PF_FLAT)](assets/cross_sim_simu5g_pf_flat.png)

Cada simulador sorteia os estados LOS e o sombreamento por conta própria; o Simu5G os sorteia por enlace, sob
demanda, e não oferece meio de impor valores dados (`fixedLos` apenas torna todo enlace LOS ou todo enlace NLOS),
então a comparação é distribucional, e 37 % dos UEs ficam em outra célula. As CDFs da SINR coincidem dentro de 0,1
a 0,2 dB em p90 / p95 e dentro de 0,7 a 1,1 dB de p5 a p50; o teste KS rejeita a igualdade ao nível de 5 %
(D = 0,079, p = 0,036). A própria amostra de 6 realizações varia nessa ordem: quatro outros conjuntos de 6
realizações do VektorRAN (sementes 101, 201, 301, 401) dão medianas de 7,1 a 7,7 dB e médias de 8,7 a 9,1 dB, contra
7,95 / 9,41 dB das sementes 1 a 6 usadas aqui e 6,87 / 8,61 dB do Simu5G. A diferença restante é, portanto, de cerca
de 0,3 a 0,6 dB, no limite da variação amostral. Os sorteios do Simu5G dependem só da semente da realização, então
todas as configs do Simu5G de uma realização (`PF_FLAT`, `PF`, `MAXCI_FLAT`, ...) compartilham os mesmos estados LOS e
sombreamento: suas amostras de SINR não são evidências independentes.

O VektorRAN entrega 18 % mais vazão (média de 3,75 contra 3,17 Mbit/s por UE, 394 contra 333 Mbit/s por
realização), sobretudo na metade inferior das células (p5 por célula 9,1 contra 5,2 Mbit/s, p95 igual), pelos
motivos de §5.1; a BLER média da primeira transmissão do Simu5G é 0,049, próxima de 1 − 0,999^52 ≈ 0,05 do seu alvo
por RB, e a do VektorRAN é 0,093.

### 5.3 Com desvanecimento rápido (`PF_ROBUST` e o caso patológico `PF`)

Com um ganho de Jakes por RB no enlace servidor, a SINR de banda larga em carga plena (média em dB sobre os RBs)
coincide em 0,3 a 0,7 dB em todo percentil em `PF` (KS D = 0,051, p = 0,38): a média em dB de um ganho de Jakes de 6
fasores é a mesma nos dois simuladores.

**Par principal com desvanecimento: `PF_ROBUST` contra o VektorRAN com CQI por sub-banda.** A seleção de bandas
padrão do Simu5G restringe um UE às bandas iguais ou acima do seu CQI médio; com 16 processos HARQ as células ainda
ocupam a banda inteira, então sua SINR de banda larga é a de carga plena (mediana de 5,26 dB, contra 5,24 dB em `PF`)
e coincide com a do VektorRAN dentro de 0,3 a 0,7 dB (KS D = 0,051, p = 0,38). A SINR recebida coincide dentro de
−0,6 a +2,5 dB (KS D = 0,148), com o VektorRAN acima na cauda inferior (p10 +2,5 dB); 6 UEs do Simu5G nunca
receberam um TB. Vazão: 219 contra 380 Mbit/s por realização (VektorRAN +73 %, KS D = 0,36 na vazão por UE); a BLER
da primeira transmissão do Simu5G é 0,19 em média (de 0 a 1,0 entre UEs) contra 0,10. A diferença é maior que sem
desvanecimento (+18 %): além da seleção de CQI de §5.1, um TB do Simu5G é perdido em toda tentativa assim que um
dos seus RBs fica abaixo das curvas, o que acontece mais com um RB em desvanecimento (coerente com a BLER mais alta,
não separado aqui).

**`PF` (um CQI para a banda toda, desvanecimento de Jakes): um caso patológico do modelo de erro do Simu5G.** O
canal é estático (os UEs derivam 1 mm/s) e o desvanecimento é sorteado de forma independente por RB, e o Simu5G usa
o mesmo mapa de desvanecimento para o CQI e para os dados. Com alocação da banda inteira, algum dos 52 RBs está
sempre num vale profundo; quando algum RB alocado fica abaixo das curvas de BLER, o Simu5G declara o TB perdido em
toda tentativa (a redução de 0,2 por retransmissão não se aplica), e num canal estático as retransmissões veem os
mesmos vales. O resultado é BLER de 0,996 na primeira transmissão, 211 de 630 UEs com vazão nula e 85 Mbit/s por
realização, contra 322 Mbit/s no VektorRAN, que mapeia as SINRs por RB de um TB numa SINR efetiva (MIESM). Trata-se
de uma propriedade do modelo de erro do Simu5G com canal estático seletivo em frequência e alocação da banda
inteira, não de uma diferença de canal; a vazão de `PF` não é usada como evidência.

### 5.4 Max-C/I (`MAXCI_FLAT`, `MAXCI_ROBUST`)

`MAXCI_FLAT` tem a mesma amostra de SINR que `PF_FLAT`. Nos dois simuladores a maioria dos UEs não recebe nada
(p50 = 0) e o melhor UE de cada célula ocupa a banda: o VektorRAN serve exatamente um UE por célula (126 de 630), o
Simu5G 154 (em 24 das 126 células-realização dois ou três UEs dividem a célula com taxas quase iguais,
provavelmente por CQIs inteiros iguais). As CDFs de vazão por UE coincidem (KS D = 0,046, p = 0,51), a vazão por
célula coincide na mediana (36,6 contra 37,9 Mbit/s; KS D = 0,23, p = 0,002, com o VektorRAN acima nas caudas: p95
de 51,2 contra 46,2 Mbit/s) e o VektorRAN fica 4 % acima no total (751 contra 723 Mbit/s por realização). A SINR
recebida dos UEs servidos coincide dentro de 0 a 1,4 dB da mediana para cima (KS D = 0,12, p = 0,22).

`MAXCI_ROBUST` (contra o max-C/I do VektorRAN com CQI por sub-banda) compara duas políticas de bandas diferentes, e
não o mesmo escalonador. O Simu5G restringe cada UE às bandas iguais ou acima do seu CQI médio, então a banda de uma
célula é dividida entre muitos UEs (481 de 630 recebem dados), enquanto o VektorRAN dá cada sub-banda ao seu melhor
UE (197 servidos). A SINR de banda larga em carga plena coincide (KS D = 0,048, p = 0,46); a SINR recebida dos UEs
servidos é menor no Simu5G (mediana de 10,2 contra 16,9 dB), porque ele também serve UEs mais fracos nas suas bandas
melhores, e o VektorRAN entrega 25 % mais (625 contra 501 Mbit/s por realização; KS D = 0,35 na vazão por célula).

Com o padrão de 5 processos HARQ do NR no Simu5G, o melhor UE fica sem processos após 5 slots consecutivos e o
escalonador passa ao UE seguinte (cerca de dois UEs servidos por célula, 676 Mbit/s por realização numa execução
anterior); com 16 processos, como no VektorRAN, isso desaparece.

### 5.5 Round robin (`DRR_FLAT`, `DRR_ROBUST`)

Não comparável, por um motivo estrutural. O escalonador DRR do Simu5G dá a cada conexão um quantum de 160 bytes,
valor fixado no seu código (não é parâmetro do ini), e serve um TB por UE e slot, de modo que um UE recebe no máximo
cerca de 160 bytes por TTI (1,28 Mbit/s). Observado: 0,67 Mbit/s por UE e 70 Mbit/s por realização contra 394 Mbit/s
no VektorRAN, com BLER de 0,47 na primeira transmissão. A maioria dos RBs fica vazia, então a SINR de banda larga
medida fica próxima do valor sem interferência (mediana de 26,8 dB, p95 de 54 dB, até 67 dB) e o CQI é otimista para os TTIs em
que os vizinhos transmitem. O `round_robin` do VektorRAN dá a banda inteira a um UE por slot, em rodízio.
`DRR_ROBUST` se comporta do mesmo modo (61 contra 322 Mbit/s por realização, BLER do Simu5G de 0,73).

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
| `PF_ROBUST` | `vr_pf_subband` | wb_sinr_db | -3.84 / -3.38 | 5.26 / 5.53 | 22.26 / 22.75 | 6.57 / 7.07 | 0.051 (0.38) |
| `PF_ROBUST` | `vr_pf_subband` | rx_sinr_db | -2.80 / -1.20 | 7.82 / 8.12 | 24.36 / 24.36 | 8.93 / 9.46 | 0.148 (1.7e-06) |
| `PF_ROBUST` | `vr_pf_subband` | throughput_mbps | 0.15 / 0.56 | 1.12 / 2.64 | 7.08 / 10.04 | 2.09 / 3.62 | 0.359 (3.9e-36) |
| `PF_ROBUST` | `vr_pf_subband` | cell_throughput_mbps | 3.23 / 8.99 | 9.43 / 17.43 | 21.06 / 28.92 | 10.44 / 18.11 | 0.532 (2e-16) |
| `MAXCI_FLAT` | `vr_maxci_flat` | wb_sinr_db | -1.82 / -1.13 | 6.87 / 7.95 | 24.96 / 25.16 | 8.61 / 9.41 | 0.079 (0.036) |
| `MAXCI_FLAT` | `vr_maxci_flat` | rx_sinr_db | 6.51 / 9.39 | 19.58 / 20.94 | 26.22 / 26.23 | 18.40 / 19.53 | 0.124 (0.22) |
| `MAXCI_FLAT` | `vr_maxci_flat` | throughput_mbps | 0.00 / 0.00 | 0.00 / 0.00 | 46.19 / 44.51 | 6.88 / 7.16 | 0.046 (0.51) |
| `MAXCI_FLAT` | `vr_maxci_flat` | cell_throughput_mbps | 11.64 / 16.07 | 36.61 / 37.89 | 46.19 / 51.22 | 34.41 / 35.78 | 0.230 (0.002) |
| `DRR_FLAT` | `vr_rr_flat` | wb_sinr_db | 1.04 / -1.13 | 26.75 / 7.95 | 54.20 / 25.16 | 26.45 / 9.41 | 0.516 (2.8e-74) |
| `DRR_FLAT` | `vr_rr_flat` | rx_sinr_db | 0.23 / -1.13 | 10.32 / 7.95 | 27.10 / 25.16 | 11.84 / 9.41 | 0.111 (0.00075) |
| `DRR_FLAT` | `vr_rr_flat` | throughput_mbps | 0.47 / 0.56 | 0.61 / 2.67 | 1.05 / 10.29 | 0.67 / 3.75 | 0.811 (5.3e-183) |
| `DRR_FLAT` | `vr_rr_flat` | cell_throughput_mbps | 1.64 / 9.08 | 3.16 / 18.15 | 5.29 / 30.99 | 3.34 / 18.76 | 0.984 (3.2e-55) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | wb_sinr_db | -3.83 / -3.38 | 5.29 / 5.53 | 22.28 / 22.75 | 6.59 / 7.07 | 0.048 (0.46) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | rx_sinr_db | -2.25 / 7.16 | 10.17 / 16.87 | 24.75 / 24.87 | 10.59 / 16.19 | 0.329 (2.3e-14) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | throughput_mbps | 0.00 / 0.00 | 0.36 / 0.00 | 27.58 / 36.59 | 4.77 / 5.96 | 0.502 (3e-70) |
| `MAXCI_ROBUST` | `vr_maxci_subband` | cell_throughput_mbps | 8.65 / 13.54 | 25.10 / 29.64 | 35.98 / 42.26 | 23.84 / 29.78 | 0.349 (2.5e-07) |
| `DRR_ROBUST` | `vr_rr_subband` | wb_sinr_db | 15.64 / -3.38 | 28.09 / 5.53 | 50.02 / 22.75 | 29.97 / 7.07 | 0.781 (1.1e-169) |
| `DRR_ROBUST` | `vr_rr_subband` | rx_sinr_db | -0.13 / -3.38 | 11.05 / 5.53 | 36.32 / 22.75 | 13.36 / 7.07 | 0.246 (3.2e-17) |
| `DRR_ROBUST` | `vr_rr_subband` | throughput_mbps | 0.47 / 0.44 | 0.53 / 2.16 | 0.84 / 8.68 | 0.58 / 3.06 | 0.741 (6.5e-153) |
| `DRR_ROBUST` | `vr_rr_subband` | cell_throughput_mbps | 1.46 / 7.20 | 2.68 / 14.73 | 5.16 / 25.37 | 2.90 / 15.32 | 0.952 (9.5e-52) |
| `PF_DET` | `vr_pf_det` | wb_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | rx_sinr_db | -3.05 / -3.05 | 3.72 / 3.72 | 15.61 / 15.61 | 5.08 / 5.08 | 0.002 (1) |
| `PF_DET` | `vr_pf_det` | throughput_mbps | 0.25 / 0.47 | 1.36 / 1.56 | 5.35 / 5.58 | 1.87 / 2.25 | 0.306 (1.8e-26) |
| `PF_DET` | `vr_pf_det` | cell_throughput_mbps | 2.33 / 4.60 | 8.26 / 10.15 | 20.45 / 21.28 | 9.35 / 11.23 | 0.198 (0.012) |

| config do Simu5G | execução do VektorRAN | vazão somada por realização S5G / VR [Mbit/s] | BLER média da 1ª transmissão S5G / VR |
|---|---|---|---|
| `PF_FLAT` | `vr_pf_flat` | 333.1 / 394.1 | 0.049 / 0.093 |
| `PF` | `vr_pf` | 84.8 / 321.5 | 0.996 / 0.099 |
| `PF_ROBUST` | `vr_pf_subband` | 219.2 / 380.2 | 0.187 / 0.100 |
| `MAXCI_FLAT` | `vr_maxci_flat` | 722.7 / 751.4 | 0.004 / 0.076 |
| `DRR_FLAT` | `vr_rr_flat` | 70.1 / 393.9 | 0.472 / 0.092 |
| `MAXCI_ROBUST` | `vr_maxci_subband` | 500.7 / 625.3 | 0.062 / 0.097 |
| `DRR_ROBUST` | `vr_rr_subband` | 61.0 / 321.7 | 0.729 / 0.098 |
| `PF_DET` | `vr_pf_det` | 196.4 / 235.7 | 0.091 / 0.086 |

As execuções do Simu5G de `PF_DET`, `PF_ROBUST`, `MAXCI_FLAT` e `MAXCI_ROBUST` usam 16 processos HARQ. `PF_FLAT`,
`PF`, `DRR_FLAT` e `DRR_ROBUST` foram executadas com o padrão de 5 do Simu5G: repetida com 16 na realização 0, a vazão
de `PF_FLAT` muda 0,06 % (345,7 contra 345,9 Mbit/s) e a SINR não muda; `PF` e `DRR*` não são usadas como evidência
de vazão. `PF_ROBUST` depende disso (realização 0: 254,6 → 273,5 Mbit/s, +7 %), por isso foi repetida.

### 5.7 Tempo de execução

Simu5G (Cmdenv, modo expresso, numa VM WSL 2 de 3,7 GB, num host sob pressão de memória; limites superiores): uma
execução por vez, de 27 a 31 s numa realização de 0,5 s de `PF_DET` e, por realização de 2 s, de 136 a 150 s em
`MAXCI_FLAT`, de 204 a 220 s em `PF_ROBUST` e de 246 a 266 s em `MAXCI_ROBUST` (68 a 133 s por segundo simulado); com
2 ou 3 execuções em paralelo, de 170 a 280 s por realização de 2 s em `PF_FLAT`, `PF` e `DRR*`. Memória: de 350 MB
(`PF_DET`) a 850 MB (`PF*`, `DRR*`) e de 1,3 a 1,4 GB (`MAXCI*`, cujas filas CBR de 60 Mbit/s crescem sem limite)
por execução. VektorRAN (um processo no host Windows, backend NumPy): 8,6 a 11,5 s por
segundo simulado (17 a 23 s por realização), mais 4 s de construção. Os tempos por execução estão em
`simu5g_runtime.csv` e `vr_<execução>.json`.

## 6. Diferenças que permanecem

| diferença | efeito aqui |
|---|---|
| abstração de enlace (curvas de BLER do LTE indexadas pelo CQI, alvo por RB de 0,001, produto das BLERs por RB, perda certa abaixo das curvas; MIESM + OLLA 0,1) | +18 % de vazão no VektorRAN com PF sem desvanecimento (§5.1, §5.2); o Simu5G colapsa com alocação da banda inteira num canal estático com desvanecimento (`PF`, §5.3) |
| combinação do HARQ (BLER x 0,2 por retransmissão; IR do NR, 4 transmissões) | pequeno: a BLER da primeira transmissão é de 0,05 a 0,10 nos casos `FLAT` |
| elementos de recurso por RB (156 contra 132) | +18 % para o Simu5G no mesmo MCS; superado pelo seu CQI mais conservador (§5.1) |
| interferência das células que transmitem no RB (Simu5G) contra toda célula em todo RB (SINR de banda larga do VektorRAN) | idênticas quando todas as células têm fila e usam a banda inteira (`PF*`, `MAXCI*` com `AVG_CQI`); diferem quando células deixam RBs vazios (`DRR*`) |
| realizações independentes de LOS / sombreamento (não podem ser impostas no Simu5G) | comparação apenas distribucional; 35 a 37 % dos UEs em outra célula |
| empates do CQI inteiro no max-C/I do Simu5G | 2 a 3 UEs dividem 24 de 126 células |
| quantum de 160 B do DRR (Simu5G) | round robin não comparável |
| CBR de 30 / 60 Mbit/s (Simu5G) contra fila cheia | nenhum nas taxas (nenhum UE atinge 90 % da taxa oferecida); a memória e o tempo do Simu5G crescem com as filas |
| deriva de 1 mm/s dos UEs (Simu5G) | nenhum (≤ 2 mm) |

## 7. Limitações

* 6 realizações; a variação amostral da mediana da SINR entre conjuntos de 6 realizações é de cerca de 0,8 dB
  (§5.2). As configs do Simu5G de uma realização compartilham os mesmos sorteios de LOS / sombreamento.
* Só enlace de descida, uma portadora, sem MIMO, sem mobilidade; só o canal de perda de percurso / sombreamento /
  Jakes do Simu5G.
* A célula servidora de um UE do Simu5G é inferida pela distância registrada (sítio) e pelo apontamento mais
  próximo do azimute do UE (setor); nenhuma inferência foi ambígua.
* Enlace de subida, handover, QoS e os escalonadores multibanda do Simu5G não foram comparados.
* Trabalho futuro (não verificado): o registro de recepções do meio de rádio do Simu5G (`recordReceptionTrace`)
  pode fornecer a potência recebida por par gNB-UE, que poderia alimentar o VektorRAN como acoplamento de larga
  escala, para comparar a mesma realização aleatória de LOS / sombreamento UE a UE.
