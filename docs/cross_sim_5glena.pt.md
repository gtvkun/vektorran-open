# Comparação entre simuladores com o 5G-LENA (DenseA)

Esta página compara o VektorRAN com um simulador em nível de sistema de código aberto independente, o 5G-LENA (o módulo
`nr` do ns-3), em um cenário totalmente especificado: o caso de calibração predefinido `DenseA` do exemplo
`cttc-nr-3gpp-calibration-user` do 5G-LENA (UMa da TR 38.901 em 4 GHz, no estilo da configuração A de Dense Urban
da ITU-R M.2412). A métrica comparada é a CDF, sobre todos os UEs de todas as realizações (drops), da **SINR média de
DL por UE**: para todo bloco de transporte (TB) de DL recebido, a SINR linear média sobre seus RBs de dados
(trace `DlDataSinr` do 5G-LENA), com média linear sobre os TBs do UE, expressa em dB.

**Resposta curta.** Após três mudanças locais no exemplo do 5G-LENA (uma escolha de configuração e dois problemas
na nossa leitura do código, §4), os dois simuladores concordam em 1,4–1,9 dB na mediana da CDF da SINR por UE
(5G-LENA 19,29 dB, VektorRAN 21,21 dB com o modelo de feixe `cellscan`, 20,74 dB com `mimo_dft`) e em até 0,5 dB
na média dos valores por UE em dB (20,59 contra 21,00 / 20,15 dB), com estatística KS de duas amostras de
0,09–0,11. A CDF do VektorRAN é mais estreita: a cauda superior fica 7,5–7,6 dB abaixo (p95 38,4 / 38,3 contra
45,9 dB) e o p5 fica 1–4 dB acima. A causa da diferença na cauda superior não está resolvida (§6), mas não é o
tráfego: uma campanha de diagnóstico do 5G-LENA com tráfego saturado desloca a mediana em menos de 0,2 dB e deixa
a cauda superior onde está (p95 46,1 dB), enquanto sua cauda inferior piora. Parte da
diferença na cauda inferior vem dos UEs que o VektorRAN nunca escalona. Sem modificações, o exemplo dá uma mediana
24 dB abaixo do VektorRAN, o que vem dos três itens da §4. A abstração de feixe analógico pela direção LOS do
VektorRAN (`analog_grid`) superestima a mediana em 10 dB neste cenário FR1 com multipercurso e não deve ser usada
nele (§5.3).

![CDF da SINR média de DL por UE](assets/cross_sim_5glena_densea.png)

## 1. Objetivo

A comparação caixa-preta de [Validação](validation.pt.md) §1 usa um simulador de referência cujos dados não podem ser
redistribuídos. Esta página acrescenta uma comparação que qualquer pessoa pode repetir com ferramentas públicas: o
5G-LENA é de código aberto, o cenário é um caso predefinido de um de seus exemplos, e todo script usado aqui
(lado do VektorRAN e executor / exportador do 5G-LENA) está neste repositório. Os dados por UE dos dois
simuladores estão em `validation/results/cross_sim_5glena/` (ver o README da pasta para a proveniência de cada
arquivo).

## 2. Mapeamento da configuração

O lado do VektorRAN é `scripts/cross_sim_5glena.py`, que monta o cenário a partir do cenário de catálogo
`3gpp_uma` com sobrescritas. Situação: **igual** = mesmo modelo e valores; **parcial** = mesma intenção, detalhe
de implementação diferente; **diferente** = modelo diferente.

| 5G-LENA DenseA | configuração do VektorRAN | situação |
|---|---|---|
| leiaute hexagonal, 1 anel = 7 sítios x 3 setores (21 células), sem wrap-around, ISD 200 m, altura da BS 25 m | `deployment: hex_38901`, `n_rings: 1`, `wrap_around: false`, `isd_m: 200`, `h_bs_m: 25`, apontamentos 30/150/270° | igual |
| sítios do anel 1 nos rumos 30/90/…/330° (rede "cloverleaf": os hexágonos dos setores de todos os sítios ladrilham o plano) | `site_rotation_deg: 30` (a rede padrão do `hex_38901` tem os sítios do anel 1 em 0/60/…/300°, onde os hexágonos dos setores de sítios vizinhos se sobrepõem e deixam lacunas) | igual |
| 10 UEs por setor, uniformes no hexágono do setor, distância 2D mínima 10 m | `ue_drop: sector_hexagon` (hexágono de raio ISD/3 centrado a ISD/3 no apontamento), `min_d2d_m: 10` | igual |
| UE ligado ao setor em que foi distribuído | `rrm.association: dropped_cell` | igual |
| 80 % indoor, altura 3(n_fl−1)+1,5 m, N_fl ~ U{4..8}; 20 % outdoor a 1,5 m | `indoor_ratio: 0.8`, `ue_height_model: tr36873_floors`, `in_car_ratio: 0` | igual |
| condição O2I pela altura do UE (O2I só acima de 1,5 m) | `ground_floor_outdoor: true` (fração O2I efetiva 0,66) | igual |
| O2I 80 % baixa perda / 20 % alta perda | `o2i_high_loss_ratio: 0.2` (TR 38.901 §7.4.3) | igual |
| perda de percurso e probabilidade de LOS de UMa da TR 38.901, 4 GHz | `channel.scenario: uma`, `pathloss/los: tr38901` | igual |
| estado LOS / O2I sorteado por nó de setor do gNB | LOS sorteado por enlace, O2I por UE | parcial |
| sombreamento ligado | `cellscan` / `mimo_dft`: `lsp_coupled` (parâmetros de larga escala correlacionados); `analog_grid`: `spatial` | parcial |
| desvanecimento rápido: canal por clusters da TR 38.901 §7.5 com a resposta do arranjo em cada raio | `cellscan` / `mimo_dft`: `stochastic_38901` (mesmo modelo) pelo caminho MIMO, canal reavaliado a cada 5 slots; `analog_grid`: desvanecimento TDL com ganhos de feixe pela direção LOS | igual (`cellscan`, `mimo_dft`) / diferente (`analog_grid`) |
| velocidade do UE 3 km/h indoor, 30 km/h outdoor | `mobility: linear`, `speed_dist: per_class` | igual |
| DL FDD, 10 MHz, numerologia 0 (52 PRB), gNB 41 dBm, figura de ruído do UE 7 dB | `numerology: 0`, `bandwidth_mhz: 10`, `bs_tx_power_dbm: 41`, `ue_noise_figure_db: 7` | igual |
| figura de ruído do gNB 5 dB | não usada (só DL) | n/a |
| gNB: UPA 4 x 8 de polarização única, elemento 3GPP (8 dBi), espaçamento 0,5 λ / 0,8 λ, downtilt 0° | 32 portas de polarização única (`phy.mimo.n_pol: 1`, `n1: 8`, `n2: 4`), desvanecimento com `bs_spacing_h: 0.5`, `bs_spacing_v: 0.8`, `bs_g_max_dbi: 8` | igual |
| portas do gNB: 2 x 2 (padrão do exemplo, SISO) | 1 x 1 nas execuções comparáveis do 5G-LENA (mudança (b), §4) | ver §4 |
| busca ideal de feixe CellScan: 32 feixes direcionais (4 zênites x 8 azimutes), maior potência de banda larga no canal real, atualização a cada 10 ms | `phy.precoder: cellscan_grid` (os mesmos 32 feixes, maior potência de banda larga no canal real, mantido por 10 slots; recalculado no primeiro escalonamento do UE em cada período) | parcial |
| UE: uma antena isotrópica | `carrier.n_rx: 1`, isotrópica | igual |
| round robin, escalonamento TDMA/OFDMA por símbolo | `mac.scheduler: round_robin`, um feixe por célula por slot | parcial |
| tráfego: preset `trafficScenario=0`, uma rajada de aplicação de 20 ms por UE (execuções comparáveis) que depois se esvazia; ou tráfego saturado (§4) | `traffic: full_buffer` durante toda a execução | diferente (rajada do preset) / parcial (saturado), §6 |
| adaptação de enlace e modelo de erro `NrEesmIrT1` | CQI (`beam_cqi`) + OLLA, MIESM, HARQ NR | diferente (vazão não comparada) |
| métrica: por TB, SINR linear média sobre seus RBs de dados; por UE, média linear sobre os TBs | mesma definição (`scripts/cross_sim_5glena.py`, `scripts/5glena/export_sinr.py`) | igual |

Opções do VektorRAN acrescentadas para esta comparação (todas opcionais, padrões inalterados):
`ue_drop: sector_hexagon`, `site_rotation_deg` e `ground_floor_outdoor` (implantação), `rrm.association: dropped_cell`,
`phy.mimo.n_pol: 1` (leiaute de portas de polarização única), `phy.precoder: dft_grid` e `cellscan_grid`,
`phy.csi: beam_cqi` e `beam_management.enforce_ssb_l_max` (permite mais feixes que o número de SSBs da FR1 na
variante `analog_grid`).

### Modelos de feixe do VektorRAN

- `cellscan`: os 32 feixes direcionais da busca CellScan do 5G-LENA. Os elementos ficam no plano y–z do painel
  (apontamento +x), o elemento t (t = 0..31, índice vertical mais rápido) em y = 0,5·⌊t/4⌋, z = 0,8·(t mod 4) comprimentos de onda; zênite
  θ_k = 45·k + 22,5° (k = 0..3), azimute φ_s = 22,5·s − 90° (s = 0..7), pesos exp(−j2π r̂(θ_k, φ_s)·d_n),
  normalizados para norma unitária (o 5G-LENA normaliza pelos elementos de uma porta; o fator é comum a sinal e
  interferência e não muda a SINR). Por UE, escolhe-se o feixe com a maior Σ_b ‖H_b w‖² sobre todos os RBs do
  canal real com multipercurso, mantido por 10 ms. As células interferentes transmitem o feixe do UE que escalonam.
  O CQI (`beam_cqi`) é calculado sobre o melhor feixe da mesma grade, buscado de novo a cada relatório sobre o canal
  branqueado pelo ruído mais interferência, de modo que pode se referir a um feixe diferente do mantido pelo
  pré-codificador; isso só afeta o MCS (a adaptação de enlace absorve o viés), não a SINR comparada aqui.
- `mimo_dft`: o mesmo, com o melhor de 128 feixes DFT 2D sobreamostrados (O1 = O2 = 2) escolhido a cada slot.
- `analog_grid`: gerenciamento de feixes com 54 feixes fixos cujos ganhos são calculados pela direção LOS geométrica de
  cada enlace sobre desvanecimento TDL SISO (sem espalhamento angular no ganho do feixe).

## 3. VektorRAN: como executar

```bash
python scripts/cross_sim_5glena.py run --beamforming cellscan --drops 8 --slots 1050 --warmup 50 \
    --out validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv
python scripts/cross_sim_5glena.py run --beamforming mimo_dft ...      # ou analog_grid (padrão)
python scripts/cross_sim_5glena.py compare --lena validation/results/cross_sim_5glena/lena_densea_like4like.csv \
    --vr validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv --plot cdf.png
```

Cada realização simula 1050 slots (1 ms) e descarta os 50 primeiros. O CSV também traz `mean_dl_sinr_20ms_db`, a média
sobre os 20 primeiros slots medidos, para comparação com janelas curtas do 5G-LENA. Tempo por realização medido em uma
campanha anterior (um processo por realização, 4 em paralelo em um notebook de 8 núcleos, sem outra carga): `cellscan`
cerca de 635 s, `mimo_dft` cerca de 670 s, `analog_grid` cerca de 28 s. As execuções publicadas aqui dividiram a
máquina com outros trabalhos, então os tempos nos seus logs são maiores.

## 4. 5G-LENA: versões, compilação, mudanças locais e execuções

Versões: ns-3.49 com o módulo `nr` na tag `v5.4` (commit d69b728d), compilação Release, no Ubuntu 26.04 sob WSL2.
O wrapper `./ns3` se recusa a executar como root, então a compilação usou CMake e Ninja diretamente:

```bash
git clone https://gitlab.com/nsnam/ns-3-dev.git ns-3 && cd ns-3 && git checkout ns-3.49
git clone https://gitlab.com/cttc-lena/nr.git contrib/nr && git -C contrib/nr checkout v5.4
cmake -S . -B cmake-cache -G Ninja -DCMAKE_BUILD_TYPE=Release -DNS3_EXAMPLES=ON -DNS3_TESTS=OFF \
      -DNS3_SQLITE=ON -DNS3_EIGEN=ON -DNS3_ENABLED_MODULES="nr;flow-monitor;stats;lte"
ninja -C cmake-cache
```

Execuções (uma saída SQLite por `RngRun`) e exportação para o formato CSV usado por `compare`:

```bash
NS3_DIR=$PWD scripts/5glena/run_densea.sh out/densea 1 8 20     # RngRun 1..8, 20 ms de tráfego
# = cttc-nr-3gpp-calibration-user --configurationType=calibrationConf --technology=NR --simulator=5GLENA
#   --operationMode=FDD --nrConfigurationScenario=DenseA --numRings=1 --ueNumPergNb=10
#   --appGenerationTime=+20ms --trafficScenario=0 --RngRun=<r>
python3 scripts/5glena/export_sinr.py out/densea/r*/s.db -o lena.csv
```

`export_sinr.py` toma, para todo (run, célula, RNTI) da BWP 0, a média linear de `AvgSinr` da tabela `sinr` (uma
linha por TB recebido) e grava `run, cell, rnti, n_tb, mean_dl_sinr_db`. Uma execução comparável com 20 ms de
tráfego levou aproximadamente 1500–2000 s por realização (tempo de relógio observado; nenhum log de tempo é versionado).

**Variantes de tráfego.** O preset `trafficScenario=0` faz cada UE gerar tráfego por `appGenerationTime` (aqui
20 ms, a partir de 400–450 ms de execução); depois as células esvaziam seus buffers, então a carga cai com o
tempo. Uma variante saturada, executada como campanha de diagnóstico, mantém a árvore comparável e muda localmente
as configurações de tráfego do exemplo: na mesma janela de 20 ms cada UE recebe um pacote de 5000 bytes a cada
1 ms, mais do que uma célula consegue servir, então os buffers ficam carregados durante toda a execução medida e
toda célula transmite em quase todo slot (todo UE recebeu pelo menos 219 TBs; arquivo
`lena_densea_like4like_saturated.csv`).

**Mudanças locais.** Nenhum código ou patch do ns-3 ou do 5G-LENA é distribuído com o VektorRAN (eles são GPL); as
mudanças abaixo foram feitas em uma árvore local e são descritas aqui para que possam ser reproduzidas:

- **(a) orientação dos setores** (bug na nossa leitura): em
  `examples/3gpp-outdoor-calibration/cttc-nr-3gpp-calibration-utils-v2.cc` o apontamento da antena de cada célula
  é escolhido por `cellId % 3`, mas os dispositivos de gNB são concatenados em blocos por setor (7 células do
  setor 1, depois 7 do setor 2, depois 7 do setor 3). 12 das 21 células apontam a antena na direção errada.
  Correção: setor = `cellId / cellsPerSector` (o número de células de um bloco de setor). Na realização sem
  modificação, as células corretamente orientadas tinham SINR mediana por UE de 8,1 dB, as mal orientadas
  −12,3 dB (calculado de `lena_densea_asshipped.csv`).
- **(b) portas de antena do gNB** (escolha de configuração / modelagem): as portas padrão do gNB no DenseA são
  2 x 2 em SISO. O feixe analógico então aponta só um subarranjo 2 x 4 e as portas são combinadas com um vetor
  fixo sem fase entre portas, o que custa cerca de 7 dB de ganho de arranjo em relação a apontar o painel 4 x 8
  inteiro. As execuções comparáveis usam 1 x 1 porta (`numVPortsGnb = numHPortsGnb = 1`), de modo que o feixe
  aponta os 32 elementos como no VektorRAN. O mesmo padrão também está por trás de um SIGFPE do cenário RuralA
  (uma coluna de antena).
- **(c) grade de azimute do CellScan** (bug na nossa leitura): o conjunto de feixes do CellScan usa a grade de
  azimute −90..67,5° como se fosse relativa ao apontamento do painel, mas as posições dos elementos já estão
  giradas pelo apontamento do painel, de modo que a grade acaba no sistema de coordenadas global. Em dois dos três
  setores parte da grade aponta para fora do setor. As execuções comparáveis aplicam a grade relativa ao
  apontamento do painel (≈ 2 dB na mediana, de uma execução de diagnóstico não publicada só com esta mudança).

As mudanças (a) e (c) parecem bugs e devem ser relatadas aos mantenedores do 5G-LENA; (b) é uma escolha dos
padrões do exemplo.

## 5. Resultados

SINR média de DL por UE em dB, CDF sobre todos os UEs de todas as realizações. 5G-LENA: 8 execuções x 210 UEs (sem
modificação: 1 execução). VektorRAN: 8 realizações x 210 UEs, 1000 slots medidos por realização, na rede cloverleaf
(`site_rotation_deg: 30`); UEs nunca escalonados não têm SINR e ficam de fora (VektorRAN `cellscan`: 99 de 1680,
`mimo_dft`: 42, `analog_grid`: 0). A coluna "média" é a média dos valores por UE em dB.

### 5.1 5G-LENA com e sem as mudanças locais, contra o VektorRAN `cellscan`

| árvore do 5G-LENA | n | p5 | p10 | p50 | p90 | p95 | média | KS D vs VR |
|---|---|---|---|---|---|---|---|---|
| sem modificação (1 execução, 200 ms) | 210 | −32,68 | −27,47 | −2,83 | 19,29 | 26,87 | −3,37 | 0,643 |
| só (a) correção dos setores (portas 2x2 padrão, grade no referencial global) | 1680 | −7,58 | −3,38 | 10,12 | 27,97 | 33,53 | 11,25 | 0,353 |
| (a)+(b)+(c) comparável | 1680 | −0,27 | 3,78 | 19,29 | 40,84 | 45,86 | 20,59 | 0,106 |
| VektorRAN `cellscan` | 1581 | 3,66 | 6,80 | 21,21 | 34,41 | 38,38 | 21,00 | — |

### 5.2 5G-LENA comparável contra os modelos de feixe do VektorRAN

| modelo do VektorRAN | n | p5 | p10 | p50 | p90 | p95 | média | KS D |
|---|---|---|---|---|---|---|---|---|
| 5G-LENA comparável, rajada do preset (referência) | 1680 | −0,27 | 3,78 | 19,29 | 40,84 | 45,86 | 20,59 | — |
| `cellscan` | 1581 | 3,66 (+3,93) | 6,80 (+3,01) | 21,21 (+1,91) | 34,41 (−6,44) | 38,38 (−7,47) | 21,00 (+0,41) | 0,106 |
| `mimo_dft` | 1638 | 0,74 (+1,01) | 5,13 (+1,35) | 20,74 (+1,44) | 34,15 (−6,69) | 38,27 (−7,59) | 20,15 (−0,44) | 0,086 |
| `analog_grid` | 1680 | 6,67 (+6,94) | 12,05 (+8,27) | 29,18 (+9,89) | 42,53 (+1,68) | 44,94 (−0,92) | 27,87 (+7,28) | 0,276 |
| 5G-LENA comparável, tráfego saturado (diagnóstico) | 1680 | −7,56 (−7,29) | −2,08 (−5,86) | 19,11 (−0,18) | 40,93 (+0,09) | 46,14 (+0,28) | 19,18 (−1,41) | 0,078 |

Diferenças em relação à referência com a rajada do preset entre parênteses. Com 1581–1680 amostras por lado, o teste KS rejeita
distribuições idênticas (p < 1e-5) mesmo com D = 0,09: a concordância é quantitativa na mediana e na média, não na
distribuição inteira. Contra a campanha saturada do 5G-LENA a estatística KS é 0,130 para o `cellscan` e 0,099
para o `mimo_dft` (diferenças na mediana +2,10 / +1,63 dB, no p95 −7,76 / −7,87 dB).

Testes de sensibilidade no `cellscan` (2 realizações, sementes 1–2; referência p5/p50/p95 = 4,45 / 21,27 / 38,03 dB):
modelar as 21 células pelo canal por clusters em vez das 8 mais fortes dá 4,12 / 21,02 / 37,65 dB, e
`antenna_normalization: mean` em vez de `los` dá 3,81 / 23,99 / 40,30 dB (um deslocamento do centro e da cauda
superior, não um espalhamento maior). A média sobre os 20 primeiros slots medidos (8 realizações) dá
p5/p50/p95 = 2,99 / 20,32 / 38,09 dB para o `cellscan` e −0,50 / 18,78 / 37,84 dB para o `mimo_dft`, próxima das
médias de 1000 slots, então a janela curta do 5G-LENA não explica sozinha o espalhamento.

### 5.3 A abstração de feixe pela direção LOS (`analog_grid`)

`analog_grid` calcula o ganho de feixe de todo enlace (servidor e interferente) pela direção LOS geométrica, sobre
desvanecimento SISO. Neste cenário urbano em FR1 (enlaces NLOS e O2I com espalhamentos de azimute de dezenas de
graus) ele superestima a SINR mediana por UE em 9,9 dB e a média em 7,3 dB em relação ao 5G-LENA, e a mediana em
8,0 dB / 8,4 dB em relação aos próprios modelos `cellscan` / `mimo_dft` do VektorRAN. O motivo é a interferência: sem
espalhamento angular, os lóbulos laterais dos feixes interferentes em direção a um UE ficam muito mais profundos
do que através de um canal com multipercurso. Use o modelo de gerenciamento de feixes (seção `beam_management:`) em
estudos de procedimentos de feixe no estilo FR2 (varredura, relatório, falha e recuperação, bloqueio), em que importa o
comportamento relativo. Para números de SINR, vazão ou capacidade em FR1 com feixes analógicos ou híbridos, use o
caminho MIMO com desvanecimento `stochastic_38901` e um pré-codificador de feixe (`cellscan_grid` ou `dft_grid`).

## 6. Diferenças residuais

- **Cauda superior (não resolvida).** O p95 do 5G-LENA fica 7,5–7,6 dB acima do VektorRAN. A carga de tráfego do
  exemplo está descartada como causa: nas execuções com o preset a rajada de 20 ms se esvazia com cada vez menos
  células ativas, mas a campanha de diagnóstico com tráfego saturado (§4, 8 execuções) desloca a mediana em
  −0,18 dB e o p95 em +0,28 dB (19,11 / 46,14 dB contra 19,29 / 45,86 dB), então a diferença de ~7,5 dB permanece.
  Saturar a carga piora, em vez disso, a cauda inferior do 5G-LENA (p5 −7,56 contra −0,27 dB): com todas as
  células transmitindo, os UEs fracos veem mais interferência e recebem muito mais TBs, o que dá mais peso aos seus
  TBs de SINR baixa. A diferença também aparece com um único sítio (execução curta de diagnóstico
  não publicada: 5G-LENA p50 34,9 / p95 62 dB contra VektorRAN 29,9 / 45,9 dB), o que aponta para o isolamento
  entre setores do mesmo sítio (lóbulo traseiro do elemento 3GPP, lóbulos laterais do arranjo em direção aos outros
  setores) ou para o estado do canal por nó, abaixo.
- **UEs nunca escalonados.** Com `cellscan`, o VektorRAN nunca escalona 99 dos 1680 UEs (5,9 %; CQI 0 em todo
  relatório) e os deixa fora da CDF, enquanto todo UE do 5G-LENA recebeu pelo menos 28 TBs. Esses UEs têm SINR de
  geometria só com o diagrama do elemento baixa (mediana −21,3 dB, máximo −9,0 dB, 61 % abaixo de −20 dB), mas a geometria
  sozinha não decide: UEs escalonados descem até −28,8 dB. A cauda inferior do VektorRAN é, portanto, otimista.
  Retirando os 99 UEs mais baixos do 5G-LENA obtém-se p5 4,07 dB e p50 20,42 dB, contra 3,66 / 21,21 dB do
  VektorRAN.
- **Estado do canal por nó.** O 5G-LENA sorteia o estado LOS e O2I por nó de setor do gNB, o VektorRAN por enlace
  (LOS) e por UE (O2I).
- **Janela curta.** As médias por UE do 5G-LENA com a rajada do preset vêm de 20 ms de tráfego (de 28 a algumas centenas de TBs por UE),
  as do VektorRAN de 1000 slots.

## 7. Limitações

- Um cenário (DenseA), uma métrica (SINR de DL). A vazão é gravada nos CSVs mas não comparada, porque os
  modelos de adaptação de enlace e de erro diferem (AMC do 5G-LENA com `NrEesmIrT1`, CQI + OLLA do VektorRAN com
  MIESM) e o tráfego do preset do 5G-LENA não é buffer cheio.
- O RuralA (e os outros cenários predefinidos) não foi executado.
- O feixe `cellscan` do VektorRAN é recalculado no primeiro escalonamento de um UE em cada período de 10 ms, não na
  fronteira do período para todos os UEs; a retenção é por UE e não é reiniciada por mudança de célula servidora
  (irrelevante aqui: a associação é estática). O canal de desvanecimento rápido é reavaliado a cada 5 slots para
  manter o tempo de execução razoável.
- Uma versão anterior desta comparação colocava os sítios do VektorRAN na rede padrão (sítios do anel 1 em
  0/60/…/300°), na qual os hexágonos dos setores não ladrilham (naquela campanha anterior,
  substituída, cerca de 13 % dos UEs ficavam mais perto do centro de outro setor). Todos os números do VektorRAN acima vêm da rede corrigida.
- O lado do 5G-LENA depende de três mudanças locais (§4); com o exemplo sem modificação a mediana difere em 24 dB.
