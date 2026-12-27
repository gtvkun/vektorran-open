# Comparação entre simuladores com o 5G-LENA (DenseA)

Esta página compara o VektorRAN com um simulador em nível de sistema de código aberto independente, o 5G-LENA (o módulo
`nr` do ns-3), em um cenário totalmente especificado: o caso de calibração predefinido `DenseA` do exemplo
`cttc-nr-3gpp-calibration-user` do 5G-LENA (UMa da TR 38.901 em 4 GHz, no estilo da configuração A de Dense Urban
da ITU-R M.2412). A métrica comparada é a CDF, sobre todos os UEs de todas as realizações (drops), da **SINR média de
DL por UE**: para todo bloco de transporte (TB) de DL recebido, a SINR linear média sobre seus RBs de dados
(trace `DlDataSinr` do 5G-LENA), com média linear sobre os TBs do UE, expressa em dB.

**Resposta curta.** Após quatro mudanças locais no exemplo do 5G-LENA (uma escolha de configuração e três
problemas na nossa leitura do código, §4), e com as opções de larga escala, de LOS e de CQI 0 do VektorRAN
ajustadas às escolhas do ns-3 / 5G-LENA (§2), os dois simuladores concordam em 0,3–0,4 dB na mediana da CDF da SINR
por UE (5G-LENA 17,84 dB, VektorRAN 17,59 dB com o modelo de feixe `cellscan`, 17,46 dB com `mimo_dft`), com
estatística KS de duas amostras de 0,05; a média dos valores por UE em dB fica 1,6 dB abaixo no VektorRAN (17,6
contra 19,2 dB). As duas caudas ainda diferem. A cauda superior do VektorRAN fica 3,6–4,7 dB abaixo (p95 40,7 /
39,7 contra 44,3 dB). Da diferença de 7,5 dB na cauda superior registrada nas versões anteriores desta página,
1,5 dB vinham de um erro do 5G-LENA (o modelo de perda de percurso do exemplo opera em 0,5 GHz, com 18 dB a menos de
perda em todo enlace, mudança (d)) e 2,9 dB de três escolhas de modelagem do ns-3 que o VektorRAN agora reproduz
(estado do canal sorteado por setor, σ_SF = 7 dB em todo enlace, perda O2I da Tab. 7.4.3-3 da TR 38.901); as duas
escolhas adicionais do ns-3 emuladas aqui (probabilidade de LOS de UEs indoor calculada com a distância 2D total,
profundidade O2I sorteada por enlace) não fecham o restante (−0,45 e +0,56 dB no p95, §5.4). A causa não era o
tráfego, o ruído, a potência por RB, os ganhos de antena nem um limite superior da SINR; os 3,6–4,7 dB restantes não
estão explicados. A cauda inferior do VektorRAN agora fica 3–5 dB abaixo (p5 −7,0 / −5,1 contra −2,1 dB): o
VektorRAN deixava de fora os UEs cujo CQI é sempre 0 (nunca escalonados; 6,7–8,2 % com `cellscan`, 2,7 % com
`mimo_dft`), o que tornava a sua cauda inferior otimista; escalonados no MCS 0, como faz o 5G-LENA, eles preenchem a
cauda inferior até cerca do nível da campanha do 5G-LENA com tráfego saturado (p5 −7,6 dB, executada na árvore
(a)–(c), isto é, com a perda de percurso em 0,5 GHz). Que a diferença restante na cauda inferior venha do tráfego do
preset do 5G-LENA, que se esvazia, é uma hipótese não testada (§5.2, §6). Sem modificações, o exemplo dá uma mediana 20 dB
abaixo do VektorRAN, o que vem dos itens da §4. A abstração de feixe analógico pela direção LOS do VektorRAN
(`analog_grid`) superestima a mediana em 11 dB neste cenário FR1 com multipercurso e não deve ser usada nele
(§5.3).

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
| layout hexagonal, 1 anel = 7 sítios x 3 setores (21 células), sem wrap-around, ISD 200 m, altura da BS 25 m | `deployment: hex_38901`, `n_rings: 1`, `wrap_around: false`, `isd_m: 200`, `h_bs_m: 25`, apontamentos 30/150/270° | igual |
| sítios do anel 1 nos rumos 30/90/…/330° (rede "cloverleaf": os hexágonos dos setores de todos os sítios ladrilham o plano) | `site_rotation_deg: 30` (a rede padrão do `hex_38901` tem os sítios do anel 1 em 0/60/…/300°, onde os hexágonos dos setores de sítios vizinhos se sobrepõem e deixam lacunas) | igual |
| 10 UEs por setor, uniformes no hexágono do setor, distância 2D mínima 10 m | `ue_drop: sector_hexagon` (hexágono de raio ISD/3 centrado a ISD/3 no apontamento), `min_d2d_m: 10` | igual |
| UE ligado ao setor em que foi distribuído | `rrm.association: dropped_cell` | igual |
| 80 % indoor, altura 3(n_fl−1)+1,5 m, N_fl ~ U{4..8}; 20 % outdoor a 1,5 m | `indoor_ratio: 0.8`, `ue_height_model: tr36873_floors`, `in_car_ratio: 0` | igual |
| condição O2I pela altura do UE (O2I só acima de 1,5 m) | `ground_floor_outdoor: true` (fração O2I efetiva 0,66) | igual |
| perda O2I: a configuração pede 80 % baixa perda / 20 % alta perda, mas abaixo de 6 GHz o ns-3 aplica sempre o modelo da Tab. 7.4.3-3 da TR 38.901 (20 dB + 0,5·d2D-in, d2D-in ~ U(0, 25 m) por enlace, sem espalhamento adicional) e ignora essa divisão | `o2i_model: tr36873` na implantação e na perda de percurso (`--o2i-loss tr36873`, padrão do script) | igual |
| perda de percurso de UMa da TR 38.901, 4 GHz (com a mudança local (d), §4: sem ela, o modelo de perda de percurso opera em 0,5 GHz) | `channel.scenario: uma`, `pathloss: tr38901` | igual |
| probabilidade de LOS de UMa da TR 38.901, calculada com a distância 2D total também para UEs indoor (`ThreeGppUmaChannelConditionModel::ComputePlos`) | `los: tr38901` com `indoor_plos_distance: d2d` (`--plos-distance d2d`, padrão do script); o padrão do VektorRAN (`d2d_out`) usa d2D-out = d2D − d2D-in para UEs indoor, como pede a TR 38.901 §7.4.2 | igual |
| estado LOS, sombreamento, profundidade O2I e canal de pequena escala sorteados por nó gNB, isto é, de forma independente para os três setores de um sítio | `channel_site: sector` (`--channel-site sector`, padrão do script): cada setor sorteia de forma independente o estado LOS, o sombreamento / parâmetros de larga escala, o h_E da perda de percurso, os clusters e o espalhamento de atraso do TDL (`Layout.cell_site` continua sendo o gNB físico); `o2i_draw: link` (`--o2i-draw link`, padrão do script): a profundidade O2I d2D-in é sorteada por chave de sorteio do canal e UE, isto é, por setor. Os padrões do VektorRAN (`channel_site: site`, `o2i_draw: ue`) os compartilham entre setores co-localizados e sorteiam o d2D-in uma vez por UE | igual |
| sombreamento com σ_SF = 7 dB em todo enlace UMa abaixo de 6 GHz (`ThreeGppUmaPropagationLossModel::GetShadowingStd`) | `cellscan` / `mimo_dft`: `lsp_coupled` (parâmetros de larga escala correlacionados), `analog_grid`: `spatial`, ambos com `sigma_los_db = sigma_nlos_db = 7` (`--sf-sigma ns3`, padrão do script; Tab. 7.4.1-1 da TR 38.901: 4 / 6 dB; O2I: 7 dB nos dois) | igual |
| desvanecimento rápido: canal por clusters da TR 38.901 §7.5 com a resposta do arranjo em cada raio | `cellscan` / `mimo_dft`: `stochastic_38901` (mesmo modelo) pelo caminho MIMO, canal reavaliado a cada 5 slots; `analog_grid`: desvanecimento TDL com ganhos de feixe pela direção LOS | igual (`cellscan`, `mimo_dft`) / diferente (`analog_grid`) |
| velocidade do UE 3 km/h indoor, 30 km/h outdoor | `mobility: linear`, `speed_dist: per_class` | igual |
| DL FDD, 10 MHz, numerologia 0 (52 PRB), gNB 41 dBm, figura de ruído do UE 7 dB | `numerology: 0`, `bandwidth_mhz: 10`, `bs_tx_power_dbm: 41`, `ue_noise_figure_db: 7` | igual |
| figura de ruído do gNB 5 dB | não usada (só DL) | n/a |
| gNB: UPA 4 x 8 de polarização única, elemento 3GPP (8 dBi), espaçamento 0,5 λ / 0,8 λ, downtilt 0° | 32 portas de polarização única (`phy.mimo.n_pol: 1`, `n1: 8`, `n2: 4`), desvanecimento com `bs_spacing_h: 0.5`, `bs_spacing_v: 0.8`, `bs_g_max_dbi: 8` | igual |
| portas do gNB: 2 x 2 (padrão do exemplo, SISO) | 1 x 1 nas execuções comparáveis do 5G-LENA (mudança (b), §4) | ver §4 |
| busca ideal de feixe CellScan: 32 feixes direcionais (4 zênites x 8 azimutes), maior potência de banda larga no canal real, atualização a cada 10 ms | `phy.precoder: cellscan_grid` (os mesmos 32 feixes, maior potência de banda larga no canal real, mantido por 10 slots; recalculado no primeiro escalonamento do UE em cada período) | parcial |
| UE: uma antena isotrópica | `carrier.n_rx: 1`, isotrópica | igual |
| round robin, escalonamento TDMA/OFDMA por símbolo | `mac.scheduler: round_robin`, um feixe por célula por slot | parcial |
| CQI 0 (fora da faixa) mapeado no MCS 0: um UE assim continua sendo escalonado e os seus TBs entram no trace de SINR | OLLA de `phy.link_adaptation` com `cqi0_policy: lowest_mcs` (`--cqi0 lowest_mcs`, padrão do script); o padrão do VektorRAN (`ineligible`) não dá dados novos a um UE com CQI 0, que então pode nunca ser escalonado e fica sem amostra de SINR (§6) | igual |
| tráfego: preset `trafficScenario=0`, uma rajada de aplicação de 20 ms por UE (execuções comparáveis) que depois se esvazia; ou tráfego saturado (§4) | `traffic: full_buffer` durante toda a execução | diferente (rajada do preset) / parcial (saturado), §5.2 |
| adaptação de enlace e modelo de erro `NrEesmIrT1` | CQI (`beam_cqi`) + OLLA, MIESM, HARQ NR | diferente (vazão não comparada) |
| métrica: por TB, SINR linear média sobre seus RBs de dados; por UE, média linear sobre os TBs | mesma definição (`scripts/cross_sim_5glena.py`, `scripts/5glena/export_sinr.py`) | igual |

Opções do VektorRAN acrescentadas para esta comparação (todas opcionais, padrões inalterados):
`ue_drop: sector_hexagon`, `site_rotation_deg`, `ground_floor_outdoor`, `channel_site` e `o2i_draw` (implantação), `indoor_plos_distance` (LOS), `rrm.association: dropped_cell`,
`phy.mimo.n_pol: 1` (layout de portas de polarização única), `phy.precoder: dft_grid` e `cellscan_grid`,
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
python scripts/cross_sim_5glena.py compare --lena validation/results/cross_sim_5glena/lena_densea_like4like_plfreq.csv \
    --vr validation/results/cross_sim_5glena/vektorran_densea_cellscan.csv --plot cdf.png
```

As opções de larga escala têm como padrão as escolhas dos modelos de propagação do ns-3 (§2): `--o2i-loss tr36873`,
`--channel-site sector`, `--sf-sigma ns3`, `--plos-distance d2d`, `--o2i-draw link`; `--cqi0 lowest_mcs` (padrão)
escalona os UEs com CQI 0 no MCS 0, como faz o 5G-LENA. `--o2i-loss 38901 --channel-site site --sf-sigma 38901
--plos-distance d2d_out --o2i-draw ue --cqi0 ineligible` reproduz as configurações da TR 38.901 / do VektorRAN usadas
nas campanhas anteriores do VektorRAN, e apenas `--plos-distance d2d_out --o2i-draw ue --cqi0 ineligible` as dos
arquivos gerados antes dessas três opções existirem (o README dos resultados lista as opções de cada arquivo).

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
tráfego levou entre cerca de 320 s (instância WSL sem outra carga) e 4900 s (hospedeiro com pouca memória) por
realização (tempo de relógio observado; nenhum log de tempo é versionado).

**Variantes de tráfego.** O preset `trafficScenario=0` faz cada UE gerar tráfego por `appGenerationTime` (aqui
20 ms, a partir de 400–450 ms de execução); depois as células esvaziam seus buffers, então a carga cai com o
tempo. Uma variante saturada, executada como campanha de diagnóstico antes da mudança (d), mantém a árvore (a)–(c) e
muda localmente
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

- **(d) frequência da perda de percurso** (bug na nossa leitura): `LenaV2Utils::SetLenaV2SimulatorParameters`, em
  `cttc-nr-3gpp-calibration-utils-v2.cc`, cria o canal de cada banda com `NrChannelHelper::CreateChannel` e
  define a frequência central apenas no modelo de canal do modelo espectral 3GPP baseado em distância (o
  desvanecimento rápido). O `ThreeGppPropagationLossModel` do canal mantém o valor padrão do seu atributo
  `Frequency`, 500 MHz (o caminho do helper que o definiria, `NrChannelHelper::AssignChannelsToBands`, não é usado).
  Durante a execução, `GetFrequency()` desse modelo retorna 5·10⁸ Hz. Toda perda de percurso é, portanto, calculada
  em 0,5 GHz em vez de 4,005 GHz: 20·log10(4,005/0,5) = 18,07 dB a menos de perda em todo enlace (a distância de
  breakpoint d'BP também fica 8 vezes menor, o que só importa para enlaces LOS distantes). Numa execução de
  diagnóstico não publicada com um único sítio, que imprimiu a perda de propagação de todo enlace, os enlaces
  outdoor tinham em média 18,0 dB a menos de perda do que a fórmula da TR 38.901 em 4 GHz (o sombreamento se anula
  na média). Como o erro é comum ao sinal e à interferência, ele muda apenas a SINR dos enlaces que não são
  limitados por interferência: nas execuções com um único sítio (3 setores) ele elevou a SNR por UE em ~18 dB
  (mediana 59,7 contra 41,7 dB com a correção); no DenseA com 21 células, desloca a CDF da SINR por UE para baixo em
  1,1–1,8 dB (§5.4). As execuções comparáveis definem o `Frequency` do modelo de perda de propagação como a frequência
  central da BWP.

As mudanças (a), (c) e (d) parecem bugs e devem ser relatadas aos mantenedores do 5G-LENA; (b) é uma escolha dos
padrões do exemplo. As escolhas dos modelos de propagação do ns-3 listadas na §2 (perda O2I e σ_SF abaixo de
6 GHz, probabilidade de LOS pela distância 2D total, estado do canal por nó gNB) não são alteradas nas execuções do
5G-LENA: o lado do VektorRAN as reproduz com opções ativadas explicitamente (opt-in).

## 5. Resultados

SINR média de DL por UE em dB, CDF sobre todos os UEs de todas as realizações. 5G-LENA: 8 execuções x 210 UEs (sem
modificação: 1 execução). VektorRAN: 8 realizações x 210 UEs, 1000 slots medidos por realização, na rede cloverleaf
(`site_rotation_deg: 30`), com as opções padrão do script (`--o2i-loss tr36873 --channel-site sector --sf-sigma ns3
--plos-distance d2d --o2i-draw link --cqi0 lowest_mcs`), salvo indicação. "Antes das opções de P_LOS, d2D-in e
CQI 0" significa `--plos-distance d2d_out --o2i-draw ue --cqi0 ineligible` (os padrões da versão anterior desta
página); "larga escala da TR 38.901" significa, além disso, `--o2i-loss 38901 --channel-site site --sf-sigma 38901`.
Com `--cqi0 ineligible`, os UEs nunca escalonados não têm SINR e ficam de fora (`cellscan` antes das três opções: 112
de 1680, `mimo_dft`: 46; com a larga escala da TR 38.901, 99 e 42; `analog_grid`: 0); com o padrão `lowest_mcs`,
todo UE é escalonado. A coluna "média" é a média dos valores por UE em dB.

### 5.1 5G-LENA com e sem as mudanças locais, contra o VektorRAN `cellscan`

| árvore do 5G-LENA | n | p5 | p10 | p50 | p90 | p95 | média | KS D vs VR |
|---|---|---|---|---|---|---|---|---|
| sem modificação (1 execução, 200 ms) | 210 | −32,68 | −27,47 | −2,83 | 19,29 | 26,87 | −3,37 | 0,504 |
| só (a) correção dos setores (portas 2x2 padrão, grade no referencial global) | 1680 | −7,58 | −3,38 | 10,12 | 27,97 | 33,53 | 11,25 | 0,211 |
| (a)+(b)+(c) (perda de percurso em 0,5 GHz) | 1680 | −0,27 | 3,78 | 19,29 | 40,84 | 45,86 | 20,59 | 0,080 |
| (a)+(b)+(c)+(d) comparável | 1680 | −2,09 | 2,09 | 17,84 | 39,70 | 44,34 | 19,18 | 0,054 |
| VektorRAN `cellscan` | 1680 | −6,99 | −1,98 | 17,59 | 36,56 | 40,74 | 17,62 | — |

As árvores sem a mudança (d) correspondem aos arquivos produzidos antes de ela ser encontrada; foram mantidas
porque as versões anteriores desta página as usavam.

### 5.2 5G-LENA comparável contra os modelos de feixe do VektorRAN

| modelo do VektorRAN | n | p5 | p10 | p50 | p90 | p95 | média | KS D |
|---|---|---|---|---|---|---|---|---|
| 5G-LENA comparável (a)–(d), rajada do preset (referência) | 1680 | −2,09 | 2,09 | 17,84 | 39,70 | 44,34 | 19,18 | — |
| `cellscan` | 1680 | −6,99 (−4,90) | −1,98 (−4,07) | 17,59 (−0,26) | 36,56 (−3,15) | 40,74 (−3,60) | 17,62 (−1,56) | 0,054 |
| `mimo_dft` | 1680 | −5,11 (−3,02) | −0,49 (−2,57) | 17,46 (−0,38) | 35,35 (−4,35) | 39,68 (−4,66) | 17,63 (−1,55) | 0,053 |
| `cellscan`, antes das opções de P_LOS, d2D-in e CQI 0 | 1568 | 1,60 (+3,69) | 4,39 (+2,31) | 19,74 (+1,89) | 36,59 (−3,12) | 41,27 (−3,07) | 20,28 (+1,10) | 0,076 |
| `mimo_dft`, antes das opções de P_LOS, d2D-in e CQI 0 | 1634 | −0,15 (+1,94) | 3,37 (+1,28) | 19,15 (+1,30) | 35,54 (−4,16) | 39,79 (−4,55) | 19,46 (+0,28) | 0,069 |
| `cellscan`, larga escala da TR 38.901 | 1581 | 3,66 (+5,75) | 6,80 (+4,71) | 21,21 (+3,36) | 34,41 (−5,30) | 38,38 (−5,95) | 21,00 (+1,82) | 0,145 |
| `mimo_dft`, larga escala da TR 38.901 | 1638 | 0,74 (+2,83) | 5,13 (+3,05) | 20,74 (+2,89) | 34,15 (−5,55) | 38,27 (−6,07) | 20,15 (+0,97) | 0,116 |
| `analog_grid`, larga escala da TR 38.901 | 1680 | 6,67 (+8,76) | 12,05 (+9,97) | 29,18 (+11,34) | 42,53 (+2,82) | 44,94 (+0,60) | 27,87 (+8,69) | 0,308 |
| 5G-LENA (a)–(c), tráfego saturado (diagnóstico)¹ | 1680 | −7,56 (−7,29) | −2,08 (−5,86) | 19,11 (−0,18) | 40,93 (+0,09) | 46,14 (+0,28) | 19,18 (−1,41) | 0,058 |

Diferenças em relação à referência comparável entre parênteses. ¹ Linha saturada: diferenças em relação às
execuções (a)–(c) com a rajada do preset (mesma árvore, §5.1), KS em relação ao `cellscan` do VektorRAN. Com 1680 amostras por lado, o teste KS ainda rejeita distribuições
idênticas com D = 0,05 (p assintótico = 0,014 para o `cellscan`, 0,017 para o `mimo_dft`): a concordância é
quantitativa na mediana, não nas caudas.

A campanha saturada foi executada na árvore (a)–(c): em relação às execuções (a)–(c) com a rajada do preset, ela
desloca a mediana em −0,18 dB e o p95 em +0,28 dB (19,11 / 46,14 contra 19,29 / 45,86 dB), então o modelo de
tráfego não explica a cauda superior; saturar a carga piora, em vez disso, a cauda inferior do 5G-LENA (p5 −7,56
contra −0,27 dB): com todas as células transmitindo, os UEs fracos veem mais interferência e recebem muito mais
TBs, o que dá mais peso aos seus TBs de SINR baixa. As execuções do VektorRAN são de buffer cheio, isto é,
saturadas: com os seus UEs de CQI 0 escalonados (`--cqi0 lowest_mcs`), a cauda inferior do VektorRAN (p5 −6,99 /
−5,11 dB) fica próxima da do 5G-LENA saturado (−7,56 dB), e ambas ficam muito abaixo das execuções do 5G-LENA com a
rajada do preset (−2,09 dB). Isso sugere que a diferença na cauda inferior em relação à referência vem do tráfego do
preset do 5G-LENA, que se esvazia, e não do canal, mas é uma hipótese não testada: a campanha saturada do 5G-LENA
foi executada na árvore (a)–(c) (perda de percurso em 0,5 GHz), não na árvore de referência (a)–(d). Uma campanha
saturada do 5G-LENA em (a)–(d), ou uma execução do VektorRAN com o mesmo tráfego em rajada de 20 ms, resolveria a
questão.

Testes de sensibilidade no `cellscan` com a larga escala da TR 38.901 (2 realizações, sementes 1–2; referência
p5/p50/p95 = 4,45 / 21,27 / 38,03 dB): modelar as 21 células pelo canal por clusters em vez das 8 mais fortes dá
4,12 / 21,02 / 37,65 dB, e `antenna_normalization: mean` em vez de `los` dá 3,81 / 23,99 / 40,30 dB (um
deslocamento do centro e da cauda superior, não um espalhamento maior). A média sobre os 20 primeiros slots
medidos (8 realizações, larga escala da TR 38.901) dá p5/p50/p95 = 2,99 / 20,32 / 38,09 dB para o `cellscan` e
−0,50 / 18,78 / 37,84 dB para o `mimo_dft`, próxima das médias de 1000 slots, então a janela curta do 5G-LENA não
explica sozinha o espalhamento.

### 5.3 A abstração de feixe pela direção LOS (`analog_grid`)

`analog_grid` calcula o ganho de feixe de todo enlace (servidor e interferente) pela direção LOS geométrica, sobre
desvanecimento SISO. Neste cenário urbano em FR1 (enlaces NLOS e O2I com espalhamentos de azimute de dezenas de
graus) ele superestima a SINR mediana por UE em 11,3 dB e a média em 8,7 dB em relação ao 5G-LENA comparável, e a
mediana em 8,0 dB / 8,4 dB em relação aos próprios modelos `cellscan` / `mimo_dft` do VektorRAN com as mesmas
configurações de larga escala (TR 38.901). O motivo é a interferência: sem
espalhamento angular, os lóbulos laterais dos feixes interferentes em direção a um UE ficam muito mais profundos
do que através de um canal com multipercurso. Use o modelo de gerenciamento de feixes (seção `beam_management:`) em
estudos de procedimentos de feixe no estilo FR2 (varredura, relatório, falha e recuperação, bloqueio), em que importa o
comportamento relativo. Para números de SINR, vazão ou capacidade em FR1 com feixes analógicos ou híbridos, use o
caminho MIMO com desvanecimento `stochastic_38901` e um pré-codificador de feixe (`cellscan_grid` ou `dft_grid`).

### 5.4 A cauda superior: de que era feita a diferença

As versões anteriores desta página deixavam sem explicação uma diferença de 7,5 dB no p95 (5G-LENA (a)–(c)
45,86 dB contra o `cellscan` do VektorRAN com a larga escala da TR 38.901, 38,38 dB), presente também com um único
sítio. Ela vinha de quatro termos de larga escala, identificados com execuções de diagnóstico de um único sítio (um
balanço de enlace impresso para todo enlace do 5G-LENA e a SNR só com ruído de todo UE do VektorRAN, ativando cada
termo candidato isoladamente) e medidos nas campanhas completas de 8 realizações:

| etapa (8 execuções / realizações cada) | lado | p5 | p50 | p95 | Δp95 | diferença no p95 |
|---|---|---|---|---|---|---|
| ponto de partida: 5G-LENA (a)–(c) / VektorRAN com larga escala da TR 38.901 | — | −0,27 / 3,66 | 19,29 / 21,21 | 45,86 / 38,38 | — | 7,48 |
| (d) perda de percurso em 4 GHz em vez de 0,5 GHz (§4) | 5G-LENA | −2,09 | 17,84 | 44,34 | −1,52 | 5,96 |
| perda O2I da Tab. 7.4.3-3 (`--o2i-loss tr36873`) | VektorRAN | 3,32 | 20,80 | 37,82 | −0,56 | 6,52 |
| estado do canal por setor (`--channel-site sector`) | VektorRAN | 1,21 | 20,02 | 40,00 | +2,18 | 4,34 |
| σ_SF = 7 dB em todo enlace (`--sf-sigma ns3`) | VektorRAN | 1,60 | 19,74 | 41,27 | +1,27 | 3,07 |
| probabilidade de LOS de UEs indoor pelo d2D total (`--plos-distance d2d`) | VektorRAN | 1,39 | 19,37 | 40,82 | −0,45 | 3,52 |
| profundidade O2I d2D-in por setor (`--o2i-draw link`) | VektorRAN | 1,40 | 19,16 | 41,38 | +0,56 | 2,96 |
| UEs com CQI 0 escalonados no MCS 0 (`--cqi0 lowest_mcs`) | VektorRAN | −6,99 | 17,59 | 40,74 | −0,64 | 3,60 |

As linhas do VektorRAN anteriores à etapa de CQI 0 excluem os UEs nunca escalonados (linhas de σ_SF, P_LOS e d2D-in:
112, 114 e 137 de 1680; linha de CQI 0: nenhum). O primeiro termo é um erro do exemplo do 5G-LENA (§4 (d)); os cinco
seguintes são escolhas do ns-3 / 5G-LENA que o VektorRAN agora reproduz com opções ativadas explicitamente. As três
últimas etapas não fecham a diferença: calcular a probabilidade de LOS de UEs indoor pelo d2D total reduz a sua
fração de LOS (enlaces servidores O2I: 54 % contra 62 % nas 8 realizações, no estado inicial de larga escala;
diagnóstico não publicado) e, com ela, a cauda superior; sortear o d2D-in por setor descorrelaciona a perda O2I dos
setores co-localizados, o que, como o estado do canal por setor, remove parte da interferência co-localizada dos
melhores UEs indoor e eleva a cauda superior em quase o mesmo tanto; escalonar os UEs com CQI 0 acrescenta 137
valores baixos à amostra, o que desloca todos os percentis para baixo (p95 −0,64 dB, dos quais ≈ −0,15 dB vêm da
interferência alterada vista pelos outros UEs: os 1543 UEs escalonados nas duas execuções se deslocam em −0,26 dB em
média, e o p95 deles passa de 41,38 para 41,23 dB).
No total, essas três etapas mudam a diferença no p95 em +0,5 dB para o `cellscan` (3,07 → 3,60 dB) e em +0,1 dB
para o `mimo_dft` (4,55 → 4,66 dB); cerca de 3,6–4,7 dB da diferença na cauda superior continuam sem explicação. Nada no balanço de enlace do VektorRAN estava
errado: o ruído térmico (−174 dBm/Hz + 7 dB sobre 180 kHz), a potência por RB (41 dBm sobre 52 PRB; o 5G-LENA a
distribui sobre 53), o elemento 3GPP e o ganho de feixe coincidem, e a SINR do VektorRAN não tem limite superior. O estado do canal por setor é o maior termo: quando os três
setores de um sítio sorteiam de forma independente o estado LOS, o sombreamento e os clusters, um UE pode ver um
setor co-localizado muito mais fraco que o seu, o que remove o principal interferente dos melhores UEs; com
sorteios compartilhados, os setores co-localizados sofrem desvanecimento em conjunto.

As execuções de diagnóstico com um único sítio (não publicadas; 8 execuções / realizações x 30 UEs, `cellscan` no
VektorRAN) mostram o mecanismo. SINR por UE p5 / p50 / p95 em dB, e a SNR só com ruído dos mesmos UEs:

| um único sítio | SINR | SNR |
|---|---|---|
| 5G-LENA (a)–(c), perda de percurso em 0,5 GHz | 14,23 / 31,44 / 56,32 | 33,63 / 59,73 / 97,31 |
| 5G-LENA (a)–(d) | 6,77 / 26,48 / 52,12 | 15,62 / 41,66 / 79,36 |
| VektorRAN, larga escala da TR 38.901 | 10,43 / 29,13 / 45,87 | 22,41 / 50,06 / 77,63 |
| VektorRAN, `--o2i-loss tr36873` | 9,86 / 28,54 / 45,88 | 17,62 / 44,30 / 77,63 |
| VektorRAN, `--o2i-loss tr36873 --channel-site sector` | 8,04 / 28,89 / 53,56 | 20,40 / 45,73 / 78,51 |

(SNR do 5G-LENA: os UEs de um setor, 80 valores, com a potência dos outros dois setores em −100 dBm.) Com a perda
de percurso em 0,5 GHz a SNR do 5G-LENA fica ~18 dB alta demais; corrigida a frequência, a SNR dos dois simuladores
concorda na cauda superior (p95 79,4 contra 77,6 dB), e a diferença restante na SINR com um único sítio é o
isolamento entre setores co-localizados, que o estado do canal por setor reproduz (p95 53,6 contra 52,1 dB).

## 6. Diferenças residuais

- **Cauda superior (explicada em parte, §5.4).** Após a mudança (d) no lado do 5G-LENA e as cinco escolhas de
  propagação do ns-3 / 5G-LENA no lado do VektorRAN, o p95 do 5G-LENA fica 3,6 dB acima do `cellscan` (4,7 dB acima
  do `mimo_dft`), contra 7,5 dB antes. As duas escolhas emuladas por último (probabilidade de LOS de UEs indoor com
  a distância 2D total, `ThreeGppUmaChannelConditionModel::ComputePlos`; profundidade O2I sorteada por enlace) eram
  as candidatas deixadas pela versão anterior desta página; juntas, mudam o p95 em +0,1 dB, então não explicam o
  restante. Nenhuma outra diferença no modelo de larga escala foi identificada; candidatos não verificados são os
  detalhes do desvanecimento rápido (canal por clusters do 5G-LENA, a sua atualização e a busca de feixe do
  CellScan sobre ele) e a SINR por TB da cadeia do modelo de erro do 5G-LENA.
- **Mediana e média.** O VektorRAN fica 0,3–0,4 dB abaixo do 5G-LENA na mediana e 1,6 dB abaixo na média. A mudança
  (d) deslocou a CDF do 5G-LENA para baixo em 1,1–1,8 dB ao longo de toda a faixa (1,45 dB na mediana), então a
  concordância na mediana citada nas versões anteriores desta página (1,4–1,9 dB) era em parte uma compensação
  desse erro. A média é menor porque a cauda inferior do VektorRAN é menor (próximo item).
- **UEs com CQI 0 e cauda inferior.** Com `--cqi0 ineligible` (a política padrão do VektorRAN), 112 dos 1680 UEs
  com `cellscan` (6,7 %; 137 com a profundidade O2I por enlace, 99 com a larga escala da TR 38.901) relatam CQI 0
  em todo relatório e nunca são escalonados, então ficavam sem SINR e fora da CDF, enquanto todo UE do 5G-LENA
  recebeu pelo menos 28 TBs. Não se tratava de um erro da tabela de CQI: a SINR deles, uma vez escalonados, fica
  abaixo do limiar do CQI 1 para a maioria (137 UEs nas 8 realizações: mediana −7,56 dB, percentil 95 de 3,21 dB,
  máximo de 6,49 dB; obtidos dos arquivos publicados, as linhas vazias de `vektorran_densea_cellscan_o2ilink.csv`
  cruzadas com `vektorran_densea_cellscan.csv`), mas a comparação os deixava de fora, o que tornava otimista a
  cauda inferior do VektorRAN (os UEs escalonados começavam em cerca de −8 dB). O 5G-LENA mapeia o CQI 0 no MCS 0
  (`NrAmc::GetMcsFromCqi`) e o seu round robin continua servindo esses UEs, então os TBs deles entram no seu trace
  de SINR. O script de comparação agora faz o mesmo por padrão (`--cqi0 lowest_mcs`, OLLA com
  `cqi0_policy: lowest_mcs`); `compare` também informa quantas linhas de cada arquivo não têm valor. Com todos os
  UEs na amostra, o p5 do VektorRAN fica 3–5 dB abaixo das execuções do 5G-LENA com a rajada do preset, cerca do
  nível da campanha do 5G-LENA com tráfego saturado (§5.2). Uma hipótese não testada é que a diferença restante na
  cauda inferior venha do modelo de tráfego (as células do 5G-LENA esvaziam a sua rajada de 20 ms, então os UEs
  fracos veem menos interferência mais adiante na execução); a campanha saturada está na árvore (a)–(c) (perda de
  percurso em 0,5 GHz), e uma campanha saturada do 5G-LENA em (a)–(d) ou uma execução do VektorRAN com tráfego em
  rajada a testaria.
- **Janela curta.** As médias por UE do 5G-LENA com a rajada do preset vêm de 20 ms de tráfego (de 28 a algumas
  centenas de TBs por UE), as do VektorRAN de 1000 slots.

## 7. Limitações

- Um cenário (DenseA), uma métrica (SINR de DL). A vazão é gravada nos CSVs mas não comparada, porque os
  modelos de adaptação de enlace e de erro diferem (AMC do 5G-LENA com `NrEesmIrT1`, CQI + OLLA do VektorRAN com
  MIESM) e o tráfego do preset do 5G-LENA não é buffer cheio.
- O RuralA (e os outros cenários predefinidos) não foi executado.
- O feixe `cellscan` do VektorRAN é recalculado no primeiro escalonamento de um UE em cada período de 10 ms, não na
  fronteira do período para todos os UEs; a retenção é por UE e não é reiniciada por mudança de célula servidora
  (irrelevante aqui: a associação é estática). O canal de desvanecimento rápido é reavaliado a cada 5 slots para
  manter o tempo de execução razoável.
- O lado padrão do VektorRAN nesta comparação reproduz cinco escolhas de propagação do ns-3 / 5G-LENA que diferem
  da TR 38.901 e a política de CQI 0 do 5G-LENA (§2); os padrões do próprio VektorRAN não mudam
  (`channel_site: site`, `o2i_draw: ue`, `indoor_plos_distance: d2d_out`, perda O2I da Tab. 7.4.3-2, σ_SF da
  Tab. 7.4.1-1, `cqi0_policy: ineligible`). A campanha do 5G-LENA com tráfego saturado e os arquivos `analog_grid`,
  `max_rsrp`, `indoor_flag`, `topk_all` e `antnorm_mean` do VektorRAN não foram executados de novo após essas
  mudanças; o `mimo_dft` foi executado de novo apenas com todas as opções (sem decomposição etapa por etapa).
- Uma versão anterior desta comparação colocava os sítios do VektorRAN na rede padrão (sítios do anel 1 em
  0/60/…/300°), na qual os hexágonos dos setores não ladrilham (naquela campanha anterior,
  substituída, cerca de 13 % dos UEs ficavam mais perto do centro de outro setor). Todos os números do VektorRAN acima vêm da rede corrigida.
- O lado do 5G-LENA depende de quatro mudanças locais (§4); com o exemplo sem modificação a mediana difere em
  20 dB (−2,83 contra 17,59 dB).
