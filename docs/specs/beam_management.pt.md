# Spec: Gestão de feixes (beamforming analógico em FR2)

> Kind: `beam_scheduler` (novo). Seção de cenário: `beam_management:`. Ação de RL: `beam_select`.
> Módulos: `beam/codebook.py`, `beam/scheduler.py`, `beam/path.py`, `beam/rl_action.py`,
> `testing/contracts/beam.py`. Cenário do catálogo: `3gpp_umi_fr2`.
> Dependências: [antenna](antenna.md) (painel TR 38.901, LCS/GCS), [pathloss_los](pathloss_los.md),
> [fading](fading.md), [schedulers](schedulers.md), [csi_harq_la](csi_harq_la.md), [rrm](rrm.md), [rl](rl.md).
> Clean-room: 3GPP TS 38.213, TS 38.214, TS 38.215, TS 38.321, TS 38.331, TS 38.133, TR 38.901 e os artigos do
> §12.

## 1. Escopo

Em FR2 (mmWave) a estação base forma feixes estreitos com beamforming analógico (ou híbrido). Um feixe analógico é
formado por defasadores depois da cadeia de RF, então uma cadeia de RF pode apontar **um feixe por instante**, para
a banda inteira. O NR trata isso com a gestão de feixes: o gNB varre blocos SS/PBCH (SSBs) em feixes diferentes, o
UE os mede e reporta os melhores, e os dois lados acompanham o par de feixes enquanto o UE se move ou o enlace é
bloqueado. Giordani et al. (2019) descrevem os procedimentos P1 (par de feixes inicial), P2 (refinamento do feixe
do gNB) e P3 (refinamento do feixe do UE).

O que é modelado:

- uma grade de feixes analógicos fixos por célula sobre o painel TR 38.901 do cenário, e feixes opcionais no UE
  (§2);
- varredura de SSB P1 com a sua periodicidade, refinamento P2/P3 opcional, medição de L1-RSRP e report periódico dos
  melhores feixes com quantização e atraso (§3);
- a restrição analógica: cada célula aponta no máximo `n_rf_chains` feixes por slot, e só os UEs dos feixes
  apontados podem ser escalonados (§6);
- potência recebida, SINR e CSI calculadas com os ganhos reais dos feixes das células servidora e interferentes em
  todo slot (§7);
- um bloqueio dinâmico simplificado (§4) e detecção e recuperação de falha de feixe (§5);
- KPIs: taxa de troca de feixe, taxa de falha de feixe, recuperações, indisponibilidade, perda por desalinhamento,
  vazão (§7.2);
- uma ação de RL que escolhe os feixes de uma célula (§8).

O que **não** é modelado (§11): espalhamento angular do canal (os ganhos de feixe usam a direção geométrica de cada
enlace), beam squint na banda, precodificação digital híbrida sobre os feixes analógicos (o caminho MIMO não é
combinado com a gestão de feixes), o uplink, o overhead de PDCCH/PUCCH dos procedimentos de feixe e a falha de
enlace de rádio após uma recuperação malsucedida.

## 2. Feixes

### 2.1 Codebook da BS

`beam_management.codebook` define uma grade de `n_az × n_zen` direções de feixe `(θ_b, φ_b)` no sistema de
coordenadas local do painel (LCS, TR 38.901 §7.1.3), uniforme em ângulo entre `az_min_deg … az_max_deg` e
`zen_min_deg … zen_max_deg` (um único feixe num eixo aponta para o meio da sua faixa). Índice do feixe:
`b = i_zen · n_az + i_az`. O número de feixes é limitado aos `L_max = 64` SSBs candidatos de um meio quadro acima de
6 GHz (TS 38.213 V17 §4.1), porque todo feixe é varrido como um SSB.

Os feixes são formados na antena do cenário, que deve ser `tr38901_panel`. Os pesos do feixe `b` são os pesos
casados nos `E'` elementos da primeira polarização (a ponderação `fixed_beam` do painel):

    w_b = a*(θ_b, φ_b) / √E',        a_e(θ', φ') = exp(j 2π r̂(θ', φ')·d'_e)        (TR 38.901 §7.3, eq. 7.3-1/A-11)

e o ganho do feixe `b` na direção de um enlace com direção LCS `(θ', φ')` é

    G_bs(b) = A'_dB(θ', φ') + 10 log10 |Σ_e w_{b,e} a_e(θ', φ')|²       (dBi)

com `A'_dB` o padrão de elemento da Tabela 7.3-1. Na própria direção um feixe tem o ganho em forma fechada
`A'_dB(θ_b, φ_b) + 10 log10 E'`, p.ex. 8 dBi + 15,05 dB para os 4×8 elementos co-polarizados de um painel 4×8×2. A
direção de um enlace é a direção geométrica (LOS) da BS ao UE, a mesma do ganho de antena de grande escala do motor
(ver [antenna](antenna.md)); orientação, downtilt mecânico e `extra_downtilt_deg` são aplicados pela rotação do LCS.

### 2.2 Feixes do UE (opcional)

`beam_management.ue_beams` acrescenta um painel de UE de `m × n` elementos isotrópicos (espaçamento `d_h`, `d_v`)
com a sua própria grade de feixes. A orientação do UE é uniforme em [0°, 360°) (`orientation: random`, TR 38.901
Tab. 7.8-1) ou 0°. A direção de chegada do enlace (c, u) é o inverso da direção de partida, `(180° − θ, φ + 180°)`.
Sem `ue_beams` a antena do UE é isotrópica (0 dBi).

### 2.3 Grande escala: melhor par de feixes

A cada atualização de grande escala o motor calcula o ganho de todo feixe da BS (e do UE) na direção de todo enlace
atualizado. O ganho de antena guardado em `links.antenna_gain_db` é o ganho do **melhor** par de feixes,
`G*(c,u) = max_b G_bs(c,u,b) + max_w G_ue(c,u,w)`. O acoplamento, o RSRP, a associação, o handover e a SINR
wideband (de geometria) supõem portanto feixes ideais. Isso corresponde a uma qualidade de célula derivada do melhor
SSB (TS 38.215 §5.1.1 SS-RSRP por SSB; qualidade da célula pelo melhor feixe). A SINR de geometria supõe que todo
interferente também aponta para o UE, então é pessimista; a SINR por slot (§7.1) usa os feixes reais.

## 3. Medição e report de feixes

### 3.1 P1, P2 e P3

- **P1 (varredura de SSB)**: a cada `ssb_period_ms` (TS 38.331 `ssb-periodicityServingCell` ∈ {5, 10, 20, 40, 80,
  160} ms) o UE mede o L1-RSRP de todo feixe de SSB da sua célula servidora. A rajada é tratada como instantânea (a
  rajada real dura até 5 ms, TS 38.213 §4.1). Com feixes no UE, o UE mede todo SSB com o seu melhor feixe de
  recepção (varredura conjunta ideal) e aponta esse feixe.
- **P2/P3 (refinamento por CSI-RS)**, opcional, a cada `p2_period_slots`: o UE mede a vizinhança 3 × 3 (±1 azimute,
  ±1 zênite) do feixe servidor e reporta o melhor; com feixes no UE ele também reaponta o melhor feixe de recepção
  (P3).

O L1-RSRP do feixe `b` é

    RSRP(u, b) = RSRP*(c,u) + G_bs(c,u,b) − G*_bs(c,u) − B(c,u) + N(0, σ²)       (dBm)

com `RSRP*` o SS-RSRP por elemento de recurso do melhor par de feixes (TS 38.215 §5.1.1, do acoplamento de grande
escala), `B` a perda por bloqueio e `σ = report.meas_error_db` (0 = ideal). O desvanecimento rápido é promediado.

### 3.2 Report de L1-RSRP

A cada `report.period_slots` slots o UE reporta os `n_reported` ∈ {1, …, 4} feixes medidos mais fortes
(`nrofReportedRS`, TS 38.214 §5.2.1.4, report por grupos desligado). Com `quantize: true` os valores seguem a
TS 38.214 §5.2.1.4.3: o L1-RSRP mais forte é quantizado com 7 bits em [−140, −44] dBm com passo de 1 dB, e os demais
como um diferencial de 4 bits com passo de 2 dB abaixo do mais forte. A direção de arredondamento (para a borda
inferior do intervalo) e os intervalos exatos das bordas das tabelas de mapeamento da TS 38.133 §10.1.6 estão **a
confirmar** (as tabelas não foram verificadas). O gNB troca o UE para o feixe reportado mais forte
`report.delay_slots` slots depois (atraso de processamento da CSI e do PUCCH). As periodicidades permitidas de um
report periódico de CSI (TS 38.331 `CSI-ReportPeriodicityAndOffset`, 4 … 320 slots) não são impostas.

Uma troca de feixe é contada quando o gNB muda o feixe servidor de um UE dentro da mesma célula. Uma nova célula
servidora (associação, handover) começa no melhor feixe do alvo (o feixe do acesso aleatório) e não é contada.

## 4. Bloqueio (simplificado)

A TR 38.901 §7.6.4.1 define o modelo de bloqueio A (uma região de autobloqueio do usuário e K bloqueadores externos,
cada um atenuando os clusters dentro da sua região angular, 30 dB para o autobloqueio). Esse modelo age sobre os
clusters do canal estocástico; o caminho de grande escala deste simulador não tem clusters, então um modelo
simplificado é usado: todo enlace BS–UE (todos os enlaces, ou só os LOS com `links: los`) segue uma cadeia de Markov
de tempo contínuo de dois estados, bloqueado com taxa `1/mean_unblocked_ms` e desbloqueado com taxa
`1/mean_blocked_ms`, iniciada na distribuição estacionária `P(bloqueado) = T_b/(T_b + T_u)`. Um enlace bloqueado
perde `loss_db` em todo feixe (sinal, interferência e L1-RSRP). Os padrões (200 ms / 2 s / 20 dB) são
**suposições**: durações de bloqueio de algumas centenas de milissegundos e atenuações de 15–30 dB são a ordem de
grandeza relatada por MacCartney et al. (2017) e usada por Raghavan et al. (2019); não são valores normativos. O
bloqueio não muda a associação.

## 5. Detecção e recuperação de falha de feixe

O modelo segue a TS 38.213 V17 §6 e a TS 38.321 V17 §5.17:

1. **Indicações.** A cada período de BFD, o máximo entre o período do sinal de referência de BFD (`rs_period_ms`,
   por padrão a periodicidade do SSB) e 2 ms (TS 38.213 §6), a camada física verifica a qualidade do enlace de
   rádio do par de feixes servidor. A qualidade é a SINR wideband do par de feixes servidor, com a interferência dos
   feixes que as outras células apontam naquele slot. Uma qualidade abaixo de `q_out_db` é uma instância de falha
   de feixe. `Q_out,LR` é definido como uma taxa de erro de bloco de 10 % de um PDCCH hipotético (TS 38.133 §8.5).
   A SINR em que isso acontece depende do receptor: o padrão −8 dB é uma **suposição a confirmar**. É o mesmo valor
   do `Q_out` de monitoramento do enlace de rádio do modelo de handover ([rrm](rrm.md)).
2. **Contador e temporizador.** Cada indicação incrementa o `BFI_COUNTER` e (re)inicia o
   `beamFailureDetectionTimer` (`detection_timer` períodos de BFD, RRC `pbfd1 … pbfd10`). Quando o temporizador
   expira sem nova indicação o contador volta a 0. Quando `BFI_COUNTER ≥ max_count` (`beamFailureInstanceMaxCount`,
   RRC `n1 … n10`) uma falha de feixe é declarada.
3. **Recuperação.** O UE escolhe um feixe candidato: o melhor feixe da sua última medição de L1-RSRP cujo RSRP é
   pelo menos `candidate_rsrp_dbm` (`rsrp-ThresholdSSB`). O enlace é recuperado `recovery_delay_ms` depois (acesso
   aleatório sem contenção e a resposta do gNB); o padrão de 10 ms é uma **suposição a confirmar** contra os
   requisitos de atraso de recuperação de enlace da TS 38.133. Sem candidato o UE procura de novo a cada rajada de
   SSB; quando o `recovery_timer_ms` (`beamFailureRecoveryTimer`) expira sem candidato uma falha de recuperação é
   contada e a busca continua (falha de enlace de rádio e restabelecimento não são modelados).
4. Durante a recuperação o UE não pode ser escalonado.

## 6. Restrição analógica e escalonamento de feixes (kind `beam_scheduler`)

Uma célula com `n_rf_chains = K` cadeias de RF aponta no máximo `K` feixes distintos por slot. No início de todo
slot o componente `beam_scheduler` devolve `select(slot, view, rng) -> [C, K]` índices de feixe (`-1` = cadeia sem
uso). Só os UEs cujo feixe servidor está apontado são elegíveis no slot (`SlotContext.eligible_base`), e o
`mac.scheduler` configurado aloca os RBs entre eles, então todo escalonador existente funciona por feixe sem
mudança.

A `BeamView` dá `slot`, `n_cells`, `n_beams`, `n_rf`, `serving_cell` [U], `serving_beam` [U] (`-1` durante a
recuperação), `demand` [U] (dados ou uma retransmissão pendente), `retx` [U], `buffer_bits` [U], `avg_tput_bps`
[U] e `beam_weight(per_ue)` → [C, NB].

| nome | regra |
|---|---|
| `round_robin` (padrão) | por célula, percorre ciclicamente os feixes que têm UEs com demanda; `retx_first` aponta primeiro os feixes com retransmissão pendente |
| `max_weight` | os `K` feixes com o maior peso agregado: número de UEs, PF `Σ 1/R̄` (padrão) ou fila; guloso, pode deixar feixes sem serviço |
| `external` | feixes comandados com `set_beams(cell, beams)` (ação de RL `beam_select`); cadeias deixadas em `-1` e células sem comando usam o `round_robin` |

Com `K > 1` os RBs de uma célula são irradiados por feixes diferentes (multiplexação em frequência das cadeias de
RF): cada RB vai pelo feixe do seu dono. Antes da alocação (medição de CSI) os RBs são divididos em `K` blocos
contíguos entre os feixes ativos.

## 7. Integração com o motor e KPIs

### 7.1 Ganchos e SINR

`Simulator.bm` é um `BeamPath` quando o cenário tem uma seção `beam_management:`, senão `None`. Com `None` o motor
só executa testes `if self.bm is not None`, então todo cenário existente é **idêntico bit a bit** (§10). Os ganchos:

1. `update_large_scale`: o ganho de antena é o ganho do melhor par de feixes (§2.3);
2. `begin_slot`, após as chegadas de tráfego e antes da CSI: mudanças de célula servidora, bloqueio, entrega de
   reports, recuperação, P1/P2/P3, reports, escalonamento de feixes, detecção de falha de feixe; devolve um
   `BeamRxPower`;
3. a elegibilidade do `SlotContext` (e da sua lista de retransmissões);
4. `end_slot`, antes da SINR: `on_allocation` associa todo RB ao feixe do seu dono;
5. `end_slot`, antes dos observadores: os campos de feixe do report.

A potência recebida do enlace (c, u) no RB b é a potência sem feixes vezes as razões de ganho dos feixes reais:

    P_cu,b · F_c,k(b)(u),     F_c,k(u) = G_bs(c,u,b_{c,k})/G*_bs(c,u) · G_ue(c,u,w_u)/G*_ue(c,u) · 10^(−B_cu/10)

com `b_{c,k}` o feixe da cadeia `k` da célula `c` e `w_u` o feixe de recepção do UE. O `BeamRxPower` divide as
transmissões em `K` posições de feixe, cada uma um `RxPower` comum com a potência de grande escala `rx · F_k` (as
saídas de desvanecimento plana, densa ou esparsa são todas suportadas). A interferência é a soma sobre as posições
de feixe (a célula servidora é excluída). Antes da alocação (CSI), o sinal é o do feixe servidor do UE. Depois
dela, o sinal do RB `b` é o do feixe que irradia `b`. Um UE escalonado fora dos feixes ativos (só possível com um
`step(allocation=...)` explícito) é servido pelo primeiro feixe ativo da sua célula (desalinhado), e uma célula que
transmite sem feixe ativo recebe o feixe do seu dono. Os dois casos são contados em
`report.extra["beam"]["violations"]`.

### 7.2 Saídas e KPIs

Por slot: `report.ue["serving_beam"]` (−1 durante a recuperação), `report.ue["beam_misalignment_db"]`,
`report.ue["beam_recovery"]` e `report.extra["beam"]` (`active` [C,K], `best_beam` [U], `link_quality_db` [U],
`violations`). Eles podem ser gravados com `results.ue_fields`. `Simulator.summary()` acrescenta:

| chave | definição |
|---|---|
| `beam_switch_rate_hz` | trocas de feixe servidor dentro de uma célula por UE por segundo |
| `beam_failure_rate_hz` | falhas de feixe declaradas por UE por segundo |
| `beam_recoveries`, `beam_recovery_failures` | recuperações concluídas; expirações do `beamFailureRecoveryTimer` |
| `beam_outage_frac` | fração de UE-slots em recuperação |
| `beam_blocked_frac` | fração de UE-slots cujo enlace servidor está bloqueado |
| `beam_misalignment_db` | média de `G*_bs + G*_ue − G_bs(feixe servidor) − G_ue(feixe de recepção)` sobre os UE-slots fora de recuperação |
| `beam_misalignment_sched_db` | o mesmo sobre os UE-slots escalonados |

Vazão, SINR e BLER vêm das métricas usuais.

Custo: os ganhos de feixe custam `O(C·U·NB·E')` operações numa atualização de grande escala e memória
`O(C·U·NB)`. Um slot custa `K` avaliações extras de `RxPower`; no `3gpp_umi_fr2` (21 células, 210 UEs, 66 RBs, 32
feixes) um slot leva mais ou menos o mesmo tempo que sem gestão de feixes.

## 8. RL: ação `beam_select`

`Dict({"sched": <ação interna>, "beam": MultiDiscrete([NB + 1]·K)})`. A parte `sched` vai inalterada à ação interna
(padrão `scores`). A parte `beam` dá um feixe do codebook por cadeia de RF da célula agente; o valor `NB` deixa a
cadeia à reserva (round robin), e todas as cadeias em `NB` descartam o comando. Ela precisa de
`beam_management.scheduler: external`. Os feixes de um slot são escolhidos antes do seu escalonamento, então o
comando vale a partir do **próximo slot**. A ação neutra é a ação neutra interna com toda cadeia em `NB`. Os
ambientes e ações existentes não mudam.

## 9. Cenário do catálogo `3gpp_umi_fr2`

TR 38.901 UMi-Street Canyon, 7 sítios × 3 setores com wrap-around (ISD 200 m), 10 UEs por setor, 20 % indoor, UEs
em linha reta a 30 km/h, LOS espacialmente consistente. Portadora: 28 GHz, 100 MHz, μ = 3 (SCS de 120 kHz, 66 PRB,
TS 38.101-2 Tabela 5.3.2-1; μ = 3 é a numerologia de dados de FR2 suportada pelo motor). BS: painel 4×8×2, 35 dBm;
figura de ruído do UE 13 dB; UE: painel 1×4 com 4 feixes. Esses três valores seguem a coluna de 30 GHz das Tabelas
7.8-1/7.8-2 da TR 38.901 e estão **a confirmar** contra a tabela. Gestão de feixes: 8 × 4 feixes de SSB (azimute
−52,5° … 52,5°, zênite LCS 95° … 125°), uma cadeia de RF, escalonamento de feixes round robin, depois PF dentro do
feixe; SSB a cada 20 ms, P2/P3 a cada 5 ms, reports dos 2 melhores feixes a cada 5 ms com 1 ms de atraso; BFD com
`Q_out` −8 dB, 3 instâncias, temporizador de 4 períodos; recuperação de 10 ms; bloqueio de Markov dos enlaces LOS
(20 dB, 200 ms a cada 2 s em média).

## 10. Validação

| verificação | onde | resultado |
|---|---|---|
| ganho de pico de todo feixe = ganho do elemento + 10 log10 E' (forma fechada), cada feixe é o melhor na sua direção, mesmo ganho do painel `fixed_beam` | `tests/test_beam_management.py::test_peak_gain_closed_form` | 1e-9 dB |
| seleção de feixe = argmax de uma busca exaustiva no codebook (API do painel), ganho de grande escala = melhor feixe | `test_selected_beam_is_the_exhaustive_optimum` | exato |
| codebook de um feixe = painel `fixed_beam` sem gestão de feixes | `test_one_beam_codebook_matches_a_fixed_beam_antenna` | rel. 1e-9 |
| sinal pelo feixe servidor, interferência pelo feixe que cada outra célula aponta | `test_sinr_uses_the_actual_beams` | rel. 1e-9 |
| restrição analógica com 1 e 2 cadeias de RF; divisão de RBs | `test_analog_constraint_*`, `test_two_rf_chains_*` | passa |
| temporização de BFD/BFR: falha na `max_count`-ésima indicação, recuperação após `recovery_delay`, não escalonável nesse meio tempo; reinício do temporizador; sem candidato | `test_bfd_*`, `test_no_candidate_*` | slots exatos |
| quantização do L1-RSRP (7 + 4 bits) | `test_l1_rsrp_quantization` | passa |
| fração estacionária do bloqueio de Markov | `test_markov_blockage_statistics` | dentro de 0,01 |
| mobilidade → trocas de feixe e desalinhamento; estático → nenhum | `test_mobility_causes_*` | passa |
| contratos de todo `beam_scheduler` e da `beam_select` | `test_beam_scheduler_contracts`, `test_beam_select_contracts` | passa |
| cenários sem `beam_management:` | testes de KPI golden (`tests/golden`), goldens inalterados | idênticos bit a bit |

Estudo sistêmico no `3gpp_umi_fr2` (semente 1, 2000 slots = 250 ms):

| caso | vazão média (Mbit/s) | vazão p5 | SINR efetiva média (dB) | trocas (Hz) | falhas (Hz) | indisponibilidade | bloqueado | desalinhamento (dB) |
|---|---|---|---|---|---|---|---|---|
| round_robin (catalog) | 24.33 | 1.43 | 19.11 | 1.96 | 0.23 | 0.034 | 0.056 | 0.054 |
| max_weight (pf) | 19.52 | 2.62 | 15.31 | 1.96 | 0.23 | 0.034 | 0.056 | 0.054 |
| no blockage | 25.24 | 1.43 | 19.71 | 1.41 | 0.19 | 0.032 | 0 | 0.039 |
| no P2/P3 | 24.35 | 1.46 | 19.04 | 1.35 | 0.21 | 0.034 | 0.056 | 0.149 |
| 2 RF chains | 25.39 | 1.62 | 18.68 | 1.96 | 0.23 | 0.034 | 0.056 | 0.054 |

O bloqueio custa ~4 % da vazão média; sem P2/P3 o desalinhamento triplica (0,05 → 0,15 dB) mas a vazão quase não muda, porque o codebook 8 × 4 é largo; o `max_weight` (PF) troca vazão média por cauda (p5 +80 %); 2 cadeias de RF ganham ~4 % de vazão média e ~20 % na mediana. A indisponibilidade (~3,4 % dos UE-slots) vem de UEs sem candidato acima de −110 dBm (principalmente indoor): eles ficam em recuperação até o fim, já que falha de enlace de rádio não é modelada (§11). Esses números servem para verificar plausibilidade e sensibilidade, não são uma calibração.

## 11. Limitações

- Os ganhos de feixe usam a direção geométrica de cada enlace: em NLOS o canal real chega de vários clusters, então
  o ganho de arranjo e a perda por desalinhamento são superestimados. Um modelo por cluster (TR 38.901 §7.5 com os
  pesos do feixe aplicados a todo cluster) é trabalho futuro.
- A SINR de geometria (wideband), a associação e o handover supõem os melhores feixes ideais; o bloqueio não
  dispara handover.
- Feixes analógicos são combinados só com o caminho SISO; precodificação digital híbrida não é modelada.
- Só downlink; a rajada de SSB é instantânea; os procedimentos de feixe não têm overhead de controle.
- Após uma falha de recuperação o UE continua procurando (sem falha de enlace de rádio / restabelecimento).
- Valores marcados "a confirmar": SINR de `Q_out` (−8 dB), atraso de recuperação (10 ms), limiar de candidato
  (−110 dBm), arredondamento do L1-RSRP, valores de calibração de 30 GHz da TR 38.901 do cenário do catálogo,
  parâmetros de bloqueio.

## 12. Referências

- 3GPP TS 38.213 V17, *NR; Physical layer procedures for control*: §4.1 (busca de célula, candidatos a bloco
  SS/PBCH, `L_max`), §6 (procedimentos de recuperação de enlace).
- 3GPP TS 38.214 V17, *NR; Physical layer procedures for data*: §5.2.1.4 (configurações de report,
  `nrofReportedRS`), §5.2.1.4.3 (report de L1-RSRP).
- 3GPP TS 38.215 V17, *NR; Physical layer measurements*: §5.1.1 (SS-RSRP).
- 3GPP TS 38.321 V17, *NR; MAC protocol specification*: §5.17 (procedimento de detecção e recuperação de falha de
  feixe).
- 3GPP TS 38.331 V17, *NR; RRC*: `RadioLinkMonitoringConfig` (`beamFailureInstanceMaxCount`,
  `beamFailureDetectionTimer`), `BeamFailureRecoveryConfig` (`rsrp-ThresholdSSB`, `beamFailureRecoveryTimer`),
  `ssb-periodicityServingCell`, `CSI-ReportConfig`.
- 3GPP TS 38.133 V17, *NR; Requirements for support of radio resource management*: §8.5 (recuperação de enlace),
  §10.1.6 (faixa de report de L1-RSRP).
- 3GPP TS 38.101-2 V17, Tabela 5.3.2-1 (configuração de largura de banda de transmissão em FR2).
- 3GPP TR 38.901 V17.0.0, §7.1.3 (LCS/GCS), §7.3 (modelo de antena), §7.6.4.1 (modelo de bloqueio A), Tabelas
  7.8-1/7.8-2 (calibração).
- M. Giordani, M. Polese, A. Roy, D. Castor, M. Zorzi, "A tutorial on beam management for 3GPP NR at mmWave
  frequencies", *IEEE Commun. Surveys Tuts.*, 21(1), 2019.
- G. R. MacCartney, T. S. Rappaport, S. Rangan, "Rapid fading due to human blockage in pedestrian crowds at 5G
  millimeter-wave frequencies", *IEEE GLOBECOM*, 2017.
- V. Raghavan et al., "Statistical blockage modeling and robustness of beamforming in millimeter-wave systems",
  *IEEE Trans. Microw. Theory Techn.*, 67(7), 2019.
