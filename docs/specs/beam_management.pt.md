# Especificação: gerenciamento de feixes (conformação de feixe analógica em FR2)

> Kind: `beam_scheduler` (novo). Seção de cenário: `beam_management:`. Ação de RL: `beam_select`, observação: `beam_features`.
> Módulos: `beam/codebook.py`, `beam/scheduler.py`, `beam/path.py`, `beam/rl_action.py`, `beam/rl_observation.py`,
> `testing/contracts/beam.py`. Cenário do catálogo: `3gpp_umi_fr2`.
> Dependências: [antenna](antenna.pt.md) (painel TR 38.901, LCS/GCS), [pathloss_los](pathloss_los.pt.md),
> [fading](fading.pt.md), [schedulers](schedulers.pt.md), [csi_harq_la](csi_harq_la.pt.md), [rrm](rrm.pt.md), [rl](rl.pt.md).
> Clean-room: 3GPP TS 38.213, TS 38.214, TS 38.215, TS 38.321, TS 38.331, TS 38.133, TR 38.901 e os artigos do
> §12.

## 1. Escopo

Em FR2 (ondas milimétricas), a estação base forma feixes estreitos por conformação de feixe analógica (ou híbrida). Um feixe analógico é
formado por defasadores após a cadeia de RF; assim, cada cadeia de RF pode apontar **um feixe por instante**, para
a banda inteira. O NR trata essa restrição por meio do gerenciamento de feixes: o gNB varre blocos SS/PBCH (SSBs) em feixes diferentes, o
UE os mede e reporta os melhores, e ambos os lados acompanham o par de feixes enquanto o UE se move ou o enlace é
bloqueado. Giordani et al. (2019) descrevem os procedimentos P1 (par de feixes inicial), P2 (refinamento do feixe
do gNB) e P3 (refinamento do feixe do UE).

O que é modelado:

- uma grade de feixes analógicos fixos por célula sobre o painel TR 38.901 do cenário, e feixes opcionais no UE
  (§2);
- varredura de SSB P1 com a sua periodicidade, refinamento P2/P3 opcional, medição de L1-RSRP e relatório periódico dos
  melhores feixes com quantização e atraso (§3);
- a restrição analógica: cada célula aponta no máximo `n_rf_chains` feixes por slot, e só os UEs dos feixes
  apontados podem ser escalonados (§6);
- potência recebida, SINR e CSI calculadas com os ganhos reais dos feixes das células servidora e interferentes a
  cada slot (§7);
- um bloqueio dinâmico simplificado (§4) e detecção e recuperação de falha de feixe (§5);
- Indicadores de desempenho (KPIs): taxa de troca de feixe, taxa de falha de feixe, recuperações, indisponibilidade, perda por desalinhamento,
  vazão (§7.2);
- uma ação de RL que escolhe os feixes de uma célula e uma observação do estado dos feixes (§8).

O que **não** é modelado (§11): espalhamento angular do canal (os ganhos de feixe usam a direção geométrica de cada
enlace), beam squint na banda, precodificação digital híbrida sobre os feixes analógicos (o caminho MIMO não é
combinado com o gerenciamento de feixes), o enlace de subida (UL), a sobrecarga (overhead) de PDCCH/PUCCH dos procedimentos de feixe e o atraso do
restabelecimento de RRC após uma falha de enlace de rádio.

## 2. Feixes

### 2.1 Codebook da BS

`beam_management.codebook` define uma grade de `n_az × n_zen` direções de feixe `(θ_b, φ_b)` no sistema de
coordenadas local do painel (LCS, TR 38.901 §7.1.3), uniforme em ângulo entre `az_min_deg … az_max_deg` e
`zen_min_deg … zen_max_deg` (um único feixe em um eixo aponta para o centro da sua faixa). Índice do feixe:
`b = i_zen · n_az + i_az`. Cada feixe é varrido como um SSB; por isso, o número de feixes é limitado aos `L_max` SSBs
candidatos de um meio quadro da portadora (TS 38.213 V17 §4.1): 4 até 3 GHz, 8 no resto da FR1 (≤ 7,125 GHz) e 64
na FR2 (≥ 24,25 GHz). O espaçamento de subportadora do SSB `ssb_scs_khz` deve ser 15/30 kHz na FR1 e 120/240 kHz na
FR2 (`None` = 30 / 120 kHz); ele é apenas verificado, já que a rajada de SSB é instantânea (§3.1). As duas verificações
geram um erro na construção do simulador. Entre a FR1 e a FR2 (sem banda NR), adotam-se os limites da FR2, com
um aviso (**a confirmar**). O limiar de 1,88 GHz que a TS 38.213 §4.1 usa para o caso C em espectro não pareado não
é aplicado (o limiar de 3 GHz é usado em qualquer modo de duplexação).

Os feixes são formados na antena do cenário, que deve ser `tr38901_panel`. Os pesos do feixe `b` são os pesos
casados nos `E'` elementos da primeira polarização (a ponderação `fixed_beam` do painel):

    w_b = a*(θ_b, φ_b) / √E',        a_e(θ', φ') = exp(j 2π r̂(θ', φ')·d'_e)        (TR 38.901 §7.3, eq. 7.3-1/A-11)

e o ganho do feixe `b` na direção de um enlace com direção LCS `(θ', φ')` é

    G_bs(b) = A'_dB(θ', φ') + 10 log10 |Σ_e w_{b,e} a_e(θ', φ')|²       (dBi)

em que `A'_dB` é o diagrama do elemento da Tabela 7.3-1. Na sua própria direção, um feixe tem o ganho em forma fechada
`A'_dB(θ_b, φ_b) + 10 log10 E'`, p.ex. 8 dBi + 15,05 dB para os 4×8 elementos co-polarizados de um painel 4×8×2. A
direção de um enlace é a direção geométrica (LOS) da BS ao UE, a mesma usada no ganho de antena de larga escala do motor
(ver [antenna](antenna.pt.md)); orientação, downtilt mecânico e `extra_downtilt_deg` são aplicados pela rotação do LCS.

### 2.2 Feixes do UE (opcional)

`beam_management.ue_beams` acrescenta um painel de UE de `m × n` elementos (espaçamento `d_h`, `d_v`) com a sua
própria grade de feixes. O elemento é isotrópico por padrão (`element: isotropic`); um arranjo planar de elementos
isotrópicos tem um **lóbulo traseiro espelhado** (o mesmo ganho para `φ` e `180° − φ`), ou seja, comporta-se como
um par ideal de painéis frontal/traseiro. Com `element: tr38901`, o diagrama do elemento da TR 38.901 Tab. 7.3-1
(relação frente-costas de 30 dB) suprime esse lóbulo; um UE real com vários painéis fica entre os dois. A orientação do UE é
uniforme em [0°, 360°) (`orientation: random`, TR 38.901 Tab. 7.8-1), 0° (`fixed`) ou a direção do movimento
(`motion`, atualizada a cada atualização de larga escala do UE; a orientação aleatória é mantida enquanto o UE está
parado). Com `random`/`fixed`, a orientação não muda enquanto o UE se move. A direção de chegada do enlace (c, u) é o
inverso da direção de partida, `(180° − θ, φ + 180°)`. Sem `ue_beams`, a antena do UE é isotrópica (0 dBi).

### 2.3 Larga escala: melhor par de feixes

A cada atualização de larga escala, o motor calcula o ganho de cada feixe da BS (e do UE) na direção de cada enlace
atualizado. O ganho de antena guardado em `links.antenna_gain_db` é o ganho do **melhor** par de feixes,
`G*(c,u) = max_b G_bs(c,u,b) + max_w G_ue(c,u,w)`. Portanto, o acoplamento, o RSRP e as medições de handover consideram
o melhor feixe, o que corresponde a uma qualidade de célula derivada do melhor SSB (TS 38.215 §5.1.1 SS-RSRP por
SSB; qualidade da célula pelo melhor feixe).

A SINR de banda larga (de geometria) (`Simulator.wideband_sinr_db`, usada pelo monitoramento do enlace de rádio do modelo
de handover) e a matriz de SINR a plena carga da associação usam o enlace servidor no seu melhor feixe, mas cada
interferente no seu feixe **esperado**: a potência do interferente `c` é `rx[c,u] · média_b G_bs(c,u,b)/G*_bs(c,u)`
(cada feixe do codebook usado com a mesma frequência), multiplicada, quando há feixes no UE, pelo ganho do feixe do UE apontado para
a célula servidora. A SINR por slot (§7.1) usa os feixes efetivamente apontados. A verificação de falha de handover no fim
de um handover (`rrm/handover.py`) ainda calcula a sua SINR a plena carga a partir do RSRP do melhor feixe de cada
célula (hipótese pessimista, §11).

## 3. Medição e relatório de feixes

### 3.1 P1, P2 e P3

- **P1 (varredura de SSB)**: a cada `ssb_period_ms` (TS 38.331 `ssb-periodicityServingCell` ∈ {5, 10, 20, 40, 80,
  160} ms) o UE mede o L1-RSRP de cada feixe de SSB da sua célula servidora. A rajada é tratada como instantânea (a
  rajada real dura até 5 ms, TS 38.213 §4.1). Com feixes no UE, este mede cada SSB com o seu melhor feixe de
  recepção (varredura conjunta ideal) e aponta esse feixe.
- **P2 (refinamento por CSI-RS)**, opcional, a cada `p2_period_slots`: o UE mede a vizinhança 3 × 3 (±1 azimute,
  ±1 zênite) do feixe servidor e reporta imediatamente o melhor. A medição por CSI-RS é mantida separada da tabela de medições
  de SSB: os relatórios periódicos e a busca de candidato do §5 usam apenas a última varredura de SSB, de modo que valores novos e
  antigos nunca são comparados. Quando um relatório periódico e um relatório do P2 coincidem no mesmo slot, o do P2 (mais
  recente) é aplicado por último.
- **P3 (refinamento do UE)**, nas mesmas ocasiões quando `p3: true` (padrão) e há feixes no UE: o UE reaponta o seu
  melhor feixe de recepção. Com `p3: false`, a medição do P2 usa o feixe atual do UE, e o feixe do UE só muda nas
  rajadas do P1 (e no acesso a uma nova célula).

O L1-RSRP do feixe `b` é

    RSRP(u, b) = RSRP*(c,u) + G_bs(c,u,b) − G*_bs(c,u) + G_ue(c,u,w) − G*_ue(c,u) − B(c,u) + N(0, σ²)       (dBm)

em que `RSRP*` é o SS-RSRP por elemento de recurso do melhor par de feixes (TS 38.215 §5.1.1, do acoplamento de grande
escala), `w` o feixe do UE que mede (o melhor no P1 e no P3), `B` a perda por bloqueio e
`σ = report.meas_error_db` (0 = ideal). O desvanecimento em pequena escala é eliminado pela média.

### 3.2 Relatório de L1-RSRP

A cada `report.period_slots` slots, o UE reporta os `n_reported` ∈ {1, …, 4} feixes medidos mais fortes
(`nrofReportedRS`, TS 38.214 §5.2.1.4, relatório por grupos desativado). As periodicidades permitidas para um relatório
periódico de CSI (TS 38.331 `CSI-ReportPeriodicityAndOffset`, 4 … 320 slots) não são impostas: qualquer período em
slots é aceito. Com `quantize: true`, os valores seguem a TS 38.214 §5.2.1.4.3 com o mapeamento da TS 38.133
§10.1.6.1:

- o L1-RSRP mais forte é reportado com 7 bits e passo de 1 dB: o valor reportado é a borda inferior `k` do seu
  intervalo `[k, k+1)` dBm, saturado em −140 dBm (`< −140`) e −44 dBm (`≥ −44`);
- os demais são um diferencial de 4 bits com passo de 2 dB em relação ao **maior L1-RSRP medido** `r_max` (não ao
  seu valor quantizado): `Δ = r_max − r ∈ [2d, 2d + 2)` → nível `d` ∈ {0, …, 15}, nível 15 para `Δ ≥ 30 dB`,
  reportado como `top − 2d`.

As bordas dos intervalos (borda inferior fechada, superior aberta) estão **a confirmar** com as tabelas da
TS 38.133 §10.1.6.1, que não foram verificadas.

O gNB passa o UE para o feixe reportado mais forte `report.delay_slots` slots após o relatório (atraso de processamento
da CSI e do PUCCH): os relatórios do slot `t` são gerados antes da aplicação dos relatórios previstos para `t`; assim, um
relatório com `delay_slots = 0` é usado no mesmo slot, e um com atraso `d`, a partir do slot `t + d`. A CSI e a SINR de um
slot sempre usam o mesmo feixe servidor (§7.1).

Uma troca de feixe é contada quando o gNB muda o feixe servidor de um UE dentro da mesma célula. Uma nova célula
servidora (associação, handover, restabelecimento, §5) é um acesso: o UE mede cada SSB da célula-alvo, o gNB o atende no
melhor feixe medido (o feixe do acesso aleatório), o estado de BFD/BFR é zerado e os relatórios pendentes, que descrevem os
feixes da célula antiga, são descartados. Esse evento não é contado como troca.

## 4. Bloqueio (simplificado)

A TR 38.901 §7.6.4.1 define o modelo de bloqueio A (uma região de autobloqueio do usuário e K bloqueadores externos,
cada um atenuando os clusters dentro da sua região angular, 30 dB para o autobloqueio). Esse modelo atua sobre os
clusters do canal estocástico; como o caminho de larga escala deste simulador não tem clusters, adota-se um modelo
simplificado: cada enlace BS–UE (todos os enlaces, ou só os LOS com `links: los`) segue uma cadeia de Markov
de tempo contínuo de dois estados, bloqueado com taxa `1/mean_unblocked_ms` e desbloqueado com taxa
`1/mean_blocked_ms`, iniciada na distribuição estacionária `P(bloqueado) = T_b/(T_b + T_u)`. Um enlace bloqueado
perde `loss_db` em todos os feixes (sinal, interferência e L1-RSRP). Os valores padrão (200 ms / 2 s / 20 dB) são
**suposições**: durações de bloqueio de algumas centenas de milissegundos e atenuações de 15–30 dB são a ordem de
grandeza relatada por MacCartney et al. (2017) e usada por Raghavan et al. (2019); não são valores normativos. A
cadeia evolui com as probabilidades de transição exatas `1 − exp(−Δt/T)` para a duração do slot; assim, as suas
estatísticas não dependem da numerologia (§10).

O bloqueio é **independente do feixe**: um enlace bloqueado perde `loss_db` em todos os feixes; portanto, nenhum outro feixe
da mesma célula consegue evitá-lo. Na prática, um bloqueador cobre uma região angular e outro feixe (uma reflexão)
pode sobreviver; aqui, um UE bloqueado só pode aguardar, restabelecer a conexão (§5) ou executar handover. Por isso, as falhas de feixe e a
indisponibilidade causadas por bloqueio são superestimadas (e o ganho da recuperação de feixe sob bloqueio,
subestimado). O bloqueio não muda a associação; o restabelecimento após uma falha de enlace de rádio o leva em conta
(§5).

## 5. Detecção e recuperação de falha de feixe

O modelo segue a TS 38.213 V17 §6 e a TS 38.321 V17 §5.17:

1. **Indicações.** A cada período de BFD (o máximo entre o período do sinal de referência de BFD (`rs_period_ms`,
   por padrão a periodicidade do SSB) e 2 ms, TS 38.213 §6), a camada física verifica a qualidade do enlace de
   rádio do par de feixes servidor. A qualidade é a SINR de banda larga do par de feixes servidor, com a interferência dos
   feixes que as outras células apontaram no slot anterior (a verificação é executada antes do escalonamento de feixes do
   slot). Uma qualidade abaixo de `q_out_db` é uma instância de falha de feixe. `Q_out,LR` é definido como uma taxa
   de erro de bloco de 10 % em um PDCCH hipotético (TS 38.133 §8.5). A SINR em que isso acontece depende do
   receptor: o padrão −8 dB é uma **suposição a confirmar**. É o mesmo valor do `Q_out` de monitoramento do enlace
   de rádio do modelo de handover ([rrm](rrm.pt.md)).
2. **Contador e temporizador.** Cada indicação incrementa o `BFI_COUNTER` e (re)inicia o
   `beamFailureDetectionTimer` (`detection_timer` períodos de BFD, RRC `pbfd1 … pbfd10`). Quando o temporizador
   expira sem nova indicação, o contador volta a 0. O temporizador só é verificado nas ocasiões de indicação; quando
   ele expira em uma ocasião que também traz uma indicação, prevalece a indicação (o contador é incrementado, não zerado).
   Quando `BFI_COUNTER ≥ max_count` (`beamFailureInstanceMaxCount`, RRC `n1 … n10`), uma falha de feixe é declarada.
3. **Falha de feixe ou problema de cobertura.** Se o melhor feixe da última medição de L1-RSRP é o feixe servidor,
   nenhum outro feixe da célula pode melhorar o enlace: o evento é contado como *falha de cobertura*
   (`beam_coverage_failure_rate_hz`), o contador é zerado e nenhuma recuperação começa; o enlace fica a cargo do
   monitoramento do enlace de rádio e do handover ([rrm](rrm.pt.md)). Trata-se de uma escolha de modelagem: na TS 38.321 o
   acesso aleatório ainda seria iniciado, no mesmo SSB.
4. **Recuperação.** Caso contrário, o UE escolhe um feixe candidato: o melhor feixe da sua última medição cujo RSRP
   é pelo menos `candidate_rsrp_dbm` (`rsrp-ThresholdSSB`). O enlace é recuperado `recovery_delay_ms` depois (acesso
   aleatório sem contenção e a resposta do gNB); o valor padrão de 10 ms é uma **suposição a confirmar** com os
   requisitos de atraso de recuperação de enlace da TS 38.133. Sem candidato, o UE repete a busca a cada rajada de
   SSB.
5. **Falha de enlace de rádio.** Quando o `recovery_timer_ms` (`beamFailureRecoveryTimer`, valores da TS 38.331 10,
   20, 40, 60, 80, 100, 150, 200 ms; iniciado na falha) expira sem candidato, o UE declara falha de enlace de rádio
   (`beam_recovery_failures`) e restabelece a conexão no fim do slot: na célula mais forte (RSRP do melhor feixe menos a
   perda por bloqueio) quando nenhum componente de handover está configurado, ou na sua célula servidora, caso
   contrário (o modelo de handover é responsável pela escolha da célula e pela sua própria RLF). O restabelecimento é um acesso
   a essa célula (§3.2) no slot seguinte; o seu atraso de RRC não é modelado. Portanto, nenhum UE permanece em
   recuperação por mais tempo que o temporizador acrescido de um slot.
6. Durante a recuperação o UE não pode ser escalonado e a sua demanda não é vista pelo escalonador de feixes.

## 6. Restrição analógica e escalonamento de feixes (kind `beam_scheduler`)

Uma célula com `n_rf_chains = K` cadeias de RF aponta no máximo `K` feixes distintos por slot. No início de cada
slot, o componente `beam_scheduler` retorna `select(slot, view, rng) -> [C, K]` índices de feixe (`-1` = cadeia sem
uso). Só os UEs cujo feixe servidor está apontado são elegíveis no slot (`SlotContext.eligible_base`), e o
`mac.scheduler` configurado aloca os RBs entre eles; assim, qualquer escalonador existente funciona por feixe sem
alterações.

A `BeamView` fornece `slot`, `n_cells`, `n_beams`, `n_rf`, `serving_cell` [U], `serving_beam` [U] (`-1` durante a
recuperação), `demand` [U] (dados ou uma retransmissão pendente, só para os UEs de `eligible_base`, ou seja, não
interrompidos por um handover, e fora de recuperação), `retx` [U], `buffer_bits` [U], `avg_tput_bps` [U] e
`beam_weight(per_ue)` → [C, NB].

| nome | regra |
|---|---|
| `round_robin` (padrão) | por célula, percorre ciclicamente os feixes que têm UEs com demanda; `retx_first` aponta primeiro os feixes com retransmissão pendente |
| `max_weight` | os `K` feixes com o maior peso agregado: número de UEs, PF `Σ 1/R̄` (padrão) ou fila; guloso, pode deixar feixes sem atendimento |
| `external` | feixes comandados com `set_beams(cell, beams)` (ação de RL `beam_select`); cadeias deixadas em `-1` e células sem comando usam o `round_robin`; uma célula fora de `[0, C)`, valores não inteiros, valores abaixo de `-1` ou um feixe repetido geram `ValueError` em `set_beams`, e um feixe `≥ NB`, no slot seguinte |

Com `K > 1`, os RBs de uma célula são irradiados por feixes diferentes (multiplexação em frequência das cadeias de
RF): cada RB é transmitido pelo feixe do UE ao qual foi alocado. Antes da alocação (medição de CSI) os RBs são divididos em `K` blocos
contíguos entre os feixes ativos.

## 7. Integração com o motor e indicadores de desempenho

### 7.1 Ganchos e SINR

`Simulator.bm` é um `BeamPath` quando o cenário tem uma seção `beam_management:`; caso contrário, é `None`. Com `None`, o motor
apenas executa testes `if self.bm is not None`; assim, todo cenário existente é **idêntico bit a bit** (§10). Os ganchos:

1. `update_large_scale`: o ganho de antena é o ganho do melhor par de feixes (§2.3);
2. `begin_slot`, após as chegadas de tráfego e antes da CSI: mudanças de célula servidora (acessos), bloqueio,
   recuperação, P1/P2/P3, relatórios, entrega de relatórios, detecção de falha de feixe, escalonamento de feixes; retorna
   um `BeamRxPower`;
3. a elegibilidade do `SlotContext` (e da sua lista de retransmissões);
4. `end_slot`, antes da SINR: `on_allocation` associa cada RB ao feixe do UE ao qual foi alocado;
5. `end_slot`, antes dos observadores: os campos de feixe do report e os restabelecimentos (§5);
6. `_update_geometry_sinr` / `sinr_wb_matrix_db`: os feixes interferentes esperados (§2.3).

A potência recebida do enlace (c, u) no RB b é a potência sem feixes vezes as razões de ganho dos feixes reais:

    P_cu,b · F_c,k(b)(u),     F_c,k(u) = G_bs(c,u,b_{c,k})/G*_bs(c,u) · G_ue(c,u,w_u)/G*_ue(c,u) · 10^(−B_cu/10)

em que `b_{c,k}` é o feixe da cadeia `k` da célula `c` e `w_u` é o feixe de recepção do UE. O `BeamRxPower` divide as
transmissões em `K` posições de feixe, cada uma delas uma cópia do `RxPower` sem feixes do slot com a potência de grande
escala `rx · F_k` (as saídas de desvanecimento plana, densa e esparsa são todas suportadas). As cópias compartilham
a seleção de enlaces e os ganhos de desvanecimento do slot; só as potências por enlace (e, na forma esparsa, os
deltas por enlace) são escaladas por `F_k`; assim, nenhum cache é reconstruído quando os feixes mudam. A interferência é a soma sobre as posições
de feixe (a célula servidora é excluída). Antes da alocação (CSI), o sinal é o do feixe servidor do UE. Depois
dela, o sinal do RB `b` é o do feixe que irradia `b`. Um UE escalonado fora dos feixes ativos (só possível com um
`step(allocation=...)` explícito) é servido pelo primeiro feixe ativo da sua célula (desalinhado), e uma célula que
transmite sem feixe ativo recebe o feixe do UE ao qual o RB foi alocado. Os dois casos são contados em
`report.extra["beam"]["violations"]`.

### 7.2 Saídas e indicadores de desempenho

Por slot: `report.ue["serving_beam"]` (−1 durante a recuperação), `report.ue["beam_misalignment_db"]`,
`report.ue["beam_recovery"]` e `report.extra["beam"]` (`active` [C,K], `report_beams` / `report_rsrp_dbm` [U,N],
`best_beam` [U], `link_quality_db` [U], `violations`). Esses campos podem ser gravados com `results.ue_fields`. `Simulator.summary()` acrescenta:

| chave | definição |
|---|---|
| `beam_switch_rate_hz` | trocas de feixe servidor dentro de uma célula por UE por segundo |
| `beam_failure_rate_hz` | falhas de feixe declaradas por UE por segundo |
| `beam_coverage_failure_rate_hz` | cruzamentos do limiar de BFD no melhor feixe (sem recuperação, §5) por UE por segundo |
| `beam_recoveries`, `beam_recovery_failures` | recuperações concluídas; falhas de enlace de rádio na expiração do `beamFailureRecoveryTimer` |
| `beam_outage_frac` | fração de UE-slots em recuperação |
| `beam_blocked_frac` | fração de UE-slots cujo enlace servidor está bloqueado |
| `beam_misalignment_db` | média de `G*_bs + G*_ue − G_bs(feixe servidor) − G_ue(feixe de recepção)` sobre os UE-slots fora de recuperação |
| `beam_misalignment_sched_db` | o mesmo sobre os UE-slots escalonados |

Vazão, SINR e BLER vêm das métricas usuais.

Custo: os ganhos de feixe exigem `O(C·U·NB·E')` operações em uma atualização de larga escala e memória
`O(C·U·NB)`. Um slot custa `K` avaliações extras de interferência do `RxPower` sem feixes; o escalonamento de feixes
é vetorizado nas células.
No `3gpp_umi_fr2` (21 células, 210 UEs, 66 RBs, 32 feixes, saída de desvanecimento esparsa) um slot custa cerca de
20–25 % a mais que sem gerenciamento de feixes (medidos 25,2 vs. 20,6 ms e 27,7 vs. 23,0 ms por slot em uma CPU; a primeira versão
custava +59 %, 28,3 vs. 17,8 ms); com 2 cadeias de RF, cerca de 1,5 vez.

## 8. RL: ação `beam_select` e observação `beam_features`

**Ação** `beam_select`: `Dict({"sched": <ação interna>, "beam": MultiDiscrete([NB + 1]·K)})`. A parte `sched` é repassada
sem alterações à ação interna (padrão `scores`). A parte `beam` define um feixe do codebook por cadeia de RF da célula
agente; o valor `NB` entrega a cadeia à regra de reserva (round robin), e todas as cadeias em `NB` descartam o comando. Valores
de ponto flutuante são arredondados para o inteiro mais próximo; valores fora de `[0, NB]` geram `ValueError`; uma cadeia que
repete o feixe de uma cadeia anterior é entregue à regra de reserva. Com `beam_space: box` a parte de feixe é um
`Box(−1, 1, (K, NB + 1))` contínuo de pontuações por feixe para DDPG/TD3/SAC: a cadeia `k` recebe o feixe de maior pontuação
ainda não tomado por uma cadeia anterior (coluna `NB` = reserva). Essa variante exige `beam_management.scheduler: external`. Os
feixes de um slot são escolhidos antes do seu escalonamento, portanto, o comando vale a partir do **próximo slot**. A
ação neutra é a ação neutra interna com todas as cadeias na reserva. `from_allocation` (imitação de um escalonador de
referência) preenche a parte de feixe com os feixes que a célula efetivamente apontou no slot (pontuações one-hot na variante
Box).

**Observação** `beam_features`: `Dict({"ue": [U_max, 5 + 2N], "beam": [NB, 3]})` em [0, 1] (`flatten: true` = um
vetor). Por UE da célula agente: `valid`, `in_recovery`, feixe servidor `(b + 1)/NB` (0 = nenhum),
`serving_pointed` (o seu feixe foi apontado no último slot), qualidade do enlace do BFD `clip((q + 10)/40)` e, para
cada um dos `N` feixes reportados, `(b + 1)/NB` e `(RSRP + 140)/96`. Por feixe do codebook: apontado pela célula, UEs
servidos pelo feixe / U_max, UEs com dados / U_max. Ela pode ser combinada com qualquer outra observação por meio da especificação de
observação do ambiente. Os ambientes e ações existentes não mudam.

## 9. Cenário do catálogo `3gpp_umi_fr2`

TR 38.901 UMi-Street Canyon, 7 sítios × 3 setores com wrap-around (ISD 200 m), 10 UEs por setor, 20 % de usuários internos (indoor), UEs
em linha reta a 30 km/h, LOS espacialmente consistente. Portadora: 28 GHz, 100 MHz, μ = 3 (SCS de 120 kHz, 66 PRB,
TS 38.101-2 Tabela 5.3.2-1; μ = 3 é a numerologia de dados de FR2 suportada pelo motor). BS: painel 4×8×2, 35 dBm;
figura de ruído do UE 13 dB; UE: painel 1×4 com 4 feixes. Esses três valores seguem a coluna de 30 GHz das Tabelas
7.8-1/7.8-2 da TR 38.901 e estão **a confirmar** com a tabela. Gerenciamento de feixes: 8 × 4 feixes de SSB (azimute
−52,5° … 52,5°, zênite LCS 95° … 125°), uma cadeia de RF, escalonamento de feixes round robin e, em seguida, PF dentro do
feixe; SSB a cada 20 ms, P2/P3 a cada 5 ms, relatórios dos 2 melhores feixes a cada 5 ms com 1 ms de atraso; BFD com
`Q_out` −8 dB, 3 instâncias, temporizador de 4 períodos; recuperação de 10 ms, falha de enlace de rádio após 100 ms
sem candidato; bloqueio de Markov dos enlaces LOS (20 dB, 200 ms a cada 2 s em média).

## 10. Validação

| verificação | onde | resultado |
|---|---|---|
| ganho de pico de todo feixe = ganho do elemento + 10 log10 E' (forma fechada), cada feixe é o melhor na sua direção, mesmo ganho do painel `fixed_beam` | `tests/test_beam_management.py::test_peak_gain_closed_form` | 1e-9 dB |
| seleção de feixe = argmax de uma busca exaustiva no codebook (API do painel), ganho de larga escala = melhor feixe | `test_selected_beam_is_the_exhaustive_optimum` | exato |
| codebook de um feixe = painel `fixed_beam` sem gerenciamento de feixes | `test_one_beam_codebook_matches_a_fixed_beam_antenna` | rel. 1e-9 |
| sinal pelo feixe servidor, interferência pelo feixe que cada outra célula aponta | `test_sinr_uses_the_actual_beams` | rel. 1e-9 |
| restrição analógica com 1 e 2 cadeias de RF; divisão de RBs | `test_analog_constraint_*`, `test_two_rf_chains_*` | passa |
| temporização de BFD/BFR: falha na `max_count`-ésima indicação, recuperação após `recovery_delay`, não escalonável nesse meio tempo; reinício do temporizador; falha de cobertura no melhor feixe | `test_bfd_*`, `test_aligned_link_below_qout_*` | slots exatos |
| sem candidato → falha de enlace de rádio no `beamFailureRecoveryTimer`, restabelecimento (célula mais forte), nenhum UE preso em recuperação | `test_no_candidate_*`, `test_reestablishment_*` | slots exatos |
| troca de célula servidora: nova medição no alvo, relatórios antigos descartados; handover A3 + RLF; SINR de geometria com feixes esperados | `test_serving_cell_change_*`, `test_beams_with_handover_and_rlf` | rel. 1e-9 |
| `L_max` e SCS do SSB por portadora (4 / 8 / 64; 15–30 / 120–240 kHz); temporizador inválido; GF + CA rejeitados | `test_ssb_lmax_*`, `test_config_rejects_*` | passa |
| atraso de relatório: atraso 0 usado no mesmo slot, atraso `d` após `d` slots; CSI e SINR no mesmo feixe | `test_report_delay_*`, `test_csi_and_sinr_*` | exato |
| quantização do L1-RSRP (7 + 4 bits), saturação −140/−44 dBm, diferencial a partir do máximo medido, nível 15 | `test_l1_rsrp_quantization*` | exato |
| K = 2: sinal e interferência por RB = potência do feixe que irradia cada RB | `test_two_rf_chains_conserve_power_per_rb` | rel. 1e-9 |
| fração estacionária do bloqueio de Markov; fração e taxa de eventos com μ = 2 e μ = 3 | `test_markov_blockage_*` | 0,02 / 10 % |
| comandos externos e ações de RL inválidos; variante Box; `from_allocation`; `beam_features` | `test_invalid_external_*`, `test_beam_select_*`, `test_beam_features_observation` | passa |
| P3 opcional; orientação do UE seguindo o movimento; TDD + desvanecimento TDL com 2 cadeias de RF | `test_p3_optional_*`, `test_beams_with_tdd_*` | passa |
| mobilidade → trocas de feixe e desalinhamento; estático → nenhum | `test_mobility_causes_*` | passa |
| contratos de todo `beam_scheduler`, da `beam_select` e da `beam_features` | `test_beam_scheduler_contracts`, `test_beam_select_contracts`, `test_beam_features_observation` | passa |
| cenários sem `beam_management:` | testes de KPI golden (`tests/golden`), goldens inalterados | idênticos bit a bit |

Estudo em nível de sistema no `3gpp_umi_fr2` (semente 1, 2000 slots = 250 ms):

| caso | vazão média (Mbit/s) | vazão p5 | SINR efetiva média (dB) | trocas (Hz) | falhas de feixe (Hz) | falhas de cobertura (Hz) | indisponibilidade | bloqueado | desalinhamento (dB) |
|---|---|---|---|---|---|---|---|---|---|
| round_robin (catálogo) | 24,10 | 1,51 | 19,11 | 1,22 | 0 | 0,63 | 0 | 0,056 | 0,001 |
| max_weight (pf) | 17,37 | 0,15 | 14,90 | 1,22 | 0 | 0,65 | 0 | 0,056 | 0,001 |
| sem bloqueio | 24,98 | 1,46 | 19,72 | 1,22 | 0 | 0,59 | 0 | 0 | 0,001 |
| sem P2/P3 | 24,12 | 1,62 | 19,12 | 0,32 | 0 | 0,63 | 0 | 0,056 | 0,003 |
| 2 cadeias de RF | 25,26 | 1,60 | 18,59 | 1,22 | 0 | 0,63 | 0 | 0,056 | 0,001 |

Todo cruzamento do limiar de BFD neste cenário ocorre no melhor feixe da célula (UEs internos e de borda de célula, e
enlaces bloqueados, já que o bloqueio é independente do feixe, §4): são falhas de cobertura, nenhuma recuperação de
falha de feixe começa e nenhum UE-slot é perdido em recuperação (a primeira versão do modelo as contava como falhas
de feixe e deixava cerca de 3,4 % dos UE-slots em recuperação). O bloqueio reduz a vazão média em ~4 %; sem P2/P3, o
desalinhamento triplica (0,001 → 0,003 dB), mas a vazão quase não muda, porque o codebook 8 × 4 é largo; neste caso, o
`max_weight` (PF) perde vazão média e de cauda em relação ao round robin; 2 cadeias de RF ganham ~5 % de vazão média
e ~16 % de vazão mediana. Esses números servem como verificação de plausibilidade e de sensibilidade, não como calibração.

## 11. Limitações

- Os ganhos de feixe usam a direção geométrica de cada enlace: em NLOS, o canal real chega por vários clusters; portanto,
  o ganho de arranjo e a perda por desalinhamento são superestimados. Um modelo por cluster (TR 38.901 §7.5, com os
  pesos do feixe aplicados a cada cluster) fica como trabalho futuro.
- A associação e as medições do handover usam o RSRP do melhor feixe; a SINR de geometria usa os feixes
  interferentes esperados (§2.3), mas a verificação de falha de handover do `rrm/handover.py` supõe cada
  interferente no seu melhor feixe (hipótese pessimista). O bloqueio, por si só, não dispara handover.
- O bloqueio é independente do feixe (§4).
- Os feixes analógicos são combinados apenas com o caminho SISO (sem MIMO, sem RIS, sem agregação de portadoras, sem fatiamento
  da RAN: cada combinação gera um erro); a pré-codificação digital híbrida não é modelada.
- Somente enlace de descida (DL); a rajada de SSB é instantânea; os procedimentos de feixe não têm sobrecarga de controle; o
  restabelecimento de RRC após uma falha de enlace de rádio não tem atraso; uma falha no melhor feixe é uma falha de
  cobertura sem acesso aleatório (§5).
- Com elementos isotrópicos no UE, o painel do UE tem um lóbulo traseiro espelhado (§2.2).
- Valores marcados "a confirmar": SINR de `Q_out` (−8 dB), atraso de recuperação (10 ms), limiar de candidato
  (−110 dBm), as bordas dos intervalos do L1-RSRP, os limites do SSB entre a FR1 e a FR2, os valores de calibração de
  30 GHz da TR 38.901 do cenário do catálogo, parâmetros de bloqueio.

## 12. Referências

- 3GPP TS 38.213 V17, *NR; Physical layer procedures for control*: §4.1 (busca de célula, candidatos a bloco
  SS/PBCH, `L_max`), §6 (procedimentos de recuperação de enlace).
- 3GPP TS 38.214 V17, *NR; Physical layer procedures for data*: §5.2.1.4 (configurações de relatório,
  `nrofReportedRS`), §5.2.1.4.3 (relatório de L1-RSRP).
- 3GPP TS 38.215 V17, *NR; Physical layer measurements*: §5.1.1 (SS-RSRP).
- 3GPP TS 38.321 V17, *NR; MAC protocol specification*: §5.17 (procedimento de detecção e recuperação de falha de
  feixe).
- 3GPP TS 38.331 V17, *NR; RRC*: `RadioLinkMonitoringConfig` (`beamFailureInstanceMaxCount`,
  `beamFailureDetectionTimer`), `BeamFailureRecoveryConfig` (`rsrp-ThresholdSSB`, `beamFailureRecoveryTimer`),
  `ssb-periodicityServingCell`, `CSI-ReportConfig`.
- 3GPP TS 38.133 V17, *NR; Requirements for support of radio resource management*: §8.5 (recuperação de enlace),
  §10.1.6.1 (mapeamento do relatório de L1-RSRP e de L1-RSRP diferencial).
- 3GPP TS 38.101-2 V17, Tabela 5.3.2-1 (configuração de largura de banda de transmissão em FR2).
- 3GPP TS 38.104 V17, §5.1 (faixas de frequência FR1 e FR2).
- 3GPP TR 38.901 V17.0.0, §7.1.3 (LCS/GCS), §7.3 (modelo de antena), §7.6.4.1 (modelo de bloqueio A), Tabelas
  7.8-1/7.8-2 (calibração).
- M. Giordani, M. Polese, A. Roy, D. Castor, M. Zorzi, "A tutorial on beam management for 3GPP NR at mmWave
  frequencies", *IEEE Commun. Surveys Tuts.*, 21(1), 2019.
- G. R. MacCartney, T. S. Rappaport, S. Rangan, "Rapid fading due to human blockage in pedestrian crowds at 5G
  millimeter-wave frequencies", *IEEE GLOBECOM*, 2017.
- V. Raghavan et al., "Statistical blockage modeling and robustness of beamforming in millimeter-wave systems",
  *IEEE Trans. Microw. Theory Techn.*, 67(7), 2019.
