# Especificação: enlace de subida (PUSCH) — controle de potência, SINR de UL, CSI por SRS, BSR, HARQ e duplexação

> Tipos: `ul_power_control`, `duplex`, `bsr` (novos nas interfaces v1.4); o UL reutiliza os
> tipos `csi`, `link_adaptation`, `link_abstraction`, `harq`, `scheduler`, `traffic`, `metric`
> e `observation`. Módulos: `uplink/path.py` (caminho no motor; a parte de TB é o
> `core/tb_pipeline.py` compartilhado), `uplink/power_control.py`, `uplink/duplex.py`, `uplink/bsr.py`, `uplink/metrics.py`, `rl/ul_observations.py`.
> Chaves de cenário: `link: dl | ul | both` e a seção `uplink:`.

## 1. Propósito e escopo

Por padrão, o motor simula o enlace de descida (DL, PDSCH). Esta especificação acrescenta o enlace de subida (UL, PUSCH) como
componentes aditivos, para que um escalonador (clássico ou de DRL) possa ser estudado no UL com
o mesmo canal, a mesma abstração enlace-sistema e o mesmo MAC:

- potência de transmissão do UE por compensação fracionária da perda de percurso em malha
  aberta, acumulação opcional de TPC em malha fechada e o limite P_CMAX, com a margem de
  potência (power headroom; TS 38.213 §7.1.1, §7.7);
- SINR de UL por PRB em cada gNB com a interferência intercelular dos UEs **de fato
  escalonados** naquele PRB nas outras células;
- uma CSI de UL simplificada baseada em SRS (período e atraso) ou um modo ideal;
- tabelas de MCS de UL (TS 38.214 §6.1.4.1), HARQ de UL, relatórios de estado do buffer (BSR) e
  solicitações de escalonamento (SR) para que o gNB conheça os buffers, e concessões (grants) de UL;
- FDD (portadora de UL separada) e TDD (padrão de slots como `DDDSU`).

Fora do escopo (ver §13): MIMO e MU-MIMO no UL, combinação na recepção do gNB com várias
antenas, sobrecarga e potência de PUCCH/SRS/PRACH, a penalidade de forma de onda do transform
precoding (PAPR/MPR), slots especiais em nível de símbolo.

## 2. Configuração e ordem do slot

```yaml
link: ul            # dl (padrão) | ul | both
uplink:
  duplex: fdd                                   # ou {name: tdd, params: {pattern: DDDSU, special: dl}}
  power_control: {name: fractional, params: {p0_dbm: -87, alpha: 0.8, p_cmax_dbm: 23}}
  bsr: periodic                                 # ou ideal
  csi: {name: ideal, params: {delay_slots: 2, period_slots: 1}}   # CSI de UL tipo SRS
  # opcionais, padrão = a escolha do DL (mesma instância com link: ul, uma cópia com link: both):
  # link_adaptation, link_abstraction, harq, scheduler, traffic
  gnb_noise_figure_db: 5.0
  ue_antenna_gain_db: 0.0
  bandwidth_mhz: null        # portadora de UL FDD com link: both (null = banda do DL)
  phr_aware: true            # §7.3
  mcs_backoff: true          # §7.4
```

- `link: ul` — o enlace simulado é o UL. `begin_slot()` retorna o `SlotContext` de UL
  (`ctx.link == "ul"`), `end_slot(alloc)` processa uma alocação de UL, e `Simulator.scheduler`,
  `traffic`, `harq`, `la`, `link`, `csi` são as instâncias de UL. As seções `mac.scheduler`,
  `traffic`, `phy.harq`, `phy.link_adaptation` e `phy.link_abstraction` configuram o UL, a
  menos que `uplink.*` as sobrescreva. Toda métrica existente passa então a medir o UL.
- `link: both` — DL e UL na mesma execução. `begin_slot()` retorna o contexto de DL e
  `Simulator.ul_ctx` o de UL; `step(action=..., ul_action=...)` e
  `end_slot(alloc, ul_allocation=None)` conduzem os dois. O relatório de UL é
  `report.extra["ul_report"]`. O UL usa instâncias separadas dos componentes do DL (mesma
  especificação, a menos que `uplink.*` diga outra coisa).
- `link: dl` — inalterado e idêntico bit a bit às interfaces v1.3. Uma seção `uplink:` com
  `duplex` TDD apaga o DL nos slots de UL.

Parte de UL de um slot (depois da mobilidade, da larga escala, do handover e do desvanecimento, que são
compartilhados com o DL — passos 1–3 do `ARCHITECTURE.md`):

1. chegadas de tráfego do UE (fluxo `ul_traffic`) → `bsr.update(slot, buffers_do_ue)`;
2. estimativa da perda de percurso pelo DL, PSD de malha aberta e margem de potência por PRB (§3);
3. em slots de UL: medição do SRS com a interferência que cada gNB mediu no **slot de UL
   anterior** (§6) → `csi.measure`; depois `csi.available` → `la.rb_estimates`;
4. limite de buffer ciente do PHR (§7.3) → `SlotContext` de UL → escalonador de UL (ou um
   agente de RL);
5. limite P_CMAX por alocação e recuo de MCS (§7.4) → SINR por PRB com a interferência real de
   UL (§5) → SINR efetiva → TPC (§3.3) → combinação HARQ → BLER → decodificação (fluxo
   `ul_link`) → realimentação HARQ → buffer do UE entregue/perdido/reenfileirado, OLLA, EWMA →
   relatório de UL.

## 3. Controle de potência (TS 38.213 §7.1.1)

### 3.1 Potência de transmissão do PUSCH

Para uma portadora, uma BWP e índice de malha fechada l = 0, a TS 38.213 §7.1.1 fornece a potência
do PUSCH na ocasião de transmissão i:

    P_PUSCH(i) = min{ P_CMAX,  P_O_PUSCH + 10·log10(2^μ · M_RB(i)) + α·PL + Δ_TF(i) + f(i) }   [dBm]

com P_O_PUSCH = P_O_NOMINAL_PUSCH + P_O_UE_PUSCH (aqui um único parâmetro `p0_dbm`),
α ∈ {0; 0,4; 0,5; …; 1} (`alpha`), M_RB o número de PRBs alocados, μ a numerologia, PL a
estimativa da perda de percurso pelo DL, Δ_TF = 0 (K_S = 0, TS 38.213 §7.1.1) e f o estado de
malha fechada. A densidade espectral de potência solicitada por PRB é

    PSD = P_O + 10·log10(2^μ) + α·PL + f      [dBm / PRB]

e o UE fica **limitado em potência** quando PSD + 10·log10(M_RB) > P_CMAX; então cada PRB recebe
P_CMAX − 10·log10(M_RB). A potência tem um piso em `p_min_dbm` (−40 dBm). α = 1 iguala a PSD
recebida dos UEs não limitados em potência (compensação total); α < 1 faz com que os UEs próximos da sua
célula cheguem com PSD recebida maior (SINR maior) e os UEs da borda com uma menor (menos
interferência nos vizinhos).

**Estimativa da perda de percurso.** PL = referenceSignalPower − RSRP filtrado pelas camadas
superiores (TS 38.213 §7.1.1). Em nível de sistema, isso corresponde a `PL = −(coupling_db[servidora, u] +
G_UE)`, em que `coupling_db` já contém o ganho de antena do gNB, a perda de percurso e o
sombreamento (SF positivo = ganho) do enlace servidor; a medição é ideal (sem erro do filtro L3).

### 3.2 Transmissor do UE

- P_CMAX = 23 dBm (classe de potência 3, TS 38.101-1 §6.2.1; potência máxima do UE na ITU-R
  M.2412 = 23 dBm); sem recuo de MPR/A-MPR.
- Uma antena de transmissão, ganho `ue_antenna_gain_db` = 0 dBi (ganho de antena do UE da
  ITU-R M.2412). O mesmo ganho entra na estimativa de PL (o RSRP é medido com a mesma antena) e
  no balanço de enlace de UL.
- Figura de ruído do receptor do gNB `gnb_noise_figure_db` = 5 dB (figura de ruído da BS da
  ITU-R M.2412): N_PRB = −174 dBm/Hz + 10·log10(12·SCS) + NF_gNB.

### 3.3 Malha fechada (acumulação)

`closed_loop: accumulated` ativa a acumulação da TS 38.213 §7.1.1, `f(i) = f(i−1) + δ`, com δ da
Tabela 7.1.1-1 (coluna acumulada: −1, 0, +1, +3 dB). A norma não define como o gNB escolhe o
comando TPC; o componente usa uma regra de SINR-alvo sobre a SINR efetiva de cada PUSCH (antes
da combinação HARQ):

    e = sinr_target_db − SINR_ef;  δ = +3 se e > big_step_db, +1 se e > hysteresis_db,
                                    −1 se e < −hysteresis_db, caso contrário, 0

Pela TS 38.213 §7.1.1, comandos positivos não são acumulados enquanto o UE transmite em P_CMAX,
nem negativos enquanto está na potência mínima. O comando passa a valer a partir da próxima transmissão
de UL (o atraso DCI→PUSCH não é modelado). A acumulação recomeça em 0 a cada troca de célula
servidora.

### 3.4 Margem de potência (power headroom, PH; TS 38.213 §7.7.1)

PH tipo 1 de um PUSCH real: `PH = P_CMAX − {P_O + 10·log10(2^μ·M_RB) + α·PL + f}`; sem PUSCH, o
PH de formato de referência (virtual) `P_CMAX − {P_O + α·PL + f}`. O relatório de UL contém o PH
verdadeiro (`ue["phr_db"]`). O gNB vê a margem de potência de um PUSCH de 1 PRB (`ctx.phr_db`),
quantizada em 1 dB e limitada à faixa de relato [−32, 38] dB (TS 38.133 §10.1.17; o passo
uniforme de 1 dB simplifica o mapeamento do relato). Com ela, o escalonador conhece o maior número
de PRBs que um UE consegue preencher com a PSD cheia: `m_max = floor(10^(PH_1PRB/10))`.

## 4. Reutilização do canal, reciprocidade e portadoras FDD/TDD

O ganho de UL do enlace (gNB c, UE u, PRB de UL b) é

    G[c,u,b] = 10^((coupling_db[c,u] + G_UE)/10) · g[c,u,b']

com a larga escala do motor (`LinkState.coupling_db`: perda de percurso, sombreamento, diagrama de
antena do gNB, O2I) e uma realização de desvanecimento de pequena escala `g` do slot, produzida
pelo componente `fading` (`FadingOutput` denso, plano ou esparso):

- **TDD** — `g` é a realização de DL do slot: **reciprocidade** do canal (mesma portadora e mesmos
  caminhos de propagação nos dois sentidos, TR 38.901 §7.6). O PRB de UL b lê a coluna de
  desvanecimento do DL `b' = floor(b·B_DL/B_UL)` (aqui, a identidade: uma única portadora).
- **FDD, `link: both`** — as portadoras pareadas ficam a dezenas de MHz uma da outra, muito além da
  banda de coerência, portanto, a pequena escala **não** é recíproca: o caminho de UL tem uma segunda
  instância do componente de desvanecimento (mesma especificação, estado próprio), alimentada pelo fluxo aleatório
  `ul_fading`, na grade de PRBs do UL (`uplink.bandwidth_mhz`, TS 38.101-1 Tabela 5.3.2-1). Apenas a
  larga escala (perda de percurso, sombreamento, LOS, diagrama de antena) é comum aos dois enlaces. O
  DL continua idêntico bit a bit (instância e fluxo separados).
- **FDD, `link: ul`** — nenhum DL é simulado; assim, a própria instância de desvanecimento do motor
  (fluxo `fading`) é o canal de UL; não é necessário um segundo sorteio.

A larga escala é calculada em `carrier.fc_ghz` para os dois enlaces (uma frequência de portadora de
UL separada para a perda de percurso e o Doppler ainda não é modelada). Enlaces interferentes que o componente de
desvanecimento não detalha (saída esparsa) usam o ganho médio `background`, como no DL.

## 5. SINR de UL com interferência intercelular

Seja `o[c,b]` o UE escalonado pela célula c no PRB b (−1 se nenhum) e `p_u` a PSD do UE u no
slot [mW por PRB] depois do limite P_CMAX (§3.1). A SINR do PUSCH de u = o[c,b] no seu gNB
servidor c é

    SINR[u,b] = p_u · G[c,u,b] / ( Σ_{c' ≠ c, o[c',b] ≥ 0} p_{o[c',b]} · G[c, o[c',b], b]  +  N_PRB )

A interferência é, portanto, **por PRB e depende dos escalonamentos de UL das outras células no
mesmo slot**. Dentro de uma célula, o UL é ortogonal (um UE por PRB, OFDMA/SC-FDMA). O motor
monta a matriz [C, K] das potências recebidas das K transmissões escalonadas (célula, PRB) em
cada gNB em um único passo vetorizado (`K ≤ C·B`) e acumula por (célula, PRB) com `bincount`. A
interferência medida por cada gNB em cada PRB, `I[c,b]` (sem a transmissão própria), é armazenada
para a próxima estimativa por SRS (§6), e a sua média dá a interferência sobre o térmico
`IoT_c = 10·log10((média_b I[c,b] + N_PRB)/N_PRB)` (`report.cell["iot_db"]`).

A SINR por PRB passa pela `link_abstraction` configurada (MIESM/EESM/Shannon), combinação HARQ,
BLER e decodificação exatamente como no DL ([link_abstraction](link_abstraction.pt.md),
[csi_harq_la](csi_harq_la.pt.md)).

## 6. CSI de UL: baseada em SRS (simplificada) ou ideal

O gNB estima o canal de UL pelo sinal de referência de sondagem (sounding reference signal, SRS) (TS 38.211 §6.4.1.4, TS 38.214
§6.2.1). O modelo mede, em todo slot de UL, a SINR por PRB que o UE teria com a sua PSD de malha
aberta limitada a P_CMAX para um PRB (`PSD_ref = min(PSD, P_CMAX)`) e a interferência que o gNB
servidor mediu no **slot de UL anterior**:

    γ_SRS[u,b] = PSD_ref,u · G[c_u,u,b] / ( I_ant[c_u,b] + N_PRB )

(apenas ruído antes do primeiro slot de UL). A medição alimenta o componente `uplink.csi`, por padrão
`csi/ideal` com `delay_slots: 2` (atraso SRS→escalonamento) e `period_slots: 1` (periodicidade
do SRS; no TDD, só há medição em slots de UL; portanto, escolha um período que coincida com eles).
`delay_slots: 0` corresponde ao modo ideal (ainda com a interferência do slot anterior, a única escolha
causal). Qualquer componente `csi` que leia `SinrMeasurement.sinr_rb_lin` funciona; a potência,
o comb e o salto do SRS não são modelados.

## 7. Conhecimento do buffer, grants e MCS

### 7.1 Relatórios de estado do buffer e solicitações de escalonamento (TS 38.321 §5.4.4, §5.4.5)

O escalonador de UL vê o buffer que o gNB acredita que cada UE tem (`ctx.bsr_bits`):

- `bsr/ideal`: o buffer exato do UE, sem atraso (limite superior).
- `bsr/periodic`: um BSR periódico a cada `period_slots` (periodicBSR-Timer; o UE u envia o relatório
  quando (slot − u) mod período = 0) e um BSR **regular** quando chegam dados a um UE cujo
  buffer conhecido é 0: o UE espera a sua próxima oportunidade de SR (`sr_period_slots`,
  deslocamento u), o gNB responde com uma concessão depois de `sr_grant_delay_slots`, e o BSR torna-se
  utilizável `delay_slots` depois. O valor é o buffer no disparo, quantizado com a tabela
  **Short BSR** de 5 bits (TS 38.321 Tabela 6.1.3.1-1; o gNB toma o limite superior do intervalo
  reportado; o índice 31, "> 150 000 bytes", é tratado como ilimitado) ou exato
  (`quantization: none`). Toda concessão de dados novos decrementa imediatamente o buffer conhecido; um
  relatório entregue desconta o que foi concedido desde o seu disparo. O formato Long BSR (Tabela
  6.1.3.1-2) e os grupos de canais lógicos não são modelados.

### 7.2 Concessões (grants) de UL e HARQ

O `SlotContext` de UL tem os mesmos campos de primeira classe do de DL; assim, toda regra do
`MetricScheduler` (RR, PF, M-LWDF, …) e o materializador de ações de RL funcionam sem alterações; a
alocação é o grant de UL do slot (DCI 0_x com K2 = 0 para TBs novos: grant e PUSCH no mesmo
slot). O HARQ de UL reutiliza o tipo `harq`: o HARQ de UL do NR é assíncrono e adaptativo
(TS 38.321 §5.4.2; sem PHICH). A instância de UL do `harq/nr` opera com a semântica do PUSCH
(`set_duplex(..., link="ul")`, §8.1): não há K1, o gNB decodifica o PUSCH no próprio slot (entrega e
OLLA nesse slot), e uma retransmissão precisa de um novo grant, enviado `gnb_proc_slots` depois e
aplicado K2 slots após a DCI (`k2_slots`, padrão j(μ) da TS 38.214 Tabela 6.1.2.1.1-4). No FDD, o
RTT do HARQ de UL é, então, `gnb_proc_slots + K2` (2 slots com μ ≤ 1). As retransmissões são
colocadas primeiro pelo escalonador (escolha adaptativa de RBs).

### 7.3 Limite de buffer ciente do PHR (`phr_aware`)

Um UE limitado em potência não se beneficia de mais PRBs do que consegue preencher com a PSD
plena, e os PRBs extras reduziriam a sua PSD e o seu MCS. Com `phr_aware: true`, o buffer
entregue ao escalonador é `min(BSR, Σ das m_max melhores estimativas de bits por PRB)` para os
UEs com `m_max < B` (§3.4), de modo que o corte de buffer do escalonador base destina os PRBs
restantes a outros UEs (um limite suave: o corte
opera com PRBs inteiros e com os PRBs que o UE efetivamente recebeu; assim, um UE pode terminar com alguns PRBs
a mais que `m_max`). `ctx.bsr_bits` armazena o relatório sem o limite.

### 7.4 Recuo de MCS (`mcs_backoff`)

A estimativa de CSI supõe `PSD_ref`. Se uma alocação de M PRBs deixa o UE limitado em potência,
a sua PSD real é menor em `Δ = PSD_ref − (P_CMAX − 10·log10 M)` dB. Com `mcs_backoff: true`, o
motor executa novamente o `link_adaptation.decide` para esses TBs novos com a SINR da CSI reduzida em
Δ (um TB cujo TBS se torna 0 libera os seus PRBs). As retransmissões mantêm o MCS.

### 7.5 Tabelas de MCS (TS 38.214 §6.1.4.1)

O PUSCH CP-OFDM usa as tabelas do PDSCH 5.1.3.1-1/-2/-3 (`mcs_table: 1..3`). Com transform
precoding (DFT-s-OFDM), a TS 38.214 §6.1.4.1 usa a Tabela 6.1.4.1-1 (64QAM) — `mcs_table: 4` em
`vektorran.phy.tables`, com q = 2 (π/2-BPSK, `tp-pi2BPSK`, não configurado): linhas 0–27
válidas, 28–31 reservadas. Todos os seus pares (Qm, R) são pares da tabela 1 do PDSCH (sem o
64QAM R = 438/1024), portanto, as curvas de BLER da abstração de enlace valem sem alterações. A
vantagem de PAPR da forma de onda (MPR menor) e o seu receptor não são modelados: a tabela apenas
altera o conjunto de MCS.

## 8. Duplexação

- `duplex/fdd`: os dois enlaces em todo slot (espectro pareado, TS 38.104 §5.4).
- `duplex/tdd`: um padrão periódico de slots `D`, `U` e `S` alinhado no slot 0 (TS 38.213
  §11.1, `tdd-UL-DL-ConfigurationCommon`). O motor tem granularidade de slot: um slot especial
  (p.ex., 10 DL : 2 GP : 2 UL símbolos em μ = 1) pertence integralmente ao enlace `special` (`dl`
  padrão, `ul`, ou `guard` = sem transmissão). Com `DDDSU` e `special: dl`, 4/5 dos slots são
  DL e 1/5 UL (a divisão real 10:2:2 dá (3 + 10/14)/5 = 74 % de símbolos de DL e
  (1 + 2/14)/5 = 23 % de UL; a aproximação superestima o DL em ~6 % e subestima o UL em ~13 %).

Em um slot que não pertence a um enlace, o motor força uma alocação vazia para esse enlace (o
escalonador não é chamado pelo `step`), não atualiza a sua vazão EWMA e mantém o estado de
interferência anterior; no TDD, os slots de UL são os únicos com medições de SRS. As vazões são
médias sobre **todos** os slots; portanto, incluem o fator de duplexação (como as eficiências
espectrais do IMT-2020 da ITU-R M.2412).

### 8.1 Temporização de HARQ e CSI ciente do TDD

O duplex é repassado aos componentes de HARQ e de CSI pelo gancho opcional `set_duplex(duplex, link)`
(`vektorran.uplink.duplex.attach_duplex`, chamado pelo caminho de UL após o `reset`). Todo atraso
em slots passa então a apontar para o **slot válido mais próximo** do padrão — uma escolha
simplificada, mas coerente com a norma, dos K1/K2 sinalizados (o gNB pode sinalizar valores maiores;
o modelo sempre toma o menor viável). Com FDD (ou sem duplex), nada muda.

| O quê | Regra | Referência |
|---|---|---|
| HARQ-ACK do PDSCH (`link = "dl"`) | PUCCH no primeiro slot UL ≥ t + `k1_slots`; retx elegível `gnb_proc_slots` depois (o escalonador de DL só é executado em slots DL) | TS 38.213 §9.2.3 |
| Decodificação do PUSCH (`link = "ul"`) | eventos de HARQ (entrega, OLLA) no próprio slot t do PUSCH (o gNB o decodifica); sem K1 | TS 38.321 §5.4.2 |
| Grant de retransmissão do PUSCH | DCI 0_x no primeiro slot DL d ≥ t + `gnb_proc_slots`, PUSCH no primeiro slot UL ≥ d + K2; K2 = `k2_slots` ou j(μ) = 1, 1, 2, 3 para μ = 0..3 | TS 38.214 §6.1.2.1, Tabela 6.1.2.1.1-4 |
| Medição de CSI-RS de DL | apenas em slots DL; uma ocasião `(t − offset) mod period = 0` que cai em um slot sem DL é medida no próximo slot DL | TS 38.214 §5.2.2.5 (recurso de referência de CSI em um slot DL) |
| Relatório de CSI de DL | utilizável a partir do primeiro slot UL (PUCCH) ≥ t_med + atraso | TS 38.214 §5.2.1.4 |
| CSI de UL (SRS) | medida pelo gNB nos slots UL, atraso inalterado | §6 |

Temporização calculada para `DDDSU` (`special: dl`, D = slots 0–3, U = slot 4), `k1_slots = 2`,
`gnb_proc_slots = 1` (testada em `tests/test_harq_nr.py`):

| Slot do PDSCH | 0 | 1 | 2 | 3 (S) |
|---|---|---|---|---|
| Slot do HARQ-ACK (PUCCH) | 4 | 4 | 4 | 9 |
| retransmissão elegível a partir de | 5 | 5 | 5 | 10 |

| PUSCH no slot 4, K2 = | 1 | 2 | 4 | 5 |
|---|---|---|---|---|
| slot do PUSCH de retransmissão | 9 | 9 | 9 | 14 |

No `DDDSU`, o RTT do HARQ fica, então, entre 5 e 10 slots, em vez dos 3 do FDD: por isso, o TDD
precisa de mais processos HARQ (padrão 16). O grant de transmissão nova não é atrasado (K2 = 0
para TBs novos, §7.2).

**`link: dl` com duplex TDD.** O gancho de HARQ/CSI de DL é conectado pelo caminho de UL, isto é, com
`link: ul | both`. Com `link: dl`, o motor precisa chamar `attach_duplex((harq, csi), duplex, "dl")`
após o `reset` (gancho do motor pendente); até lá, a temporização de HARQ/CSI de DL de uma execução
`link: dl` TDD continua sendo a do FDD (o DL continua apagado nos slots U).

## 9. Escalonamento, RL e `SlotContext`

O contexto de UL tem `link = "ul"`, `phr_db` [U] (margem de potência de 1 PRB quantizada, §3.4) e
`bsr_bits` [U] (§7.1), além dos campos usuais calculados sobre o UL: `sinr_est_db`/
`bits_per_rb` pela CSI de SRS e pela adaptação de enlace de UL (o OLLA mantém um deslocamento
próprio por UE), `buffer_bits` = BSR com o limite do PHR, `harq_free`/`retx` do HARQ de UL,
`avg_tput_bps` = EWMA de UL. `ctx.action` funciona como no DL: com `link: ul`,
`Simulator.step(action=...)`; com `link: both`, `step(ul_action=...)` atua em
`Simulator.ul_ctx`.

O ambiente Gymnasium `VektorRAN/Scheduling-v0` opera no UL com a sobrescrita de cenário
`link: ul` (p.ex. `VektorRanEnv("drl_small", overrides={"link": "ul"})`); a observação
`ul_ue_features` acrescenta `phr = (PH + 32)/70` e `bsr = log1p(bytes)/log1p(1e8)` (relatório
ilimitado = 1) às colunas de `ue_features`. A ação neutra de `scores` também é proportional fair
no UL (`tests/test_rl_uplink.py`).

## 10. Métricas

Métrica `uplink` (lê o relatório de UL, funciona com `link: ul` e `link: both`):

| chave | definição |
|---|---|
| `ul_mean/p5/p50/p95_ue_tput_mbps` | bits de UL entregues / tempo simulado, por UE |
| `ul_mean_cell_tput_mbps` | média sobre as células |
| `ul_avg_se_bps_hz` | vazão da célula / banda de UL (SE média por TRxP, ITU-R M.2412 §7.1.2) |
| `ul_p5_user_se_bps_hz` | vazão do UE no 5º percentil / banda de UL (ITU-R M.2412 §7.1.1) |
| `ul_mean/p5/p50_sinr_eff_db` | média por UE da SINR efetiva do PUSCH nas suas transmissões |
| `ul_tx_power_p5/p50/p95_dbm` | potência de transmissão do UE nas transmissões de PUSCH (bins de 0,25 dB) |
| `ul_power_limited_frac` | fração das transmissões com PH tipo 1 ≤ 0 (em P_CMAX) |
| `ul_phr_p5/p50/p95_db` | PH verdadeiro sobre todos os UE-slots dos slots de UL (tipo 1, virtual sem PUSCH) |
| `ul_initial_bler`, `ul_bler` | fração de NACK das primeiras transmissões / de todas |
| `ul_mean_iot_db` | interferência sobre o térmico média nos gNBs |
| `ul_slot_fraction` | fração dos slots que são de UL |

Com `link: ul`, as métricas genéricas (`throughput`, `sinr`, `bler`, `jain`) também medem o UL.

## 11. Validação (verificação de coerência com a ITU-R M.2412 / TR 38.913)

Configuração: cenário do catálogo `3gpp_uma_ul` (UMa da TR 38.901, 19 sites × 3 setores,
10 UEs por célula, 80 % de usuários internos (indoor), 3,5 GHz, 20 MHz, μ = 1, buffer cheio, PF, BSR ideal, CSI por SRS
com atraso de 2 slots, OLLA sobre a tabela de MCS 1), 400 slots × 2 sementes por ponto
(`python examples/11_uplink.py --workers 2`). Valores de SE conforme a ITU-R M.2412 §7.1 (banda de
UL, todos os slots).

| α | P0 [dBm] | SE média [b/s/Hz/célula] | SE do usuário 5 % [b/s/Hz] | SINR_ef média [dB] | IoT [dB] | em P_CMAX | BLER inicial |
|---|---|---|---|---|---|---|---|
| 1.0 | −110 | 1.003 | **0.0029** | 6.3 | 3.2 | 0.28 | 0.12 |
| 1.0 | −106 | 1.211 | 0.0021 | 8.1 | 5.3 | 0.37 | 0.13 |
| 1.0 | −102 | 1.344 | 0.0016 | 9.1 | 7.7 | 0.45 | 0.15 |
| 1.0 | −98 | 1.434 | 0.0012 | 9.7 | 10.2 | 0.55 | 0.17 |
| 0.8 | −95 | 0.575 | 0.0035 | 1.6 | 1.0 | 0.08 | 0.15 |
| 0.8 | −91 | 0.895 | **0.0040** | 4.7 | 2.1 | 0.13 | 0.12 |
| 0.8 | −87 | 1.190 | 0.0028 | 7.1 | 4.0 | 0.22 | 0.13 |
| 0.8 | −83 | 1.405 | 0.0019 | 8.6 | 6.6 | 0.33 | 0.14 |
| 0.8 | −79 | **1.502** | 0.0014 | 9.3 | 9.6 | 0.44 | 0.16 |
| 0.6 | −80 | 0.229 | 0.0000 | −5.6 | 0.3 | 0.00 | 0.30 |
| 0.6 | −74 | 0.549 | 0.0005 | −0.1 | 1.0 | 0.00 | 0.22 |
| 0.6 | −68 | 1.016 | **0.0027** | 4.8 | 3.1 | 0.08 | 0.17 |
| 0.6 | −62 | 1.398 | 0.0020 | 7.8 | 7.2 | 0.21 | 0.15 |

Verificações:

1. **Comportamento em malha aberta (TS 38.213 §7.1.1).** Para todo α, cada +4 dB de P0 acrescenta 2–3 dB de IoT
   (α = 1: +2,1; +2,4; +2,5 dB) e leva mais UEs a P_CMAX. A SE média cresce com o P0 e satura (+0,07 b/s/Hz/célula no
   último passo de 4 dB em α = 0,8), enquanto a SE do usuário no 5º percentil apresenta um ótimo interior. Esse é
   o compromisso esperado do controle de potência fracionário (Simonsson & Furuskär 2008;
   Castellanos et al. 2008).
2. **Compensação fracionária vs. total.** α = 0,8 alcança a melhor SE do usuário no 5º percentil da grade
   (0,0040 em P0 = −91 dBm, +38 % sobre o melhor ponto com α = 1) e também a melhor SE média
   (1,50 em P0 = −79 dBm). α = 0,6 precisa de um P0 bem mais alto (ótimo perto de −68 dBm) e nunca
   alcança o desempenho de borda de α = 0,8. O melhor P0 sobe cerca de 20 dB a cada 0,2 de queda
   de α, como esperado de α·PL com perdas de percurso medianas perto de 100–120 dB. As
   configurações de avaliação da ITU-R M.2412 usam α = 0,8 com P0 em torno de −86 dBm para eMBB
   macro. O ótimo de borda obtido aqui (−91 dBm) fica a 5 dB desse ajuste, e −87 dBm (o padrão do
   catálogo) a 1 dB.
3. **Margem de potência.** Com o padrão do catálogo (α = 0,8, P0 = −87 dBm), 22 % das
   transmissões de PUSCH estão em P_CMAX, a potência mediana do UE é ≈ 13–14 dBm e o PH mediano
   ≈ 11 dB (execução TDD abaixo). Apenas os UEs de borda situados bem dentro de prédios ficam limitados em
   potência, que é o regime visado pelas avaliações de UL da TR 38.802 / TR 38.913.
4. **TDD (`3gpp_uma_tdd`, DDDSU, 800 slots):** exatamente 80 % de slots de DL e 20 % de UL. Vazão
   média do UE no DL 2,92 Mbit/s (p5 0,39), no UL 0,49 Mbit/s (p5 0,011). Potência p50 no UL
   13,75 dBm, PH p50 11 dB.
5. **Nível absoluto.** Os requisitos de UL da ITU-R M.2410 (eMBB Dense Urban: SE do usuário no 5º percentil
   0,15, média 5,4 b/s/Hz/TRxP) supõem receptores massive MIMO (p.ex., 32+ antenas de recepção).
   Aqui, o gNB tem **uma antena de recepção** (§13), 80 % dos UEs são internos (indoor) (perda O2I de até
   ~20–30 dB em 3,5 GHz) e 10 UEs dividem os PRBs de cada célula sob PF. Por isso, a SE do usuário
   no 5º percentil fica duas ordens de grandeza abaixo, e a SE média, cerca de 3–4× abaixo. A validação trata
   de tendências e das ordens de grandeza de potência, PH e IoT, não dos números do IMT-2020.
   Acrescentar a combinação na recepção do gNB é o principal item em aberto para uma comparação
   absoluta.

## 12. Testes

`tests/test_uplink.py`: verificações calculadas à mão do controle de potência (malha aberta, limite
P_CMAX, PH, PH virtual, compensação total, acumulação de TPC e congelamento em P_CMAX),
contabilidade de slots TDD (componente e motor), tabela Short BSR e temporização do BSR, tabela de MCS
4, contratos dos tipos novos, SINR de UL por PRB comparada a uma soma de interferência por força
bruta, limite ciente do PHR e recuo de MCS, UL de `link: both` igual ao de `link: ul` (números
aleatórios comuns), ida e volta (round-trip) da configuração, e a regressão do DL (execuções DL idênticas bit
a bit com e sem uma seção `uplink:` e com `link: both`; os digests de DL de `minimal`, `drl_small` e
`3gpp_uma` também foram conferidos iguais aos do motor anterior ao uplink, e de novo após a mudança
de desvanecimento FDD / temporização TDD, com e sem `link: both`), temporização da CSI de DL no
DDDSU (sem medição em slots U, ocasião movida para o próximo slot DL, relatório no próximo slot U),
desvanecimento de UL do FDD independente do DL (correlação < 0,1, mesma média) e o do TDD igual à
realização de DL, o mapa denso de ganhos esparsos comparado a uma busca direta, e o recuo de MCS sem
alterar a alocação do chamador. `tests/test_harq_nr.py`: as tabelas K1/K2 do DDDSU da §8.1, K2
padrão = j(μ) e a temporização do FDD. Testes lentos:
execuções curtas de `3gpp_uma_ul` e `3gpp_uma_tdd`. `tests/test_rl_uplink.py`: ação neutra = PF
no UL, colunas PHR/BSR da observação.

## 13. Desvios e limitações

- Apenas SISO (`phy.mimo` precisa estar desativado): sem MIMO/MU-MIMO no UL e sem combinação na
  recepção do gNB com várias antenas — o ganho do arranjo do gNB entra apenas pelo diagrama de antena
  em `coupling_db`. Esse é o principal motivo de os valores absolutos de SE ficarem muito abaixo dos
  requisitos do IMT-2020 (que supõem receptores massive MIMO).
- Grant de TB novo e PUSCH no mesmo slot (K2 = 0; as retransmissões usam K2, §8.1). O comando de
  TPC é calculado a partir do PUSCH do slot t (SINR efetiva antes da combinação HARQ) e aplicado a
  partir da transmissão de UL seguinte: o atraso K_PUSCH entre DCI e PUSCH da TS 38.213 §7.1.1 não
  é modelado (simplificação documentada).
- K1/K2 sempre tomam o slot válido mais próximo do padrão TDD (§8.1).
- Sem recursos nem potência de PUCCH/SRS/PRACH; todos os PRBs estão disponíveis para o PUSCH;
  Δ_TF = 0; sem MPR.
- Estimativa ideal da perda de percurso pelo DL; o FDD tem uma realização de desvanecimento de UL
  independente, mas a larga escala na frequência da portadora de DL (§4).
- TDD em nível de slot (§8); o SRS mede todos os PRBs de uma vez.
- Apenas Short BSR, um grupo de canais lógicos; PHR conhecido no gNB sem atraso.

## Referências

- 3GPP TS 38.213 V17, §7.1.1 (controle de potência do PUSCH, Tabela 7.1.1-1), §7.7.1 (margem
  de potência), §11.1 (configuração de slots).
- 3GPP TS 38.214 V17, §6.1.4.1 (MCS do PUSCH, Tabela 6.1.4.1-1), §6.1.4.2 (TBS), §6.2.1 (SRS).
- 3GPP TS 38.321 V17, §5.4.2 (HARQ de UL), §5.4.4 (SR), §5.4.5 (BSR), §6.1.3.1 (MAC CE de BSR,
  Tabela 6.1.3.1-1), §6.1.3.8 (MAC CE de PHR).
- 3GPP TS 38.133 §10.1.17 (mapeamento do relato da margem de potência).
- 3GPP TS 38.101-1 §6.2.1 (classe de potência do UE), Tabela 5.3.2-1 (N_RB).
- 3GPP TS 38.211 §6.4.1.4 (SRS).
- 3GPP TR 38.901 V17 §7 (modelo de canal usado pelos dois enlaces).
- 3GPP TR 38.913 V17 §7 (indicadores de desempenho e avaliação), TR 38.802 V14 Anexo A
  (premissas de avaliação em nível de sistema do NR, incluindo o controle de potência de UL).
- ITU-R M.2410-0 (requisitos mínimos: eficiência espectral do usuário no 5º percentil e média).
- ITU-R M.2412-0 §7.1 (definições de SE), §8.4 (configurações de avaliação: potência do UE
  23 dBm, ganho de antena do UE 0 dBi, figura de ruído da BS 5 dB, parâmetros de controle de
  potência de UL).
- A. Simonsson, A. Furuskär, "Uplink power control in LTE — overview and performance",
  IEEE VTC 2008-Fall.
- C. U. Castellanos et al., "Performance of uplink fractional power control in UTRAN LTE",
  IEEE VTC 2008-Spring.
