# Especificação: agregação de portadoras (CA) e conectividade dupla (DC)

> Seção de cenário: `carriers:` (nova). Campo de contexto: `SlotContext.ca` (`CaInfo`, novo). Métrica:
> `carrier_aggregation` (alias `ca`). Cenário do catálogo: `3gpp_uma_ca`.
> Módulos: `ca/path.py` (auxiliar do motor), `ca/metrics.py`, `core/config.py` (`CarrierAggregationConfig`,
> `ComponentCarrierConfig`), `core/results.py` (dimensão `cc`).
> Dependências: [pathloss_los](pathloss_los.pt.md), [fading](fading.pt.md), [csi_harq_la](csi_harq_la.pt.md),
> [schedulers](schedulers.pt.md), [traffic_qos](traffic_qos.pt.md), [rrm](rrm.pt.md), [uplink](uplink.pt.md) (padrão TDD).
> Clean-room: 3GPP TS 38.300, TS 38.321, TS 38.214, TS 38.306, TS 38.101-1, TS 36.300, TR 38.901, TS 37.340 e o
> artigo do §12. A conectividade dupla (§9) é **apenas uma proposta de projeto**: não está implementada.

## 1. Escopo

Com a agregação de portadoras, um UE é atendido simultaneamente em várias portadoras componentes (CCs). Uma CC é a
célula primária (PCell), e as demais são células secundárias (SCells). Este módulo acrescenta CA ao motor de enlace de descida (DL)
como recurso opcional. Um cenário sem a seção `carriers:` é executado exatamente como antes (idêntico bit a bit; nenhum
módulo de `vektorran.ca` é importado).

O que é modelado:

- até 16 células servidoras (PCell + 15 SCells) com frequência de portadora, largura de banda / `n_rb`, potência
  da BS e figura de ruído do UE próprias;
- por CC: perda de percurso na frequência da CC, desvanecimento em pequena escala, CSI, adaptação de enlace
  (OLLA), abstração de enlace, uma entidade HARQ e uma instância de escalonador;
- um buffer de tráfego compartilhado por UE: dados escalonados em qualquer CC esvaziam a mesma fila e são contados
  uma única vez;
- capacidade do UE: número de células servidoras por UE capaz de CA e a fração de UEs capazes de CA; ativação
  estática de SCells;
- duas políticas entre CCs: escalonamento independente por CC e proporcionalmente justo (proportional fair) entre CCs (vazão média
  agregada, §5);
- indicadores de desempenho (KPIs) por CC e agregados; uma dimensão `cc` no conjunto de dados de resultados.

O que **não** é modelado (ver §10): CCs com numerologias diferentes, os caminhos de enlace de subida (UL) e MIMO com CA,
ativação/desativação de SCells ao longo do tempo, sinalização de escalonamento entre portadoras (PDCCH em outra
CC), desvanecimento correlacionado entre CCs contíguas e conectividade dupla.

## 2. Base normativa

| Tema | Regra usada aqui | Referência |
|---|---|---|
| Conceito de CA | Duas ou mais CCs são agregadas; o UE tem uma conexão RRC, com uma PCell e SCells adicionadas pelo RRC. Até 16 células servidoras (a confirmar: cláusula e release exatas). | TS 38.300 §5.4.1 (número da cláusula a confirmar) |
| MAC | Uma entidade MAC por UE (por grupo de células). A natureza multiportadora da PHY só é visível ao MAC, que tem **uma entidade HARQ por célula servidora**. | TS 38.300 §6 (Camada 2; subcláusula de CA a confirmar), TS 38.321 §5.3.2.1 |
| HARQ | Uma retransmissão fica na célula servidora da sua entidade HARQ. | TS 38.321 §5.3.2.1 |
| Ativação de SCell | SCells são ativadas/desativadas por MAC CE ou temporizadores. Aqui, toda SCell configurada está ativa desde o início (ativação estática). | TS 38.321 §5.9 |
| TBS | O TBS é calculado por PDSCH, isto é, por CC, a partir do MCS, dos PRBs e das camadas da CC. | TS 38.214 §5.1.3.2 |
| Capacidade do UE | O suporte a CA é sinalizado por combinação de bandas (número de CCs, larguras de banda). Aqui, ele é reduzido a "células servidoras por UE". | TS 38.306 §4.2.7 (parâmetros de combinação de bandas; cláusula a confirmar) |
| Implantação | CCs colocalizadas e sobrepostas nos mesmos sítios e setores; a cobertura de cada CC resulta da sua perda de percurso (cenários de implantação de CA 1 e 2). | TS 36.300 Anexo J |
| Bandas / N_RB | n78 (3300–3800 MHz) e n41 (2496–2690 MHz), ambas TDD; 20 MHz a 30 kHz = 51 PRB. | TS 38.101-1 Tabela 5.2-1, Tabela 5.3.2-1 |
| Canal | A perda de percurso depende da frequência; o estado LOS é uma propriedade da geometria; as mesmas variáveis aleatórias de larga escala são usadas para todas as frequências de uma simulação multifrequência (a confirmar: redação exata da cláusula). | TR 38.901 §7.4.1, §7.4.2, §7.6.5 |

## 3. Configuração

As seções base `carrier:`, `channel.fading`, `phy:` e `mac:` descrevem a PCell (CC 0). A seção `carriers:` lista
as SCells:

```yaml
carriers:
  secondary:                 # CC 1..K-1 (1 a 15 entradas)
    - name: n41              # rótulo (padrão scell<k>)
      fc_ghz: 2.6            # obrigatório
      bandwidth_mhz: 20      # padrão 20
      n_rb: null             # null = tabela da TS 38.101-1/-2 para (banda, SCS)
      numerology: null       # deve ser igual a simulation.numerology (null = a mesma)
      bs_tx_power_dbm: null  # [-30, 80] dBm, só com power_split: per_cc; null = a potência da célula (abaixo)
      ue_noise_figure_db: null
      fading: null           # null = a spec da PCell (uma instância nova); idem para as chaves abaixo
      csi: null
      link_abstraction: null
      link_adaptation: null
      harq: null
      scheduler: null
  policy: independent        # independent | cross_cc_pf
  max_ccs_per_ue: null       # células servidoras por UE capaz de CA (null = todas as CCs)
  capable_fraction: 1.0      # fração de UEs capazes de CA; os demais usam só a PCell
  power_split: per_cc        # per_cc | shared (potência da BS entre as CCs, ver abaixo)
```

Validação:

- uma CC com outra numerologia é rejeitada (uma grade de slots, §10);
- os nomes das CCs (dados ou o padrão `scell<k>`) devem ser únicos;
- os canais `[f_c − BW/2, f_c + BW/2]` de quaisquer duas CCs, PCell incluída, não podem se sobrepor (canais
  adjacentes são permitidos);
- `n_rb` é derivado quando omitido e não pode exceder o N_RB da Tabela 5.3.2-1 da TS 38.101-1/-2 para (banda,
  SCS, FR). Um par banda/SCS fora dessa tabela gera um aviso; `n_rb` é então estimado (ocupação de 90 %) e limitado
  por `⌊BW/(12·SCS)⌋`;
- `bs_tx_power_dbm` deve estar em [−30, 80] dBm e é rejeitado com `power_split: shared`;
- `max_ccs_per_ue < K` gera um aviso: as SCells de índice `≥ max_ccs_per_ue` não atendem nenhum UE, mas continuam
  sendo simuladas (canal, CSI, alocações vazias), o que custa tempo de execução;
- as especificações de componente são validadas em relação aos seus kinds, como em qualquer outra seção.

`resolved()` omite `carriers` quando a seção não é usada.

Potência da BS (`power_split`). Trata-se de uma hipótese de modelagem, não de uma regra do 3GPP:

- `per_cc` (padrão): cada CC tem o seu próprio amplificador de potência e a potência total da célula (as
  potências por célula da implantação, ou `carrier.bs_tx_power_dbm`), a menos que a CC defina `bs_tx_power_dbm`.
  Acrescentar uma SCell acrescenta potência;
- `shared`: um orçamento de potência por célula, dividido em proporção à banda, `P_k = P_cell·BW_k/ΣBW` (PCell
  incluída; portanto, a potência da PCell também diminui). O motor aplica esse deslocamento (offset) às potências por célula da PCell
  antes da primeira atualização de larga escala. O `SystemInfo.bs_tx_power_dbm` da PCell mantém o valor
  configurado.

Capacidade do UE. `⌊capable_fraction·U + 0.5⌋` UEs (com o meio arredondado para cima) são capazes de CA,
escolhidos por uma permutação aleatória (fluxo `ca`; sem sorteio quando todos ou nenhum são capazes). Um UE capaz é configurado com
`min(max_ccs_per_ue, K)` células servidoras: a PCell e as primeiras SCells da lista. Os demais têm apenas a PCell.

## 4. Integração com o motor

A PCell é o próprio caminho de portadora única do motor. `vektorran.ca.path.CarrierAggregationPath` executa as SCells
em paralelo a ela. Cada SCell é um `ComponentCarrier` com o seu próprio `SystemInfo` (`n_rb`, `fc_hz`,
`bandwidth_hz`, `bs_tx_power_dbm`, `noise_figure_db`), as suas próprias instâncias de componentes e o seu próprio
`TbPipeline`. O caminho se conecta ao motor em cinco pontos (todos protegidos por `if self.ca is not None`):

1. **Larga escala** (`update_large_scale`). Para as colunas de UE atualizadas, a perda de percurso da SCell é
   recalculada em `fc_ghz` com a geometria, o estado LOS e as chaves de hash por (sítio, UE) (h_E, O2I) da PCell.
   A instância de perda de percurso do motor é reutilizada, e os modelos da TR 38.901 sorteiam a sua semente de
   hash uma única vez, na primeira chamada da PCell; assim, as partes aleatórias (h_E da UMa, O2I N(0, σ_P²)) são as
   mesmas em todas as CCs, e apenas as médias dependentes da frequência mudam (testado). Um modelo de perda de percurso que
   sorteia do seu `rng` a cada chamada faria sorteios independentes por CC (fluxo `ca_channel[k]`).
   O sombreamento e o ganho de antena são os da PCell (o σ de sombreamento da Tabela 7.4.1-1 da TR 38.901 não
   depende da frequência, e o modelo de antena não tem termo de frequência). Potência recebida por RB por CC:
   `rx_k = P_k − 10·log10(N_RB,k) + G − PL(f_k) + SF`, com `P_k` definido por `power_split` (§3).
2. **Mudança de célula servidora** (`_on_serving_change`). Como as SCells são colocalizadas com a PCell, elas
   a acompanham: a cada mudança de célula servidora (associação ou handover), as entidades HARQ das SCells são
   esvaziadas conforme `rrm.harq_on_ho`, a sua CSI é invalidada e os seus deslocamentos de OLLA são zerados.
3. **Início do slot** (`begin_slot`, depois de montado o contexto da PCell). Para cada SCell: desvanecimento
   (`fading.channel` da instância da SCell, fluxo `ca_fading[k]`), medição de CSI com a interferência do slot
   anterior **naquela CC**, `csi.available`, estimativas da LA e um `SlotContext` (`info` = o da CC,
   `eligible_base` = elegibilidade na PCell E CC configurada, `harq_free`/`retx` da entidade HARQ da CC).
4. **Fim do slot** (`end_slot`). Antes de qualquer TB do slot ser simulado, as SCells são escalonadas em ordem
   crescente de índice (`schedule`). O escalonador da CC k vê `buffer_bits = max(B − G_k, 0)`, em que `B` é o buffer no início do slot e `G_k`, o
   TBS de dados novos já concedido nas CCs `< k` neste slot (`ctx.ca.granted_bits`). A alocação é verificada (um
   RB atribuído a um UE que não tem aquela célula servidora gera `AllocationError`) e validada com o contrato da v1.5 na
   LA da CC (um formato incorreto de `rb_owner` também gera erro). Uma alocação rejeitada deixa o slot aberto, como
   ocorre na PCell. As alocações definidas com `sim.ca.set_allocation` são consumidas por esta chamada mesmo quando
   ela gera erro; por isso, devem ser redefinidas antes de uma nova tentativa; `sim.ca.clear_allocation(k)` descarta uma pendente. Depois do
   pipeline de TB da PCell
   (`end`), são executados o cálculo da SINR por RB (interferência apenas da **mesma CC**) e o pipeline de TB de cada SCell. Todas as CCs obtêm
   ids de TB de um único contador, porque o tráfego compartilhado indexa os seus segmentos pelo id do TB.
5. **Observadores** (`_finish`). Os componentes da PCell (`phy.*`, `mac.*`, `channel.fading`) observam o relatório
   da PCell; cada componente de SCell observa o relatório da sua própria CC; métricas, gravador e observadores
   recebem o relatório agregado (§6).

Buffer compartilhado, sem contagem dupla. O componente de tráfego é uma única instância. `traffic.pull` é chamado
uma vez por CC, e cada chamada retira o que restou. A parte de um TBS concedido que excede os dados restantes é preenchimento
(padding): a carga útil (payload) é o que o `pull` retorna. Bits entregues, perdidos e reenfileirados são informados pela
entidade HARQ que os carregou. Os bits são conservados (`chegados = entregues + descartados + na fila + em
trânsito`, testado com FTP3 sobre RLC AM).

TDD. As SCells usam o padrão de duplexação da PCell (`uplink.duplex`): nenhuma transmissão de SCell em slots de
UL, e temporização de HARQ/CSI que leva em conta o TDD (`attach_duplex`).

Fluxos (streams) do gerador de números aleatórios (somente com CA): `ca` (capacidade), `ca_channel[k]`, `ca_fading[k]`, `ca_csi[k]`,
`ca_scheduler[k]`, `ca_link[k]`. Os fluxos da PCell não mudam. Assim, uma execução com CA e
`capable_fraction: 0` produz exatamente os KPIs de portadora única (testado).

## 5. Políticas de escalonamento entre CCs e `ctx.ca`

Todo contexto de uma execução com CA tem `ctx.ca` (`vektorran.core.interfaces.CaInfo`, imutável):

| Campo | Significado |
|---|---|
| `cc`, `n_cc` | índice desta CC (0 = PCell), número de CCs |
| `configured` [U] | o UE tem esta CC como célula servidora ativada |
| `policy` | `independent` ou `cross_cc_pf` |
| `avg_tput_cc_bps` [U] | vazão EWMA nesta CC (`mac.tc_slots`, `mac.average_on`) |
| `avg_tput_agg_bps` [U] | EWMA da vazão agregada sobre todas as CCs |
| `granted_bits` [U] | bits de dados novos já concedidos nas CCs de índice menor neste slot (zeros na PCell) |
| `fc_hz` | frequência da portadora da CC |

`ctx.avg_tput_bps`, lido pelos escalonadores do tipo PF, depende da política:

- `independent`: a EWMA naquela CC. Cada CC executa o seu escalonador como se estivesse isolada, sobre o buffer
  compartilhado.
- `cross_cc_pf`: a EWMA agregada em todas as CCs. Uma métrica PF passa então a ser `r_{u,k}(t) / R_u(t)`, em que `R_u` é a
  vazão média do UE `u` sobre todas as suas CCs. Este é o escalonador PF entre CCs de Wang et al. (2010). Ele atribui
  a um usuário de CA, em cada CC, prioridade menor que a de um usuário de portadora única com a mesma taxa por CC, o
  que restaura a justiça para os usuários de portadora única. Em `tests/test_carrier_aggregation.py` (cenário
  mínimo, metade dos UEs capazes de CA) ele aumenta a vazão dos UEs de portadora única em mais de 20 % em
  relação a `independent`.

Qualquer escalonador pode ser usado em qualquer CC (`carriers.secondary[i].scheduler`). Um escalonador conjunto
personalizado pode ler `ctx.ca` (por exemplo, `granted_bits`) para coordenar as CCs.

## 6. Indicadores de desempenho e resultados

O `SlotReport` de um slot com CA é o relatório **no nível do UE (entidade MAC)**:

- somados sobre as CCs: `ue.served_bits`, `ue.n_rb`, `ue.tbs_bits`, `cell.rb_used`, `cell.served_bits`;
- `ue.scheduled` = escalonado em alguma CC; `ue.avg_tput_bps` = EWMA agregada; `ue.buffer_bits` = buffer
  compartilhado no fim do slot;
- campos de transport block (`mcs`, `layers`, `is_retx`, `ack`, `bler`, `sinr_eff_db`): os da CC de menor índice
  em que o UE está escalonado (os da PCell quando ele não está escalonado). Por isso, as estatísticas por TB devem ler
  os relatórios por CC: a métrica `bler`, a recompensa `bler` e as estatísticas de episódio do RL (`tx`, `nack`)
  contam os TBs de todas as CCs em `extra["cc_reports"]`; a métrica `carrier_aggregation` fornece a BLER por CC;
- por CC: `ue.cc_served_bits`, `ue.cc_n_rb`, `ue.cc_tbs_bits`, `ue.cc_sinr_eff_db` [U,K]; `cell.cc_rb_used`,
  `cell.cc_served_bits` [C,K];
- `extra["cc_reports"]`: os relatórios por CC (índice 0 = PCell; cada um tem `extra["cc"]` e os seus próprios
  `harq_events`); `extra["harq_events"]` concatena os eventos HARQ de todas as CCs (assim, a recompensa `drops`
  considera as perdas das SCells); `allocation` e `extra["ho_events"]` são os da PCell.

Assim, `throughput`, `jain` e as recompensas de RL consideram a vazão agregada sem nenhuma alteração.

Métrica `carrier_aggregation` (alias `ca`): por CC `cc<k>_mean_ue_tput_mbps`, `cc<k>_sum_tput_mbps`,
`cc<k>_rb_utilization`, `cc<k>_initial_bler`; agregados `ca_mean_ue_tput_mbps`, `ca_p<q>_ue_tput_mbps`,
`ca_sum_tput_mbps`, `n_cc`, `multi_cc_fraction` (fração dos UE-slots escalonados servidos em duas ou mais CCs).

Conjunto de dados de resultados: os campos por CC acima são gravados automaticamente como `ue_cc_*` (slot, ue, cc) e
`cell_cc_*` (slot, cell, cc), com as coordenadas `cc`, `cc_fc_ghz`, `cc_bandwidth_mhz`, `cc_n_rb` (cc) e `ue_n_cc`
(ue). `Results.save(formats=("parquet",))` escreve as variáveis 2-D em `ue.parquet`/`cell.parquet` (inalterado) e
as variáveis com `cc` em `ue_cc.parquet`/`cell_cc.parquet` (formato longo: uma linha por slot, ue/cell e cc). O
arquivo NetCDF mantém as variáveis 3-D como são. O registro de procedência lista
os componentes das SCells como `carriers.secondary[i].<kind>`.

## 7. Cenário do catálogo `3gpp_uma_ca`

`3gpp_uma` (TR 38.901 UMa, 57 setores, 570 UEs, μ = 1) acrescido de uma SCell:

| CC | Banda | f_c | Largura de banda | N_RB | Papel |
|---|---|---|---|---|---|
| 0 | n78 (TDD) | 3,5 GHz | 20 MHz | 51 | PCell (a portadora do `3gpp_uma`) |
| 1 | n41 (TDD) | 2,6 GHz | 20 MHz | 51 | SCell, colocalizada |

Bandas e N_RB: TS 38.101-1 Tabelas 5.2-1 e 5.3.2-1. A presença da combinação interbanda CA_n41-n78 na TS 38.101-3
está **a confirmar**; isso não altera a física deste modelo. Por operar em frequência menor, a SCell tem perda de percurso
menor e, portanto, a melhor cobertura (cenário de implantação de CA 2 do Anexo J da TS 36.300). Política
`independent`; para comparação, defina `carriers.policy: cross_cc_pf`.

## 8. Aprendizado por reforço

Os ambientes de RL continuam funcionando sem alterações: o agente atua sobre o contexto da PCell
(`begin_slot`/`end_slot`), as SCells são escalonadas pelos seus escalonadores configurados dentro do `end_slot`,
e as observações/recompensas leem o relatório agregado. **Limitação:** ainda não há ações de RL por CC. Um código
personalizado pode controlar uma SCell diretamente: `sim.ca.contexts()` fornece os contextos das SCells do slot atual (o seu
`buffer_bits` é o buffer do início do slot até a CC ser escalonada) e `sim.ca.set_allocation(k, alloc)` substitui
o escalonador da SCell `k` no próximo `end_slot` (uma vez).

## 9. Conectividade dupla (apenas proposta, não implementada)

A conectividade dupla multi-rádio (TS 37.340) atende um UE a partir de dois grupos de células: um grupo de células
mestre (MCG) no nó mestre e um grupo de células secundário (SCG) em um nó secundário, em geral em sítios diferentes
(por exemplo, uma camada macro em FR1 com células pequenas, small cells). Ao contrário da CA, cada grupo de células tem a sua
**própria entidade MAC** e o seu próprio escalonador; os dois nós são interligados por um backhaul não ideal. Um
bearer dividido (split bearer) é dividido no PDCP (TS 37.340 §4.2.2; TS 38.323 §5.2.1 para a operação de
transmissão do PDCP).

Projeto proposto (reaproveitando este módulo):

1. **Implantação**: uma segunda implantação para o SCG (`dc.secondary_deployment`), com as suas próprias células
   e associação. O SCG seria um `ComponentCarrier` cujo `LinkState` tem a sua **própria** geometria, estado LOS e
   sombreamento (outros sítios) e a sua própria célula servidora por UE.
2. **Tráfego**: um buffer no nível do PDCP por UE alimentando dois buffers RLC/MAC (um por grupo de células).
   Políticas de divisão: `static` (razão fixa) e com base em `buffer`/`throughput` (parcela proporcional à vazão
   recente ou ao tempo de esvaziamento da fila de cada perna), com um atraso de backhaul configurável antes de os
   dados chegarem ao buffer do SCG.
3. **Escalonamento**: independente por grupo de células (cada nó escalona de forma autônoma, sem coordenação por
   `granted_bits`), indicadores de desempenho por grupo de células e uma dimensão `cg` nos resultados.
4. **Mobilidade**: adição/liberação/troca de SCG disparadas por eventos de RSRP do SCG, independentes do handover
   do MCG.

Motivo da não implementação: uma segunda implantação com associação e handover próprios, um modelo de
tráfego com PDCP/RLC divididos e o atraso de backhaul são, cada um, maiores que o caminho de CA. Uma DC
parcialmente funcional enviesaria os resultados; por isso, ela fica como trabalho futuro, e o cenário de
catálogo `hetnet_dc` não é fornecido.

## 10. Limitações

- **Numerologia**: todas as CCs usam `simulation.numerology` (uma grade de slots). Numerologias mistas (por exemplo, uma
  SCell de 15 kHz com uma PCell de 30 kHz) precisam de um laço de slots multitaxa e são rejeitadas na validação.
- **Somente DL, SISO**: `link: ul | both`, o caminho MIMO e `ris:` são rejeitados com CA.
- **Ativação estática de SCells**: sem MAC CE de ativação/desativação, sem `sCellDeactivationTimer`, sem atraso de
  ativação.
- **CCs colocalizadas**: mesmos sítios, setores, diagrama de antena e célula servidora da PCell; as SCells seguem
  o handover da PCell. CA entre sítios não é modelada.
- **Desvanecimento**: realização independente por CC (uma segunda instância com o seu próprio fluxo). Isso
  é adequado para CA interbanda; para CCs intrabanda contíguas, o desvanecimento real é correlacionado através da
  fronteira das CCs (mesmo perfil de atrasos).
- **Sombreamento / LOS**: a realização da PCell é reutilizada em todas as CCs (totalmente correlacionada entre frequências).
- **Ordem de escalonamento**: CC 0 primeiro, depois as SCells na ordem da lista; nenhuma otimização conjunta
  sobre as CCs além de `cross_cc_pf` e `granted_bits`.
- **Canal de controle**: sem limite de capacidade do PDCCH por CC e sem escalonamento entre portadoras.
- **Relatório**: os campos de transport block do relatório agregado são os de uma CC (§6).
- **Potência da BS**: `per_cc` (padrão) atribui a cada CC a potência total da célula; `shared` divide um orçamento
  pela banda (§3). Nenhum dos dois modela back-off do amplificador ou limites de potência por banda.
- **Sorteios da perda de percurso**: as partes aleatórias da perda de percurso são compartilhadas entre CCs apenas
  nos modelos que as indexam por uma semente sorteada uma vez (os modelos da TR 38.901, §4).
- **RL**: sem ações por CC (§8). **DC**: apenas proposta (§9).

## 11. Validação

`tests/test_carrier_aggregation.py`:

- config: ausente por padrão, ida e volta em YAML, numerologia diferente, especificações inválidas, `n_rb` derivado,
  canais sobrepostos, nomes duplicados, `n_rb` acima da tabela, limites de potência, avisos para bandas fora da
  tabela e SCells sem uso;
- uma SCell adjacente com os SINRs da PCell (mesma banda, canal plano, figura de ruído compensando a diferença de
  perda de percurso) dobra a vazão;
- `power_split: shared` (potência por CC e total), sorteios de perda de percurso compartilhados, contagem de
  capacidade com o meio arredondado para cima;
- métrica/recompensa `bler` e eventos HARQ agregados sobre todas as CCs; reenfileiramento do HARQ da SCell no
  handover com conservação de bits; `clear_allocation` e uma alocação de SCell com formato errado;
- `carriers: null` produz o mesmo conjunto de dados e o mesmo registro de procedência que a ausência da seção; exportação NetCDF e Parquet
  das variáveis com `cc`;
- `capable_fraction: 0` produz exatamente os KPIs de portadora única;
- perda de percurso da SCell = perda da PCell + `20·log10(f_k/f_0)` no espaço livre (também após atualizações por
  mobilidade);
- capacidade do UE (`max_ccs_per_ue`, `capable_fraction`): uma CC não configurada nunca é usada; uma alocação a
  um UE não configurado gera `AllocationError`;
- buffer compartilhado (FTP3 sobre RLC AM, HARQ NR nas duas CCs): conservação dos bits, ids de TB únicos entre as
  CCs, a SCell vê o buffer do início do slot menos a concessão da PCell;
- `cross_cc_pf` favorece os UEs de portadora única em relação a `independent` (Wang et al. 2010);
- efeitos do handover nas SCells, apagamento no TDD, dimensões dos resultados, registro de procedência, o ambiente de RL em um
  cenário com CA e uma execução curta de `3gpp_uma_ca`;
- um teste aleatorizado da agregação dos relatórios (`aggregate_reports`).

Os KPIs de referência (golden) de portadora única (`tests/test_golden_kpis.py`) não mudam.

## 12. Referências

- 3GPP TS 38.300, NR and NG-RAN overall description, Stage 2 (Release 17; versão a confirmar): §5.4.1 agregação
  de portadoras, §6 Camada 2 (números das cláusulas a confirmar).
- 3GPP TS 38.321, NR MAC protocol specification: §5.3.2.1 entidade HARQ (uma por célula servidora), §5.9
  ativação/desativação de SCells.
- 3GPP TS 38.214, NR physical layer procedures for data: §5.1.3.2 determinação do tamanho do transport block.
- 3GPP TS 38.306, NR UE radio access capabilities: §4.2.7 parâmetros de combinação de bandas (cláusula a
  confirmar).
- 3GPP TS 38.101-1, NR UE radio transmission and reception, Part 1 (FR1): Tabela 5.2-1 (bandas de operação),
  Tabela 5.3.2-1 (configuração de largura de banda máxima de transmissão N_RB); TS 38.101-3 (combinações de bandas
  de CA).
- 3GPP TS 36.300, E-UTRA and E-UTRAN overall description: Anexo J (cenários de implantação de agregação de
  portadoras).
- 3GPP TR 38.901, Study on channel model for frequencies from 0.5 to 100 GHz: §7.4.1 (perda de percurso), §7.4.2
  (probabilidade de LOS), §7.6.5 (simulações multifrequência; cláusula a confirmar).
- 3GPP TS 37.340, Multi-connectivity, overall description, Stage 2: §4 (MR-DC), §4.2.2 (tipos de bearer, split
  bearer); TS 38.323, NR PDCP: §5.2.1 (operação de transmissão).
- Y. Wang, K. I. Pedersen, T. B. Sørensen, P. E. Mogensen, "Carrier load balancing and packet scheduling for
  multi-carrier systems," IEEE Trans. Wireless Commun., vol. 9, no. 5, pp. 1780–1789, maio 2010 (PF entre CCs com
  a vazão média agregada; número da equação a confirmar).
