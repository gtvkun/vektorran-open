# Especificação: interface no estilo O-RAN (RIC near-RT e xApps)

> Kind: `xapp` (novo). Seção do cenário: `oran:`. Wrapper do Gymnasium: `vektorran.oran.env.XAppEnv`.
> Módulos: `oran/model.py`, `oran/e2node.py`, `oran/kpm.py`, `oran/xapp.py`, `oran/ric.py`, `oran/xapps.py`,
> `oran/env.py`, `oran/service.py`, `testing/contracts/oran.py`; ferramentas MCP em `mcp/tools.py`, GUI em
> `gui/backend/oran.py` e `gui/app/tab_run.py`.
> Dependências: [fatiamento](slicing.pt.md) (cotas e pesos das fatias), [escalonadores](schedulers.pt.md)
> (parâmetros do escalonador, pesos por UE), [rrm](rrm.pt.md) (offsets individuais de célula do A3),
> [rl](rl.pt.md) (Gymnasium).
> Sala limpa (*clean-room*): redigida a partir de conhecimento público e geral da arquitetura O-RAN. Nenhum texto,
> ASN.1 ou tabela de especificação da O-RAN foi utilizado. A interface é **inspirada na E2**: ela não implementa o
> E2AP nem nenhum modelo de serviço E2 e não declara conformidade com eles.

## 1. Escopo

A arquitetura O-RAN abre a rede de acesso de rádio (RAN) a aplicações de controle de terceiros. Um controlador
inteligente da RAN de tempo quase real (*near-RT RAN Intelligent Controller*, RIC near-RT) hospeda os *xApps*. Um
xApp assina medidas dos nós da RAN, recebe relatórios periódicos e envia ações de controle de volta. Esse laço
opera entre 10 ms e 1 s.

Este módulo reproduz esse laço dentro do simulador, de modo que um pesquisador possa escrever um xApp (baseado em
regras ou em aprendizado por reforço profundo, DRL) e avaliá-lo sobre a RAN simulada:

- uma visão de nó E2 dos gNBs e das células simulados: um nó para a RAN inteira ou um nó por gNB (§2);
- assinaturas e relatórios de medidas de desempenho (*Key Performance Measurement*, KPM) por célula, por fatia e
  por equipamento de usuário (UE), com período de relatório e período de granularidade em slots (§3);
- uma classe base `XApp` e o kind registrado `xapp` (§4);
- um RIC near-RT interno ao processo, com atraso de controle configurável (§5);
- controles no estilo RC (*RAN Control*) validados contra a configuração: cotas de blocos de recursos físicos
  (PRBs) e pesos das fatias, parâmetros do escalonador, pesos por UE e offsets de transferência (handover) (§6);
- uma política configurável para xApps que controlam o mesmo alvo (§5.2);
- dois xApps embutidos baseados em regras (§7) e um wrapper do Gymnasium em que o agente é o próprio xApp (§8);
- ferramentas MCP e um painel na GUI para executar xApps e consultar o log do RIC (§12).

Não são modelados: o transporte e as codificações da E2 (E2AP, ASN.1, SCTP), as interfaces A1 e O1, o RIC
não-RT, os procedimentos de estabelecimento da E2, de remoção de assinatura e de falha, nem qualquer lógica de
mitigação de conflitos além da política simples de reivindicação de alvos descrita na §5.2.

Um cenário sem a seção `oran:` executa exatamente como antes: `Simulator.ric` vale `None`, nenhum módulo de
`vektorran.oran` é importado e os testes de referência (*golden*) passam sem alterações.

## 2. Correspondência entre os conceitos da O-RAN e o VektorRAN

| Conceito da O-RAN | Objeto do VektorRAN | Observações |
|---|---|---|
| Nó E2 (gNB) | `E2Node` (visão dinâmica), `E2NodeInfo` (descrição estática) | `oran.node_scope: ran` (padrão): um único nó E2 para toda a RAN simulada. `per_gnb`: um nó E2 por gNB (site de `E2NodeInfo.cell_site`); §2.1. |
| Célula NR | índice de célula `0..C-1` | Arrays por célula têm forma `[C]`. |
| Terminação E2, mensagens E2AP | chamadas Python dentro do processo | Sem codificação, sem transporte, sem perda de mensagens. |
| RIC near-RT | `NearRtRic` | Construído a partir de `oran:` ou anexado com `NearRtRic.attach(sim, xapps)`. |
| xApp | subclasse de `XApp`, kind `xapp` | Registrado com `@register("xapp", nome)` e listado em `oran.xapps`. |
| Assinatura | `KpmSubscription` | Devolvida por `XApp.start(node)`. |
| Relatório KPM, período de relatório | `KpmReport`, `period_slots` | Um relatório por período, entregue ao fim do período. |
| Período de granularidade | `granularity_slots` | `G = período / granularidade` linhas por relatório. |
| Níveis de medida | `report.cell` `[G,C]`, `report.slice` `[G,C,S]`, `report.ue` `[G,U]` | §3.2. |
| Indicação | `XApp.on_indication(report)` | A implementação padrão chama `XApp.on_report`. |
| Controle RC | subclasses de `RcControl`, `XApp.control()`, `NearRtRic.submit` | Validado e aplicado após o atraso de controle. |
| Cota de recursos da fatia (política de RRM) | `SliceQuotaControl` | `slice_allocator/external.set_shares`. |
| Prioridade da fatia | `SliceWeightControl` | Pesos na divisão dos PRBs acima das garantias. |
| Configuração do escalonador | `SchedulerParamsControl` | `params` escalares do escalonador (p.ex. `alpha` e `beta` do PF). |
| Prioridade por UE | `UeWeightControl` | Multiplica a métrica dos escalonadores baseados em métrica. |
| Controle de mobilidade (offset de transferência) | `HandoverOffsetControl` | `A3Handover.set_cio` (offsets individuais de célula). |
| Laço near-RT, de 10 ms a 1 s | verificação de `oran.near_rt_bounds` | §5. |
| Latência da E2 e de processamento | `oran.control_delay_slots` | §5. |
| Tratamento de conflitos entre xApps | `oran.conflict`, `NearRtRic.conflicts` | `last_wins` (padrão), `reject` ou `priority`; todo conflito é registrado (§5.2). |

### 2.1 Escopo de nós

Com `oran.node_scope: per_gnb`, cada gNB é um nó E2 cujo id é o seu índice de site (`E2NodeInfo.node_ids`,
`E2NodeInfo.node_cells(id)`). Um xApp escolhe os nós que assina pelo parâmetro `nodes` (`None` = todos os nós, um
id ou uma lista de ids) ou, no seu próprio `start`, com `KpmSubscription(..., node=...)`. O seu *escopo* é a união
das células desses nós; `XApp.start` guarda a visão `E2NodeInfo.select(nodes)` em `self.node` (`node`, `cells`,
`scope_cells`, `full_scope`, `in_scope(cell)`).

- Os índices continuam globais em toda visão: células `0..C-1`, UEs `0..U-1`, formas de array `[G,C]`, `[G,C,S]`,
  `[G,U]`.
- Um relatório de escopo parcial (`report.node`, `report.cells`) é mascarado: as linhas das células de outros nós
  valem NaN (peso 0), assim como os UEs cuja célula servidora ao fim de um período de granularidade está fora do
  escopo. `report.ue_mask [G,U]` marca os UEs no escopo. Assim, após um handover, o UE passa para o nó da sua nova
  célula servidora, e o período de granularidade que contém o handover já pertence ao novo nó. Isso introduz um
  viés nas medidas aditivas por UE desses períodos (os bits servidos antes do handover contam para o novo nó); as
  medidas por célula e por fatia são exatas, pois são indexadas por célula. Em estudos de mobilidade, recomenda-se
  um `granularity_slots` pequeno.
- Os controles são validados contra o escopo (§5.1).
- Com `node_scope: ran`, o único nó é o `0`; `nodes: 0` corresponde à RAN inteira. Um xApp que assina todos os nós
  se comporta exatamente como com `ran`.

## 3. Relatórios no estilo KPM

### 3.1 Assinatura

```python
KpmSubscription(period_slots=40, granularity_slots=10, levels=("cell", "slice"), metrics=None)
```

- `period_slots ≥ 1`: um relatório a cada `period_slots` slots;
- `granularity_slots` (padrão: o período) deve dividir o período; o relatório contém `G = period_slots /
  granularity_slots` linhas, da mais antiga para a mais recente;
- `levels`: subconjunto não vazio de `cell`, `slice`, `ue`; níveis que nenhuma assinatura solicita não são
  calculados;
- `metrics`: subconjunto opcional, na forma `"nível.nome"` ou apenas `nome` para todos os níveis;
- `node`: o(s) nó(s) E2 assinado(s): `None` (padrão, todos os nós), um id ou uma sequência de ids (armazenada como
  tupla ordenada); ver §2.1.

`XApp.start` constrói uma assinatura a partir dos parâmetros `period_ms` (ou `period_slots`), `granularity_slots`
e `levels`. Um xApp pode devolver várias assinaturas; `control()` é chamado uma vez após os relatórios de um slot.

### 3.2 Medidas

Todas as medidas são calculadas a partir de dados que o motor já produz: o relatório (`SlotReport`) e o contexto
(`SlotContext`) de cada slot. Nenhum processamento adicional de simulação é feito. Para um período de
granularidade de `n` slots de duração `T`:

| medida | níveis | definição | unidade |
|---|---|---|---|
| `prb_used` | célula, fatia, UE | média de PRBs usados por slot (`rb_used`, PRBs da fatia, `n_rb` do UE) | PRB |
| `prb_util` | célula | `prb_used / n_rb` | — |
| `prb_quota` | fatia | PRBs garantidos da fatia ao fim do período | PRB |
| `thp_bps` | célula, fatia, UE | bits confirmados (`served_bits`) divididos por `n·T` | bit/s |
| `active_ues` | célula, fatia | número médio de UEs ativos por slot¹ | UE |
| `buffer_bits` | célula, fatia, UE | bits em buffer ao fim do período | bit |
| `hol_delay_s` | célula, fatia, UE | atraso médio de cabeça de fila (HOL) sobre os pares UE-slot ativos (0 se não houver) | s |
| `hol_delay_max_s` | célula, fatia | atraso HOL máximo de um UE ativo | s |
| `cqi` | célula, UE | indicador de qualidade de canal (CQI) de banda larga (wideband) médio (NaN se o modelo de CSI não fornece CQI) | — |
| `sinr_db` | célula, UE | SINR de banda larga média | dB |
| `bler` | célula, fatia, UE | blocos de transporte com erro divididos pelos blocos enviados (NaN se nenhum) | — |
| `serving_cell`, `slice` | UE | ao fim do período | índice |

¹ Um UE está ativo num slot se tem dados em fila ao fim do slot, se foi escalonado nele ou se tinha atraso HOL
positivo no seu início. O atraso HOL e o CQI são os valores que o escalonador observou no início do slot.

Sem fatiamento, o nível de fatia tem uma única fatia, `"default"`, com todos os UEs. `KpmReport.mean(level)` dá o
valor sobre a janela inteira do relatório. As medidas que são razões são agregadas: `KpmReport.weights` guarda os
seus denominadores por período de granularidade (pares UE-slot ativos para `hol_delay_s`, blocos de transporte
enviados para `bler`, amostras de CQI para `cqi`, pares UE-slot para a `sinr_db` da célula), e `mean` devolve a
soma dos numeradores sobre a soma dos denominadores. Assim, um período ocioso não puxa `hol_delay_s` para 0, e
`bler` é a taxa de erro da janela, e não uma média de razões. Máximos continuam máximos; `buffer_bits`,
`prb_quota` e os índices são o último valor; as demais medidas são médias simples sobre os períodos, que têm a
mesma duração. `KpmReport.latest(level)` devolve o último período.

## 4. xApps (kind `xapp`)

Um xApp é um componente com o ciclo de vida habitual e três métodos (Protocol `XAppProtocol`):

| método | chamado | devolve |
|---|---|---|
| `start(node: E2NodeInfo)` | uma vez por execução, após `bind` / `reset` | lista de `KpmSubscription` |
| `on_indication(report)` | ao fim de cada período de relatório | — |
| `control()` | logo após as indicações de um slot | zero ou mais `RcControl` |

A classe base `XApp` converte o período em slots, guarda o último relatório em `self.report` e chama `on_report`.
Cada xApp recebe o seu próprio stream aleatório `self.rng` (`sim.rng.get("oran", i)`); assim, um xApp estocástico
é reproduzível com a semente.

Contratos (`testing/contracts/oran.py`), executados contra um nó E2 sintético (`synthetic_node`, com fatiamento e
alocador `external`) e relatórios sintéticos (`synthetic_report`): `xapp_controls_valid` (todo controle passa em
`RcControl.check`), `xapp_deterministic` e o recomendado `xapp_period_near_rt`.

## 5. RIC e modelo de temporização

O motor chama `NearRtRic.on_slot(report, ctx)` ao fim de cada slot, depois das métricas e dos observadores, e
`NearRtRic.on_reset(sim)` a cada `Simulator.reset`. Para um período de relatório de `P` slots e um atraso de
controle de `d` slots:

```
slots s0+kP … s0+(k+1)P−1  ──►  relatório entregue ao fim do slot t = s0+(k+1)P−1
                         xApp.control() executa imediatamente (tempo de decisão nulo)
                         controle agendado em Simulator.events para o slot t+1+d
slot t+1+d           ──►  evento aplicado no início do slot, antes do escalonamento
```

- `s0` é o slot em que o RIC é iniciado: 0 quando ele vem da seção `oran:` (ele reinicia a cada
  `Simulator.reset`), o slot atual quando `NearRtRic.attach` é chamado no meio de uma execução. As janelas de
  relatório ficam alinhadas a `s0`, e não aos múltiplos de `P`.
- `d = 0` significa que o controle atua no slot seguinte. O atraso total do laço, do último slot medido ao
  primeiro slot controlado, é de `d + 1` slots.
- Os períodos são números inteiros de slots: `period_ms` é arredondado para `round(period_ms / duração do slot)`.
  Com `near_rt_bounds: true` (padrão), um período fora da faixa de 10 ms a 1 s levanta `ValueError` quando o RIC
  é iniciado.
- Os controles são validados no momento da submissão, contra o `E2NodeInfo` atual. Com `on_invalid: raise`
  (padrão), um controle inválido levanta `ControlError`; com `drop`, ele é registrado em `NearRtRic.rejected` e a
  execução continua. Um controle que passou na validação mas falha ao ser aplicado (o nó mudou nesse intervalo) é
  sempre descartado, registrado em `NearRtRic.rejected` e informado com um aviso de `logging`, independentemente
  de `on_invalid`: levantar uma exceção nesse ponto interromperia o slot pela metade. Os controles aplicados são
  registrados em `NearRtRic.applied` (`ControlRecord`: slot do relatório, slot de aplicação, xApp, controle).
- O RIC não sorteia números aleatórios. Mesma semente → mesmos relatórios → mesmos controles.
- `Simulator.reset` esvazia a fila de eventos e reinicia o RIC: nova visão de nó E2, xApps reiniciados e iniciados
  outra vez, logs e reivindicações de conflito vazios.

### 5.1 Escopo dos controles

Um controle de um xApp é verificado contra o `E2NodeInfo.select(escopo)` desse xApp. Com escopo parcial (alguns nós
de uma RAN `per_gnb`), ele é inválido, e tratado conforme `on_invalid` como qualquer controle inválido, quando

- cita uma célula fora do escopo (`SliceQuotaControl.cell`, as chaves de um mapeamento de `HandoverOffsetControl`);
- atua sobre todas as células de uma vez: `SliceQuotaControl(cell=None)`, um vetor `[C]` completo de
  `HandoverOffsetControl`, um vetor `[U]` completo de `UeWeightControl` ou os tipos de alcance global
  `slice_weight` e `scheduler_params` (`RAN_WIDE_CONTROLS`: um único escalonador e uma única tabela de pesos
  atendem todas as células; eles são retirados dos `controls` de uma visão parcial);
- cita um UE (mapeamento de `UeWeightControl`) que não é servido por uma célula do escopo no momento da submissão.

Um controle por UE é verificado novamente quando é aplicado: se, nesse intervalo, algum dos seus UEs passou para
uma célula fora do escopo, o controle é descartado e registrado em `NearRtRic.rejected` (com um aviso de `logging`).
Quando um UE cujo peso foi definido por um xApp de escopo parcial sai desse escopo (handover), o RIC libera a
reivindicação desse xApp sobre o UE e restabelece o seu peso em 1: o xApp não pode mais ver nem controlar o UE, e o
xApp do novo nó pode assumi-lo sem conflito. Cada liberação é registrada em `NearRtRic.released` (slot, xApp, UE,
nova célula).

Controles submetidos de fora dos xApps (`NearRtRic.submit(..., xapp=None)`) não passam pela verificação de escopo
e também não reivindicam alvos (§5.2).

### 5.2 Conflitos entre xApps

Todo controle validado de um xApp *reivindica* os seus alvos (`RcControl.claims(node)`): um rótulo por célula para
`slice_quota` e `handover_offset` (`slice_quota/cell3`), por UE para `ue_weight`, por escalonador de fatia e
parâmetro para `scheduler_params` (`scheduler_params/embb/beta`) e um único rótulo para `slice_weight`. Um controle
entre cujos alvos há algum reivindicado por último por outro xApp configura um conflito. `oran.conflict` decide:

| política | o controle posterior | a reivindicação |
|---|---|---|
| `last_wins` (padrão) | é aplicado (o comportamento anterior a esta opção) | passa para o xApp posterior |
| `reject` | é rejeitado | permanece com o xApp anterior |
| `priority` | é aplicado apenas se a `priority` do seu xApp for maior que a de todo detentor; empates são rejeitados | muda apenas quando ele é aplicado |

Como empates são rejeitados, com todos os xApps na `priority: 0` padrão a política `priority` equivale a `reject`.

Todo conflito é registrado em `NearRtRic.conflicts` (`ConflictRecord`: slots do relatório e de aplicação, xApp,
detentores, alvos, controle, resolução, política) e numa mensagem INFO de `logging`. Um conflito rejeitado também
é registrado em `NearRtRic.rejected`, com um motivo que começa com `conflict with`; ele nunca levanta exceção. As
reivindicações são verificadas na submissão, na ordem dos xApps dentro de um slot. Uma reivindicação caduca quando
o seu detentor não a reafirma por mais de `oran.claim_ttl_slots` slots (padrão: o menor período de relatório do
detentor); assim, um xApp que deixou de enviar um controle não bloqueia os demais pelo resto da execução. Um xApp
que só envia um controle quando o valor muda precisa de um TTL maior para manter a sua reivindicação. O `reset`
apaga as reivindicações. Com um único xApp não há o que verificar, e nenhuma reivindicação é registrada. Controles
vindos de fora dos xApps não reivindicam alvos nem geram conflitos.

O log é limitado: um `ConflictRecord` guarda no máximo 16 rótulos de alvo (`n_targets` dá o total); são mantidos no
máximo `oran.max_log` registros de conflito e de liberação (padrão 10 000; `n_conflicts` e `n_released` continuam
exatos); e a forma em dados simples de um controle (`ControlRecord.to_dict`) resume um vetor ou mapeamento com mais
de 16 entradas como `{"head": primeiras 16, "len": n}`. `NearRtRic.log(max_rows, tail=False)` devolve as contagens
e as linhas das listas em dados simples (as primeiras linhas ou, com `tail=True`, a primeira e a última metades);
`NearRtRic.nodes()` lista os nós E2 e os xApps assinantes de cada um.

## 6. Controles no estilo RC

| controle | campos | validação | efeito | requer |
|---|---|---|---|---|
| `SliceQuotaControl` | `shares [S]`, `cell` (None = todas) | finitas, ≥ 0, soma positiva, célula válida | `set_shares` do alocador externo: frações projetadas nas razões da política de RRM | `slicing.allocator: external` |
| `SliceWeightControl` | `weights [S]` | finitos, > 0 | pesos das fatias na divisão dos PRBs acima das garantias | fatiamento |
| `SchedulerParamsControl` | `params {nome: valor}`, `slice` | valores escalares; nomes em `runtime_params` do escalonador; faixas verificadas pelo modelo `Params` de cada escalonador atingido | novos `params` do escalonador (de uma fatia ou de todas) | escalonador com `runtime_params` |
| `UeWeightControl` | `weights [U]` ou `{ue: w}` | escalares finitos em `(0, 10⁶]`, UE válido | métrica × peso (peso 1 = inalterado) | todo escalonador atingido tem `supports_ue_weight` |
| `HandoverOffsetControl` | `cio_db [C]` ou `{célula: dB}` | escalares finitos dentro de ±24 dB, célula válida | `A3Handover.set_cio` | `rrm.handover: a3` |

`E2NodeInfo.controls` lista os controles que o nó aceita; um controle que o nó não suporta é rejeitado
(`ControlError`). Dois atributos de classe de `MetricScheduler` indicam o que um escalonador aceita, e ambos exigem
adesão explícita (por padrão, nada):

- `supports_ue_weight = True` nos escalonadores cuja métrica é uma prioridade não negativa usada pela atribuição
  padrão: `proportional_fair` (e `gpf`), `max_ci`, `alpha_fair`, `bet`, as regras de atraso (`mlwdf`, `exp_pf`,
  `exp_rule`, `log_rule`) e `fls`. Fica desligado no `round_robin` (a sua métrica de idade vale 0 para um UE
  recém-servido), no `score` (pontuações brutas podem ser negativas), no `weighted` (métrica log-linear), no `onnx`
  (a política substitui `allocate`) e no `optim_milp_slot` (`assign_new` próprio).
- `runtime_params`: os parâmetros que o escalonador lê a cada slot, de modo que uma mudança entre dois slots tem
  efeito. `SchedulerParamsControl.check` rejeita qualquer outro parâmetro (por exemplo, `max_frames` do `fls`, que
  dimensiona um estado criado em `reset`). `SchedulerInfo.runtime_params` expõe esse conjunto aos xApps.

`E2NodeInfo.schedulers` e `SchedulerInfo.params` são mapeamentos somente leitura. Os controles alteram apenas o estado que nomeiam: uma execução cujos xApps não enviam controles é
idêntica bit a bit a uma execução sem RIC.

## 7. xApps embutidos

- `xapp/slice_delay_balancer` — em cada célula, se a fatia com a maior pressão de atraso (`hol_delay_max_s /
  orçamento de atraso`) está acima de `target`, uma fração `step` é transferida para ela a partir da fatia com a
  menor pressão; se nenhuma fatia está acima de `target/2`, as frações voltam gradualmente aos valores iniciais.
  Exige `slicing.allocator: external`. O xApp mantém a sua própria cópia das frações que comandou e não relê
  `prb_quota` (com atraso de controle, o relatório ainda mostra a cota anterior); por isso, deve ser o único
  controlador das frações das fatias.
- `xapp/pf_fairness_tuner` — calcula o índice de justiça de Jain das vazões médias dos UEs ativos na janela e
  ajusta o expoente `beta` do PF em `step`, dentro de `[beta_min, beta_max]` (verifica-se que
  `beta_min ≤ beta_max`), para manter o índice dentro de `target_jain ± band` (`beta` maior = mais justo).

Ambos são referências simples, não controladores otimizados. O cenário de catálogo `oran_slicing` executa o
`slice_delay_balancer` sobre o `drl_slicing`, com período de 20 ms e atraso de controle de 2 slots.

## 8. Wrapper do Gymnasium

`XAppEnv(scenario="drl_slicing", cell=0, period_ms=50, control_delay_slots=None, episode_reports=40, ...)` (extra
`[rl]`). Um passo corresponde a um período de controle:

- ação `Box(-1, 1, (S,))`: frações `softmax(kappa·a)` das fatias da `cell`, enviadas como `SliceQuotaControl`;
- observação `Box(0, 1, (S·7,))`: para cada fatia da `cell`, fração de PRBs, fração da cota, fração da vazão, UEs
  ativos por UE da célula, `log(1 + buffer)` normalizado em 100 Mbit, atraso HOL máximo dividido pelo dobro do
  orçamento e BLER;
- recompensa: `sla − delay_weight · excesso + thp_weight · atendido`, em que `sla` é a fração das fatias ativas que
  cumpriram o seu orçamento de atraso, `excesso` é a média, sobre as fatias ativas com orçamento, de
  `min(max(0, hol_delay_max_s / orçamento − 1), 10)` (um termo de atraso graduado: uma violação por pouco e uma de
  10× se distinguem) e `atendido` é a parcela da demanda da célula atendida na janela, bits entregues / (bits
  entregues + bits ainda em fila); com filas infinitas de buffer cheio, `atendido` recai na vazão dividida por um
  pico nominal (`n_rb·12·14·6` bits por slot). `reward_fn(report, env)` a substitui;
- após o `reset`, o simulador executa `warmup_reports + 1` períodos de relatório com as frações iniciais; o último
  fornece a primeira observação;
- o episódio é truncado após `episode_reports` passos. O episódio `k` após `reset(seed=b)` (ou a semente do
  construtor) usa a semente de simulador `SeedSequence([b, k]).generate_state(1)[0]` (`XAppEnv.episode_seed`).
  Com a regra anterior, `b + k`, o episódio 1 da base 0 era a mesma execução que o episódio 0 da base 1; as
  sementes derivadas de pares `(b, k)` diferentes não se repetem (testado com 20 bases × 50 episódios).

Os xApps de uma seção `oran:` do cenário não são executados pelo wrapper; apenas o seu `control_delay_slots` é
usado.

## 9. Configuração

```yaml
oran:
  enabled: true              # padrão true quando a seção está presente
  control_delay_slots: 2     # o controle atua no slot t + 1 + 2 após um relatório que termina no slot t
  near_rt_bounds: true       # períodos entre 10 ms e 1 s
  on_invalid: raise          # ou drop (registrado em ric.rejected)
  node_scope: ran            # ou per_gnb: um nó E2 por gNB (§2.1)
  conflict: last_wins        # ou reject | priority (§5.2)
  claim_ttl_slots: null      # tempo de vida das reivindicações em slots (null: o menor período de cada xApp; §5.2)
  max_log: 10000             # registros de conflito e de liberação de UE mantidos (as contagens continuam exatas)
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, step: 0.05, target: 0.8}
    - name: pf_fairness_tuner
      params: {period_ms: 100, target_jain: 0.6}
```

Todo xApp aceita também `nodes` (`None`, um id ou uma lista de ids; §2.1) e `priority` (inteiro, padrão 0; §5.2).
Dois balanceadores, cada um responsável por um grupo de gNBs:

```yaml
oran:
  node_scope: per_gnb
  conflict: reject
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [0, 1, 2]}
    - name: slice_delay_balancer
      params: {period_ms: 20, nodes: [3, 4, 5, 6]}
```

O `slice_delay_balancer` controla apenas as células dos seus nós. O `pf_fairness_tuner` altera um parâmetro de
alcance global e, por isso, recusa um escopo parcial.

As especificações dos xApps são validadas como as de qualquer componente (`ValueError` para um nome desconhecido ou
parâmetros inválidos).

## 10. Limitações

- Um nó E2 por gNB compartilha com os demais nós o único escalonador e a única tabela de pesos de fatia do
  simulador; por isso, os controles de alcance global exigem um xApp assinante de todos os nós. Os relatórios
  mantêm as formas globais dos arrays (as entradas fora do escopo valem NaN), e a associação de UEs a nós usa a
  célula servidora ao fim de cada período de granularidade (§2.1: o período de um handover conta para o novo nó).
- Não há codificação, transporte, perda ou variação de atraso (*jitter*) na E2: o atraso de controle é um número
  fixo de slots e o atraso de medida é nulo (um relatório fica disponível ao fim da sua janela).
- O tratamento de conflitos é feito por alvo e em primeira ordem: considera reivindicações, não intenções nem
  efeitos. Dois xApps que atuam sobre alvos diferentes com efeitos opostos (p.ex. a cota de uma célula e o CIO da
  célula vizinha) não são detectados.
- Os controles atuam sobre a portadora primária (DL, ou UL com `link: ul`); os escalonadores das portadoras
  secundárias (agregação de portadoras) não são controlados.
- `UeWeightControl` e `SchedulerParamsControl` só funcionam nos escalonadores que declaram `supports_ue_weight` e
  `runtime_params` (§6). Um novo escalonador herda ambos da sua classe base (uma subclasse de `proportional_fair`
  os mantém e deve desligar `supports_ue_weight` se a sua métrica puder ser negativa); uma subclasse direta de
  `MetricScheduler` não tem nenhum dos dois até que o seu autor faça a adesão.
- Os nomes e as definições das medidas são do próprio VektorRAN; não são os identificadores de medidas das
  especificações da O-RAN ou do 3GPP.

## 11. Testes

`tests/test_oran.py`: caminho padrão intacto (sem a chave `oran`, módulo não importado, seção desativada e xApp
passivo idênticos bit a bit nos bits servidos, UEs escalonados, células servidoras e PRBs de cada slot, com e sem
fatiamento), médias agregadas das medidas que são razões, as adesões `supports_ue_weight` / `runtime_params`,
falhas no momento da aplicação descartadas e registradas, sementes de episódio sem sobreposição no wrapper do
Gymnasium, relatórios iguais aos relatórios de slot do motor (vazão, PRBs, PRBs por fatia, BLER,
atraso HOL), verificações da assinatura, atraso de controle `d ∈ {0, 3}`, limites near-RT, rejeição de controles
inválidos (`raise` e `drop`), efeito de cada controle, a seção YAML e os xApps embutidos, determinismo com a semente
e após `reset`, e o wrapper do Gymnasium. Escopo de nós e conflitos: `node_scope: ran` / `conflict: last_wins`
explícitos e `per_gnb` com xApps assinantes de todos os nós são idênticos bit a bit ao padrão; dois balanceadores
em conjuntos complementares de gNBs reproduzem um único balanceador na RAN; os relatórios por nó são iguais ao
relatório completo nas células e nos UEs do escopo e valem NaN nas demais posições; os UEs mudam de nó no handover;
controles fora do escopo e de alcance global são rejeitados; controles por UE são verificados novamente na
aplicação, e a reivindicação e o peso de um UE que sai do escopo são liberados; cada política de conflito
(`last_wins`, `reject`, `priority`, empates), o TTL das reivindicações, o log de conflitos limitado e as
prioridades vindas do YAML; determinismo de execuções `per_gnb` com conflitos, também
após `reset`. Ferramentas MCP: `tests/test_mcp.py`; GUI: `tests/test_gui_backend.py`, `tests/test_gui_app.py`. Os
contratos do kind `xapp` são executados para todo xApp registrado
(`tests/test_contracts.py`). Exemplos: `examples/17_oran/rule_xapp.py` e `examples/17_oran/drl_xapp.py`
(`tests/test_examples.py`, `--quick`).

## 12. Ferramentas MCP e GUI

Servidor MCP ([mcp](../mcp.pt.md)), construído sobre as funções auxiliares em dados simples de
`vektorran.oran.service`:

- `list_xapps` — os xApps registrados com as suas tabelas de parâmetros e os valores aceitos de `node_scope`,
  `conflict` e `on_invalid`;
- `describe_e2_nodes(scenario | yaml, node_scope)` — os nós E2 de um cenário: células e controles aceitos de cada
  nó, além dos controles de alcance global; constrói o simulador, mas não executa nenhum slot;
- `run_oran(scenario | yaml, xapps, node_scope, conflict, control_delay_slots, on_invalid, slots, seed,
  overrides, max_rows)` — uma semente: métricas de resumo, nós E2 com os seus xApps e o log do RIC
  (`NearRtRic.log`, no máximo `max_rows ≤ 200` linhas por lista). Os argumentos omitidos mantêm a seção `oran:` do
  cenário; aqui, `on_invalid` vale `drop` por padrão, para que um controle rejeitado apareça no log em vez de
  encerrar a execução. Com componentes embutidos, a execução é um job do pool de jobs do servidor (conta para
  `max_concurrent_jobs`, grava `job.json` e `summary.json` em `runs/<run_id>/` e é aguardada até `max_wait_s`;
  passado esse prazo, a ferramenta devolve o estado do job, a ser consultado com `job_status`).

Elas seguem as regras das demais ferramentas: nomes de cenário, nunca caminhos; os limites de orçamento; xApps
apenas pelo nome registrado, com os parâmetros validados pelo respectivo modelo; um cenário que cita plugins do
workspace é executado somente no subprocesso isolado (operação `oran` do sandbox). Nesse caso, o servidor mede ele
próprio o tempo do processo filho (nunca confia num tempo informado por código de plugin), verifica a forma e os
tipos da saída e marca o resultado com `"untrusted": true`.

GUI (`vektor gui`), aba Execução, cartão "RIC near-RT O-RAN (xApps)": habilitar o RIC, adicionar xApps e editar os
seus parâmetros (inclusive `nodes` e `priority`), escolher o escopo de nós, a política de conflito, o atraso de
controle e a política para controles inválidos, e exibir os nós E2 do cenário selecionado. Ao fim da execução, a
aba exibe as contagens e uma tabela dos controles aplicados, rejeitados e conflitantes (as primeiras e as últimas
linhas de cada lista). A lógica fica em
`vektorran.gui.backend.oran` (`oran_overrides`, `e2_nodes`, `ric_log`, `ric_rows`).
