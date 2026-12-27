# Especificação: interface no estilo O-RAN (RIC near-RT e xApps)

> Kind: `xapp` (novo). Seção do cenário: `oran:`. Wrapper do Gymnasium: `vektorran.oran.env.XAppEnv`.
> Módulos: `oran/model.py`, `oran/e2node.py`, `oran/kpm.py`, `oran/xapp.py`, `oran/ric.py`, `oran/xapps.py`,
> `oran/env.py`, `testing/contracts/oran.py`.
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

- uma visão de nó E2 dos gNBs e das células simulados (§2);
- assinaturas e relatórios de medidas de desempenho (*Key Performance Measurement*, KPM) por célula, por fatia e
  por equipamento de usuário (UE), com período de relatório e período de granularidade em slots (§3);
- uma classe base `XApp` e o kind registrado `xapp` (§4);
- um RIC near-RT interno ao processo, com atraso de controle configurável (§5);
- controles no estilo RC (*RAN Control*) validados contra a configuração: cotas de blocos de recursos físicos
  (PRBs) e pesos das fatias, parâmetros do escalonador, pesos por UE e offsets de handover (§6);
- dois xApps embutidos baseados em regras (§7) e um wrapper do Gymnasium em que o agente é o próprio xApp (§8).

Não são modelados: o transporte e as codificações da E2 (E2AP, ASN.1, SCTP), as interfaces A1 e O1, o RIC
não-RT, a mitigação de conflitos entre xApps e os procedimentos de estabelecimento da E2, de remoção de assinatura
e de falha.

Um cenário sem a seção `oran:` executa exatamente como antes: `Simulator.ric` vale `None`, nenhum módulo de
`vektorran.oran` é importado e os testes de referência (*golden*) passam sem alterações.

## 2. Correspondência entre os conceitos da O-RAN e o VektorRAN

| Conceito da O-RAN | Objeto do VektorRAN | Observações |
|---|---|---|
| Nó E2 (gNB) | `E2Node` (visão dinâmica), `E2NodeInfo` (descrição estática) | Um único nó E2 para toda a RAN simulada; `E2NodeInfo.cell_site` indica o gNB (site) de cada célula. |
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
| Controle de mobilidade (offset de handover) | `HandoverOffsetControl` | `A3Handover.set_cio` (offsets individuais de célula). |
| Laço near-RT, de 10 ms a 1 s | verificação de `oran.near_rt_bounds` | §5. |
| Latência da E2 e de processamento | `oran.control_delay_slots` | §5. |
| Mitigação de conflitos | não modelada | Os controles são aplicados em ordem: o último prevalece. |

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
- `metrics`: subconjunto opcional, na forma `"nível.nome"` ou apenas `nome` para todos os níveis.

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
| `cqi` | célula, UE | indicador de qualidade de canal (CQI) wideband médio (NaN se o modelo de CSI não fornece CQI) | — |
| `sinr_db` | célula, UE | SINR wideband média | dB |
| `bler` | célula, fatia, UE | blocos de transporte com erro divididos pelos blocos enviados (NaN se nenhum) | — |
| `serving_cell`, `slice` | UE | ao fim do período | índice |

¹ Um UE está ativo num slot se tem dados em fila ao fim do slot, se foi escalonado nele ou se tinha atraso HOL
positivo no seu início. O atraso HOL e o CQI são os valores que o escalonador observou no início do slot.

Sem fatiamento, o nível de fatia tem uma única fatia, `"default"`, com todos os UEs. `KpmReport.mean(level)` calcula
a média sobre os períodos de granularidade (máximos continuam máximos; buffer e índices são o último valor);
`KpmReport.latest(level)` devolve o último período.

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
slots kP … (k+1)P−1  ──►  relatório entregue ao fim do slot t = (k+1)P−1
                         xApp.control() executa imediatamente (tempo de decisão nulo)
                         controle agendado em Simulator.events para o slot t+1+d
slot t+1+d           ──►  evento aplicado no início do slot, antes do escalonamento
```

- `d = 0` significa que o controle atua no slot seguinte. O atraso total do laço, do último slot medido ao
  primeiro slot controlado, é de `d + 1` slots.
- Os períodos são números inteiros de slots: `period_ms` é arredondado para `round(period_ms / duração do slot)`.
  Com `near_rt_bounds: true` (padrão), um período fora da faixa de 10 ms a 1 s levanta `ValueError` quando o RIC
  é iniciado.
- Os controles são validados no momento da submissão, contra o `E2NodeInfo` atual. Com `on_invalid: raise`
  (padrão), um controle inválido levanta `ControlError`; com `drop`, ele é registrado em `NearRtRic.rejected` e a
  execução continua. Os controles aplicados são registrados em `NearRtRic.applied` (`ControlRecord`: slot do
  relatório, slot de aplicação, xApp, controle).
- O RIC não sorteia números aleatórios. Mesma semente → mesmos relatórios → mesmos controles.
- `Simulator.reset` esvazia a fila de eventos e reinicia o RIC: nova visão de nó E2, xApps reiniciados e iniciados
  outra vez, logs vazios.

## 6. Controles no estilo RC

| controle | campos | validação | efeito | requer |
|---|---|---|---|---|
| `SliceQuotaControl` | `shares [S]`, `cell` (None = todas) | finitas, ≥ 0, soma positiva, célula válida | `set_shares` do alocador externo: frações projetadas nas razões da política de RRM | `slicing.allocator: external` |
| `SliceWeightControl` | `weights [S]` | finitos, > 0 | pesos das fatias na divisão dos PRBs acima das garantias | fatiamento |
| `SchedulerParamsControl` | `params {nome: valor}`, `slice` | valores escalares; nomes e faixas verificados pelo modelo `Params` de cada escalonador atingido | novos `params` do escalonador (de uma fatia ou de todas) | — |
| `UeWeightControl` | `weights [U]` ou `{ue: w}` | finitos, > 0, UE válido | métrica × peso nos escalonadores baseados em métrica (peso 1 = inalterado) | escalonadores por métrica |
| `HandoverOffsetControl` | `cio_db [C]` ou `{célula: dB}` | finitos, dentro de ±24 dB, célula válida | `A3Handover.set_cio` | `rrm.handover: a3` |

`E2NodeInfo.controls` lista os controles que o nó aceita; um controle que o nó não suporta é rejeitado
(`ControlError`). Os controles alteram apenas o estado que nomeiam: uma execução cujos xApps não enviam controles é
idêntica bit a bit a uma execução sem RIC.

## 7. xApps embutidos

- `xapp/slice_delay_balancer` — em cada célula, se a fatia com a maior pressão de atraso (`hol_delay_max_s /
  orçamento de atraso`) está acima de `target`, uma fração `step` é transferida para ela a partir da fatia com a
  menor pressão; se nenhuma fatia está acima de `target/2`, as frações voltam gradualmente aos valores iniciais.
  Exige `slicing.allocator: external`.
- `xapp/pf_fairness_tuner` — calcula o índice de justiça de Jain das vazões médias dos UEs em cada relatório e
  ajusta o expoente `beta` do PF em `step` para manter o índice dentro de `target_jain ± band` (`beta` maior =
  mais justo).

Ambos são referências simples, não controladores otimizados. O cenário de catálogo `oran_slicing` executa o
`slice_delay_balancer` sobre o `drl_slicing`, com período de 20 ms e atraso de controle de 2 slots.

## 8. Wrapper do Gymnasium

`XAppEnv(scenario="drl_slicing", cell=0, period_ms=50, control_delay_slots=None, episode_reports=40, ...)` (extra
`[rl]`). Um passo corresponde a um período de controle:

- ação `Box(-1, 1, (S,))`: frações `softmax(kappa·a)` das fatias da `cell`, enviadas como `SliceQuotaControl`;
- observação `Box(0, 1, (S·7,))`: para cada fatia da `cell`, fração de PRBs, fração da cota, fração da vazão, UEs
  ativos por UE da célula, `log(1 + buffer)` normalizado em 100 Mbit, atraso HOL máximo dividido pelo dobro do
  orçamento e BLER;
- recompensa: fração das fatias ativas que cumpriram o seu orçamento de atraso mais `thp_weight` × a vazão da
  célula dividida por um pico nominal (`n_rb·12·14·6` bits por slot); `reward_fn(report, env)` a substitui;
- o episódio é truncado após `episode_reports` passos; o episódio `k` usa a semente `base + k`.

Os xApps de uma seção `oran:` do cenário não são executados pelo wrapper; apenas o seu `control_delay_slots` é
usado.

## 9. Configuração

```yaml
oran:
  enabled: true              # padrão true quando a seção está presente
  control_delay_slots: 2     # o controle atua no slot t + 1 + 2 após um relatório que termina no slot t
  near_rt_bounds: true       # períodos entre 10 ms e 1 s
  on_invalid: raise          # ou drop (registrado em ric.rejected)
  xapps:
    - name: slice_delay_balancer
      params: {period_ms: 20, step: 0.05, target: 0.8}
    - name: pf_fairness_tuner
      params: {period_ms: 100, target_jain: 0.6}
```

As especificações dos xApps são validadas como as de qualquer componente (`ValueError` para um nome desconhecido ou
parâmetros inválidos).

## 10. Limitações

- Um único nó E2 para toda a RAN; a divisão por gNB é apenas o índice `cell_site`.
- Não há codificação, transporte, perda ou variação de atraso (*jitter*) na E2: o atraso de controle é um número
  fixo de slots e o atraso de medida é nulo (um relatório fica disponível ao fim da sua janela).
- Não há mitigação de conflitos: vários xApps podem controlar o mesmo parâmetro; os controles são aplicados em
  ordem.
- Os controles atuam sobre a portadora primária (DL, ou UL com `link: ul`); os escalonadores das portadoras
  secundárias (agregação de portadoras) não são controlados.
- `UeWeightControl` supõe uma métrica de escalonamento não negativa; o peso padrão 1 mantém a métrica inalterada.
- `SchedulerParamsControl` supõe que o escalonador lê os seus `params` a cada alocação (o que vale para os
  escalonadores por métrica embutidos); um escalonador que armazena os seus parâmetros em `reset` precisa de
  tratamento próprio.
- Os nomes e as definições das medidas são do próprio VektorRAN; não são os identificadores de medidas das
  especificações da O-RAN ou do 3GPP.

## 11. Testes

`tests/test_oran.py`: caminho padrão intacto (sem a chave `oran`, módulo não importado, seção desativada e xApp
passivo idênticos bit a bit), relatórios iguais aos relatórios de slot do motor (vazão, PRBs, PRBs por fatia, BLER,
atraso HOL), verificações da assinatura, atraso de controle `d ∈ {0, 3}`, limites near-RT, rejeição de controles
inválidos (`raise` e `drop`), efeito de cada controle, a seção YAML e os xApps embutidos, determinismo com a semente
e após `reset`, e o wrapper do Gymnasium. Os contratos do kind `xapp` são executados para todo xApp registrado
(`tests/test_contracts.py`). Exemplos: `examples/17_oran/rule_xapp.py` e `examples/17_oran/drl_xapp.py`
(`tests/test_examples.py`, `--quick`).
