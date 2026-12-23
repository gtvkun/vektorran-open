# Spec: fatiamento da RAN (RAN slicing)

> Kind: `slice_allocator` (novo). Seção de cenário: `slicing:`. Escalonador: `sliced`. Métrica: `slicing`.
> RL: ação `slice_shares`, observação `slice_features`, recompensa `slice_sla`.
> Módulos: `slicing/model.py`, `slicing/allocators.py`, `slicing/scheduler.py`, `slicing/hook.py`,
> `slicing/kpi.py`, `slicing/rl.py`, `testing/contracts/slicing.py`.
> Dependências: [schedulers](schedulers.md) (escalonadores intra-fatia), [traffic_qos](traffic_qos.md) (grupos de
> tráfego, 5QI), [rl](rl.md) (ambiente).
> Clean-room: 3GPP TS 23.501, TS 28.541, TS 23.003 e o artigo da §9.

## 1. Escopo

Uma fatia de rede (*network slice*) é uma rede lógica que atende um tipo de serviço com garantias próprias
(TS 23.501 §5.15). Na RAN, fatiar significa dividir os PRBs de uma célula entre fatias, e cada fatia escalona os
seus próprios UEs. Este módulo acrescenta o fatiamento da RAN ao downlink:

- fatias com identidade tipo S-NSSAI, mapeamento de UEs e metas de SLA (§2);
- um escalonador de dois níveis: um alocador entre fatias decide o orçamento de PRBs de cada fatia por célula, e
  um escalonador intra-fatia por fatia usa esse orçamento (§3);
- quatro alocadores: frações fixas, as razões da política de RRM da TS 28.541, uma heurística ciente de SLA e um
  externo, comandado por um agente de RL (§4);
- KPIs por fatia (§7) e blocos de RL para a alocação entre fatias (§6).

Fora do modelo: a parte de núcleo do fatiamento (NSSF, registro, sessões PDU), o controle de admissão ciente de
fatia, o fatiamento do uplink e o fatiamento de camadas MU-MIMO (cada PRB pertence a uma fatia). As fatias
compartilham a potência e a interferência da célula: não há numerologia nem *bandwidth part* por fatia.

Um cenário sem seção `slicing:` roda exatamente como antes. Nenhum módulo de `vektorran.slicing` é importado, e os
testes golden passam inalterados.

## 2. Fatias

```yaml
slicing:
  slices:
    - {name: embb, type: eMBB, groups: [video], min_ratio: 0.3, thpt_per_ue_bps: 2.0e6}
    - {name: urllc, type: URLLC, five_qi: [85], scheduler: mlwdf, min_ratio: 0.3,
       dedicated_ratio: 0.1, max_delay_ms: 5, priority: 1, weight: 2}
  allocator: sla_dynamic      # static | rrm_policy | sla_dynamic | external
  period_slots: 1             # slots entre duas decisões do alocador
  default_slice: null         # fatia dos UEs sem mapeamento
```

| Chave | Significado | Fonte |
|---|---|---|
| `name` | nome único feito de `[A-Za-z0-9_-]` (vira a chave de KPI `slice_<nome>_...`) | |
| `type`, `sst`, `sd` | tipo de fatia/serviço e S-NSSAI. `sst` tem como padrão o valor padronizado de `type`: eMBB 1, URLLC 2, MIoT (apelido `mMTC`) 3, V2X 4, HMTC 5 (Rel-17, a confirmar). Um `sst` explícito deve casar com um `type` padronizado; `type: custom` exige um `sst` explícito. `sd` é o diferenciador de fatia de 24 bits em hexadecimal | TS 23.501 §5.15.2.1–§5.15.2.2, Tabela 5.15.2.2-1; formato do S-NSSAI TS 23.003 §28.4.2 (a confirmar) |
| `ues`, `groups`, `five_qi` | mapeamento de UEs, maior precedência primeiro: índices globais de UE, grupos de tráfego de um tráfego `mix` (por nome ou índice), 5QIs. Se duas fatias casam com um UE, vence a listada primeiro. Uma lista vazia (`ues: []`) é um mapeamento explícito que não casa com nenhum UE: a fatia fica vazia | |
| `scheduler` | escalonador intra-fatia: um escalonador por métrica que mantém o pipeline `allocate` padrão (`mu_sus`, `onnx` e `sliced` são rejeitados). `None` = `mac.scheduler`, que então deve ser um escalonador assim | [schedulers](schedulers.md) |
| `share` | fração fixa do `static` e fração inicial do `external` (frações não dadas dividem o resto igualmente); deve estar em `[min_ratio, max_ratio]` | |
| `min_ratio`, `max_ratio`, `dedicated_ratio` | razões da política de RRM como frações em [0, 1], com `dedicated ≤ min ≤ max`, `Σ min ≤ 1` e `Σ dedicated ≤ 1` | `RRMPolicyRatio` da TS 28.541: `rRMPolicyMinRatio`, `rRMPolicyMaxRatio`, `rRMPolicyDedicatedRatio` (lá em porcentagens inteiras; número da seção a confirmar) |
| `priority`, `weight` | ordem (maior primeiro) e peso (entre fatias de mesma prioridade) quando os PRBs compartilhados são distribuídos | |
| `thpt_per_ue_bps`, `thpt_per_slice_bps`, `max_delay_ms` | metas de SLA: vazão de DL garantida por UE ativo, vazão de DL garantida da fatia por célula, orçamento de atraso da RAN (atraso HOL) | inspiradas nos atributos do `SliceProfile` da TS 28.541 (vazão de DL por fatia / por UE, latência); nomes dos atributos e seções a confirmar |

Validação, além da tabela:

- na carga: nomes únicos, `default_slice` conhecida, nenhum índice de UE em duas fatias, índices de UE ≥ 0, 5QIs
  em 0–255, `Σ share ≤ 1`, e uma fração finita ≥ 0 por fatia no `initial` do `slice_allocator/external`;
- os S-NSSAIs são únicos. Quando várias fatias compartilham um SST sem `sd`, cada uma recebe `sd` = a sua posição
  em hexadecimal (`000001`, `000002`, ...); duas fatias com o mesmo `sst` e `sd` explícitos são rejeitadas;
- em `Simulator.reset`, quando o sistema é conhecido: índices de UE abaixo de `n_ues`, nomes de grupos de tráfego
  do modelo `mix` e índices de grupo no intervalo;
- no primeiro slot, um aviso quando um mapeamento `groups` / `five_qi` não casa com nenhum UE;
- `link: ul` é rejeitado; com `link: both` só o downlink é fatiado (aviso). Fatiamento junto com agregação de
  portadoras (`carriers:`) é rejeitado por enquanto.

Um UE que nenhuma fatia mapeia vai para `default_slice`. Quando `default_slice` não é dado, ele vai para a primeira
fatia sem mapeamento, ou então para a primeira fatia. O mapeamento é avaliado a cada slot, então grupos de tráfego
atribuídos em tempo de execução são respeitados. Uma fatia está *ativa* numa célula quando um dos seus UEs tem
dados na fila ou uma retransmissão pendente e não está interrompido por um handover.

A TS 28.541 define três tipos de recursos para um membro de política de RRM (definições dos atributos de
`RRMPolicyRatio`):

- recursos **dedicados** são usados só pelo membro, mesmo quando ele não precisa deles;
- recursos **priorizados** (`min − dedicated`) são usados primeiro pelo membro, e outros membros podem usá-los
  quando o membro não os usa;
- recursos **compartilhados** (até `max`) são divididos com os outros membros.

## 3. Escalonamento de dois níveis (`scheduler/sliced`)

Quando o cenário tem `slicing:`, o motor troca o escalonador de DL pelo `scheduler/sliced`. Isso é um pequeno
gancho em `Simulator.reset` (`vektorran.slicing.hook.wrap_scheduler`). O alocador é o componente `slicing.allocator`
do motor, então o motor o liga, reinicia e observa. O escalonador `sliced` também pode ser definido diretamente como
`mac.scheduler`, com as mesmas chaves como parâmetros; o gancho então lhe dá os nomes dos grupos de tráfego e o
stream aleatório.

Por slot, com o orçamento `(quota, cap, dedicated)` da decisão corrente:

0. **Retransmissões não adaptativas** (`retx_mode: non_adaptive`) são posicionadas primeiro nos seus PRBs
   originais (TS 38.214 §5.1.3.1), onde quer que estejam; elas contam para a sua fatia.
1. **Espaço para retransmissões.** Retransmissões adaptativas mantêm o seu número de PRBs. Quando as retransmissões
   pendentes de uma fatia numa célula precisam de mais PRBs que a sua cota, a fatia recebe os PRBs que faltam neste
   slot: primeiro dos PRBs fora de toda cota, depois da cota das outras fatias acima de `max(dedicated, a própria
   necessidade de retx)`, depois — um empréstimo transitório, os processos HARQ são limitados — dos seus PRBs
   dedicados acima da própria necessidade. A necessidade é limitada a `max(floor(max_ratio·n_rb), cap)`; um TB
   nunca ocupa mais PRBs, então a retransmissão mais antiga sempre cabe e nenhum processo HARQ espera para sempre.
   O orçamento decidido não muda; os KPIs reportam o efetivo.
2. **Regiões.** A fatia `s` possui os PRBs contíguos `[Σ_{k<s} quota_k, Σ_{k≤s} quota_k)`, na ordem da
   configuração. Os PRBs além de `Σ quota` não pertencem a nenhuma fatia.
3. **Fase garantida.** Fatia por fatia, as retransmissões adaptativas dos UEs da fatia são posicionadas primeiro (a
   mais antiga primeiro, nos melhores PRBs da região). Depois o escalonador da fatia posiciona os dados novos com o
   seu próprio `assign_new`, restrito à região.
4. **Fase de compartilhamento.** Os PRBs livres formam um pool. Os PRBs dedicados não usados de cada fatia são
   tirados dele (`max(dedicated − used, 0)` PRBs no topo da sua região). As fatias tomam PRBs do pool por
   `priority` decrescente. Fatias de mesma prioridade primeiro dividem o pool de cada célula em proporção a
   `weight` (enchimento inteiro limitado pelo espaço `cap − used` de cada fatia); o que elas deixam volta a elas na
   ordem da configuração. Cada fatia toma até `cap − used` PRBs, menor índice primeiro: as suas retransmissões,
   depois os dados novos dos seus UEs cujo buffer ainda não está coberto. As retransmissões ainda esperando recebem
   então PRBs livres não reservados dentro do teto da sua fatia.
5. `complete` (adaptação de enlace, TS 38.214 §5.1.3) roda sobre os conjuntos finais de PRBs. Depois roda o
   `post_allocate` de todo escalonador de fatia.

A alocação de um slot é calculada uma vez, para todas as células, e guardada. Uma chamada com `cells` (o núcleo de
RL pede as células não agente, depois a ação as células agente) devolve as suas linhas dessa alocação, então o
orçamento, os escalonadores das fatias e o seu `post_allocate` rodam uma vez por slot.

**Restrição.** O escalonador de uma fatia é restrito aos seus PRBs permitidos por `MetricScheduler.rb_allowed`, uma
máscara `[C,B]` que o `_assign_new` (e o escalonador MILP) aplicam à métrica (`−∞` fora dela). As passadas por
métrica, o corte ciente de buffer e as passadas de reatribuição funcionam, portanto, inalterados dentro do conjunto
permitido, quaisquer que sejam os UEs elegíveis. O FLS e o escalonador MILP também funcionam. Um `assign_new` próprio
que não passa por `_assign_new` deve respeitar a máscara; como rede de segurança, PRBs posicionados fora dela são
apagados. A `Allocation` resultante passa pela `validate_allocation` usual do motor.

**Propriedades** (testadas em `tests/test_slicing.py`):

- uma fatia nunca tem mais que o seu `cap` efetivo de PRBs, e na fase garantida no máximo a sua `quota`;
- com partição rígida (`cap = dedicated = quota`) e UEs com dados, uma fatia tem exatamente a sua `quota`;
- os PRBs que uma fatia não usa (menos os seus PRBs dedicados não usados) são usados pelas outras fatias, até o
  teto delas;
- uma fatia com todos os PRBs reproduz o seu escalonador bit a bit (`test_single_slice_is_bit_exact`);
- uma fatia restrita à sua região aloca exatamente como o seu escalonador restrito a esses PRBs
  (`test_zero_ue_slice_restriction_is_exact`).

## 4. Alocadores entre fatias (kind `slice_allocator`)

```python
class SliceAllocator(Protocol):
    def budgets(self, slot: int, state: SliceState, rng: Generator) -> SliceBudget: ...
```

O `SliceState` dá, por célula e fatia `[C,S]`: os UEs conectados e ativos, os bits na fila (`inf` = buffer cheio),
a estimativa média da LA de bits por PRB dos UEs ativos, o maior atraso HOL, a EWMA da fração de PRBs usada e a
EWMA da taxa servida. Ele também dá a tabela das fatias. O `SliceBudget` contém `quota`, `cap` e `dedicated`
inteiros `[C,S]` com `0 ≤ dedicated ≤ quota ≤ cap ≤ n_rb` e `Σ_s quota ≤ n_rb`; o escalonador verifica isso. O
orçamento é redecidido a cada `period_slots` slots. O alocador `external` também redecide após todo comando novo.
`rng` é o stream próprio `"slicing"` do motor (independente do stream do escalonador), ou um stream fixo quando o
escalonador é usado sem o motor.

Razões viram PRBs por `floor(ratio·n_rb)`, então uma garantia nunca passa da sua razão. Frações viram cotas pelo
método do maior resto (Hamilton) por célula. Cada linha soma então `floor(min(Σ frações, 1)·n_rb)`, e toda cota
fica a menos de um PRB de `share·n_rb`. As frações devem ser finitas e ≥ 0. As cotas baseadas em frações são então
projetadas nos limites da política de RRM (`SliceAllocatorBase.feasible`): pelo menos `floor(min_ratio·n_rb)` para
fatias ativas (`floor(dedicated_ratio·n_rb)` para as ociosas), no máximo `floor(max_ratio·n_rb)`, e `Σ ≤ n_rb` (o
excesso sai das fatias mais acima do seu limite inferior).

| Alocador | quota | cap | dedicated |
|---|---|---|---|
| `static` | `share·n_rb`, projetada | `quota` (`share_unused: false`, padrão) ou `max_ratio·n_rb` | `quota` ou `dedicated_ratio·n_rb` |
| `rrm_policy` | `min_ratio·n_rb` | `max_ratio·n_rb` | `dedicated_ratio·n_rb` |
| `sla_dynamic` | ver abaixo | `max_ratio·n_rb` (`share_unused`, padrão) ou `quota` | `dedicated_ratio·n_rb` |
| `external` | `share·n_rb` de `set_shares(cell, shares)`, projetada | `max_ratio·n_rb` (`share_unused`, padrão) ou `quota` | `dedicated_ratio·n_rb` ou `quota` |

O contrato `slice_budget_valid` verifica os invariantes e os limites: `cap ≤ floor(max_ratio·n_rb)`,
`dedicated ≥ floor(dedicated_ratio·n_rb)` e `quota ≥ min(floor(min_ratio·n_rb), demanda em PRBs)` para fatias
ativas. `set_shares` verifica o índice da célula e as frações quando é chamado.

O **`sla_dynamic`** decide por célula a partir do estado:

- `g_s` = PRBs que levam a meta de vazão à taxa estimada:
  `⌈(thpt_per_ue·n_active + thpt_per_slice)·T_slot / bits_por_PRB⌉`;
- `d_s` = PRBs que esvaziam a fila (`n_rb` para buffer cheio);
- urgência `u_s = W_s / τ_s` para uma fatia com orçamento de atraso `τ_s` e maior atraso HOL `W_s`;
  `boost_s = 1 + urgency_boost·clip((u_s − θ)/(1 − θ), 0, 1)`;
- `want_s = max(dedicated_s, min(max(⌈g_s·boost_s⌉, min_s), d_s, max_s))`.

Se `Σ want ≤ n_rb`, cada fatia recebe `want_s`. O resto vai para as fatias com demanda não atendida, limitado por
`min(d_s, max_s)`, em proporção a `weight_s / max(fração EWMA_s, ε)`. Isso é um enchimento inteiro (*water-filling*).
Senão (sobrecarga), toda fatia mantém `min(want_s, min_s)` (pelo menos os seus PRBs dedicados; `Σ min ≤ n_rb`) e o
restante vai por prioridade decrescente, depois por urgência.

A regra peso-sobre-média vem do escalonador de fatias do NVS (Kokku et al., §9). O NVS escolhe a cada slot a fatia
com a maior razão entre reserva e alocação média exponencial, e dá a ela o slot inteiro. Aqui a mesma razão divide os
PRBs que sobram após as cotas guiadas pelo SLA. A adaptação para PRBs e as cotas de GBR/urgência são nossas.

## 5. Integração com o motor e custo

- Config: `ScenarioConfig.slicing` (`SlicingConfig`, `SliceConfig` em `core/config.py`). Ela é validada como toda
  seção de componente: o alocador por `COMPONENT_FIELDS` (`slicing.allocator`) e os escalonadores intra-fatia por
  `_resolve`. `resolved()` omite a chave quando não é usada, assim como os jobs de estudo
  (`studies.runner.make_jobs`). `mac.scheduler: sliced` junto com `slicing:` é rejeitado.
- Motor: algumas linhas em `Simulator.reset`, executadas quando `slicing:` é dado ou `mac.scheduler` é `sliced`. O
  motor envolve `comps["mac.scheduler"]` antes de `bind`/`reset` e passa o stream aleatório `"slicing"`. Nenhum
  outro caminho do motor muda. O `MetricScheduler` ganha a máscara opcional `rb_allowed` (`None` por padrão:
  inalterado).
- Os grupos de tráfego são resolvidos por nome a partir do modelo de tráfego `mix` (também dentro do `rlc_am`).
- KPIs: `scheduler/sliced.observe(report)` escreve `report.extra["slicing"]` (`SliceSlotStats`) a partir da alocação
  de fato simulada. Os componentes observam antes das métricas e das recompensas de RL, então ambas o leem.
- Custo: em `slicing_embb_urllc` (21 células, 24 PRB, duas fatias), 400 slots levam cerca de 10 % mais que o mesmo
  cenário sem fatiamento. Cada fatia roda o `assign_new` do seu escalonador uma vez por fase.

## 6. RL: alocação entre fatias por um agente

| Componente | Definição |
|---|---|
| `action/slice_shares` | `Box(−1, 1, (S,))` por célula agente. Frações `π = softmax(κ·a)` (`mapping: softmax`, κ = 2 por padrão) ou `π ∝ a + 1` (`linear`); `a = 0` dá frações iguais. Com `a ∈ [−1, 1]` uma fração softmax fica entre `1/(1 + (S−1)·e^{2κ})` e `1/(1 + (S−1)·e^{−2κ})` (S = 2, κ = 2: 1,8 % a 98,2 %); depois valem os limites da política de RRM da §4. A ação chama `set_shares` no `slice_allocator/external` e devolve uma decisão por regra: as células agente são alocadas pelo `scheduler/sliced`, então retransmissões, escalonamento intra-fatia e compartilhamento seguem a §3. `from_allocation` dá a ação cujas frações casam com os PRBs de uma alocação (para datasets offline). Exige `slicing.allocator: external` |
| `observation/slice_features` | `Box(0, 1, (S, 8))` por célula agente: UEs ativos / UEs da célula, `log1p(bits na fila)/log1p(1e8)`, bits por PRB / máximo, HOL / orçamento de atraso (100 ms sem orçamento), PRBs usados no último slot / `n_rb`, cota atual / `n_rb`, 1 − SLA violado no último slot, taxa servida EWMA / meta de vazão |
| `reward/slice_sla` | `Σ_s w_s·1[ativa ∧ ¬violada] / Σ_s w_s·1[ativa]` por célula e slot, em [0, 1] (pesos ≥ 0). `mode: violation` dá a fração violada negativa. Combine com `throughput` para eficiência |

O cenário do catálogo `drl_slicing` (a partir de `slicing_embb_urllc`) deixa o agente da célula 0 definir as frações
(`decision_period: 5`). A sua recompensa é `slice_sla + 0,5·throughput`. A ação é contínua com duas dimensões, o que
serve a DDPG/TD3/SAC. As outras células mantêm as frações iniciais do alocador externo. Qualquer outra ação (p.ex.
`scores`) num cenário fatiado é rejeitada pelo núcleo de RL: ela escreveria donos de PRB e contornaria os orçamentos
das fatias.

## 7. KPIs (`metric/slicing`, `report.extra["slicing"]`)

Por slot (`SliceSlotStats`, arrays `[C,S]`): `quota`, `cap`, `dedicated` (o orçamento efetivo da §3), `prb` (PRBs
usados), `served_bits` (carga útil com ACK), `active`, `violated`, `hol_max_s` e
`guarantee = clip(prb / min(quota, demanda_PRB), 0, 1)` (`nan` onde a fatia não pediu nada). `ue_slice [U]` dá a
fatia de todo UE.

Um par (célula, fatia) está **violado** num slot quando está ativo e uma destas vale: um UE com meta por UE tem vazão
EWMA (`avg_tput_bps`) abaixo dela; a EWMA da taxa servida da fatia está abaixo de `thpt_per_slice_bps`; ou o maior
atraso HOL passa de `max_delay_ms`. As EWMAs começam perto de 0, então use um aquecimento (`rl.warmup_slots` ou uma
execução mais longa) antes de ler SLAs de vazão. A verificação de atraso usa o atraso HOL visto na hora do
escalonamento, então um pacote atrasado conta como violação no slot em que espera, antes de ser servido.

Resumo por fatia `<n>`: `slice_<n>_tput_mbps`, `slice_<n>_prb_util` (fração de todos os PRBs),
`slice_<n>_quota_util`, `slice_<n>_hol_delay_ms`, `slice_<n>_sla_violation_rate` e `slice_<n>_isolation` (garantia
média). Isolamento significa que a garantia vale qualquer que seja o comportamento das outras fatias: isolamento 1
significa que a fatia recebeu `min(quota, demanda)` em todo slot ativo.

## 8. Validação

`tests/test_slicing.py`:

| Teste | Verifica |
|---|---|
| `test_single_slice_is_bit_exact` | uma fatia com fração 1 dá as mesmas alocações e resultados que PF / RR |
| `test_static_shares_respected_exactly` | partição rígida, buffer cheio: `prb == quota` em toda célula com UEs da fatia, todo slot |
| `test_unused_prbs_redistributed_and_dedicated_kept` | uma fatia vazia empresta os seus PRBs priorizados; os seus PRBs dedicados ficam ociosos (`rb_used = n_rb − dedicated`) |
| `test_max_ratio_cap_respected` | uma fatia sozinha nunca passa de `floor(max_ratio·n_rb)` |
| `test_isolation_against_the_load_of_another_slice` | com `min_ratio = 0.5`, o tenant *a* mantém ≥ 50 % dos PRBs das suas células com 2 ou 8 UEs concorrentes; sem fatiamento a sua fração cai mais de 25 % |
| `test_retx_larger_than_the_slice_quota_is_served`, `test_retx_never_starve_after_share_change` | uma retransmissão maior que a nova cota da fatia é servida na hora (adaptativa: PRBs emprestados; não adaptativa: PRBs originais); nenhuma retransmissão fica pendente após mudanças de frações |
| `test_zero_ue_slice_restriction_is_exact` | a restrição à região é igual ao escalonador simples restrito a esses PRBs, também quando todo UE é elegível |
| `test_static_and_external_respect_rrm_bounds`, `test_equal_priority_pool_split_by_weight` | projeção em mín/máx/dedicado; PRBs livres divididos 3:1 para pesos 3:1 |
| `test_config_rejects_*`, `test_reset_checks_ue_range_and_groups`, `test_explicit_empty_slice_and_unmatched_mapping_warning` | a validação da §2 |
| `test_period_slots_with_handover` | `period_slots: 7` com handovers A3: decisões só a cada 7 slots, `prb ≤ cap`, nenhuma retransmissão velha |
| `test_sla_dynamic_*`, `test_rrm_policy_*` | regras dos alocadores (razões, razões mínimas mantidas sob sobrecarga, prioridade, GBR, reforço por urgência, fatias ociosas) |
| `test_rl_*` | a ação define a cota (projetada) da célula agente; as outras células mantêm as suas frações; outras ações são rejeitadas; os escalonadores das fatias rodam uma vez por slot com células agente e não agente; observação no espaço; recompensa em [0, 1] |
| `test_study_jobs_with_and_without_slicing` | os jobs de estudo levam `slicing` só quando ele é dado |
| contratos | `slice_budget_valid`, `slice_budget_deterministic` (kind `slice_allocator`), e os contratos de escalonador, métrica e RL dos novos componentes |

Medido em `minimal` (21 células, 52 PRB, buffer cheio, 300 slots, PF em cada fatia). O tenant *a* tem um UE por célula
e o tenant *b* os demais. As posições dos UEs mudam com o seu número:

| UEs de *b* por célula | *a* / *b* sem fatiamento (Mbit/s) | estático 50/50 | `rrm_policy` (mín 0,5 / 0,3) |
|---|---|---|---|
| 1 | 124,5 / 97,3 | 120,0 / 102,3 | 152,4 / 72,0 |
| 4 | 41,7 / 163,4 | 85,7 / 105,1 | 105,5 / 80,8 |
| 9 | 19,9 / 198,5 | 89,6 / 110,9 | 110,3 / 85,3 |

Sem fatiamento, o proportional fair dá ao tenant *a* cerca de `1/(k+1)` dos PRBs. Com fatiamento a sua vazão não
depende mais da carga de *b*. Com `rrm_policy` os 20 % de PRBs fora dos dois mínimos são divididos entre os dois
tenants de mesma prioridade por peso (1:1 aqui).

## 9. Questões em aberto

- `report.extra["slicing"]` deve virar um campo próprio do `SlotReport` (e um campo do gravador de resultados)?
- As regiões devem ser escolhidas conforme o canal (por exemplo, as melhores sub-bandas por fatia) como opção de um
  alocador?
- S-NSSAI: quando várias fatias compartilham um SST sem `sd`, o `sd` é atribuído pela posição da fatia (`000001`,
  ...). Um erro explícito seria preferível?

## 10. Referências

- 3GPP TS 23.501 V17, *System architecture for the 5G System*, §5.15 (fatiamento de rede), §5.15.2 (S-NSSAI),
  Tabela 5.15.2.2-1 (valores de SST padronizados).
- 3GPP TS 23.003 V17, *Numbering, addressing and identification*, §28.4.2 (formato do S-NSSAI, a confirmar).
- 3GPP TS 28.541 V17, *5G Network Resource Model (NRM)*: `RRMPolicyRatio` (`rRMPolicyMaxRatio`,
  `rRMPolicyMinRatio`, `rRMPolicyDedicatedRatio`) e os atributos do `SliceProfile` (seções a confirmar).
- R. Kokku, R. Mahindra, H. Zhang, S. Rangarajan, "NVS: A substrate for virtualizing wireless resources in
  cellular networks", *IEEE/ACM Transactions on Networking* 20(5), 2012.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016 (DDPG).
