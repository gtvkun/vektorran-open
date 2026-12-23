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
| `name` | nome único | |
| `type`, `sst`, `sd` | tipo de fatia/serviço e S-NSSAI. `sst` tem como padrão o valor padronizado de `type`: eMBB 1, URLLC 2, mMTC (MIoT) 3, V2X 4. `sd` é o diferenciador de fatia de 24 bits em hexadecimal | TS 23.501 §5.15.2.1–§5.15.2.2, Tabela 5.15.2.2-1; formato do S-NSSAI TS 23.003 §28.4.2 (a confirmar) |
| `ues`, `groups`, `five_qi` | mapeamento de UEs, maior precedência primeiro: índices globais de UE, grupos de tráfego de um tráfego `mix` (por nome ou índice), 5QIs. Se duas fatias casam com um UE, vence a listada primeiro | |
| `scheduler` | escalonador intra-fatia (qualquer escalonador por métrica). `None` = `mac.scheduler` | [schedulers](schedulers.md) |
| `share` | fração fixa do `static` (frações não dadas dividem o resto igualmente) | |
| `min_ratio`, `max_ratio`, `dedicated_ratio` | razões da política de RRM como frações em [0, 1], com `dedicated ≤ min ≤ max`, `Σ min ≤ 1` e `Σ dedicated ≤ 1` | `RRMPolicyRatio` da TS 28.541: `rRMPolicyMinRatio`, `rRMPolicyMaxRatio`, `rRMPolicyDedicatedRatio` (lá em porcentagens inteiras; número da seção a confirmar) |
| `priority`, `weight` | ordem e peso quando os PRBs compartilhados são distribuídos | |
| `thpt_per_ue_bps`, `thpt_per_slice_bps`, `max_delay_ms` | metas de SLA: vazão de DL garantida por UE ativo, vazão de DL garantida da fatia por célula, orçamento de atraso da RAN (atraso HOL) | inspiradas nos atributos do `SliceProfile` da TS 28.541 (vazão de DL por fatia / por UE, latência); nomes dos atributos e seções a confirmar |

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
`mac.scheduler`, com as mesmas chaves como parâmetros. Essa forma é usada nos testes e no uso avulso.

Por slot e célula, com o orçamento `(quota, cap, dedicated)` da decisão corrente:

1. **Regiões.** A fatia `s` possui os PRBs contíguos `[Σ_{k<s} quota_k, Σ_{k≤s} quota_k)`, na ordem da
   configuração. Os PRBs além de `Σ quota` não pertencem a nenhuma fatia.
2. **Fase garantida.** Fatia por fatia, as retransmissões HARQ pendentes dos UEs da fatia são posicionadas
   primeiro, dentro da sua região. Retransmissões adaptativas pegam os melhores PRBs livres da região. Uma não
   adaptativa só é posicionada se os seus PRBs originais estão no conjunto permitido. Depois o escalonador da fatia
   posiciona os dados novos com o seu próprio `assign_new`, restrito à região.
3. **Fase de compartilhamento.** Os PRBs livres formam um pool. Os PRBs dedicados não usados de cada fatia são
   tirados dele (`max(dedicated − used, 0)` PRBs no topo da sua região). As fatias tomam PRBs do pool por
   `priority` decrescente, na ordem da configuração nos empates. Cada fatia toma até `cap − used` PRBs, menor índice
   primeiro. As suas retransmissões vêm primeiro, depois os dados novos dos UEs cujo buffer ainda não está coberto.
4. `complete` (adaptação de enlace, TS 38.214 §5.1.3) roda sobre os conjuntos finais de PRBs. Depois roda o
   `post_allocate` de todo escalonador de fatia.

O escalonador de uma fatia vê os PRBs que não pode usar como pertencentes a um UE que ele não pode escalonar. As
suas passadas por métrica, o corte ciente de buffer e as passadas de reatribuição funcionam, portanto, inalterados
dentro do conjunto permitido. O FLS e o escalonador MILP também funcionam, porque o seu `assign_new` só preenche
entradas livres. Escalonadores que sobrescrevem `allocate` (`mu_sus`, `onnx`) são rejeitados. A `Allocation`
resultante passa pela `validate_allocation` usual do motor.

**Propriedades** (testadas em `tests/test_slicing.py`):

- uma fatia nunca tem mais que `cap` PRBs, e na fase garantida no máximo `quota`;
- com partição rígida (`cap = dedicated = quota`) e UEs com dados, uma fatia tem exatamente a sua `quota`;
- os PRBs que uma fatia não usa (menos os seus PRBs dedicados não usados) são usados pelas outras fatias, até o
  teto delas;
- uma fatia com todos os PRBs reproduz o seu escalonador bit a bit (`test_single_slice_is_bit_exact`).

**Retransmissões** contam no orçamento da fatia. Uma retransmissão que não cabe espera um slot posterior, como o
HARQ permite. Isso mantém exata a garantia das outras fatias.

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

Razões viram PRBs por `floor(ratio·n_rb)`, então uma garantia nunca passa da sua razão. Frações viram cotas pelo
método do maior resto (Hamilton) por célula. Cada linha soma então `floor(min(Σ frações, 1)·n_rb)`, e toda cota
fica a menos de um PRB de `share·n_rb`.

| Alocador | quota | cap | dedicated |
|---|---|---|---|
| `static` | `share·n_rb` | `quota` (`share_unused: false`, padrão) ou `max_ratio·n_rb` | `quota` ou 0 |
| `rrm_policy` | `min_ratio·n_rb` | `max(max_ratio·n_rb, quota)` | `dedicated_ratio·n_rb` |
| `sla_dynamic` | ver abaixo | `max_ratio·n_rb` (`share_unused`, padrão) ou `quota` | `dedicated_ratio·n_rb` |
| `external` | `share·n_rb` de `set_shares(cell, shares)` | `max_ratio·n_rb` (`share_unused`, padrão) ou `quota` | 0 ou `quota` |

O **`sla_dynamic`** decide por célula a partir do estado:

- `g_s` = PRBs que levam a meta de vazão à taxa estimada:
  `⌈(thpt_per_ue·n_active + thpt_per_slice)·T_slot / bits_por_PRB⌉`;
- `d_s` = PRBs que esvaziam a fila (`n_rb` para buffer cheio);
- urgência `u_s = W_s / τ_s` para uma fatia com orçamento de atraso `τ_s` e maior atraso HOL `W_s`;
  `boost_s = 1 + urgency_boost·clip((u_s − θ)/(1 − θ), 0, 1)`;
- `want_s = max(dedicated_s, min(max(⌈g_s·boost_s⌉, min_s), d_s, max_s))`.

Se `Σ want ≤ n_rb`, cada fatia recebe `want_s`. O resto vai para as fatias com demanda não atendida, limitado por
`min(d_s, max_s)`, em proporção a `weight_s / max(fração EWMA_s, ε)`. Isso é um enchimento inteiro (*water-filling*).
Senão (sobrecarga), toda fatia mantém os seus PRBs dedicados e o restante vai por prioridade decrescente, depois
por urgência.

A regra peso-sobre-média vem do escalonador de fatias do NVS (Kokku et al., §9). O NVS escolhe a cada slot a fatia
com a maior razão entre reserva e alocação média exponencial, e dá a ela o slot inteiro. Aqui a mesma razão divide os
PRBs que sobram após as cotas guiadas pelo SLA. A adaptação para PRBs e as cotas de GBR/urgência são nossas.

## 5. Integração com o motor e custo

- Config: `ScenarioConfig.slicing` (`SlicingConfig`, `SliceConfig` em `core/config.py`). Ela é validada como toda
  seção de componente: o alocador por `COMPONENT_FIELDS` (`slicing.allocator`) e os escalonadores intra-fatia por
  `_resolve`. `resolved()` omite a chave quando não é usada. `link: ul` e `mac.scheduler: sliced` junto com
  `slicing:` são rejeitados.
- Motor: algumas linhas em `Simulator.reset`. O motor envolve `comps["mac.scheduler"]` antes de `bind`/`reset`.
  Nenhum outro caminho do motor muda.
- Os grupos de tráfego são resolvidos por nome a partir do modelo de tráfego `mix` (também dentro do `rlc_am`).
- KPIs: `scheduler/sliced.observe(report)` escreve `report.extra["slicing"]` (`SliceSlotStats`) a partir da alocação
  de fato simulada. Os componentes observam antes das métricas e das recompensas de RL, então ambas o leem.
- Custo: em `slicing_embb_urllc` (21 células, 24 PRB, duas fatias), 400 slots levam cerca de 9 % mais que o mesmo
  cenário sem fatiamento. Cada fatia roda o `assign_new` do seu escalonador uma vez por fase.

## 6. RL: alocação entre fatias por um agente

| Componente | Definição |
|---|---|
| `action/slice_shares` | `Box(−1, 1, (S,))` por célula agente. Frações `π = softmax(κ·a)` (`mapping: softmax`, κ = 2 por padrão) ou `π ∝ a + 1` (`linear`); `a = 0` dá frações iguais. A ação chama `set_shares` no `slice_allocator/external` e devolve uma decisão por regra: as células agente são então alocadas pelo `scheduler/sliced` (`allocate(ctx, cells=agent_cells)`), então retransmissões, escalonamento intra-fatia e compartilhamento seguem a §3. `from_allocation` dá a ação cujas frações casam com os PRBs de uma alocação (para datasets offline). Exige `slicing.allocator: external` |
| `observation/slice_features` | `Box(0, 1, (S, 8))` por célula agente: UEs ativos / UEs da célula, `log1p(bits na fila)/log1p(1e8)`, bits por PRB / máximo, HOL / orçamento de atraso (100 ms sem orçamento), PRBs usados no último slot / `n_rb`, cota atual / `n_rb`, 1 − SLA violado no último slot, taxa servida EWMA / meta de vazão |
| `reward/slice_sla` | `Σ_s w_s·1[ativa ∧ ¬violada] / Σ_s w_s·1[ativa]` por célula e slot, em [0, 1]. `mode: violation` dá a fração violada negativa. Combine com `throughput` para eficiência |

O cenário do catálogo `drl_slicing` (a partir de `slicing_embb_urllc`) deixa o agente da célula 0 definir as frações
(`decision_period: 5`). A sua recompensa é `slice_sla + 0,5·throughput`. A ação é contínua com duas dimensões, o que
serve a DDPG/TD3/SAC. As outras células mantêm as frações iniciais do alocador externo. Uma ação de escalonamento
como `scores` num cenário fatiado contorna os orçamentos das fatias nas células agente (ela é materializada pelo
pipeline de métrica); use `slice_shares` para fatiamento.

## 7. KPIs (`metric/slicing`, `report.extra["slicing"]`)

Por slot (`SliceSlotStats`, arrays `[C,S]`): `quota`, `cap`, `dedicated`, `prb` (PRBs usados), `served_bits` (carga
útil com ACK), `active`, `violated`, `hol_max_s` e `guarantee = clip(prb / min(quota, demanda_PRB), 0, 1)` (`nan` onde a
fatia não pediu nada). `ue_slice [U]` dá a fatia de todo UE.

Um par (célula, fatia) está **violado** num slot quando está ativo e uma destas vale: um UE com meta por UE tem vazão
EWMA (`avg_tput_bps`) abaixo dela; a EWMA da taxa servida da fatia está abaixo de `thpt_per_slice_bps`; ou o maior
atraso HOL passa de `max_delay_ms`. As EWMAs começam perto de 0, então use um aquecimento (`rl.warmup_slots` ou uma
execução mais longa) antes de ler SLAs de vazão.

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
| `test_sla_dynamic_*`, `test_rrm_policy_*` | regras dos alocadores (razões, prioridade sob sobrecarga, GBR, reforço por urgência, fatias ociosas) |
| `test_rl_*` | a ação define exatamente a cota da célula agente; as outras células mantêm as suas frações; observação no espaço; recompensa em [0, 1] |
| contratos | `slice_budget_valid`, `slice_budget_deterministic` (kind `slice_allocator`), e os contratos de escalonador, métrica e RL dos novos componentes |

Medido em `minimal` (21 células, 52 PRB, buffer cheio, 300 slots, PF em cada fatia). O tenant *a* tem um UE por célula
e o tenant *b* os demais. As posições dos UEs mudam com o seu número:

| UEs de *b* por célula | *a* / *b* sem fatiamento (Mbit/s) | estático 50/50 | `rrm_policy` (mín 0,5 / 0,3) |
|---|---|---|---|
| 1 | 124,5 / 97,3 | 120,0 / 102,3 | 174,3 / 54,0 |
| 4 | 41,7 / 163,4 | 85,7 / 105,1 | 122,0 / 60,6 |
| 9 | 19,9 / 198,5 | 89,6 / 110,9 | 127,5 / 64,0 |

Sem fatiamento, o proportional fair dá ao tenant *a* cerca de `1/(k+1)` dos PRBs. Com fatiamento a sua vazão não
depende mais da carga de *b*. Com `rrm_policy` os 20 % de PRBs fora dos dois mínimos são compartilhados: por
prioridade, e na ordem da configuração nos empates, então *a* os toma primeiro.

## 9. Referências

- 3GPP TS 23.501 V17, *System architecture for the 5G System*, §5.15 (fatiamento de rede), §5.15.2 (S-NSSAI),
  Tabela 5.15.2.2-1 (valores de SST padronizados).
- 3GPP TS 23.003 V17, *Numbering, addressing and identification*, §28.4.2 (formato do S-NSSAI, a confirmar).
- 3GPP TS 28.541 V17, *5G Network Resource Model (NRM)*: `RRMPolicyRatio` (`rRMPolicyMaxRatio`,
  `rRMPolicyMinRatio`, `rRMPolicyDedicatedRatio`) e os atributos do `SliceProfile` (seções a confirmar).
- R. Kokku, R. Mahindra, H. Zhang, S. Rangarajan, "NVS: A substrate for virtualizing wireless resources in
  cellular networks", *IEEE/ACM Transactions on Networking* 20(5), 2012.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016 (DDPG).
