# Especificação: ambiente de aprendizado por reforço (`rl/`, extra `[rl]`)

> Kinds: `action`, `observation`, `reward` (blocos plugáveis) + ambientes
> `VektorRanEnv` (Gymnasium) e `VektorRanParallelEnv` (PettingZoo). Público-alvo principal:
> pesquisa de **escalonadores baseados em aprendizado por reforço profundo (DRL)** (DDPG, TD3, SAC, PPO, DQN, GNN, RL offline).
> Dependências: `schedulers.md` (o ambiente reutiliza o `MetricScheduler` para materializar as ações),
> `traffic_qos.md`, `csi_harq_la.md`.

## 1. Princípios de projeto
1. **step = slot** (TTI) por padrão; `decision_period` > 1 permite decisões mais lentas
   (a ação é mantida, e o escalonador "materializador" é executado em todos os slots).
2. A ação do agente **nunca** contorna as regras físicas/MAC: ela passa pela base `MetricScheduler`
   (elegibilidade, HARQ, buffer, MCS por LA). As ações inválidas são corrigidas por máscara.
3. Observação = o que o gNB conhece (CSI atrasada, filas, HARQ) — nunca o canal verdadeiro
   (exceto com `obs_oracle=true`, explicitamente marcado para estudos de limitante superior).
4. Números aleatórios comuns: canal/tráfego/decodificação independentes das ações (ARCHITECTURE §5);
   duas políticas avaliadas com a mesma semente encontram os mesmos canais e chegadas.
5. Tudo em formas fixas, com preenchimento (padding): `U_max` (UEs por célula) e `B` (RBs lógicos), com máscaras.

## 2. Ambiente Gymnasium (`VektorRanEnv`)

```python
env = gymnasium.make("VektorRan-v0", scenario="bench_fullbuffer_7",
                     action="scores", observation="ue_features", reward="pf_utility",
                     agent_cells=[0], decision_period=1, episode_slots=1000, warmup_slots=200)
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
```

| Aspecto | Especificação |
|---|---|
| `reset(seed, options)` | recria o `Simulator` com `seed` (SeedSequence raiz); `options["scenario_overrides"]` permite aleatorização de domínio (domain randomization); executa `warmup_slots` com o escalonador padrão (`warmup_scheduler="pf"`) para preencher filas/médias; retorna a observação do 1º slot de decisão; com `reset_cache`, uma semente repetida é restaurada de um snapshot pós-aquecimento (§2.3) |
| `step(a)` | aplica `a` nas células `agent_cells` (demais usam `default_scheduler`), avança `decision_period` slots (passos 1–10 do slot), acumula recompensa (soma, ou média com `reward_aggregation="mean"`; §2.1), retorna a observação do próximo slot |
| Episódio | `episode_slots` (padrão 1000); `terminated=False` sempre (tarefa contínua); `truncated=True` ao final. Um bootstrapping correto exige que o agente diferencie truncamento de término (API do Gymnasium ≥ 0.26) |
| `info` | `action_mask`, `reward_terms` (dict), `reward_vec` (np.ndarray, multiobjetivo), `costs` (CMDP), `invalid_actions` (contagem), `rb_owner`, `t`, `slot`, `slot_type`, `ue_ids`, `skipped_slots` (§2.1–2.2) |
| Agente centralizado multicélula | `agent_cells="all"`: observação/ação concatenadas por célula (dimensão extra `C_a` à frente) |
| Espaços | sempre `gymnasium.spaces` com `dtype=float32` (Box) / `int64` (Discrete/MultiDiscrete) |
| Verificação | `gymnasium.utils.env_checker.check_env(env)` deve passar (teste de CI) |

### 2.1 Posições de UE e ações mantidas (`ue_slots`, `decision_period > 1`)
- **Atribuição de posições** (`ue_slots`): `"sorted"` (padrão) coloca os UEs da célula nas
  primeiras posições pelo índice global — quando um UE entra ou sai, os UEs de índice maior se deslocam
  uma posição. `"persistent"`: um UE mantém a posição enquanto estiver na célula; uma posição
  liberada torna-se preenchimento e é reaproveitada pelo próximo UE que entrar (menor posição livre,
  novos UEs pelo índice global); as posições válidas, então, não formam necessariamente um prefixo
  (use a coluna `valid` / a máscara). UEs além de `U_max` sempre recebem a ação neutra.
  `info["ue_ids"]` informa o UE global de cada posição da próxima observação (`-1` = preenchimento).
  Para políticas invariantes à ordem dos UEs, use `graph` ou `ue_rb_tensor` com uma rede
  equivariante a permutações (codificador por UE compartilhado + pooling/atenção): a ordem das
  posições, então, não carrega informação.
- **Ação mantida = identidade, não posição.** Com `decision_period = K > 1`, a ação escolhida no
  slot `t` é aplicada nos slots `t … t+K−1` aos UEs que ocupavam cada posição em `t`
  (`vektorran.rl.view.hold_view`). Um UE que sai da célula no meio do período (handover,
  reassociação) é descartado: sua linha da ação é ignorada. Um UE que entra no meio do período
  recebe a ação neutra (como um UE além de `U_max`) até que a próxima decisão lhe atribua uma posição. O
  materializador continua sendo executado em todos os slots, com a associação atual.
- **Agregação no período**: a recompensa é a **soma** das recompensas por slot
  (`reward_aggregation="mean"`: a média, para que a escala não dependa de `K`); os custos
  (`info["costs"]`, CMDP) são sempre a **média** por slot, para que o limiar de uma restrição não
  dependa de `K`. `reward_vec` segue a recompensa.

### 2.2 Slots TDD e semântica do episódio
- **TDD** (`uplink.duplex`): com `skip_non_dl=True` (padrão), os slots sem DL (`U`) são simulados
  entre as decisões com alocação de DL vazia (como no `Simulator.step`); não são observados nem
  recompensados, mas contam nas estatísticas do episódio (vazão no tempo de relógio). `t`,
  `decision_period` e `episode_slots` contam apenas os slots **controlados**; `info["skipped_slots"]`
  informa quantos foram pulados. `info["slot_type"]` é o tipo de duplexação do slot da próxima decisão
  (`D`, `S`, `U`, `F` = FDD); `ue_features(slot_type=True)` o acrescenta como coluna (D/F = 1,
  S = 0,5, U = 0). Com `skip_non_dl=False`, o agente também atua nos slots `U`, onde o motor
  descarta a alocação de DL. Com `link: ul`, nenhum slot é pulado.
- **Término**: `terminated` é sempre `False` (tarefa contínua: filas e canais não acabam);
  `truncated=True` após `episode_slots` slots controlados. Deve-se fazer bootstrapping através do truncamento.
- **Aquecimento**: `warmup_policy=None` (padrão) executa `warmup_slots` com o escalonador
  configurado; `"neutral"` ou um chamável `(obs_list, info) -> ações` (também
  `reset(options={"warmup_policy": ...})`) executa o aquecimento como decisões do agente que não
  contam em `t` nem nas estatísticas do episódio.

### 2.2.1 Células não agente (`cells=` do escalonador configurado)
As células fora de `agent_cells` mantêm o escalonador configurado, chamado como
`allocate(ctx, cells=<máscara das não agente>)` (`MetricScheduler` e subclasses; escalonadores sem
o argumento, ex.: `mu_sus`, recebem um `allocate(ctx)` completo). As células agente, portanto, não
são escalonadas duas vezes: sem adaptação de enlace fantasma, atualização do `last_mcs` do OLLA ou
`post_allocate` com estado para linhas que o materializador sobrescreve. O `step_scheduler` chama o
seu escalonador com a máscara das células agente da mesma forma. **Os resultados mudaram** em
relação às versões que executavam a alocação base completa (a adaptação de enlace com estado nas
células agente não vê mais essa alocação); a ação neutra continua reproduzindo uma simulação PF bit
a bit (testado).

### 2.3 Resets rápidos: snapshots pós-aquecimento (`reset_cache`)
Um `reset(seed)` a frio reconstrói todos os componentes (implantação, mapas de sombreamento,
desvanecimento) e executa o aquecimento: cerca de 2 s no `drl_small`, contra ~15 ms por passo.
`reset_cache=N` armazena o estado logo após o aquecimento das últimas `N` sementes (`copy.deepcopy`
do simulador, dos componentes de RL e das estatísticas do episódio; LRU). Um `reset` posterior com
uma dessas sementes (e as mesmas sobrescritas de cenário e `warmup_policy` não chamável) restaura
uma cópia: **o episódio é idêntico** ao de um reset a frio (observações, recompensas, alocações,
métricas; testado). Use onde as sementes se repetem:

* **avaliação** — toda política/referência é executada nas mesmas sementes (`reset_cache=len(seeds)`);
* **validação durante o treinamento** — o `train.py` do gerador o ativa no ambiente de validação;
* **treinamento em um conjunto de sementes** — `SeedCycle(env, seeds)` (ou `train.py --seed-pool N`)
  percorre uma lista fixa de sementes de treinamento; todo reset após a primeira volta é uma restauração.

Custos e ressalvas: memória (≈ 45 MB por snapshot no `drl_small`); `core.sim` é um objeto novo
após um reset restaurado (os observadores acrescentados com `core.sim.add_observer` são mantidos, mas
não recebem os slots de aquecimento de um episódio restaurado); uma política de aquecimento chamável
nunca entra no cache; mudar `scenario_overrides` descarta o cache. `core.cache_info()` informa
acertos/faltas.

### 2.4 Controle conjunto DL+UL (`joint_ul`)
Com `link: both` e `joint_ul=True`, o agente controla as duas direções das suas células:

* `action_space = Dict({"dl": A_dl, "ul": A_ul})`, `observation_space = Dict({"dl": O_dl,
  "ul": O_ul})`; `ul_action` (padrão: a especificação da ação de DL) é materializada sobre `sim.ul_ctx`
  (HARQ de UL, buffer limitado por PHR/BSR, adaptação de enlace de UL) e `ul_observation` tem
  padrão `ul_ue_features` (§5, colunas de PHR e BSR). As duas metades usam as mesmas posições de UE
  (`info["ue_ids"]`).
* Recompensa: `r = r_DL + r_UL`, com `ul_reward` (padrão: a especificação de `reward`) avaliada sobre o
  relatório de UL; `info["reward_dl"]` / `info["reward_ul"]` fornecem as parcelas; `info["ul_action_mask"]`
  e `info["ul_invalid_actions"]` espelham os campos de DL; `episode_metrics()` acrescenta
  `ul_tput_mean_mbps`, `ul_tput_p5_mbps`, `ul_cell_tput_mbps`.
* TDD: todo slot com DL **ou** UL é uma decisão (apenas os slots sem nenhum dos dois são pulados).
  `info["dl_active"]` / `info["ul_active"]` indicam qual metade da próxima ação tem efeito; a outra
  é ignorada (sem chamada ao escalonador, como no `Simulator.step`) e não é recompensada.
* A ação neutra `core.neutral()` = `{"dl": neutra_dl, "ul": neutra_ul}` reproduz uma simulação
  PF/PF slot a slot nas duas direções (testado, FDD e TDD).
* O SB3 não suporta ações `Dict`: use o invólucro `FlattenDictAction` (um único `Box` plano; zero continua
  sendo zero; assim, o `pf_residual_init` mantém o início PF) e use `MultiInputPolicy` ou achate a
  observação.

### 2.5 Normalização e máscaras de ação para os seus agentes
* `RunningObsNorm(env)` normaliza observações `Box` (ou `Dict` de `Box`) com estatísticas
  correntes, `clip((o − μ)/√(σ² + ε), ±10)`; as posições de UE de preenchimento
  (`info["ue_ids"] == −1`) não atualizam as estatísticas. `training=False` as congela;
  `save(caminho)` grava o `obs_norm.npz` lido por `vektorran.rl.sb3.load_policy`
  (`<modelo>_obs_norm.npz`). `RunningMeanStd` é o estimador de Welford por elemento (com máscara)
  subjacente, utilizável em um laço próprio.
* `RunningRewardScale(env, gamma)` divide a recompensa pelo desvio-padrão corrente do retorno
  descontado (`info["reward_raw"]` armazena a recompensa original).
* Máscaras: `info["action_mask"]` vem do `mask(ctx, view)` do componente de ação. Os modos
  discretos a usam para validade (`MaskablePPO`); para ações contínuas, ela marca as entradas que
  podem ser relevantes (a ação do gerador retorna as posições de UEs reais e elegíveis), e o `TorchDDPG`
  do gerador substitui as entradas mascaradas pela ação neutra no passo, no buffer de replay e na perda
  do ator.

## 3. PettingZoo multicélula (`VektorRanParallelEnv`)
- `ParallelEnv`; agentes = `"cell_<c>"` para c em `agent_cells`; todos atuam a cada slot.
- `observation_space(agent)` / `action_space(agent)` iguais aos do caso de agente único, por célula.
- Recompensa por agente: `reward_scope ∈ {"local", "global", "mixed"}`;
  mixed: `r_c = (1−ρ)·r_local,c + ρ·mean_c' r_local,c'` (ρ padrão 0.5).
- Observação opcional de vizinhança (`neighbor_obs=k`): agrega atributos das k células mais
  interferentes (carga, utilização de RB por RB), o que permite a coordenação de interferência.
- Teste: `pettingzoo.test.parallel_api_test(env, num_cycles=100)`.
- Integração com o RLlib por meio de `ParallelPettingZooEnv` (invólucro do próprio RLlib).

## 4. Modos de ação (kind `action`)

Cada modo implementa `space(ctx_shape)`, `mask(ctx) -> np.ndarray|None` e
`to_scheduler(a, ctx) -> SchedulerInput` (pontuações `[U,B]` ou nome de regra / pesos).

| `action` | Espaço | Materialização | Algoritmos típicos |
|---|---|---|---|
| `rb_discrete` | `MultiDiscrete([U_max+1]·B)` (U_max = "deixar vazio") | dono do RB b = a[b]; se inválido (UE inelegível/preenchimento/sem buffer restante) → `invalid_policy`: `"fallback"` (dono = argmax da métrica padrão) ou `"empty"`; contabiliza `invalid_actions` | PPO/MaskablePPO, A2C |
| `rb_sequential` | `Discrete(U_max+1)` por micro-passo; B micro-passos por slot | constrói a alocação RB a RB (autorregressivo); o slot avança após o último RB; recompensa apenas no último micro-passo (ou distribuída) | DQN, PPO |
| `scores` | `Box(−1, 1, (U_max,))` ou `(U_max, B)` (`score_shape`) | métrica do `MetricScheduler` = função das pontuações (§4.1) | DDPG, TD3, SAC, PPO contínuo |
| `rule_choice` | `Discrete(K)` | escolhe uma regra da lista `rules` (ex. [rr, pf, max_ci, mlwdf, exp_rule, log_rule]) para o slot / período | DQN, PPO |
| `metric_weights` | `Box(−1, 1, (F,))` → w ∈ [lo, hi] | métrica log-linear de atributos (§4.2) | DDPG, TD3, SAC |
| `noma_power` | `Box(0, 1, (1,))` ou `(B,)` | fração de potência do UE forte em cada par NOMA (mapeada para [p_min, 0.5]) | DDPG, SAC |
| `la_offset` | `Box(−Δ, Δ, (U_max,))` | deslocamento de MCS/SINR somado ao OLLA (RL para adaptação de enlace) | SAC, TD3 |
| `hierarchical` | `Dict({"high": ..., "low": ...})` | alto nível a cada `N_high` slots (regra/pesos), baixo nível por slot (scores) | HRL, options |

Máscara (`info["action_mask"]`): `rb_discrete` → `bool[B, U_max+1]` (True = permitido; sempre
permite "vazio"); `rule_choice` → `bool[K]`; `rb_sequential` → `bool[U_max+1]`. Compatível com
`sb3_contrib.MaskablePPO` por meio do método `action_masks()` exposto pelo ambiente.

### 4.1 Mapeamento de pontuações contínuas
`score_map` (parâmetro):
- `"raw"`: M[u,b] = a[u,b] (ou a[u] broadcast) — o agente aprende a regra inteira.
- `"pf_mult"` (padrão): M[u,b] = (r_{u,b}/R̄_u) · exp(κ·a_u), κ = 3 — o agente modula o PF;
  a = 0 ⇒ PF exato (bom ponto de partida para o DDPG; exploração ruidosa ≈ PF perturbado).
- `"softmax_share"`: a_u → fração de RBs `π_u = softmax(κ a)_u` (apenas UEs elegíveis); RBs
  atribuídos pelo método dos maiores restos (largest remainder) e, dentro da cota, por r_{u,b} (alocação proporcional).
As pontuações de UEs inelegíveis/de preenchimento são ignoradas (−inf). DDPG/TD3 com saída `tanh` são compatíveis com
o domínio [−1, 1].

### 4.2 Métrica por pesos de atributos
`log M[u,b] = Σ_k w_k · log(f_k(u,b) + ε_k)`, com atributos positivos:
f = (r_{u,b}, R̄_u, W_u + w0, Q_u + q0, 1/τ_u, prioridade, …). Exemplos: w = (1, −1, 0, …) ⇒ PF;
(1, −1, 1, 0, 1) ≈ M-LWDF (a menos de −ln δ); (1, 0, …) ⇒ Max C/I; (0, −1, …) ⇒ BET.
Espaço `Box(−1, 1, (F,))`, mapeado em w = c + h·a com c = (lo+hi)/2, h = (hi−lo)/2 (padrão lo = −2,
hi = 2: o PF é a = (0,5, −0,5, 0, …) = `neutral()`); `normalized=False` mantém o `Box(lo, hi)` antigo com
w = a. Permite políticas interpretáveis e transferíveis entre cenários.

### 4.3 Testes de ações
- A1 `rb_discrete`, U=2 elegíveis, B=3, a = [0, 1, 2(vazio)] → rb_owner = [0, 1, −1].
- A2 a = [5 (preenchimento), …] com `fallback` → dono = argmax PF; `invalid_actions == 1`.
- A3 `scores` + `pf_mult` com a = 0 ⇒ alocação idêntica ao escalonador `pf` (mesma semente).
- A4 `metric_weights` w = (1, −1, 0…) ⇒ idêntico a `pf`.
- A5 `rule_choice` índice de `mlwdf` ⇒ idêntico ao `mlwdf`.
- A6 máscara: UEs sem buffer/sem processo HARQ livre são mascarados em todos os RBs.
- A7 ação mantida com `decision_period = 4` e handover forçado no 2º slot: a linha da ação mantém seu UE,
  o UE que saiu é descartado, o que entrou recebe PF (`test_held_action_follows_ue_identity_across_handover`).
- A8 as linhas por UE seguem a ordem das posições da visão (lacunas, UEs permutados), em todos os modos por UE.

## 5. Observações (kind `observation`)

### 5.1 Atributos por UE (`ue_features`): `Box(0, 1, (U_max, F))` + `mask[U_max]`
Normalização **fixa e física** (padrão; reprodutível entre cenários). Tabela de atributos padrão:

| Atributo | Fonte | Normalização |
|---|---|---|
| `valid` | UE presente/conectado | {0,1} |
| `cqi_wb` | CSI | /15 |
| `sinr_est_db` | LA (γ_adj médio) | clip((x+10)/40, 0, 1) |
| `rate_wb` | bits/RB médio esperado | / max bits/RB da tabela MCS (ν_max) |
| `avg_tput` | R̄_u | log1p(R̄·slots/s)/log1p(1e9) |
| `buffer` | Q_u bytes | log1p(Q)/log1p(1e8) (full buffer = 1) |
| `hol_over_pdb` | W_u/τ_u | clip(·, 0, 2)/2 |
| `pdb` | τ_u | log10(τ_ms)/log10(1100) |
| `is_gbr`, `is_rt` | QoS | {0,1} |
| `gbr_ratio` | R̄_u·(slots/s)/GBR | clip(·, 0, 2)/2 (0 se non-GBR) |
| `harq_free`, `retx_pending` | HARQ | {0,1} |
| `ri` | CSI | /4 |
| `csi_age` | CSI | clip(age/period, 0, 2)/2 |
| `priority` | 5QI | /100 |
| `olla_offset` | LA | (Δ+10)/20 |

Opção `obs_normalization="running"` (média/variância móveis, que podem ser congeladas para avaliação), para quem
prefere `VecNormalize`. Ordem dos UEs: ver §2.1 (`ue_slots`); `shuffle_ues=true` permuta os UEs
aleatoriamente a cada episódio (fluxo `rl/perm`) para induzir invariância a permutações.

### 5.2 Tensor UE×RB (`ue_rb_tensor`): `Box(0, 1, (U_max, B, F_rb))`
Canais por RB: `sinr_est_db[u,b]` normalizada, `rate_rb[u,b]` normalizada, `subband_cqi/15`,
+ replicação dos atributos de UE (opcional, `broadcast_ue=true`) — adequado a CNN/Transformer.
Tamanho: U_max·B·F_rb (ex. 20·51·4 ≈ 4 k floats).

### 5.3 Grafo (`graph`) para GNN
Grafo heterogêneo por célula agente (ou rede inteira com `scope="network"`):
- Nós: `ue` (atributos do §5.1), `rb` (ocupação no slot anterior, interferência medida média por RB),
  `cell` (carga, nº UEs, utilização).
- Arestas: `ue–rb` (atributos: rate_rb, sinr_est), `ue–cell serving`, `cell–ue interferes`
  (ganho de grande escala em dB normalizado, top-k interferentes, k=`graph_k`=3).
- Representação no Gymnasium: `Dict` de `Box` com preenchimento fixo: `x_ue[U_max,F]`, `x_rb[B,F_rb]`,
  `x_cell[C_max,F_c]`, `edge_index_<tipo>[2, E_max]` (int64, −1 = preenchimento), `edge_attr_<tipo>[E_max, F_e]`,
  `mask_<tipo>`. Utilitário `rl.graph.to_pyg(obs) -> torch_geometric.data.HeteroData` (dependência opcional).

### 5.4 Testes de observações
- O1 `observation_space.contains(obs)` para 1000 passos aleatórios.
- O2 UE de preenchimento: todos os atributos iguais a 0 e `mask=False`.
- O3 normalização: R̄ = 0 → avg_tput = 0; buffer 1e8 B → 1.
- O4 a observação não depende do canal verdadeiro do slot corrente (perturbar H do slot t não altera obs_t
  com CSI de atraso ≥ 1).

## 6. Recompensas (kind `reward`)

Recompensa = soma ponderada de termos modulares, cada um registrado em `info["reward_terms"]`
e empilhado em `info["reward_vec"]` (ordem fixa, para RL multiobjetivo — compatível com o
padrão `mo-gymnasium`, que usa recompensa vetorial).

| Termo | Definição por slot (célula c) | Escala |
|---|---|---|
| `throughput` | Σ_u bits entregues (ACK) / (B·bits_max_rb) | ∈[0,1] |
| `pf_utility` | Σ_u [log(R̄_u(t+1)+ε) − log(R̄_u(t)+ε)] (Δ-utilidade; potencial) | ~[−1,1] |
| `alpha_utility` | Δ Σ_u U_α(R̄_u), α parâmetro | – |
| `jain` | J = (Σ R̄)²/(n Σ R̄²) sobre UEs ativos | ∈[0,1] |
| `delay_violation` | −(1/n)Σ_u 1[W_u > τ_u] | ∈[−1,0] |
| `delay_norm` | −(1/n)Σ_u min(W_u/τ_u, 2)/2 | ∈[−1,0] |
| `drops` | −bytes descartados/(bytes chegados + 1) no slot | ∈[−1,0] |
| `gbr_deficit` | −(1/n_gbr)Σ_{u∈GBR} max(0, 1 − R̄_u/GBR_u) | ∈[−1,0] |
| `bler` | −fração de TBs com NACK | ∈[−1,0] |
| `rb_usage` | −RBs usados/B (energia) | ∈[−1,0] |
| `invalid` | −invalid_actions/B | ∈[−1,0] |

Config:
```yaml
reward:
  terms: {throughput: 1.0, pf_utility: 0.0, delay_violation: 0.5, invalid: 0.1}
  clip: [-10, 10]
  scale: 1.0
```
Recompensas **baseadas em potencial** (potential-based; Ng, Harada & Russell 1999), como `pf_utility`, não alteram a política
ótima em relação à maximização da utilidade final; documentar no card.

### 6.1 CMDP Lagrangiano
Problema: max_π E[Σ γ^t r_t] sujeito a E[(1/T)Σ c_k,t] ≤ d_k (Altman 1999). Custos padrão:
`c_delay = 1[W_u > τ_u]` médio, `c_drop`, `c_gbr`. Invólucro `LagrangianWrapper`:

    r̃_t = r_t − Σ_k λ_k (c_k,t − d_k)
    λ_k ← max(0, λ_k + η_λ (Ĉ_k − d_k))     ao fim de cada episódio (ou a cada N passos)

Ĉ_k = média do custo no episódio; η_λ padrão 0.05; λ inicial 0; λ exposto em `info["lambda"]`
(RCPO — Tessler, Mankowitz & Mannor 2019). Com o SB3, o invólucro atualiza λ por meio de um callback.
Teste: custo constante c = 0.3, d = 0.1, η = 0.05 → λ_n = n·0.05·0.2 = 0.01·n; após 4 episódios λ = 0.04;
com c = 0.05 < d a partir de λ=0.04: λ decresce 0.0025 por episódio até 0 (nunca negativo).

## 7. Números aleatórios comuns e avaliação
- Fluxos derivados de `SeedSequence(seed)` por finalidade: `channel`, `shadowing`, `traffic/<ue>`,
  `link/decode`, `csi`, `sched/<cell>`, `rl/perm`, `rl/explore` (este apenas para invólucros de exploração).
- Garantia testada: com a mesma semente, os arrays `H`, as chegadas e as uniformes de decodificação são
  idênticos bit a bit, independentemente da política (teste com RR vs. ações aleatórias).
- Protocolo de avaliação: `eval_seeds` fixas por cenário de avaliação (ex. 1000–1019); métricas por semente;
  comparação **pareada** (diferença por semente, IC 95% por bootstrap com 10⁴ reamostragens).
  Sementes de treinamento e de avaliação disjuntas (o treinamento usa 0–999 por padrão).

## 8. Cenários padronizados de avaliação comparativa (benchmark) (`catalog/bench/*.yaml`)

Benchmarks v1 no catálogo (`src/vektorran/catalog/bench/`, detalhes e resultados em
`docs/benchmark_drl.md`):

| Nome | Descrição | Foco | Referências (baselines) |
|---|---|---|---|
| `bench_fullbuffer_7` | 7 sites × 3 setores wrap-around (21 células), 6 UEs/setor, full buffer, μ=1, 10 MHz (24 PRB), UMa + TDL; agente na célula 0 | vazão × justiça | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |
| `bench_qos_mixed` | rede de `bench_fullbuffer_7` com 8 UEs/setor: 25 % VoIP, 50 % vídeo NGMN (GBR), 25 % FTP3 (RLC AM) | atraso/QoS | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |
| `bench_mobility` | `bench_fullbuffer_7` com mobilidade 30/60/120 km/h, HO A3 e CSI envelhecida | robustez a HO/CSI atrasada | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |
| `bench_multicell` | `bench_fullbuffer_7` com 3 células agentes (PettingZoo, política compartilhada, recompensa mista ρ = 0,5) | multiagente, interferência | RR, PF, Max C/I, M-LWDF, EXP-rule, LOG-rule |

Planejados (ainda não no catálogo): XR (5QI 89, varredura do nº de UEs), MU-MIMO 32T (SUS-PF)
e NOMA (PF-NOMA FTPA).

Cada benchmark fixa: configuração resolvida (hash), `episode_slots`, `warmup_slots`, `eval_seeds`,
métricas reportadas (vazão média, p5 de vazão, Jain, p95 de atraso, taxa de violação de PDB,
perda) e o formato do resultado `leaderboard.json`:
```json
{"benchmark": "bench_fullbuffer_7", "config_hash": "...", "policy": "ppo-scores-v1",
 "seeds": [1000, ...], "metrics": {"tput_mean_mbps": [..per seed..], "tput_p5_mbps": [...], ...},
 "inference_ms_p99": 0.21, "vektorran_version": "...", "code_hash": "..."}
```

## 9. Orçamento de inferência e exportação ONNX
- Duração do slot: 1 ms (μ=0), 0,5 ms (μ=1), 0,125 ms (μ=3). O escalonador real dispõe de
  uma fração disso. Parâmetro `inference_budget_us` (padrão = 0,2·slot, ex. 100 µs em μ=1 —
  decisão de engenharia; não existe valor normativo. O laço RT do O-RAN é < 10 ms, ver abaixo).
- O ambiente mede (opcionalmente, com `time_policy=true`) o tempo de inferência por passo e reporta p50/p99.
- `rl.export.to_onnx(policy, env, path, opset=17)`: exporta o ator (determinístico) com formas
  fixas `[1, U_max, F]` (ou dict achatado), incluindo a normalização das observações; validado com o
  ONNX Runtime: |a_torch − a_onnx|_∞ ≤ 1e−5 em 100 observações amostradas.
- `rl.export.OnnxScheduler`: escalonador do catálogo (`kind="scheduler"`, `name="onnx"`) que
  carrega o `.onnx` e é executado no simulador **sem torch** (apenas `onnxruntime`) — permite a comparação com
  regras clássicas e a medição da latência de CPU com uma única thread.
- Contexto O-RAN: laços non-RT (> 1 s), near-RT RIC (10 ms–1 s), RT/dApps (< 10 ms) — O-RAN
  Alliance WG1 (em aberto: fontes secundárias atribuem esses limites a
  O-RAN.WG1.O-RAN-Architecture-Description-v06.00; documento primário não conferido). Decisões por slot correspondem ao laço de tempo real (MAC).

## 10. Conjuntos de dados offline
Formato: **Minari** (Farama Foundation; HDF5) — padrão aberto para RL offline. Cada conjunto de dados:
- episódios com `observations`, `actions`, `rewards`, `terminations`, `truncations`, `infos`
  (subconjunto: `reward_vec`, `costs`, `action_mask`);
- metadados: `dataset_id = "vektorran/<benchmark>/<behavior>-v0"`, configuração resolvida,
  versão do VektorRAN, `code_hash`, sementes, política comportamental, espaços.
- Políticas comportamentais padrão: `rr`, `pf`, `mlwdf`, `pf_eps` (PF com ε=0.1 de ações aleatórias
  válidas), `random_valid`, `mix` (episódios de cada) — emula os níveis "random/medium/expert".
- Geração: `vektor rl dataset --benchmark ... --behavior pf --episodes 100`.
- Alternativa sem Minari: Parquet por episódio com colunas achatadas + `meta.json` (mesmos campos).
- Para ações `scores` a partir de políticas clássicas: registrar a ação "equivalente" (ex. `pf_mult`
  com a=0) e também a alocação real (`rb_owner`), o que permite a clonagem de comportamento (behavior cloning) em qualquer modo.

## 11. Integração com bibliotecas
- **Stable-Baselines3**: `vektorran.rl.make_vec_env(cenario, n_envs=8, seed=0, backend="sb3", **env_kwargs)`
  (subclasse de `SubprocVecEnv` com sementes de treinamento disjuntas por ambiente; `backend="gymnasium"` fornece um
  `AsyncVectorEnv`; ver o Tutorial 10); PPO,
  A2C, DQN (Discrete), DDPG/TD3/SAC (Box); `sb3_contrib.MaskablePPO` para `rb_discrete`. Exemplo
  `examples/rl/sb3_ppo_rb.py`, `examples/rl/sb3_ddpg_scores.py`.
- **CleanRL**: scripts de arquivo único em `examples/rl/cleanrl_*.py` (PPO, DDPG, TD3, SAC) usando
  `gymnasium.vector.SyncVectorEnv`.
- **RLlib**: `register_env` com `ParallelPettingZooEnv(VektorRanParallelEnv(...))`; políticas
  compartilhadas entre células (`policy_mapping_fn = lambda agent, *a, **k: "shared"`).
- Invólucros fornecidos (`vektorran.rl.wrappers`): `LagrangianWrapper` (também `info["episode_costs"]`,
  `info["skipped_slots_total"]` no fim de um episódio), `ScalarizeReward(weights)`, `SeedCycle`,
  `RunningObsNorm`, `RunningRewardScale`, `FlattenDictAction` (§2.3–2.5). Para observações `Dict`
  use `gymnasium.wrappers.FlattenObservation`; `decision_period` é um parâmetro do ambiente.
- `vektorran.rl.sb3.load_model` carrega checkpoints do SB3 no PyTorch ≥ 2.15 sem alterar o
  `torch.load` (`readable_checkpoint` reescreve os membros `.pth` na memória).
- `vektorran.rl.marl.ParallelVecEnv` repassa os infos por agente, preenche `reset_infos`,
  acrescenta `skipped` a `info["episode"]` e responde `env_method("action_masks")` por agente.
- Versões (**corrigido**, conforme o `pyproject.toml` atual): `gymnasium>=0.29`, `pettingzoo>=1.24`,
  `stable-baselines3>=2.2`, `torch>=2.1`, `threadpoolctl>=3.1`. Esta especificação indicava Gymnasium ≥ 1.0 e SB3 ≥ 2.3; alinhar caso a API do
  Gymnasium 1.x seja necessária.

## 12. Testes de contrato do ambiente
1. `check_env` / `parallel_api_test` passam.
2. Determinismo: `reset(seed=s)` + mesma sequência de ações ⇒ mesmas observações/recompensas.
3. Números aleatórios comuns (CRN): canais e chegadas idênticos com políticas diferentes (mesma semente).
4. `truncated=True` exatamente em `episode_slots`; `terminated` sempre False.
5. Ação neutra (`scores` a=0 com `pf_mult`) reproduz o escalonador `pf` slot a slot.
6. Desempenho: `step()` com 1 célula, 10 UEs, 51 RBs, SISO < 2 ms (CPU de referência; reportado).

## 13. Referências
- M. Towers et al., "Gymnasium: A standard interface for reinforcement learning environments",
  arXiv:2407.17032, 2024.
- J. K. Terry et al., "PettingZoo: Gym for multi-agent reinforcement learning", NeurIPS 2021.
- A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning implementations", JMLR 22, 2021.
- S. Huang et al., "CleanRL: High-quality single-file implementations of deep RL algorithms", JMLR 23, 2022.
- E. Liang et al., "RLlib: Abstractions for distributed reinforcement learning", ICML 2018.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning" (DDPG), ICLR 2016.
- S. Fujimoto, H. van Hoof, D. Meger, "Addressing function approximation error in actor-critic methods" (TD3), ICML 2018.
- T. Haarnoja et al., "Soft actor-critic", ICML 2018.
- J. Schulman et al., "Proximal policy optimization algorithms", arXiv:1707.06347, 2017.
- S. Huang, S. Ontañón, "A closer look at invalid action masking in policy gradient algorithms", FLAIRS 2022.
- A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations", ICML 1999.
- E. Altman, *Constrained Markov Decision Processes*, Chapman & Hall, 1999.
- C. Tessler, D. J. Mankowitz, S. Mannor, "Reward constrained policy optimization", ICLR 2019.
- I.-S. Comşa et al., "Towards 5G: A reinforcement learning-based scheduling solution for data traffic
  management", IEEE TNSM 15(4), pp. 1661–1675, 2018, doi:10.1109/TNSM.2018.2863563 (seleção/parametrização de regras por RL — conferido).
- Farama Foundation, Minari (documentação), https://minari.farama.org.
- ONNX / ONNX Runtime, https://onnx.ai, https://onnxruntime.ai.
