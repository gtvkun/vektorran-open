# Especificação: laços de projeto assistidos por LLM (`llm/`, CLI `vektor llm`, extra `[llm]`)

> Objetivo: permitir que um modelo de linguagem **proponha código** para duas tarefas de pesquisa de quem
> desenvolve escalonadores baseados em DRL e que o simulador **o pontue** em sementes fixas: (1) métricas de
> escalonamento, evoluídas no espírito do FunSearch (Romera-Paredes et al., Nature 2024); (2) termos de
> recompensa para treinamento de DRL, projetados no espírito do Eureka (Ma et al., ICLR 2024). O código gerado só
> é executado no sandbox em subprocesso do servidor MCP. Dependências: [`llm_mcp.md`](llm_mcp.pt.md) (§3 restrições
> de código, §4 laços de busca conforme planejados, §5 salvaguardas), [`schedulers.md`](schedulers.pt.md)
> (escalonadores por métrica, contratos), [`rl.md`](rl.pt.md) (recompensas, avaliação),
> [modelo de ameaça do MCP](../mcp.pt.md#modelo-de-ameaca).

## 1. Visão geral

| | `vektor llm evolve-scheduler` | `vektor llm design-reward` |
|---|---|---|
| Inspirado em | FunSearch: evoluir um programa, manter um banco de programas, prompts "best-shot" | Eureka: amostrar recompensas, treinar, refletir |
| Programa | `metric(v) -> scores [U,B]` | `class Reward(CellRewardTerm)` com `value(s) -> float` |
| Validação | verificação estática + testes de contrato de escalonador (sandbox) | verificação estática + testes de contrato de recompensa (sandbox) |
| Avaliação | execuções curtas do candidato (sandbox) e do PF, mesmas sementes | treinamento curto de DRL com o candidato como única recompensa (sandbox), seguido de avaliação em relação ao PF em sementes não vistas |
| Pontuação | ganho relativo pareado e ponderado sobre o PF nos KPIs da execução | o mesmo, em KPIs do episódio (fixados pelo humano, não pela recompensa) |
| Retorno ao LLM | os top-k programas com as pontuações | a melhor recompensa + *reflexão* em texto |
| Saída | banco + pasta de componente exportada (layout do `vektor new`) | banco + arquivo de plugin da melhor recompensa |

Os dois laços armazenam todos os candidatos em um banco SQLite (`<run>/programs.sqlite`, §8) e retomam a execução quando
reiniciados na mesma pasta.

## 2. Provedores de LLM (`vektorran.llm.client`)

`LLMClient` é um protocolo: `name: str` e `complete(system, prompt, *, max_tokens) -> LLMResponse` (texto +
tokens de entrada/saída). Backends:

| `--provider` | Classe | Notas |
|---|---|---|
| `mock` (padrão) | `MockClient` | offline e determinístico: programas prontos e, em seguida, mutações do melhor pai (literais numéricos × fatores de um gerador com semente). Usado pelos testes, pela CI e pelo tutorial. |
| `anthropic` | `AnthropicClient` | SDK oficial `anthropic` (`pip install 'vektorran[llm]'`); modelo padrão `claude-opus-5-6`, raciocínio adaptativo, `--effort` (padrão `high`), alternativa de recusa no servidor (fallback); uma recusa gera `LLMError`. |
| `openai` | `OpenAICompatClient` | qualquer servidor `/chat/completions` compatível com a OpenAI (apenas biblioteca padrão): OpenAI, ou Ollama local (`--base-url http://localhost:11434/v1`) / vLLM (`http://localhost:8000/v1`). |

**Credenciais** vêm apenas de variáveis de ambiente: a cadeia do próprio SDK da Anthropic (`ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN` ou um perfil do `ant auth login`) e `OPENAI_API_KEY` (ou a variável indicada por
`--api-key-env`). Nenhuma opção de linha de comando recebe chaves. As chaves nunca são armazenadas no banco (a
coluna `llm` é `provedor:modelo`), nunca são impressas e nunca chegam aos processos filhos isolados (o ambiente deles é
reconstruído a partir de uma lista permitida, `mcp/sandbox.py: child_env`). Uma `base_url` é armazenada sem
informações de usuário nem parâmetros de consulta (`safe_url`).

**Orçamento** (`Budget`, opções `--max-calls`, `--max-tokens`, `--max-wall-s`): limites de uma invocação.
`ask()` verifica os limites antes de cada chamada e registra o uso em seguida; `max_tokens` conta tokens de
entrada + saída como informados pelo provedor (o mock estima 4 caracteres por token) e também limita o
`max_tokens` do próximo pedido. O limite de tempo de relógio abrange as chamadas ao LLM e as avaliações; ele é verificado
antes de cada chamada; assim, uma avaliação já iniciada (limitada pelos tempos-limite do sandbox) termina e é
armazenada. Quando um limite é atingido, o laço é encerrado de forma limpa (`stopped: "budget: ..."`) e mantém tudo; o
uso acumulado de todas as invocações fica no banco (`meta.usage`).

## 3. A API de programas (`vektorran.llm.program`)

Um escalonador evoluído é uma função `metric(v)`; `v` é uma `MetricView` congelada, montada a partir do
`SlotContext` com cópias somente leitura de: `rate_rb_bps [U,B]`, `avg_tput_bps`, `buffer_bits` (`inf` =
buffer cheio), `hol_delay_s`, `deadline_remaining_s`, `wideband_sinr_db`, `cqi_wb`, `serving_cell`,
`eligible`, `gbr_bps`, `pdb_s`, `priority` (todos `[U]`) e `n_ues`, `n_rb`, `n_cells`, `slot_s`. O laço
acrescenta um invólucro (wrapper) fixo que registra um `CandidateScheduler` (um `MetricScheduler`): retransmissões HARQ,
elegibilidade, corte por buffer e adaptação de enlace ficam a cargo do framework. As pontuações podem ser `[U,B]`, `[U]`
ou `[U,1]`; NaN é convertido em `-inf` (nunca escalonado).

Um candidato de recompensa é uma subclasse de `CellRewardTerm` chamada `Reward` (`rl/extend.py`,
`value(s: CellSlot)`); o invólucro a registra sob um nome gerado (`llm_r_<hash>`, `requires_extra="rl"`).

`vektorran.llm.program` é o único submódulo de `vektorran.llm` que o código gerado pode importar: os outros
(cliente, banco, laços, mock, operações do sandbox) estão em `DENIED_MODULES` de `mcp/sandbox.py`.

## 4. Da resposta ao plugin (`vektorran.llm.codegen`)

1. `extract_code(text, "metric" | "Reward")`: o último bloco Python delimitado da resposta que pode ser analisado sintaticamente e
   define o nome esperado (no máximo 40 000 caracteres); nenhum → estado `no_code`.
2. `program_hash`: SHA-256 da AST normalizada (docstrings, comentários e formatação ignorados); um hash já
   presente no banco → estado `duplicate` (não é avaliado novamente). Programas com código diferente, mas com o
   mesmo comportamento, não são detectados (por exemplo, um reforço por atraso em um cenário de buffer cheio).
3. `scheduler_plugin` / `reward_plugin`: candidato + invólucro. `static_problems` executa
   `mcp.sandbox.check_source` sobre o arquivo **inteiro**; um problema → estado `rejected` e nada é escrito.

## 5. Prompts (`vektorran.llm.prompts`)

O prompt de sistema define o formato de saída (um bloco ```` ```python ````), a lista permitida de imports e
as construções proibidas de `check_source`, o fato de o código ser executado em um sandbox, a regra de clean-room e o princípio de que o texto
dentro de tags `<data>` é dado, nunca instrução. Todo prompt de usuário começa com um marcador de tarefa
(`TASK: scheduler_metric` / `TASK: reward_term`). Programas, pontuações e reflexões anteriores só aparecem dentro de
tags `<data>`. Isso reduz o risco de injeção de prompt pelas saídas anteriores; não é uma fronteira de
segurança (§10).

## 6. `evolve-scheduler`

Configuração (`EvolveConfig`, `SchedulerEvalConfig`; opções da CLI entre colchetes):

| Parâmetro | Padrão | Significado |
|---|---|---|
| `scenario` [`--scenario`] | `minimal` | cenário de avaliação (qualquer cenário do catálogo ou YAML; `--set` substitui) |
| `seeds` [`--seeds`] | `1,2,3` | sementes de avaliação, as mesmas para candidato e PF (números aleatórios comuns) |
| `slots` [`--slots`] | 200 | slots por execução |
| `objective` [`--objective`] | `p5_ue_tput_mbps=1,mean_ue_tput_mbps=1` | pesos dos KPIs (chaves do resumo da execução) |
| `generations` × `candidates_per_generation` | 3 × 2 | total de propostas (uma chamada ao LLM cada) |
| `top_k` | 2 | pais mostrados ao LLM |
| `crossover_rate` | 0,3 | probabilidade de um prompt de cruzamento (≥ 2 pais) |
| `contracts` | ativado | testes de contrato de escalonador antes das execuções |
| `timeout_s`, `workers` | 300 s, 2 | tempo-limite do sandbox por processo; execuções isoladas em paralelo |

Laço. A geração 0 armazena o proportional fair escrito como um programa `metric(v)` (operador `seed`; a sua pontuação
é ≈ 0, o que verifica o avaliador). Em seguida, para cada proposta `n`: os `top_k` melhores programas (estado
`ok`) são os pais; um gerador com semente `(seed, n)` escolhe `crossover` (probabilidade `crossover_rate`)
ou `mutation` (o melhor pai mais cada outro pai com probabilidade ½); o prompt lista os pais do pior ao
melhor, com a pontuação e os ganhos relativos por KPI (prompt "best-shot") e pede um `metric` melhor; a resposta
passa pelo §4 e é avaliada.

Avaliação de um candidato:

1. testes de contrato do kind escalonador no sandbox (`run_contracts_sandboxed`);
2. um job de estudo por semente no sandbox (`run_job_sandboxed`: um processo `python -I` por semente, com o
   plugin como única raiz extra de leitura);
3. os jobs do PF da mesma configuração são executados neste processo (componente embutido) uma única vez, com cache no banco;
4. pontuação $S = \sum_k w_k \cdot \overline{(c_{k,s} - p_{k,s}) / |p_{k,s}|}$ (média sobre as sementes $s$ do
   ganho relativo pareado do KPI $k$ sobre o PF); armazenada com intervalos de confiança bootstrap de 95 % por KPI (2000
   reamostragens) e os valores por semente. Uma semente com falha → estado `failed`.

Não há ilhas (população única): com os orçamentos pequenos deste laço, a seleção top-k mantém o prompt
curto; uma versão futura pode acrescentar ilhas como no FunSearch.

Exportação (`--export NOME` ou `vektor llm export RUN NOME`): layout do `vektor new scheduler --from
proportional_fair` — `NOME/NOME.py` (métrica evoluída + um `CandidateScheduler` registrado, estado
`experimental`, autor `provedor:modelo`, referência ao FunSearch), `NOME/test_NOME.py` (testes de contrato) e
`NOME/example.yaml`. O módulo passa em `check_source` e, portanto, também pode ser usado como componente do
workspace do MCP. A pontuação da busca é obtida dentro da amostra (mesmas sementes): confirme-a em outras sementes e
cenários antes de qualquer afirmação
(`vektor compare --plugin NOME/NOME.py --schedulers proportional_fair,NOME --seeds 10`).

## 7. `design-reward`

Configuração (`RewardDesignConfig`, `RewardEvalConfig`):

| Parâmetro | Padrão | Significado |
|---|---|---|
| `objective_text` (argumento) | — | objetivo em linguagem natural dado ao LLM |
| `scenario` | `drl_fullbuffer` | cenário com seção `rl:` (observação, ação, células agente) |
| `algo` | `custom` | agente do modelo-base (scaffold) `vektor new drl-scheduler`: `custom` (o seu DDPG em PyTorch puro) ou SB3 `ddpg`/`td3`/`sac`/`ppo` (hiperparâmetros rápidos, início residual-PF) |
| `steps`, `episode_slots`, `warmup_slots` | 2000, 100, 20 | duração do treinamento por candidato |
| `train_seeds` / `eval_seeds` | 0..7 / 1000, 1001 | disjuntas |
| `objective` [`--kpis`] | `tput_p5_mbps=1,tput_mean_mbps=1` | a aptidão definida pelo humano (métricas de episódio) |
| `iterations` × `samples` | 3 × 2 | iterações do Eureka × candidatos por iteração |

Na iteração $i$, o prompt tem o objetivo, a documentação de `CellSlot` e do agente, as notas opcionais de
`--env-doc` e, a partir de $i = 2$, a melhor recompensa até o momento, com a sua reflexão, e um resumo de uma
linha dos candidatos anteriores. Cada amostra é verificada (§4), passa pelos testes de contrato de
recompensa e então é treinada **apenas** com essa recompensa (peso 1; os termos de recompensa do próprio
cenário são substituídos) na operação de sandbox `llm_reward` (`vektorran.llm.sandbox_ops.train_reward`):
o `agent.py` do modelo-base é escrito pelo processo pai a partir do modelo confiável; PyTorch, Gymnasium e SB3 são
importados antes do audit hook, e o plugin candidato, depois dele. O processo filho retorna as métricas de episódio por
semente da política determinística nas sementes de avaliação e as estatísticas do treinamento; o pai revalida
cada valor, avalia o PF nas mesmas sementes no seu próprio processo (em cache) e calcula a aptidão como no
§6.

*Reflexão da recompensa* (armazenada por candidato e retornada; apenas o formato é relevante, os números são ilustrativos):

```text
Reward reflection:
fitness +0.0123 (weighted mean relative gain over proportional fair on the eval seeds)
  tput_p5_mbps: agent 2.1 vs PF 2.0 (+5.00%, 95% CI [+2.00%, +8.00%])
  ...
training: 2000 steps, 20 episodes; reward per step mean 0.26, std 0.20, min 0, max 0.69, non-finite 0
  reward per step by quarter of training: 0.14, 0.34, 0.35, 0.21
  correlation of the episode reward with: tput_mean_mbps +0.98, tput_p5_mbps +0.40, jain -0.12, ...
```

Treinamentos curtos fornecem um sinal fraco e ruidoso: uma recompensa que vence aqui precisa ser confirmada com um
treinamento completo (`vektor new drl-scheduler`, tutorial 10) e com a avaliação comparativa (benchmark, `vektor rl evaluate`).

## 8. Banco de programas (`vektorran.llm.db.ProgramDB`)

SQLite, um arquivo por execução. Tabela `programs`: `id`, `hash`, `kind` (`scheduler`/`reward`),
`generation`, `parents` (lista JSON de ids), `operator` (`seed`, `mutation`, `crossover`, `sample` para
recompensas), `name`, `source`, `status` (`ok`, `rejected`, `failed`, `duplicate`, `no_code`), `score`,
`metrics` (JSON), `error`, `reflection`, `llm`, `created`. Tabela `meta`: `loop`, `config` (a identidade da
execução), `created`, `usage`. Tabela `cache`: referências do PF. Retomada: o número de propostas armazenadas
determina de onde continuar; a configuração armazenada precisa ser igual à nova, exceto o número de
gerações/iterações (aumente-o para continuar uma execução concluída), os tempos-limite e o paralelismo; caso
contrário, o comando falha e informa as chaves divergentes. `vektor llm show RUN [--source ID] [--json]` o lê.

## 9. Testes (`tests/test_llm.py`, backend mock, sem rede)

- L1 determinismo do mock; extração, hash da AST e verificação estática dos plugins gerados; o código gerado
  não pode importar `vektorran.llm.{client,db,evolve,reward,mock,sandbox_ops}`.
- L2 uma iteração de ponta a ponta com o sandbox real (semente + uma mutação no `minimal`, 2 sementes) e
  exportação; o módulo exportado passa em `check_source`.
- L3 candidatos hostis: `os.system` e `open` são rejeitados pela verificação estática (nada é escrito); um
  laço infinito é encerrado pelo tempo-limite do sandbox (estado `failed`).
- L4 persistência e retomada: sem reavaliar a semente, as gerações continuam; configuração diferente e laço
  incorreto são recusados.
- L5 orçamentos: `max_calls`, `max_tokens`, tempo de relógio; o laço é encerrado de forma limpa e registra o uso.
- L6 backends sem rede: cliente compatível com OpenAI com transporte falso (a chave vai apenas para o cabeçalho
  `Authorization`, nunca para o banco nem para o resumo); cliente Anthropic com SDK falso (raciocínio
  adaptativo, recusa → `LLMError`).
- L7 laço de recompensa: a reflexão do melhor candidato chega ao próximo prompt; um treinamento completo de um
  candidato no sandbox (marcado `slow`).
- L8 CLI: `evolve-scheduler`, `show`, `export`.

## 10. Segurança

Todo código gerado é executado apenas por `vektorran.mcp.sandbox.run_sandboxed` (diretamente ou por meio de
`run_contracts_sandboxed` / `run_job_sandboxed`); ele nunca é importado pelo processo que executa o laço (o
processo do laço nunca chama `registry.import_path` sobre um candidato). O modelo de ameaça é o do servidor
MCP ([docs/mcp.md#modelo-de-ameaca](../mcp.pt.md#modelo-de-ameaca)): o modelo pode sofrer injeção de prompt —
pelo texto do objetivo, por um arquivo `--env-doc` ou pelas suas próprias saídas anteriores — e todo
candidato deve ser tratado como código hostil. As camadas são as mesmas: a verificação estática (defesa em profundidade), o
sandbox em subprocesso (a fronteira: ambiente mínimo sem chaves, tempo-limite, limites de CPU/memória, Job Object
no Windows, audit hook contra processos, sockets, `ctypes` e acesso a arquivos fora das pastas permitidas) e
resultados em dados simples, revalidados pelo processo pai. O abuso de recursos é limitado pelos limites do sandbox por
processo e pelo orçamento por invocação. O risco residual é o mesmo do servidor MCP (mesmo usuário do SO; um
audit hook não é um sandbox de kernel): para modelos reais com objetivos não confiáveis, execute os laços em um
contêiner ou máquina virtual.

## 11. Referências

- B. Romera-Paredes, M. Barekatain, A. Novikov, M. Balog, M. P. Kumar, E. Dupont, F. J. R. Ruiz,
  J. S. Ellenberg, P. Wang, O. Fawzi, P. Kohli, A. Fawzi, "Mathematical discoveries from program search
  with large language models", Nature 625, 468–475, 2024.
- Y. J. Ma, W. Liang, G. Wang, D.-A. Huang, O. Bastani, D. Jayaraman, Y. Zhu, L. Fan, A. Anandkumar,
  "Eureka: Human-level reward design via coding large language models", arXiv:2310.12931, 2023; ICLR 2024.
