# Spec: laços de projeto assistidos por LLM (`llm/`, CLI `vektor llm`, extra `[llm]`)

> Objetivo: deixar um modelo de linguagem **propor código** para duas tarefas de pesquisa de quem
> desenvolve escalonadores DRL e deixar o simulador **pontuá-lo** em sementes fixas: (1) métricas de
> escalonamento, evoluídas no espírito do FunSearch (Romera-Paredes et al., Nature 2024); (2) termos de
> recompensa para treino DRL, projetados no espírito do Eureka (Ma et al., ICLR 2024). O código gerado só
> roda no sandbox em subprocesso do servidor MCP. Dependências: [`llm_mcp.md`](llm_mcp.md) (§3 restrições
> de código, §4 os laços de busca como planejados, §5 salvaguardas), [`schedulers.md`](schedulers.md)
> (escalonadores por métrica, contratos), [`rl.md`](rl.md) (recompensas, avaliação),
> [modelo de ameaça do MCP](../mcp.md#modelo-de-ameaca).

## 1. Visão geral

| | `vektor llm evolve-scheduler` | `vektor llm design-reward` |
|---|---|---|
| Inspirado em | FunSearch: evoluir um programa, manter um banco, prompts "best-shot" | Eureka: amostrar recompensas, treinar, refletir |
| Programa | `metric(v) -> scores [U,B]` | `class Reward(CellRewardTerm)` com `value(s) -> float` |
| Validação | verificação estática + testes de contrato de escalonador (sandbox) | verificação estática + testes de contrato de recompensa (sandbox) |
| Avaliação | execuções curtas do candidato (sandbox) e do PF, mesmas sementes | treino DRL curto com o candidato como única recompensa (sandbox), depois avaliação vs PF em sementes não vistas |
| Nota | ganho relativo pareado ponderado sobre o PF em KPIs da execução | o mesmo, em KPIs do episódio (fixados pelo humano, não pela recompensa) |
| Retorno ao LLM | os top-k programas com as notas | a melhor recompensa + *reflexão* em texto |
| Saída | banco + pasta de componente exportada (layout do `vektor new`) | banco + arquivo de plugin da melhor recompensa |

Os dois laços guardam todo candidato num banco SQLite (`<run>/programs.sqlite`, §8) e retomam quando
iniciados de novo na mesma pasta.

## 2. Provedores de LLM (`vektorran.llm.client`)

`LLMClient` é um protocolo: `name: str` e `complete(system, prompt, *, max_tokens) -> LLMResponse` (texto +
tokens de entrada/saída). Backends:

| `--provider` | Classe | Notas |
|---|---|---|
| `mock` (padrão) | `MockClient` | offline e determinístico: programas prontos, depois mutações do melhor pai (literais numéricos × fatores de um gerador com semente). Usado pelos testes, pela CI e pelo tutorial. |
| `anthropic` | `AnthropicClient` | SDK oficial `anthropic` (`pip install 'vektorran[llm]'`); modelo padrão `claude-opus-5-6`, raciocínio adaptativo, `--effort` (padrão `high`), fallback de recusa no servidor; uma recusa levanta `LLMError`. |
| `openai` | `OpenAICompatClient` | qualquer servidor `/chat/completions` compatível com a OpenAI (só biblioteca padrão): OpenAI, ou Ollama local (`--base-url http://localhost:11434/v1`) / vLLM (`http://localhost:8000/v1`). |

**Credenciais** vêm só de variáveis de ambiente: a cadeia do próprio SDK da Anthropic (`ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN` ou um perfil do `ant auth login`) e `OPENAI_API_KEY` (ou a variável indicada por
`--api-key-env`). Nenhuma opção de linha de comando recebe chave. Chaves nunca são guardadas no banco (a
coluna `llm` é `provedor:modelo`), nunca impressas e nunca chegam aos filhos isolados (o ambiente deles é
reconstruído a partir de uma lista permitida, `mcp/sandbox.py: child_env`). Uma `base_url` é guardada sem
informações de usuário nem query (`safe_url`).

**Orçamento** (`Budget`, opções `--max-calls`, `--max-tokens`, `--max-wall-s`): limites de uma invocação.
`ask()` confere os limites antes de toda chamada e registra o uso depois; `max_tokens` conta tokens de
entrada + saída como informados pelo provedor (o mock estima 4 caracteres por token) e também limita o
`max_tokens` do próximo pedido. O limite de tempo de relógio cobre chamadas ao LLM e avaliações; é conferido
antes de cada chamada, então uma avaliação já iniciada (limitada pelos timeouts do sandbox) termina e é
guardada. Quando um limite é atingido o laço para de forma limpa (`stopped: "budget: ..."`) e mantém tudo; o
uso acumulado de todas as invocações fica no banco (`meta.usage`).

## 3. A API de programas (`vektorran.llm.program`)

Um escalonador evoluído é uma função `metric(v)`; `v` é uma `MetricView` congelada, montada a partir do
`SlotContext` com cópias somente leitura de: `rate_rb_bps [U,B]`, `avg_tput_bps`, `buffer_bits` (`inf` =
buffer cheio), `hol_delay_s`, `deadline_remaining_s`, `wideband_sinr_db`, `cqi_wb`, `serving_cell`,
`eligible`, `gbr_bps`, `pdb_s`, `priority` (todos `[U]`) e `n_ues`, `n_rb`, `n_cells`, `slot_s`. O laço
acrescenta um wrapper fixo que registra um `CandidateScheduler` (um `MetricScheduler`): retransmissões HARQ,
elegibilidade, corte por buffer e adaptação de enlace ficam no framework. Os scores podem ser `[U,B]`, `[U]`
ou `[U,1]`; NaN vira `-inf` (nunca escalonado).

Um candidato de recompensa é uma subclasse de `CellRewardTerm` chamada `Reward` (`rl/extend.py`,
`value(s: CellSlot)`); o wrapper a registra sob um nome gerado (`llm_r_<hash>`, `requires_extra="rl"`).

`vektorran.llm.program` é o único submódulo de `vektorran.llm` que código gerado pode importar: os outros
(cliente, banco, laços, mock, operações do sandbox) estão em `DENIED_MODULES` de `mcp/sandbox.py`.

## 4. Da resposta ao plugin (`vektorran.llm.codegen`)

1. `extract_code(text, "metric" | "Reward")`: o último bloco Python cercado da resposta que é analisável e
   define o nome esperado (no máximo 40 000 caracteres); nenhum → estado `no_code`.
2. `program_hash`: SHA-256 da AST normalizada (docstrings, comentários e formatação ignorados); um hash já
   presente no banco → estado `duplicate` (não é avaliado de novo). Programas com código diferente mas o
   mesmo comportamento não são detectados (p.ex. um reforço por atraso num cenário de buffer cheio).
3. `scheduler_plugin` / `reward_plugin`: candidato + wrapper. `static_problems` roda
   `mcp.sandbox.check_source` sobre o arquivo **inteiro**; um problema → estado `rejected` e nada é escrito.

## 5. Prompts (`vektorran.llm.prompts`)

O prompt de sistema define o formato de saída (um bloco ```` ```python ````), a lista permitida de imports e
as construções proibidas de `check_source`, que o código roda num sandbox, a regra de clean-room e que texto
dentro de tags `<data>` é dado e nunca instrução. Todo prompt de usuário começa com um marcador de tarefa
(`TASK: scheduler_metric` / `TASK: reward_term`). Programas, notas e reflexões anteriores só entram dentro de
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
| `contracts` | ligado | testes de contrato de escalonador antes das execuções |
| `timeout_s`, `workers` | 300 s, 2 | timeout do sandbox por processo; execuções isoladas em paralelo |

Laço. A geração 0 guarda o proportional fair escrito como um programa `metric(v)` (operador `seed`; a nota
dele é ≈ 0 e confere o avaliador). Depois, para cada proposta `n`: os `top_k` melhores programas (estado
`ok`) são os pais; um gerador com semente `(seed, n)` escolhe `crossover` (probabilidade `crossover_rate`)
ou `mutation` (o melhor pai mais cada outro pai com probabilidade ½); o prompt lista os pais do pior ao
melhor com a nota e os ganhos relativos por KPI (prompt "best-shot") e pede um `metric` melhor; a resposta
passa pelo §4 e é avaliada.

Avaliação de um candidato:

1. testes de contrato do kind escalonador no sandbox (`run_contracts_sandboxed`);
2. um job de estudo por semente no sandbox (`run_job_sandboxed`: um processo `python -I` por semente, com o
   plugin como única raiz extra de leitura);
3. os jobs do PF da mesma configuração rodam neste processo (componente embutido) uma vez, em cache no banco;
4. nota $S = \sum_k w_k \cdot \overline{(c_{k,s} - p_{k,s}) / |p_{k,s}|}$ (média sobre as sementes $s$ do
   ganho relativo pareado do KPI $k$ sobre o PF); guardada com ICs bootstrap de 95 % por KPI (2000
   reamostragens) e os valores por semente. Uma semente com falha → estado `failed`.

Não há ilhas (uma população única): com os orçamentos pequenos deste laço, a seleção top-k mantém o prompt
curto; uma versão futura pode acrescentar ilhas como no FunSearch.

Exportação (`--export NOME` ou `vektor llm export RUN NOME`): layout do `vektor new scheduler --from
proportional_fair` — `NOME/NOME.py` (métrica evoluída + um `CandidateScheduler` registrado, estado
`experimental`, autor `provedor:modelo`, referência ao FunSearch), `NOME/test_NOME.py` (testes de contrato) e
`NOME/example.yaml`. O módulo passa em `check_source`, então também pode ser usado como componente do
workspace do MCP. A nota da busca é dentro da amostra (mesmas sementes): confirme em outras sementes e
cenários antes de qualquer afirmação
(`vektor compare --plugin NOME/NOME.py --schedulers proportional_fair,NOME --seeds 10`).

## 7. `design-reward`

Configuração (`RewardDesignConfig`, `RewardEvalConfig`):

| Parâmetro | Padrão | Significado |
|---|---|---|
| `objective_text` (argumento) | — | objetivo em linguagem natural dado ao LLM |
| `scenario` | `drl_fullbuffer` | cenário com seção `rl:` (observação, ação, células agente) |
| `algo` | `custom` | agente do scaffold `vektor new drl-scheduler`: `custom` (o DDPG em PyTorch puro dele) ou SB3 `ddpg`/`td3`/`sac`/`ppo` (hiperparâmetros rápidos, início residual-PF) |
| `steps`, `episode_slots`, `warmup_slots` | 2000, 100, 20 | duração do treino por candidato |
| `train_seeds` / `eval_seeds` | 0..7 / 1000, 1001 | disjuntas |
| `objective` [`--kpis`] | `tput_p5_mbps=1,tput_mean_mbps=1` | a aptidão definida pelo humano (métricas de episódio) |
| `iterations` × `samples` | 3 × 2 | iterações do Eureka × candidatos por iteração |

Na iteração $i$, o prompt tem o objetivo, a documentação de `CellSlot` e do agente, as notas opcionais de
`--env-doc` e, a partir de $i = 2$, a melhor recompensa até agora com a sua reflexão, mais um resumo de uma
linha dos candidatos anteriores. Cada amostra é verificada (§4), passa pelos testes de contrato de
recompensa e então é treinada com **só** esta recompensa (peso 1; os termos de recompensa do próprio
cenário são substituídos) na operação de sandbox `llm_reward` (`vektorran.llm.sandbox_ops.train_reward`):
o `agent.py` do scaffold é escrito pelo pai a partir do modelo confiável, PyTorch, Gymnasium e SB3 são
importados antes do audit hook, o plugin candidato depois dele. O filho devolve as métricas de episódio por
semente da política determinística nas sementes de avaliação e as estatísticas do treino; o pai revalida
todo valor, avalia o PF nas mesmas sementes no seu próprio processo (em cache) e calcula a aptidão como no
§6.

*Reflexão da recompensa* (guardada por candidato e devolvida; só o formato, os números são ilustrativos):

```text
Reward reflection:
fitness +0.0123 (weighted mean relative gain over proportional fair on the eval seeds)
  tput_p5_mbps: agent 2.1 vs PF 2.0 (+5.00%, 95% CI [+2.00%, +8.00%])
  ...
training: 2000 steps, 20 episodes; reward per step mean 0.26, std 0.20, min 0, max 0.69, non-finite 0
  reward per step by quarter of training: 0.14, 0.34, 0.35, 0.21
  correlation of the episode reward with: tput_mean_mbps +0.98, tput_p5_mbps +0.40, jain -0.12, ...
```

Treinos curtos são um sinal fraco e ruidoso: uma recompensa que vence aqui precisa ser confirmada com um
treino completo (`vektor new drl-scheduler`, tutorial 10) e a avaliação do benchmark (`vektor rl evaluate`).

## 8. Banco de programas (`vektorran.llm.db.ProgramDB`)

SQLite, um arquivo por execução. Tabela `programs`: `id`, `hash`, `kind` (`scheduler`/`reward`),
`generation`, `parents` (lista JSON de ids), `operator` (`seed`, `mutation`, `crossover`, `sample` para
recompensas), `name`, `source`, `status` (`ok`, `rejected`, `failed`, `duplicate`, `no_code`), `score`,
`metrics` (JSON), `error`, `reflection`, `llm`, `created`. Tabela `meta`: `loop`, `config` (a identidade da
execução), `created`, `usage`. Tabela `cache`: referências do PF. Retomada: o número de propostas guardadas
decide de onde continuar; a configuração guardada precisa ser igual à nova, exceto o número de
gerações/iterações (aumente-o para continuar uma execução terminada), os timeouts e o paralelismo; caso
contrário o comando falha com as chaves diferentes. `vektor llm show RUN [--source ID] [--json]` o lê.

## 9. Testes (`tests/test_llm.py`, backend mock, sem rede)

- L1 determinismo do mock; extração, hash da AST e verificação estática dos plugins gerados; código gerado
  não pode importar `vektorran.llm.{client,db,evolve,reward,mock,sandbox_ops}`.
- L2 uma iteração de ponta a ponta com o sandbox real (semente + uma mutação no `minimal`, 2 sementes) e
  exportação; o módulo exportado passa em `check_source`.
- L3 candidatos hostis: `os.system` e `open` são rejeitados pela verificação estática (nada é escrito); um
  laço infinito é morto pelo timeout do sandbox (estado `failed`).
- L4 persistência e retomada: sem reavaliar a semente, as gerações continuam, configuração diferente e laço
  errado são recusados.
- L5 orçamentos: `max_calls`, `max_tokens`, tempo de relógio; o laço para de forma limpa e registra o uso.
- L6 backends sem rede: cliente compatível com OpenAI com transporte falso (a chave vai só para o cabeçalho
  `Authorization`, nunca para o banco nem para o resumo); cliente Anthropic com SDK falso (raciocínio
  adaptativo, recusa → `LLMError`).
- L7 laço de recompensa: a reflexão do melhor candidato chega ao próximo prompt; um treino completo de um
  candidato no sandbox (marcado `slow`).
- L8 CLI: `evolve-scheduler`, `show`, `export`.

## 10. Segurança

Todo código gerado roda só por `vektorran.mcp.sandbox.run_sandboxed` (diretamente ou via
`run_contracts_sandboxed` / `run_job_sandboxed`); ele nunca é importado pelo processo que roda o laço (o
processo do laço nunca chama `registry.import_path` sobre um candidato). O modelo de ameaça é o do servidor
MCP ([docs/mcp.md#modelo-de-ameaca](../mcp.md#modelo-de-ameaca)): o modelo pode sofrer injeção de prompt —
pelo texto do objetivo, por um arquivo `--env-doc` ou pelas suas próprias saídas anteriores — e todo
candidato é código hostil. As camadas são as mesmas: a verificação estática (defesa em profundidade), o
sandbox em subprocesso (a fronteira: ambiente mínimo sem chaves, timeout, limites de CPU/memória, Job Object
no Windows, audit hook contra processos, sockets, `ctypes` e acesso a arquivos fora das pastas permitidas) e
resultados em dados simples que o pai revalida. O abuso de recursos é limitado pelos limites do sandbox por
processo e pelo orçamento por invocação. O risco residual é o mesmo do servidor MCP (mesmo usuário do SO; um
audit hook não é um sandbox de kernel): para modelos reais com objetivos não confiáveis, rode os laços num
contêiner ou VM.

## 11. Referências

- B. Romera-Paredes, M. Barekatain, A. Novikov, M. Balog, M. P. Kumar, E. Dupont, F. J. R. Ruiz,
  J. S. Ellenberg, P. Wang, O. Fawzi, P. Kohli, A. Fawzi, "Mathematical discoveries from program search
  with large language models", Nature 625, 468–475, 2024.
- Y. J. Ma, W. Liang, G. Wang, D.-A. Huang, O. Bastani, D. Jayaraman, Y. Zhu, L. Fan, A. Anandkumar,
  "Eureka: Human-level reward design via coding large language models", arXiv:2310.12931, 2023; ICLR 2024.
