# Spec: LLMs e servidor MCP (`mcp/`, extra `[mcp]`)

> Objetivo: permitir que LLMs (via Model Context Protocol) **rodem estudos** no VektorRAN, criem
> cenários a partir de texto, gerem/evoluam componentes (escalonadores, recompensas) sob testes de
> contrato, e traduzam intenções de operador em configurações — com salvaguardas fortes.
> Dependências: `schedulers.md` (contratos), `rl.md` (recompensas, benchmarks), registro/catálogo
> (ARCHITECTURE.md §Catálogo).

## 1. Servidor MCP

### 1.1 Transporte e execução
- Implementado com o SDK Python oficial do MCP (`mcp` ≥ 1.x, classe `mcp.server.fastmcp.FastMCP` — conferido).
  Transportes: `stdio` (default, uso local por clientes como IDEs/assistentes) e `streamable-http`
  (opcional, bind em `127.0.0.1` por default).
- Comando: `vektor mcp serve [--transport stdio|http] [--workspace DIR] [--max-workers N]`.
- Execução de simulações em **processos separados** (`concurrent.futures.ProcessPoolExecutor` para
  componentes embutidos; um subprocesso isolado por execução quando componentes do workspace são
  usados, §5), com fila de jobs, limites (§5) e resultados persistidos em `workspace/runs/<run_id>/`
  (config resolvida, `results.nc` xarray/NetCDF, `provenance.json`, logs).
- Toda ferramenta retorna JSON estruturado (`structuredContent`) **e** um resumo textual curto.
  Erros: objeto `{"error": {"code": "...", "message": "...", "details": {...}}}`.

### 1.2 Ferramentas

| Ferramenta | Entrada (JSON Schema resumido) | Saída | Efeitos |
|---|---|---|---|
| `list_catalog` | `{kind?: str, status?: "validated"\|"tested"\|"experimental", query?: str}` | lista de `{name, kind, summary, status, version}` | nenhum |
| `show_component` | `{name: str, kind?: str}` | `ComponentCard` completo (params com tipo/default/faixa/unidade, referências, exemplos), JSON Schema dos params | nenhum |
| `show_scenario` | `{name: str, resolved?: bool}` | YAML (e config resolvida com cadeia `extends`) | nenhum |
| `validate_scenario` | `{yaml: str}` | `{valid, errors[], resolved_config}` | nenhum |
| `create_scenario_from_text` | `{description: str, base?: str, save_as?: str}` | ver §2 | grava YAML no workspace (não no catálogo do pacote) |
| `run_scenario` | `{scenario: str\|yaml, overrides?: dict, seeds?: int[], slots?: int, metrics?: str[], wait?: bool}` | `{run_id, status, summary?}` | cria job |
| `get_results` | `{run_id: str, metrics?: str[], aggregate?: "mean"\|"per_seed"\|"cdf", format?: "json"\|"csv"}` | métricas (tabelas pequenas; arrays grandes → caminho de arquivo) | nenhum |
| `compare` | `{runs: str[] \| {scenario, variants: {name: overrides}}, metrics: str[], paired?: bool}` | tabela por métrica com média, IC95% (bootstrap pareado por seed), ranking | pode criar jobs |
| `sweep` | `{scenario, grid: {param_path: values[]}, seeds, metrics, max_runs?: int}` | `{sweep_id, n_runs, table}` | cria jobs (limitado) |
| `job_status` / `cancel_job` | `{run_id}` | estado / confirmação | cancelamento |
| `test_component` | `{path_or_code: str, kind: str}` | relatório de testes de contrato (§3) | roda em sandbox |
| `plot` (opcional) | `{run_id, metric, kind: "cdf"\|"timeseries"\|"bar"}` | PNG (recurso MCP) | nenhum |

Recursos MCP (`resources`): `vektorran://catalog`, `vektorran://scenario/<name>`,
`vektorran://run/<id>/summary`, `vektorran://specs/<file>` (estas specs — dão contexto ao LLM).
Prompts MCP (`prompts`): `compare-schedulers`, `design-reward`, `explain-result`.

### 1.3 Esquemas
Os JSON Schemas de entrada são gerados dos modelos pydantic (`model_json_schema()`) — fonte única.
`param_path` usa notação de ponto (`mac.scheduler.params.tc_slots`); validação contra o schema do
cenário antes de enfileirar. Teste: para cada ferramenta, chamadas com entrada inválida retornam
`error.code="invalid_input"` sem criar job.

## 2. `create_scenario_from_text`

Fluxo (determinístico na parte do simulador; o LLM é o **cliente**, não o servidor):
1. O servidor **não** chama LLM por default. A ferramenta recebe `description` e devolve um
   *template guiado*: o JSON Schema completo do cenário, o cenário `base` sugerido (por busca
   lexical simples no catálogo: palavras-chave → cenário), e campos obrigatórios. O LLM-cliente
   preenche e chama `validate_scenario`/`create_scenario_from_text` com `yaml`.
   Modo opcional `server_llm=true` (config do servidor, chave de API do usuário via variável de
   ambiente) faz a geração no servidor com o mesmo ciclo.
2. Validação em camadas:
   a. **JSON Schema/pydantic** (tipos, faixas, enums, unidades);
   b. **regras semânticas** (ex.: combinação μ/banda válida — `phy_tables.md` §4; frações de mistura
      somam 1; 5QI existe; MCS table ↔ CQI table compatíveis; tempo de simulação ≥ warm-up);
   c. **orçamento** (estimativa de custo: C·U·B·R·T·slots·seeds ≤ limite; §5);
   d. **dry run** de 10 slots com 1 seed (detecta exceções).
3. Resposta: `{valid, yaml, resolved_config, diff_from_base, warnings[], estimated_cost_s}`.
   Inválido ⇒ lista de erros com `path` e mensagem — o LLM corrige e reenvia (máx. `max_repair_rounds`=3
   no modo servidor).
Testes: T1 descrição "1 célula 20 MHz 30 kHz, 10 UEs full buffer, PF" com YAML correto → valid;
T2 `mu: 0` com 100 MHz → erro em `phy.bandwidth_mhz` (N/A na Tab. 5.3.2-1); T3 frações 0.5+0.6 → erro.

## 3. Geração de componentes por LLM com testes de contrato
Fluxo `vektor new <kind> --from <nome>` (ARCHITECTURE) + LLM:
1. O LLM recebe: ficha do componente-base, Protocol do kind, specs relevantes, testes de contrato.
2. Gera código em `workspace/components/<name>/` (classe + `ComponentCard` + exemplo).
3. `test_component` executa, **em sandbox** (§5): lint (`ruff`), checagem de tipos opcional, importação
   restrita, testes de contrato do kind (`testing/`), teste de desempenho (orçamento de tempo), e
   comparação de referência (roda o benchmark mínimo do kind contra 2 baselines).
4. Status: falha → `experimental` com relatório; passou → `tested` (nunca `validated` automaticamente —
   `validated` exige revisão humana contra referência publicada).
5. Procedência: card registra `author: "llm:<modelo>"`, prompt/hash, data.

Restrições do código gerado (verificadas por AST antes de importar): sem `import` fora da allowlist
(`numpy`, `scipy`, `math`, `vektorran.*`, `typing`, `dataclasses`), sem `open`, `exec`, `eval`,
`__import__`, `subprocess`, `os`, `socket`, acesso a atributos dunder; tamanho ≤ 400 linhas.

## 4. Busca automatizada guiada por LLM

> **Estado.** §4.1 e §4.2 estão implementadas como `vektor llm design-reward` e `vektor llm evolve-scheduler`;
> o projeto implementado está especificado em [`llm_design.md`](llm_design.md) (tutorial 15). Diferenças em
> relação ao plano abaixo: a recompensa é um `CellRewardTerm` (`rl/extend.py`) em vez de uma função livre, a
> aptidão é o ganho relativo pareado sobre o PF em KPIs escolhidos pelo humano, o banco de programas é uma
> população única (ainda sem ilhas) e os padrões são menores (execuções curtas e com orçamento). §4.3 não
> está implementada.

### 4.1 Projeto de recompensa estilo Eureka
Referência: Y. J. Ma et al., "Eureka: Human-level reward design via coding large language models",
arXiv:2310.12931, 2023 (ICLR 2024).
- Entrada: descrição da tarefa (ex. "maximizar vazão com p95 de atraso de VoIP < 50 ms"), código-fonte
  das observações/estado disponíveis (`rl.md` §5–6: termos de recompensa e `SlotReport`).
- Loop (`vektor llm design-reward`): para iteração i = 1..N_iter (default 5):
  1. LLM gera K candidatos (default 8) de função de recompensa em Python (assinatura
     `reward(report: SlotReport, prev: SlotReport, params) -> float`, mesmas restrições de §3).
  2. Cada candidato treina uma política curta (ex. PPO, `train_steps`=2·10⁵, seeds 2) no benchmark.
  3. Avaliação pela **métrica de fitness fixa e definida pelo humano** (não pela recompensa gerada!),
     ex. vazão média sujeita a satisfação VoIP ≥ 95% (penalidade se violado), em `eval_seeds`.
  4. "Reward reflection": estatísticas por termo da recompensa (média, correlação com fitness)
     devolvidas ao LLM em texto para a próxima geração.
- Saída: melhor recompensa + histórico completo (`workspace/eureka/<id>/`), reprodutível dado o log
  das respostas do LLM.

### 4.2 Evolução de métricas de escalonamento estilo FunSearch
Referência: B. Romera-Paredes et al., "Mathematical discoveries from program search with large
language models", Nature 625, 468–475, 2024 (publicado online dez. 2023).
- Programa evoluído: apenas a função `metric(features) -> scores[U,B]` de um `MetricScheduler`,
  com features fixas (`r`, `R̄`, `W`, `Q`, `τ`, `δ`, `is_gbr`, …, `rl.md` §4.2).
- Banco de programas em "ilhas" (default 4 ilhas, migração a cada 20 gerações); prompt "best-shot":
  2 programas da ilha ordenados por score → o LLM propõe `metric_v3`.
- Avaliador determinístico: benchmark(s) curtos com `eval_seeds` fixos; score = fitness escalar
  definida pelo usuário (ex. utilidade PF média + penalidade de violação de PDB); timeout por
  avaliação; programas que falham nos testes de contrato recebem −inf.
- Deduplicação por hash do AST normalizado; registro de todos os programas e scores.
- Saída: top-k métricas como componentes `experimental` (com cards gerados) + comparação contra
  PF/M-LWDF/EXP/LOG no(s) benchmark(s) e em um benchmark **de validação não visto** (evita overfitting).

### 4.3 Intent-based (escala de tempo não-RT)
- Ferramenta `apply_intent` `{intent: str, scenario, constraints?}`: o LLM traduz a intenção
  ("priorizar XR na célula 3 à noite mantendo p5 de vazão eMBB ≥ 5 Mb/s") para um **conjunto de
  parâmetros permitidos** (allowlist: pesos de prioridade por 5QI, CIO/A3 offset, `tc_slots`, escolha
  de escalonador do catálogo, frações de RB por fatia), nunca código.
- Escala de tempo: ≥ segundos (non-RT, análogo ao laço non-RT RIC / rApps do O-RAN, > 1 s; em aberto:
  conferir no documento primário O-RAN.WG1, cujo download exige aceitar a licença do O-RAN); aplicado como mudança de config em `t_apply` (eventos do motor).
- Verificação: simulação "what-if" com a config proposta vs. atual (mesmas seeds); aplicada somente se
  os KPIs-restrição da intenção forem satisfeitos (verificador determinístico escrito a partir de
  `constraints` estruturadas, não do texto livre).
- Registro: intenção, tradução, verificação e decisão em `provenance.json`.

## 5. Salvaguardas
1. **Sandbox de código** (modelo de ameaça: o cliente é um LLM que pode sofrer injeção de prompt,
   então código do workspace é hostil). Componentes do workspace **nunca são importados pelo
   processo do servidor**. Toda operação que precisa deles — testes de contrato, validação e dry
   run de um cenário com `plugins:`, planejamento de um estudo e cada execução que os usa —
   acontece num subprocesso `python -I` (`vektorran.mcp.sandbox.run_sandboxed`) com: ambiente
   mínimo (sem segredos, sem diretório home), `stdin` fechado (`DEVNULL`: um filho nunca pode herdar
   o pipe stdio do cliente MCP — no Windows isso travava o servidor), diretório de trabalho
   temporário, timeout, limites `resource` (CPU s, memória, tamanho de arquivo — POSIX) / um Job
   Object (memória, tempo de CPU, sem processos filhos, morto junto com o pai — Windows), e um
   audit hook da PEP 578 que bloqueia criação de processos, sockets, chamadas `ctypes`, acesso ao
   registro e acesso a arquivos fora da instalação do Python, do workspace e das pastas do sandbox.
   A verificação de AST (`check_source`) é **defesa em profundidade, não a fronteira**: uma lista
   permitida de uma linguagem dinâmica não tem como ser completa, então ela bloqueia as rotas de
   fuga conhecidas (`registry.import_path`, objetos de módulo, `numpy.load`/`save`/`ctypeslib`,
   `scipy.io`, anotações em string avaliadas pelo pydantic, atributos privados/dunder). Risco
   residual (mesmo usuário do SO; um bug numa extensão C pode contornar um audit hook): para
   clientes não confiáveis, rode o servidor num contêiner/VM ou como usuário sem privilégios
   (docs/mcp.pt.md, *Modelo de ameaça*).
2. **Orçamento de computação** por chamada e por sessão: `max_runs_per_call` (default 50),
   `max_slots_per_run` (10⁶), `max_total_cpu_s_per_session` (3600), estimativa prévia de custo;
   `sweep` acima do limite → erro com estimativa (o LLM deve reduzir).
3. **Escopo de escrita**: só em `workspace/`; nunca altera o catálogo do pacote nem arquivos do usuário
   fora do workspace; nomes sanitizados (`[a-z0-9_-]{1,64}`).
4. **Sem segredos/rede**: o servidor não faz requisições externas (exceto LLM opcional no modo
   `server_llm`, com chave lida de variável de ambiente, nunca retornada).
5. **Rastreabilidade**: todo run iniciado via MCP marca `origin: "mcp"`, cliente, ferramenta, entrada
   completa; componentes gerados ficam `experimental` até revisão humana.
6. **Honestidade de resultados**: `compare` sempre reporta IC e número de seeds; com < 3 seeds,
   adiciona aviso "evidência fraca". Ferramentas não "resumem" resultados com afirmações causais.
7. **Clean-room**: prompts de geração incluem a regra de clean-room do projeto; verificação
   (heurística) de que o código gerado não contém nomes/identificadores característicos de
   simuladores de licença restritiva (lista de bloqueio mantida pelos mantenedores).
8. **Injeção de prompt**: textos de cards/cenários de terceiros (plugins) são marcados como dados no
   retorno (`"untrusted": true`); o servidor nunca executa instruções contidas em dados.

## 6. Testes
- M1 `list_catalog(kind="scheduler")` inclui `pf`, `rr`, `max_ci` com status.
- M2 `run_scenario` com `wait=true` em cenário mínimo (10 slots) retorna `status="done"` e métricas.
- M3 `compare` de RR vs PF em `bench_fullbuffer_7` (3 seeds) → PF com vazão média ≥ RR (sanidade).
- M4 `sweep` com grade que excede `max_runs_per_call` → erro `budget_exceeded` sem jobs criados.
- M5 código gerado com `import os` → rejeitado na verificação AST.
- M6 componente gerado que viola unicidade de RB → `test_component` falha o contrato 1 e status
  permanece `experimental`.
- M7 determinismo: mesmo `run_scenario` (mesmas seeds) via MCP e via CLI → resultados idênticos.
- M8 cliente MCP de teste (SDK) lista ferramentas e seus schemas (snapshot).
- M9 tentativas de fuga (HIG-04): `registry.import_path`, objetos de módulo, `numpy.load/save/fromfile/ctypeslib`,
  `scipy.io`, eval em anotações em string... são rejeitados pela verificação de AST; um módulo hostil importado no
  sandbox não consegue ler/escrever fora das suas pastas, listá-las, iniciar processos, abrir sockets, chamar
  `ctypes`, ver as variáveis de ambiente do servidor nem ler `stdin`; um cenário com plugin do workspace valida,
  faz dry run e roda sem que o plugin jamais seja importado no processo do servidor.

## 7. Referências
- Model Context Protocol, especificação, https://modelcontextprotocol.io (versão 2025-06-18 ou posterior — conferido; a versão corrente em 12/2026 é 2026-07-28, e as versões até 2025-11-25
  usam o handshake `initialize`).
- Y. J. Ma, W. Liang, G. Wang, D.-A. Huang, O. Bastani, D. Jayaraman, Y. Zhu, L. Fan, A. Anandkumar,
  "Eureka: Human-level reward design via coding large language models", arXiv:2310.12931, 2023; ICLR 2024.
- B. Romera-Paredes, M. Barekatain, A. Novikov, M. Balog, M. P. Kumar, E. Dupont, F. J. R. Ruiz,
  J. S. Ellenberg, P. Wang, O. Fawzi, P. Kohli, A. Fawzi, "Mathematical discoveries from program search
  with large language models", Nature 625, 468–475, 2024.
- O-RAN Alliance, "O-RAN Architecture Description" (O-RAN.WG1) — laços non-RT / near-RT / RT (em aberto: fontes secundárias citam O-RAN.WG1.O-RAN-Architecture-Description-v06.00,
  03/2022, com RT < 10 ms, near-RT 10 ms–1 s, non-RT > 1 s; documento primário não conferido).
- 3GPP TS 28.312, "Management and orchestration; Intent driven management services for mobile networks" (conferido: mesmo título em ETSI TS 128 312 V18.6.0, 2025-01).
