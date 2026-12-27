# Servidor MCP (clientes LLM)

O VektorRAN inclui um servidor [Model Context Protocol](https://modelcontextprotocol.io) para
que um cliente LLM (Claude Desktop, Claude Code, assistentes de IDE, ...) possa navegar pelo
catálogo, escrever e validar cenários, executar estudos com várias sementes e testar componentes
novos. O servidor **nunca chama um LLM por conta própria**: o cliente escreve o YAML/código, e o
servidor o valida e executa dentro de limites.

```bash
pip install "vektorran[mcp]"
vektor mcp serve                      # stdio (padrão)
vektor mcp serve --transport http     # HTTP com streaming em 127.0.0.1:8765
vektor mcp config --workspace ~/vektor-ws   # imprime um trecho de configuração do cliente
```

Funciona com o SDK oficial em Python 1.x (`FastMCP`) e 2.x (`MCPServer`).

## Conexão

**Claude Code** — coloque um `.mcp.json` na raiz do seu projeto (ou execute
`claude mcp add vektorran -- vektor mcp serve`):

```json
{
  "mcpServers": {
    "vektorran": {
      "command": "vektor",
      "args": ["mcp", "serve", "--workspace", "/home/me/vektor-ws"]
    }
  }
}
```

**Claude Desktop** — adicione a mesma entrada `mcpServers` ao `claude_desktop_config.json`
(Settings → Developer → Edit config) e reinicie o aplicativo. Se `vektor` não estiver no `PATH`
do aplicativo, use o interpretador explicitamente:
`"command": "C:\\path\\to\\python.exe", "args": ["-m", "vektorran", "mcp", "serve"]`.

## Ferramentas

| Ferramenta | O que faz |
|---|---|
| `list_catalog` | componentes `{name, kind, summary, status, version}` (filtros kind/status/query) |
| `show_component` | ficha completa + JSON Schema dos parâmetros (aceita apelidos `pf`, `rr`) |
| `list_scenarios` / `show_scenario` | cenários do catálogo + da área de trabalho (workspace), YAML e configuração resolvida |
| `scenario_schema` | JSON Schema de um cenário e uma base sugerida para uma descrição |
| `validate_scenario` | esquema + verificações semânticas (tabela de N_RB) + orçamento de tamanho (+ execução de teste de 10 slots) |
| `create_scenario` | valida e salva `workspace/scenarios/<name>.yaml` |
| `run_scenario` | job assíncrono (`run_id`); `wait=true` bloqueia (com limite) |
| `job_status` / `cancel_job` / `get_results` | controle de jobs; resultados como média ± IC de 95% ou por semente |
| `compare` | escalonadores / variantes nas mesmas sementes (CRN), diferença pareada em relação à primeira |
| `sweep` | grade cartesiana sobre caminhos com pontos, recusada acima de `max_runs_per_call` |
| `scaffold_component` / `write_component` / `test_component` | componente novo na área de trabalho, verificação estática, testes de contrato em subprocesso isolado |
| `list_xapps` | xApps no estilo O-RAN (kind `xapp`) com os seus parâmetros e os valores de `node_scope` / `conflict` / `on_invalid` |
| `describe_e2_nodes` | nós E2 de um cenário para `node_scope` `ran` ou `per_gnb`: células e controles aceitos de cada nó (sem executar slots) |
| `run_oran` | uma semente com o RIC near-RT: `xapps`, `node_scope`, `conflict`, `control_delay_slots`, `on_invalid` (padrão `drop`), `max_rows` (≤ 200); devolve as métricas de resumo, os nós E2 e o log do RIC (contagens, controles aplicados / rejeitados / conflitantes). Componentes embutidos: um job do pool (conta para `max_concurrent_jobs`, `job.json` / `summary.json` na sua pasta de execução, aguardado até `max_wait_s`; depois, consultar `job_status`). Plugins do workspace: o sandbox, com o tempo medido pelo servidor e a saída reverificada e marcada como `untrusted`. Spec [oran §12](specs/oran.pt.md#12-ferramentas-mcp-e-gui) |
| `get_limits` | limites e recursos de computação consumidos |

Recursos: `vektorran://catalog`, `vektorran://scenario/{name}`, `vektorran://run/{run_id}/summary`,
`vektorran://docs/{interfaces|architecture|...}`, `vektorran://specs/{name}`.
Prompts: `compare-schedulers`, `explain-result`.

## Salvaguardas

* **Só a área de trabalho**: arquivos só são gravados dentro da área de trabalho (`--workspace`, padrão
  `~/.vektorran/workspace`, ou `$VEKTORRAN_WORKSPACE`); os nomes devem corresponder ao padrão
  `[a-z0-9_-]{1,64}`; cenários são referenciados pelo *nome* no catálogo/área de trabalho, nunca por
  caminho; `plugins:` só pode citar componentes da área de trabalho.
* **Orçamento** (`Limits`): slots por execução (10⁶), UEs (2000) e células (200) por cenário,
  sementes (20), execuções por chamada (50), custo estimado (células·UEs·RBs·slots), segundos de
  simulação por sessão (3600), jobs simultâneos. Ultrapassar um limite devolve
  `error.code = "budget_exceeded"` e não cria nenhum job.
* **Código gerado** — ver a seção *Modelo de ameaça* abaixo. Componentes da área de trabalho
  nunca são importados pelo processo do servidor; um componente aprovado é *sugerido* como
  `tested`, nunca `validated`.
* **Resultados honestos**: toda comparação informa o número de sementes e o IC, com um aviso de
  "evidência fraca" abaixo de 3 sementes. Toda execução guarda `origin: "mcp"` na sua
  proveniência e a entrada da ferramenta em `runs/<run_id>/job.json`.
* Textos de plugins de terceiros ou da área de trabalho são marcados com `"untrusted": true`.

## Modelo de ameaça

O cliente MCP é um LLM, e um LLM pode sofrer injeção de prompt (por uma página web, um
documento, a descrição de um cenário...). Por isso o servidor trata todo argumento de ferramenta
e todo arquivo da área de trabalho como hostil:

1. **Verificação estática (defesa em profundidade, não a fronteira).** `write_component` e todo
   uso de um componente passam por uma verificação de AST: imports só de numpy, scipy, math,
   typing, dataclasses, pydantic, collections, functools, itertools, enum e
   `from vektorran.<módulo> import <Nome>`; sem `open/exec/eval/__import__/getattr/help`, sem
   atributos dunder ou privados, sem atributos de E/S de arquivos (`np.load`, `np.save`, `tofile`,
   `memmap`, `read_text`, ...), sem objetos de módulo (`from vektorran.core import registry`), sem
   carregadores de código (`import_path`, `load_plugins`, `ImportString`), sem submódulos negados
   (`numpy.lib`, `numpy.ctypeslib`, `scipy.io`, `vektorran.cli/mcp/studies/core.config/...`), e
   constantes de string são verificadas como código (o pydantic avalia anotações em string). Uma
   lista permitida de uma linguagem dinâmica **não tem como ser completa**, então esta camada só
   bloqueia as rotas de fuga que conhecemos.
2. **Sandbox em subprocesso (a fronteira).** Código da área de trabalho só é importado em um processo
   `python -I` separado — no `test_component`, no `validate_scenario`/`create_scenario` e no dry
   run, no planejamento de um estudo e em toda execução de simulação que usa um plugin da
   área de trabalho. O filho recebe um ambiente mínimo (sem chaves de API, tokens nem diretório home;
   `stdin` fechado, então nunca herda o pipe stdio do cliente — isso travava no Windows), um
   diretório de trabalho temporário, timeout, limites de CPU/memória (`rlimit` no POSIX; no
   Windows um Job Object que também proíbe processos filhos) e um audit hook da PEP 578 que recusa
   criação de processos, rede, chamadas `ctypes`, acesso ao registro e leitura/escrita de arquivos
   fora da instalação do Python, da área de trabalho e das suas próprias pastas. Execuções que só usam
   componentes embutidos usam o pool de processos normal.
3. **Dados, não instruções.** Arquivos de cenário são referenciados pelo nome; `plugins:` só pode
   citar componentes da área de trabalho; `extends` de um cenário da área de trabalho que usa plugins é recusado;
   textos de plugins e da área de trabalho são marcados com `"untrusted": true`.

**Laços de projeto com LLM.** `vektor llm evolve-scheduler` / `design-reward` ([spec](specs/llm_design.pt.md))
geram código sem cliente MCP; os candidatos passam pela mesma verificação estática e pelo mesmo sandbox em
subprocesso, e nunca são importados pelo processo que executa o laço.

**Risco residual.** O processo filho é executado com o mesmo usuário do SO que o servidor. Um audit hook não é
um sandbox de kernel: um bug em uma extensão C (numpy, scipy) pode contorná-lo, e o código dentro
do sandbox ainda pode ler a instalação do Python e a área de trabalho e gastar o seu orçamento de
CPU/tempo. Se o cliente puder não ser confiável, execute `vektor mcp serve` em um contêiner ou VM, ou
como um usuário sem privilégios e sem acesso aos seus arquivos, e mantenha a área de trabalho sem
segredos.

## Plugins em arquivos de cenário

A mesma regra — *validar um cenário nunca executa código* — vale fora do servidor MCP.
`ScenarioConfig.model_validate` nunca importa as entradas de `plugins:`; `load_scenario` as
importa *antes* da validação conforme `allow_plugins`:

| `allow_plugins` | importa |
|---|---|
| `None` / `"local"` (padrão) | entradas declaradas por um **arquivo** de cenário que sejam nomes de módulo ou arquivos `.py` dentro da pasta desse arquivo (subpastas incluídas) — o layout do `vektor new`, do `vektor new drl-scheduler` e dos tutoriais |
| `True` | toda entrada (arquivos em que você confia; `--allow-plugins` na CLI ou `VEKTORRAN_ALLOW_PLUGINS=1`) |
| `False` | nada (entrada não confiável; o servidor MCP sempre usa isto) |

Entradas que vêm só de um dict, e arquivos fora da pasta do cenário (`../x.py`, caminhos absolutos
em outro lugar), são ignoradas; se, nesse caso, a validação falhar, `PluginNotLoadedError` diz quais
plugins foram ignorados e como habilitá-los. Um arquivo de cenário ao lado de arquivos `.py` é
código, como um script: não execute pastas de cenário de terceiros sem lê-las, ou carregue-as com
`allow_plugins=False`.
