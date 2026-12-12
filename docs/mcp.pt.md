# Servidor MCP (clientes LLM)

O VektorRAN inclui um servidor [Model Context Protocol](https://modelcontextprotocol.io) para
que um cliente LLM (Claude Desktop, Claude Code, assistentes de IDE, ...) possa navegar pelo
catálogo, escrever e validar cenários, rodar estudos com várias sementes e testar componentes
novos. O servidor **nunca chama um LLM por conta própria**: o cliente escreve o YAML/código, e o
servidor o valida e executa dentro de limites.

```bash
pip install "vektorran[mcp]"
vektor mcp serve                      # stdio (padrão)
vektor mcp serve --transport http     # HTTP com streaming em 127.0.0.1:8765
vektor mcp config --workspace ~/vektor-ws   # imprime um trecho de configuração do cliente
```

Funciona com o SDK oficial em Python 1.x (`FastMCP`) e 2.x (`MCPServer`).

## Conectando

**Claude Code** — coloque um `.mcp.json` na raiz do seu projeto (ou rode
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
| `list_scenarios` / `show_scenario` | cenários do catálogo + do workspace, YAML e configuração resolvida |
| `scenario_schema` | JSON Schema de um cenário e uma base sugerida para uma descrição |
| `validate_scenario` | esquema + verificações semânticas (tabela de N_RB) + orçamento de tamanho (+ execução de teste de 10 slots) |
| `create_scenario` | valida e salva `workspace/scenarios/<name>.yaml` |
| `run_scenario` | job assíncrono (`run_id`); `wait=true` bloqueia (com limite) |
| `job_status` / `cancel_job` / `get_results` | controle de jobs; resultados como média ± IC de 95% ou por semente |
| `compare` | escalonadores / variantes nas mesmas sementes (CRN), diferença pareada em relação à primeira |
| `sweep` | grade cartesiana sobre caminhos com pontos, recusada acima de `max_runs_per_call` |
| `scaffold_component` / `write_component` / `test_component` | componente novo no workspace, verificação estática, testes de contrato em subprocesso isolado |
| `get_limits` | limites e computação consumida |

Recursos: `vektorran://catalog`, `vektorran://scenario/{name}`, `vektorran://run/{run_id}/summary`,
`vektorran://docs/{interfaces|architecture|...}`, `vektorran://specs/{name}`.
Prompts: `compare-schedulers`, `explain-result`.

## Salvaguardas

* **Só o workspace**: arquivos só são gravados dentro do workspace (`--workspace`, padrão
  `~/.vektorran/workspace`, ou `$VEKTORRAN_WORKSPACE`); os nomes devem casar com
  `[a-z0-9_-]{1,64}`; cenários são referenciados pelo *nome* no catálogo/workspace, nunca por
  caminho; `plugins:` só pode citar componentes do workspace.
* **Orçamento** (`Limits`): slots por execução (10⁶), UEs (2000) e células (200) por cenário,
  sementes (20), execuções por chamada (50), custo estimado (células·UEs·RBs·slots), segundos de
  simulação por sessão (3600), jobs simultâneos. Ultrapassar um limite devolve
  `error.code = "budget_exceeded"` e não cria nenhum job.
* **Código gerado**: lista de permissões da AST (numpy, scipy, math, typing, dataclasses,
  pydantic, vektorran, ...), sem `open/exec/eval/__import__/getattr`, sem atributos dunder,
  ≤ 400 linhas; os testes de contrato rodam em subprocessos `python -I` com tempo limite,
  sockets desativados e rlimits de CPU/memória em POSIX. Um componente aprovado é *sugerido*
  como `tested`; nunca `validated`.
* **Resultados honestos**: toda comparação informa o número de sementes e o IC, com um aviso de
  "evidência fraca" abaixo de 3 sementes. Toda execução guarda `origin: "mcp"` na sua
  proveniência e a entrada da ferramenta em `runs/<run_id>/job.json`.
* Textos de plugins de terceiros ou do workspace são marcados com `"untrusted": true`.
