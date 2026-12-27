# Tutorial 9 — Assistentes LLM e o servidor MCP

O VektorRAN expõe seu catálogo, seus cenários e seu executor de estudos como ferramentas de um
servidor [Model Context Protocol](https://modelcontextprotocol.io). Um cliente LLM (Claude
Code, Claude Desktop, um assistente de IDE, um arcabouço de agentes) pode então navegar pelos
componentes, escrever e validar cenários, executar estudos com várias sementes e testar
componentes novos. O servidor **nunca chama um LLM por conta própria**: o cliente escreve o
YAML ou o código, e o servidor o valida e executa dentro de limites. A referência das
ferramentas está em [Servidor MCP](../mcp.pt.md).

## 1. Instale e conecte

```bash
pip install "vektorran[mcp]"
vektor mcp config --workspace ~/vektor-ws    # imprime o trecho de configuração abaixo
```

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

* **Claude Code**: salve como `.mcp.json` na raiz do seu projeto, ou execute
  `claude mcp add vektorran -- vektor mcp serve --workspace ~/vektor-ws`. Confira com `/mcp`.
* **Claude Desktop**: adicione a entrada `mcpServers` ao `claude_desktop_config.json`
  (Settings → Developer → Edit config) e reinicie o aplicativo. Se `vektor` não estiver no
  `PATH` do aplicativo, use
  `"command": "/path/to/python", "args": ["-m", "vektorran", "mcp", "serve"]`.

`vektor mcp serve --transport http` serve HTTP com streaming em `127.0.0.1:8765` para clientes
que não iniciam processos.

## 2. Uma sessão de exemplo

> **Você:** Compare PF e M-LWDF no `qos_mix` com 5 sementes. Algum é melhor?

Um bom cliente faz, nesta ordem:

1. `show_scenario(name="qos_mix")`: 57 células, 285 UEs, mistura VoIP / vídeo / FTP3, M-LWDF.
2. `get_limits()`: 10 execuções de 1000 slots cabem no orçamento.
3. `compare(scenario="qos_mix", schedulers=["pf", "mlwdf"], seeds=5, slots=1000)`: os apelidos
   são resolvidos pelo registro (`pf` → `proportional_fair`); as duas variantes são executadas nas
   sementes 1–5 (números aleatórios comuns). Em um notebook com 4 processos de trabalho isso
   levou 160 s.
4. Ele responde a partir do bloco `results` devolvido (média, IC de 95 % de Student-t,
   diferença pareada em relação à primeira variante):

| métrica | PF | M-LWDF | diferença pareada (M-LWDF − PF) |
|---|---|---|---|
| vazão média da célula [Mbit/s] | 2.408 ± 0.755 | 2.408 ± 0.755 | +0.0004 ± 0.0009 |
| vazão média por UE [Mbit/s] | 0.482 ± 0.151 | 0.482 ± 0.151 | +0.0001 ± 0.0002 |

> **Assistente:** Com 5 sementes, todas as diferenças pareadas estão dentro dos seus ICs: não há
> evidência de que um escalonador seja melhor nessas métricas de vazão. A carga do `qos_mix` é
> limitada pelo tráfego (a maioria dos UEs esvazia o buffer), então as regras raramente
> divergem; métricas de atraso dos grupos de tempo real ou uma carga maior
> (`traffic.params...`) os separariam.

Esse último passo é essencial: as ferramentas devolvem o número de sementes e os ICs, e o prompt
`compare-schedulers` pede ao cliente que diga explicitamente quando os ICs se sobrepõem.

Outros pedidos possíveis:

* *"Crie um cenário como o `3gpp_umi` com 20 UEs por setor em 28 GHz e valide-o"*:
  `scenario_schema` → `validate_scenario(yaml, dry_run=true)` → `create_scenario("umi_28ghz", yaml)`;
  o cenário passa a ser usável pelo nome em `run_scenario` / `compare`.
* *"Proponha uma variante do PF que reforce UEs com grande atraso HOL, teste-a e compare-a"*:
  `scaffold_component("scheduler", "proportional_fair", "pf_hol")` → editar →
  `write_component("pf_hol", source)` → `test_component("scheduler", "pf_hol")` (testes de
  contrato em sandbox) → `compare(..., variants={"pf": {...}, "pf_hol": {"mac.scheduler": "pf_hol"}})`.
  Repetir esse ciclo é uma busca guiada por LLM sobre métricas de escalonamento.
* *"Varra 5, 10, 20 UEs por setor para PF e RR"*: `sweep(grid={"mac.scheduler": ["pf", "rr"],
  "deployment.params.ue_per_cell": [5, 10, 20]}, seeds=3)`.

## 3. Salvaguardas

* **Só o workspace.** Arquivos só são gravados dentro do workspace; os nomes devem corresponder ao padrão
  `[a-z0-9_-]{1,64}`; cenários são referenciados pelo nome no catálogo/workspace, nunca por
  caminho; um cenário do workspace não pode encobrir um do catálogo.
* **Orçamento.** Slots por execução, UEs e células por cenário, sementes, execuções por
  chamada, custo estimado e segundos de simulação por sessão são limitados (`get_limits`).
  Ultrapassar um limite devolve `error.code = "budget_exceeded"` e não cria nenhum job.
* **Código gerado.** Componentes escritos pelo cliente passam por uma lista de permissões da
  AST (sem acesso a arquivos, processos ou rede, sem `exec`/`eval`) e têm seus testes de
  contrato executados em um subprocesso isolado com tempo limite. Um componente aprovado é *sugerido* como
  `tested`, nunca `validated`.
* **Resultados honestos.** Todo resultado traz as sementes e os ICs e avisa abaixo de 3
  sementes; toda execução guarda `origin: "mcp"` e a entrada da ferramenta na sua proveniência,
  então um estudo feito por um LLM pode ser auditado e repetido.
* Textos de plugins de terceiros ou do workspace são marcados com `"untrusted": true`.

## 4. O mesmo estudo sem LLM

Toda ferramenta MCP corresponde a algo que você pode fazer à mão, então um estudo conduzido por
LLM sempre pode ser reproduzido pela CLI:

| Ferramenta MCP (veja [Servidor MCP](../mcp.pt.md)) | Equivalente na CLI / Python |
|---|---|
| `list_catalog` / `show_component` | `vektor catalog`, `vektor show <kind> <name>` |
| `show_scenario` (resolvido) | `vektor run <scenario> --show-config` |
| `run_scenario` | `vektor run <scenario> --seeds N --out DIR` |
| `compare` | `vektor compare --scenario qos_mix --schedulers pf,mlwdf --seeds 5` |
| `sweep` | `vektor sweep --scenario ... --grid path=v1,v2` |
| `scaffold_component` / `test_component` | `vektor new scheduler --from proportional_fair --name pf_hol`, `vektor test <kind> <name> --plugin file.py` |

## Veja também

`docs/specs/llm_mcp.md`: a especificação das ferramentas, o fluxo de cenário a partir de texto, os
ciclos de busca guiada por LLM e as salvaguardas.

[Tutorial 15](15-llm-design.pt.md): o LLM escreve o próprio código — métricas de escalonamento evoluídas
(`vektor llm evolve-scheduler`) e termos de recompensa DRL (`vektor llm design-reward`), executados no mesmo
sandbox ([spec](../specs/llm_design.pt.md)).
