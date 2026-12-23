# Security policy

[Português (pt-BR)](#política-de-segurança-pt-br)

VektorRAN is a research simulator and a **work in progress** (pre-alpha). It runs locally and has
no network service of its own, except the optional MCP server (`vektor mcp serve`, extra `[mcp]`),
which accepts tool calls from an LLM client and can run code that the LLM wrote.

## Supported versions

| version | security fixes |
|---|---|
| latest `0.x` release | yes |
| `main` branch | yes (fixed first here) |
| older releases | no; please upgrade |

## Reporting a vulnerability

**Please do not report security problems in public issues, discussions or pull requests.**

Use GitHub's **private vulnerability reporting**:

1. go to the [Security tab](https://github.com/gtvkun/vektorran-open/security) of the repository;
2. click **Report a vulnerability**
   ([direct link](https://github.com/gtvkun/vektorran-open/security/advisories/new));
3. describe the problem, the affected version or commit, and how to reproduce it (a minimal
   scenario, MCP tool call or component file is ideal).

The report is visible only to you and the maintainers. We aim to acknowledge it within 7 days and
to agree on a fix and a disclosure date with you. Credit is given in the advisory unless you prefer
otherwise.

## What is in scope

* **MCP server**: escapes from the workspace, from the subprocess sandbox or from the budgets;
  generated component code that runs in the server process; secrets leaking to sandboxed code;
  prompt-injection paths that make the server act on files outside the workspace.
  The design and its known limits are in the threat model:
  [docs/mcp.md § Threat model](https://gtvkun.github.io/vektorran-open/mcp/#threat-model) and the
  spec [docs/specs/llm_mcp.md](https://gtvkun.github.io/vektorran-open/specs/llm_mcp/).
* **Loading untrusted files**: scenario YAML, plugins, checkpoints or datasets that execute code
  where the documentation says they do not.
* **Packaging and release**: problems in the published wheel or in the release workflow.

The *residual risks* already documented in the threat model (for example, that the sandbox child
runs as the same OS user) are known limitations, not vulnerabilities; reports that show a practical
way to exploit them are still welcome. Plugins you install yourself (`pip install`, entry points,
`plugins:` in your own scenarios) run with your permissions by design, like any Python package.

## Hardening advice

If the MCP client may be untrusted, run `vektor mcp serve` in a container or VM, or as an
unprivileged user without access to your files, and keep the workspace free of secrets. Load
checkpoints and datasets only from sources you trust.

---

## Política de segurança (pt-BR)

O VektorRAN é um simulador de pesquisa e ainda está **em desenvolvimento** (pré-alfa). Ele roda
localmente e não tem serviço de rede próprio, exceto o servidor MCP opcional (`vektor mcp serve`,
extra `[mcp]`), que recebe chamadas de ferramentas de um cliente LLM e pode executar código escrito
pelo LLM.

### Versões atendidas

| versão | correções de segurança |
|---|---|
| última versão `0.x` | sim |
| branch `main` | sim (corrigida primeiro) |
| versões antigas | não; atualize |

### Como relatar uma vulnerabilidade

**Não relate problemas de segurança em issues, discussões ou pull requests públicos.**

Use o **relato privado de vulnerabilidades** do GitHub:

1. abra a [aba Security](https://github.com/gtvkun/vektorran-open/security) do repositório;
2. clique em **Report a vulnerability**
   ([link direto](https://github.com/gtvkun/vektorran-open/security/advisories/new));
3. descreva o problema, a versão ou o commit afetado e como reproduzi-lo (um cenário mínimo, uma
   chamada de ferramenta MCP ou um arquivo de componente é o ideal).

O relato fica visível só para você e para os mantenedores. Procuramos responder em até 7 dias e
combinar com você a correção e a data de divulgação. O crédito aparece no aviso de segurança, a
menos que você prefira o contrário.

### O que está no escopo

* **Servidor MCP**: fugas do workspace, do sandbox em subprocesso ou dos limites de orçamento;
  código de componente gerado que roda no processo do servidor; vazamento de segredos para o
  código no sandbox; caminhos de prompt injection que façam o servidor agir sobre arquivos fora do
  workspace. O projeto e seus limites conhecidos estão no modelo de ameaça:
  [docs/mcp.pt.md § Modelo de ameaça](https://gtvkun.github.io/vektorran-open/pt/mcp/#modelo-de-ameaca)
  e a spec [docs/specs/llm_mcp.pt.md](https://gtvkun.github.io/vektorran-open/pt/specs/llm_mcp/).
* **Carregamento de arquivos não confiáveis**: YAML de cenário, plugins, checkpoints ou datasets
  que executem código onde a documentação diz que não executam.
* **Empacotamento e release**: problemas no wheel publicado ou no workflow de release.

Os *riscos residuais* já documentados no modelo de ameaça (por exemplo, o processo filho do
sandbox roda com o mesmo usuário do sistema) são limitações conhecidas, não vulnerabilidades;
relatos que mostrem um jeito prático de explorá-los continuam bem-vindos. Plugins que você mesmo
instala (`pip install`, entry points, `plugins:` nos seus cenários) rodam com as suas permissões,
por projeto, como qualquer pacote Python.

### Recomendações

Se o cliente MCP puder não ser confiável, rode `vektor mcp serve` num contêiner ou VM, ou com um
usuário sem privilégios e sem acesso aos seus arquivos, e não guarde segredos no workspace.
Carregue checkpoints e datasets só de fontes confiáveis.
