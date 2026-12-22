# Como contribuir com o VektorRAN

[English](CONTRIBUTING.md)

Obrigado pela ajuda! Leia esta página inteira antes de abrir um pull request.

## 1. Regra de clean-room (obrigatória)

O VektorRAN é escrito **somente a partir de normas (3GPP/ITU) e da literatura**.

* É **proibido** copiar, traduzir ou transliterar código, identificadores, comentários,
  tabelas numéricas ou arquivos de dados de simuladores com licenças restritivas (ou de
  qualquer coisa derivada deles). Implemente a partir da norma/especificação, com a estrutura
  própria deste projeto (`docs/INTERFACES.md`).
* Código de projetos de código aberto compatíveis (Apache-2.0, MIT, BSD) só pode ser usado como
  **dependência**, nunca copiado para este repositório.
* **Toda fórmula cita sua fonte** (documento, versão, seção/equação/tabela) na docstring e nas
  `references` da ficha do componente.
* Ao enviar uma contribuição, você confirma que ela cumpre esta regra e que você tem o direito
  de licenciá-la sob Apache-2.0.

## 2. Ambiente de desenvolvimento

```bash
pip install -e .[dev]
pytest -q            # testes unitários + de contrato
ruff check .         # lint (ruff format . para formatar)
mkdocs serve         # documentação
```

A CI roda `pytest` e `ruff check` no Linux e no Windows.

## 3. Criando um componente

Tudo (perda de percurso, desvanecimento, escalonador, tráfego, métrica, ...) é um
**componente** de um *tipo* (kind); veja a tabela em `docs/ARCHITECTURE.md` e os Protocols em
`src/vektorran/core/interfaces.py` (formatos de arrays e unidades são fixados ali; resumidos por
tipo em `docs/INTERFACES.md`).

1. Gere um esqueleto derivado de um item existente do catálogo:

   ```bash
   vektor new scheduler --from proportional_fair --name meu_escalonador --dir .
   ```

   Isso cria `meu_escalonador/meu_escalonador.py` (classe que herda da base, com sua ficha),
   `meu_escalonador/test_meu_escalonador.py` (testes de contrato + execução de fumaça) e
   `meu_escalonador/example.yaml` (cenário com `extends: minimal` que usa o novo componente).
2. Implemente os métodos. Mantenha tudo **vetorizado** (NumPy sobre células/UEs/RBs; nada de
   objetos Python por UE no laço crítico). Sorteie números aleatórios somente do argumento
   `rng` que você recebe.
3. Declare os parâmetros no modelo pydantic aninhado `Params`: valor padrão, `description`,
   limites (`ge`, `le`, ...) e unidade (`json_schema_extra={"unit": "dB"}`).
4. Preencha a ficha: `summary`, `references`, `author`, `examples` (conjuntos de parâmetros que
   os testes de contrato também executam).
5. Rode `pytest meu_escalonador/` e
   `vektor test scheduler meu_escalonador --plugin meu_escalonador/meu_escalonador.py`.
6. Para contribuir com o núcleo, mova o módulo para o subpacote certo
   (`src/vektorran/mac/` ...), adicione-o a `BUILTIN_MODULES` em `core/registry.py` e aos entry
   points `vektorran.<kind>` em `pyproject.toml`, e acrescente testes unitários específicos
   (valores de referência da norma/artigo citado).

Pacotes externos podem fornecer componentes sem mexer neste repositório, declarando um entry
point no grupo `vektorran.<kind>` (valor `module:Class` ou um módulo).

## 4. Status dos componentes

| status | significado |
|---|---|
| `experimental` | padrão; funciona, mas não foi verificado |
| `tested` | passa em todos os testes de contrato *obrigatórios* do seu tipo (`vektor test`) e tem testes unitários |
| `validated` | reproduz resultados de referência (calibração 3GPP, figuras de artigos) documentados na sua ficha |

## 5. Pull requests

* Um assunto por PR, com testes. Mantenha estáveis as interfaces públicas de
  `core/interfaces.py`; mudanças ali exigem antes uma issue/discussão.
* Estilo de código: ruff (linhas de até 120 caracteres), anotações de tipo, docstrings com
  unidades.
* Código bilíngue: as docstrings são escritas primeiro em inglês, seguidas de um parágrafo
  `PT-BR:` com a tradução completa para o português do Brasil; os comentários são
  `# texto em inglês` seguidos de `# PT: texto`. Identificadores, chaves de configuração, nomes
  da CLI e mensagens de erro ficam em inglês. Use os termos do [glossário](docs/glossary.pt.md).
* As páginas da documentação existem nos dois idiomas: `page.md` (inglês) e `page.pt.md`
  (português do Brasil). Atualize as duas quando mudar uma.
* Mensagens de commit em inglês, no modo imperativo.
