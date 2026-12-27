# Como contribuir com o VektorRAN

[English](CONTRIBUTING.md)

Obrigado pela ajuda! O VektorRAN ainda está **em desenvolvimento** (pré-alfa), portanto relatos de
bugs, verificações de conformidade com as normas, componentes novos e dados de calibração são todos muito
bem-vindos. Leia esta página inteira antes de abrir um pull request. Todas as pessoas que
participam seguem o [Código de Conduta](CODE_OF_CONDUCT.pt-BR.md).

* Dúvidas e ideias de estudos: [Discussions](https://github.com/gtvkun/vektorran-open/discussions).
* Bugs, números errados, divergências com as normas, componentes novos:
  [issues](https://github.com/gtvkun/vektorran-open/issues/new/choose) (há um modelo para cada caso).
* Problemas de segurança: **não abra uma issue pública**; veja o [SECURITY.md](SECURITY.md).

## 1. Regra de clean-room (obrigatória)

O VektorRAN é escrito **somente a partir de normas (3GPP/ITU) e da literatura**.

* É **proibido** copiar, traduzir ou transliterar código, identificadores, comentários,
  tabelas numéricas ou arquivos de dados de simuladores com licenças restritivas (ou de
  qualquer coisa derivada deles), e também consultar esse código lado a lado durante a
  escrita. Implemente a partir da norma/especificação, com a estrutura própria deste
  projeto (`docs/INTERFACES.md`).
* Código de projetos de código aberto compatíveis (Apache-2.0, MIT, BSD) só pode ser usado como
  **dependência**, nunca copiado para este repositório.
* Ao enviar uma contribuição, você confirma que ela cumpre esta regra e que você tem o direito
  de licenciá-la sob Apache-2.0.

## 2. Cite as fontes

**Toda fórmula, tabela e valor padrão cita sua fonte** na docstring e nas `references` da ficha
do componente:

* documentos 3GPP / ITU com número, **versão** e localização, por exemplo
  `3GPP TS 38.214 V17.5.0, Table 5.2.2.1-2` ou `3GPP TR 38.901 V17.0.0, §7.4.1, Table 7.4.1-1`;
  TDocs com o número e a reunião (`R1-165974, RAN1#85`);
* artigos com autores, título, veículo, ano e o número da equação ou da figura.

Os valores ainda não confirmados estão listados no FAQ como *a confirmar*; se você confirmar ou
corrigir algum, use o modelo de issue *Standards conformance*. Não cole trechos grandes de
documentos protegidos por direitos autorais: uma citação curta e a localização exata bastam.

## 3. Ambiente de desenvolvimento

Python ≥ 3.10.

```bash
git clone https://github.com/gtvkun/vektorran-open && cd vektorran-open
pip install -e ".[dev]"            # núcleo leve; ".[dev,all]" para todas as extras (RL, GUI, MCP, ONNX, ...)
```

Antes de abrir um pull request, execute as mesmas verificações da CI:

```bash
ruff check . && ruff format --check .           # lint e formatação (ruff format . corrige)
pytest -q -m "not slow" -n auto                 # testes unitários + de contrato (pytest-xdist)
pytest -q -m slow                               # testes longos (> ~10 s); a CI os executa à noite
python scripts/gen_cards.py && mkdocs build --strict   # páginas do catálogo + documentação
```

* O marcador `slow` (`pyproject.toml`) indica testes que levam mais de uns 10 s; marque testes
  longos novos com `@pytest.mark.slow`.
* Testes que dependem de uma extra opcional são ignorados quando ela não está instalada; a CI instala
  todas as extras no job `full`, então instale `.[dev,all]` se alterar código de RL, GUI, MCP
  ou ONNX.
* `mkdocs serve` mostra o site em <http://127.0.0.1:8000> (português em `/pt/`).
* A CI também constrói o wheel e o testa num ambiente virtual limpo (`python -m build &&
  twine check --strict dist/*`).

## 4. Como contribuir com um componente ou plugin

Tudo (perda de percurso, desvanecimento, escalonador, tráfego, métrica, observação,
recompensa, ...) é um **componente** de um *tipo* (kind); veja a tabela em
`docs/ARCHITECTURE.md` e os protocolos (Protocols) em `src/vektorran/core/interfaces/` (formatos de arrays
e unidades são fixados ali; resumidos por tipo em `docs/INTERFACES.md`). Cada tipo tem **testes
de contrato** que todo componente daquele tipo precisa passar.

1. Gere um esqueleto derivado de um item existente do catálogo:

   ```bash
   vektor new scheduler --from proportional_fair --name meu_escalonador --dir .
   vektor new scenario --from 3gpp_uma --name meu_estudo --set mac.scheduler=mlwdf
   vektor new drl-scheduler meu_ddpg           # projeto DRL: observação, recompensa, ação, agente
   ```

   `vektor new <kind>` cria `meu_escalonador/meu_escalonador.py` (classe que herda da base, com
   sua ficha), `meu_escalonador/test_meu_escalonador.py` (testes de contrato + teste rápido
   de execução (smoke test)) e `meu_escalonador/example.yaml` (cenário com `extends: minimal` que usa o novo
   componente).
2. Implemente os métodos. Mantenha tudo **vetorizado** (NumPy sobre células/UEs/RBs; nada de
   objetos Python por UE no laço crítico). Gere números aleatórios somente a partir do
   argumento `rng` recebido.
3. Declare os parâmetros no modelo pydantic aninhado `Params`: valor padrão, `description`,
   limites (`ge`, `le`, ...) e unidade (`json_schema_extra={"unit": "dB"}`).
4. Preencha a ficha: `summary`, `references` (§2), `author`, `examples` (conjuntos de parâmetros
   que os testes de contrato também executam).
5. Confira os contratos: `pytest meu_escalonador/` e
   `vektor test scheduler meu_escalonador --plugin meu_escalonador/meu_escalonador.py`.
6. Escolha onde ele vai morar:
   * **Pacote de plugin (recomendado para modelos novos de pesquisa).** Publique seu próprio
     pacote e declare um entry point no grupo `vektorran.<kind>` (valor `module:Class` ou um
     módulo); veja `docs/howto/plugins.pt.md` e `examples/plugin_package/`. Não é preciso mudar
     nada neste repositório.
   * **Catálogo do núcleo.** Mova o módulo para o subpacote certo (`src/vektorran/mac/` ...),
     adicione-o a `BUILTIN_MODULES` em `core/registry.py` e aos entry points `vektorran.<kind>`
     em `pyproject.toml`, acrescente testes unitários específicos (valores de referência da
     norma/artigo citado) e execute `python scripts/gen_cards.py` para regenerar as páginas do
     catálogo. Para mudanças grandes, abra antes uma issue *New component*.

### Status dos componentes

| status | significado |
|---|---|
| `experimental` | padrão; funciona, mas não foi verificado |
| `tested` | passa em todos os testes de contrato *obrigatórios* do seu tipo (`vektor test`) e tem testes unitários |
| `validated` | reproduz resultados de referência (calibração 3GPP, figuras de artigos) documentados na sua ficha |

## 5. Regra bilíngue (inglês + português do Brasil)

* As **docstrings** são escritas primeiro em inglês, seguidas de um parágrafo `PT-BR:` com a
  tradução completa para o português do Brasil.
* Os **comentários** são `# texto em inglês` seguidos de `# PT: texto`.
* Identificadores, chaves de configuração, nomes da CLI e mensagens de erro ficam em inglês.
* As **páginas da documentação** existem nos dois idiomas: `page.md` (inglês) e `page.pt.md`
  (português do Brasil). Atualize as duas quando mudar uma, e registre páginas novas no `nav`
  do `mkdocs.yml`.
* Use os termos do [glossário](docs/glossary.pt.md).

## 6. Pull requests

* Um assunto por PR, acompanhado de testes. Mantenha estáveis as interfaces públicas de
  `core/interfaces/`; mudanças ali exigem antes uma issue/discussão.
* Estilo de código: ruff (linhas de até 120 caracteres), anotações de tipo, docstrings com
  unidades.
* Acrescente uma linha na seção `[Unreleased]` do [CHANGELOG.md](CHANGELOG.md).
* Mensagens de commit em inglês, no modo imperativo.
* O modelo de PR traz a lista de verificação; um mantenedor revisa todo PR antes do merge.
