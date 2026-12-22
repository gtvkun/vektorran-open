# Como publicar uma versão do VektorRAN

Guia do mantenedor para levar uma versão ao **PyPI** (via *Trusted Publishing*, sem token) e obter
um **DOI no Zenodo**. Os workflows já estão prontos no repositório:

| workflow | quando roda | o que faz |
|---|---|---|
| `.github/workflows/ci.yml` | todo push e PR; noturno | lint, testes (núcleo em Linux/Windows/macOS × Python 3.10–3.13), job `full` com todas as extras e cobertura, job `package` (build + `twine check` + teste do wheel num venv limpo), mypy informativo, testes lentos à noite |
| `.github/workflows/docs.yml` | todo push e PR | `gen_cards.py` + `mkdocs build --strict`; publica no GitHub Pages só a partir da `main` |
| `.github/workflows/release.yml` | push de tag `v*` | confere que a tag bate com a versão do `pyproject.toml`, constrói sdist + wheel, `twine check`, teste rápido do wheel e **publica no PyPI só se a variável `PYPI_PUBLISH` for `true`** |

Enquanto os passos 1 e 2 abaixo não forem feitos, uma tag `v*` apenas constrói e verifica os
pacotes (os arquivos ficam como artefato `dist` da execução). Nada é publicado.

---

## 1. Configurar o PyPI (uma única vez)

O *Trusted Publishing* deixa o GitHub Actions publicar usando um token OIDC de curta duração, sem
guardar senha nem API token no repositório.

1. Crie uma conta em <https://pypi.org> (e, se quiser ensaiar antes, em <https://test.pypi.org>),
   com autenticação em dois fatores.
2. Como o projeto `vektorran` ainda não existe no PyPI, cadastre um **"pending publisher"**:
   *Your account → Publishing → Add a new pending publisher → GitHub*, com:
   - **PyPI Project Name:** `vektorran`
   - **Owner:** `gtvkun`
   - **Repository name:** `vektorran-open`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`

   (Se o projeto já existir, o caminho é *Your projects → vektorran → Manage → Publishing*.)
3. No GitHub, crie o *environment* `pypi`: *Settings → Environments → New environment → `pypi`*.
   Recomendado: em *Deployment branches and tags*, permitir só tags `v*`, e marcar
   *Required reviewers* com o seu usuário (assim cada publicação pede um clique de aprovação).
4. Ligue a publicação: *Settings → Secrets and variables → Actions → Variables → New repository
   variable*, nome `PYPI_PUBLISH`, valor `true`.

Para desligar a publicação depois, basta mudar `PYPI_PUBLISH` para `false` (ou apagá-la).

> O `pending publisher` vira um publisher normal na primeira publicação bem-sucedida. O nome
> `vektorran` só fica reservado depois disso; até lá outra pessoa pode registrá-lo.

## 2. Configurar o Zenodo para o DOI (uma única vez)

O Zenodo arquiva cada **GitHub Release** (não basta a tag) e atribui um DOI a ela, além de um
*concept DOI* que sempre aponta para a versão mais recente.

1. Entre em <https://zenodo.org> com a conta do GitHub (*Log in → GitHub*).
2. Em *Account → GitHub*, clique em *Sync now* e ligue a chave do repositório
   `gtvkun/vektorran-open`.
3. O Zenodo lê o `CITATION.cff` (título, autores, licença, palavras-chave) para preencher os
   metadados. Antes do primeiro release, se quiser, acrescente em `CITATION.cff` o ORCID
   (`orcid: "https://orcid.org/0000-..."`) e a afiliação (`affiliation: "..."`) do autor.
4. Depois do primeiro release (passo 3), copie o **concept DOI** da página do registro no
   Zenodo e:
   - em `CITATION.cff`, descomente e preencha `doi:` (ou use `identifiers:`);
   - no `README.md` e no `README.pt-BR.md`, descomente os badges de PyPI e DOI (bloco
     `<!-- ... -->` logo abaixo do logo) e troque `XXXXXXX` pelo número;
   - acrescente `doi = {10.5281/zenodo.XXXXXXX}` ao BibTeX dos dois READMEs.

## 3. Lançar uma versão

1. Escolha a versão (PEP 440), por exemplo `0.1.0` ou `0.1.0a1` para um alfa.
2. Atualize, num mesmo commit na `main`:
   - `pyproject.toml` → `version = "0.1.0"`;
   - `CITATION.cff` → `version: "0.1.0"` e `date-released: "AAAA-MM-DD"` (descomentar);
   - `CHANGELOG.md` → troque `unreleased` pela data e abra uma nova seção `unreleased`;
   - BibTeX dos READMEs → `version = {0.1.0}`.
3. Confira localmente:

   ```bash
   pip install -e ".[dev]"
   ruff check . && ruff format --check .
   pytest -q -m "not slow" -n auto
   python scripts/gen_cards.py && mkdocs build --strict
   python -m build && twine check --strict dist/*
   ```

4. Espere o CI da `main` ficar verde.
5. Crie e envie a tag (o prefixo `v` é obrigatório e o número tem de ser igual ao do
   `pyproject.toml`, senão o `release.yml` falha de propósito):

   ```bash
   git tag -a v0.1.0 -m "VektorRAN 0.1.0"
   git push origin v0.1.0
   ```

6. Acompanhe *Actions → release*. Com `PYPI_PUBLISH=true` e o environment `pypi` com revisor,
   aprove o job `pypi`. O pacote aparece em <https://pypi.org/project/vektorran/>.
7. Crie o **GitHub Release** a partir da tag (é isso que dispara o Zenodo):
   *Releases → Draft a new release → tag `v0.1.0`*, título `VektorRAN 0.1.0`, cole a seção do
   `CHANGELOG.md` e publique. Pela linha de comando:

   ```bash
   gh release create v0.1.0 --title "VektorRAN 0.1.0" --notes-file notas.md
   ```

8. Em poucos minutos o Zenodo cria o DOI. Faça o passo 2.4 (badges e DOI) num commit seguinte.
9. Teste a instalação limpa: `pip install vektorran` num venv novo e rode
   `vektor catalog` e `vektor test csi_predictor nn`.

## Ensaio no TestPyPI (opcional)

Para ensaiar sem tocar no PyPI real, cadastre o mesmo *pending publisher* em
<https://test.pypi.org> (environment `testpypi`), crie o environment `testpypi` no GitHub e, numa
cópia do job `pypi` do `release.yml`, use:

```yaml
      - uses: pypa/gh-action-pypi-publish@release/v1
        with:
          repository-url: https://test.pypi.org/legacy/
```

Uma versão publicada no PyPI **não pode ser substituída** (só "yanked"); por isso vale ensaiar
com uma versão de pré-lançamento (`0.1.0a1`) antes da `0.1.0`.
