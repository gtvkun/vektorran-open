# Como publicar uma versão do VektorRAN

[English summary](#release-checklist-english-summary)

Guia do mantenedor para levar uma versão ao **PyPI** (via *Trusted Publishing*, sem token) e obter
um **DOI no Zenodo**. Os workflows já estão prontos no repositório:

| workflow | quando roda | o que faz |
|---|---|---|
| `.github/workflows/ci.yml` | todo push e PR; noturno | lint, testes (núcleo em Linux/Windows/macOS × Python 3.10–3.13), job `full` com todas as extras e cobertura, job `package` (build + `twine check` + teste do wheel num venv limpo), mypy bloqueante (0 erros), testes lentos à noite |
| `.github/workflows/docs.yml` | todo push e PR | `gen_cards.py` + `mkdocs build --strict`; publica no GitHub Pages só a partir da `main` |
| `.github/workflows/release.yml` | push de tag `v*` | confere que a tag bate com a versão do `pyproject.toml`, constrói sdist + wheel, `twine check`, teste rápido do wheel e **publica no PyPI só se a variável `PYPI_PUBLISH` for `true`** |

Enquanto os passos 1 e 2 abaixo não forem feitos, uma tag `v*` apenas constrói e verifica os
pacotes (os arquivos ficam como artefato `dist` da execução). Nada é publicado.

---

## Checklist da v0.1.0

A versão já está em `0.1.0` no `pyproject.toml`, em `src/vektorran/__init__.py` e no
`CITATION.cff`, e o `CHANGELOG.md` tem a seção `[0.1.0] — unreleased`. Falta o que só o
mantenedor pode fazer, nesta ordem:

**A. Configuração do GitHub (uma vez)**

- [ ] *Settings → General → Features*: ligar **Discussions** (os modelos de issue apontam para lá).
- [ ] *Settings → Code security → Private vulnerability reporting*: **Enable** (usado pelo
      `SECURITY.md`).
- [ ] *Settings → Moderation options → Reported content*: permitir relatos de "prior
      contributors" ou de todos (usado pelo `CODE_OF_CONDUCT.md`).
- [ ] *Settings → Environments → New environment* `pypi`, com *Required reviewers* = você e
      *Deployment branches and tags* = só tags `v*` (§1.3).

**B. PyPI Trusted Publisher (uma vez, §1)**

- [ ] Em <https://pypi.org> (com 2FA): *Your account → Publishing → Add a new pending publisher →
      GitHub* com projeto `vektorran`, owner `gtvkun`, repositório `vektorran-open`, workflow
      `release.yml`, environment `pypi`.
- [ ] *(Opcional)* o mesmo no TestPyPI e um ensaio com `0.1.0a1` (ver o fim desta página).
- [ ] *Settings → Secrets and variables → Actions → Variables*: criar `PYPI_PUBLISH` = `true`.

**C. Zenodo (uma vez, §2)**

- [ ] Entrar em <https://zenodo.org> com o GitHub, *Account → GitHub → Sync now* e **ligar a
      chave** de `gtvkun/vektorran-open`. Tem de ser feito **antes** do GitHub Release.
- [ ] *(Opcional)* acrescentar ORCID e afiliação em `CITATION.cff`.

**D. Commit da versão**

- [ ] `CHANGELOG.md`: trocar `unreleased` da seção `[0.1.0]` pela data (`AAAA-MM-DD`); manter a
      seção `[Unreleased]` vazia acima dela.
- [ ] `CITATION.cff`: descomentar `date-released: "AAAA-MM-DD"` com a mesma data.
- [ ] `README.md` e `README.pt-BR.md`: linha de status `0.1.0.dev0` → `0.1.0` e
      `version = {0.1.0}` no BibTeX.
- [ ] Rodar as verificações do §3.3 e esperar o CI da `main` ficar verde.

**E. Tag e publicação**

- [ ] Criar e enviar a tag (tem de ser igual à versão do `pyproject.toml`):

      git tag -a v0.1.0 -m "VektorRAN 0.1.0"
      git push origin v0.1.0

- [ ] *Actions → release*: conferir o job `build` e **aprovar** o job `pypi` (environment `pypi`).
- [ ] Conferir <https://pypi.org/project/vektorran/> e testar `pip install vektorran` num venv
      limpo (`vektor catalog`, `vektor test csi_predictor nn`).
- [ ] Criar o **GitHub Release** a partir da tag `v0.1.0`, título `VektorRAN 0.1.0`, com a seção
      `[0.1.0]` do `CHANGELOG.md` como texto e marcado como *pre-release* (o projeto é pré-alfa):

      gh release create v0.1.0 --title "VektorRAN 0.1.0" --notes-file notas.md --prerelease

**F. Depois que o DOI existir (commit seguinte)**

- [ ] Copiar o **concept DOI** da página do registro no Zenodo.
- [ ] `CITATION.cff`: descomentar `doi: "10.5281/zenodo.XXXXXXX"` com o número (e
      `date-released`, se não foi feito no passo D).
- [ ] `README.md` e `README.pt-BR.md`: descomentar os badges de PyPI e DOI (bloco `<!-- ... -->`
      logo abaixo do logo), trocar `XXXXXXX` e acrescentar `doi = {10.5281/zenodo.XXXXXXX}` ao
      BibTeX.
- [ ] `docs/index.md` e `docs/index.pt.md`: descomentar os mesmos badges e trocar a instalação
      via GitHub por `pip install vektorran`.
- [ ] `docs/release-notes.md` / `.pt.md`: trocar "unreleased" pela data e pôr o link do DOI.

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

---

## Release checklist (English summary)

The steps above, for maintainers who do not read Portuguese:

1. **GitHub settings (once):** enable Discussions, *Private vulnerability reporting* and
   *Reported content*; create the `pypi` environment (required reviewer, tags `v*` only).
2. **PyPI (once):** add a *pending trusted publisher* for project `vektorran`, owner `gtvkun`,
   repository `vektorran-open`, workflow `release.yml`, environment `pypi`; then set the
   repository variable `PYPI_PUBLISH=true`.
3. **Zenodo (once, before the GitHub release):** log in with GitHub and switch on the
   `gtvkun/vektorran-open` repository.
4. **Version commit:** date the `[0.1.0]` section of `CHANGELOG.md`, uncomment `date-released` in
   `CITATION.cff`, update the README status line and BibTeX `version`; wait for green CI.
5. **Tag:** `git tag -a v0.1.0 -m "VektorRAN 0.1.0" && git push origin v0.1.0`; approve the
   `pypi` job of the `release` workflow; check `pip install vektorran` in a clean venv.
6. **GitHub release** from the tag (pre-release), notes = the `[0.1.0]` section of the changelog.
   This triggers the Zenodo DOI.
7. **After the DOI exists:** uncomment `doi` in `CITATION.cff`, the PyPI / DOI badges in both
   READMEs and in `docs/index*.md`, and add the DOI to the BibTeX.
