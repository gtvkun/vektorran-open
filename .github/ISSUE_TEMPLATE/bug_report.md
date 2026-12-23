---
name: Bug report
about: "Something crashes, gives wrong numbers or does not match the documentation / PT-BR: algo trava, dá números errados ou não bate com a documentação"
title: "[bug] "
labels: bug
---

<!-- You can write in English or Brazilian Portuguese. / PT-BR: Você pode escrever em inglês ou em português do Brasil. -->

**What happened**
A clear description. Wrong numbers are bugs too: say what you expected and why (cite the standard or paper if relevant).

**How to reproduce**
Minimal scenario YAML (use `extends:` from a catalog scenario) and command or Python snippet:

```yaml
extends: minimal
```

```bash
vektor run my.yaml --slots 50 --seed 1
```

**Provenance**
Attach `provenance.json` of the run, or paste: `vektorran_version`, `git.commit`, `python`, `numpy`, `platform`
(`python -c "import vektorran, numpy, sys; print(vektorran.__version__, numpy.__version__, sys.version)"`).

**Traceback / output**

```text
```
