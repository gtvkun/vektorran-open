<!-- You can write in English or Brazilian Portuguese. / PT-BR: Você pode escrever em inglês ou em português do Brasil. -->

## Summary

What does this PR change and why? Link the issue it closes (`Closes #...`).

## Type

- [ ] new component (`kind/name`: ...)
- [ ] bug fix
- [ ] engine / CLI / results
- [ ] RL / MCP / GUI
- [ ] docs / examples / scenarios
- [ ] calibration data

## Checklist

- [ ] **Clean-room**: written from standards/papers only; no code, identifiers, comments, tables or data copied or
      transliterated from simulators with restrictive licenses (CONTRIBUTING.md §1).
- [ ] Every formula/table/default cites its source (document, **version**, section/equation/table) in the docstring
      and the card `references` (CONTRIBUTING.md §2).
- [ ] Vectorized (no per-UE Python loop in the hot path); random numbers only from the provided `rng`.
- [ ] Parameters have default, bounds, description and unit.
- [ ] `pytest -q -m "not slow" -n auto` passes; long new tests are marked `@pytest.mark.slow`;
      `vektor test <kind> <name>` passes for new/changed components.
- [ ] `ruff check .` and `ruff format --check .` pass.
- [ ] Docs changed: `python scripts/gen_cards.py && mkdocs build --strict` passes.
- [ ] **Bilingual**: docstrings with a `PT-BR:` paragraph, comments with `# PT:` lines, and both `page.md` and
      `page.pt.md` updated (CONTRIBUTING.md §5).
- [ ] A line was added to the `[Unreleased]` section of CHANGELOG.md.

I confirm that I have the right to license this contribution under the Apache License 2.0 and that I follow the
[Code of Conduct](https://github.com/gtvkun/vektorran-open/blob/main/CODE_OF_CONDUCT.md).
