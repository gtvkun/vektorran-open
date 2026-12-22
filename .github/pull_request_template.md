## Summary

What does this PR change and why?

## Type

- [ ] new component (`kind/name`: ...)
- [ ] bug fix
- [ ] engine / CLI / results
- [ ] docs / examples / scenarios
- [ ] calibration data

## Checklist

- [ ] **Clean-room**: written from standards/papers only; no code, identifiers, comments, tables or data copied or
      transliterated from simulators with restrictive licenses (CONTRIBUTING.md §1).
- [ ] Every formula/table cites its source (document, version, section/equation/table) in the docstring and card `references`.
- [ ] Vectorized (no per-UE Python loop in the hot path); random numbers only from the provided `rng`.
- [ ] Parameters have default, bounds, description and unit.
- [ ] `pytest -q -m "not slow"` passes; `vektor test <kind> <name>` passes for new/changed components.
- [ ] `ruff check .` passes; `mkdocs build --strict` passes if docs changed (`python scripts/gen_cards.py` for cards).
- [ ] CHANGELOG.md updated.

I confirm that I have the right to license this contribution under the Apache License 2.0.
