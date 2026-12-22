# Contributing to VektorRAN

[Português (pt-BR)](CONTRIBUTING.pt-BR.md)

Thank you for helping! Please read this whole page before opening a pull request.

## 1. Clean-room rule (mandatory)

VektorRAN is written **from standards (3GPP/ITU) and the literature only**.

* It is **forbidden** to copy, translate or transliterate code, identifiers, comments,
  numeric tables or data files from simulators with restrictive licenses (or anything
  derived from them). Implement from the
  standard/spec, with this project's own structure (`docs/INTERFACES.md`).
* Code from compatible open-source projects (Apache-2.0, MIT, BSD) may only be used as a
  **dependency**, never copied into this repository.
* **Every formula cites its source** (document, version, section/equation/table) in the
  docstring and in the component card `references`.
* By submitting a contribution you confirm that it complies with this rule and that you
  have the right to license it under Apache-2.0.

## 2. Development setup

```bash
pip install -e .[dev]
pytest -q            # unit + contract tests
ruff check .         # lint (ruff format . to format)
mkdocs serve         # documentation
```

CI runs `pytest` and `ruff check` on Linux and Windows.

## 3. Creating a component

Everything (pathloss, fading, scheduler, traffic, metric, ...) is a **component** of a
*kind*; see the table in `docs/ARCHITECTURE.md` and the Protocols in
`src/vektorran/core/interfaces.py` (array shapes and units are fixed there; summarized
per kind in `docs/INTERFACES.md`).

1. Generate a skeleton derived from an existing catalog entry:

   ```bash
   vektor new scheduler --from proportional_fair --name my_sched --dir .
   ```

   This creates `my_sched/my_sched.py` (class inheriting the base, with its card),
   `my_sched/test_my_sched.py` (contract tests + smoke run) and `my_sched/example.yaml`
   (scenario `extends: minimal` that uses the new component).
2. Implement the methods. Keep everything **vectorized** (NumPy over cells/UEs/RBs; no
   per-UE Python objects in the hot loop). Draw random numbers only from the `rng`
   argument you receive.
3. Declare parameters in the nested `Params` pydantic model: default, `description`,
   bounds (`ge`, `le`, ...) and unit (`json_schema_extra={"unit": "dB"}`).
4. Fill the card: `summary`, `references`, `author`, `examples` (parameter sets that the
   contract tests also run).
5. Run `pytest my_sched/` and `vektor test scheduler my_sched --plugin my_sched/my_sched.py`.
6. To contribute it to the core, move the module into the right subpackage
   (`src/vektorran/mac/` ...), add it to `BUILTIN_MODULES` in `core/registry.py` and to the
   `vektorran.<kind>` entry points in `pyproject.toml`, and add specific unit tests
   (reference values from the cited standard/paper).

External packages can ship components without touching this repository by declaring an
entry point in group `vektorran.<kind>` (value `module:Class` or a module).

## 4. Component status

| status | meaning |
|---|---|
| `experimental` | default; works but not verified |
| `tested` | passes all *required* contract tests of its kind (`vektor test`) and has unit tests |
| `validated` | reproduces reference results (3GPP calibration, paper figures) documented in its card |

## 5. Pull requests

* One topic per PR, with tests. Keep the public interfaces in `core/interfaces.py` stable;
  changes there need an issue/discussion first.
* Code style: ruff (line length 120), type hints, docstrings with units.
* Bilingual code: docstrings are written in English first, followed by a `PT-BR:` paragraph
  with the full Brazilian Portuguese translation; comments are `# English text` followed by
  `# PT: texto`. Identifiers, configuration keys, CLI names and error messages stay in English.
  Use the terms of the [glossary](docs/glossary.md).
* Documentation pages exist in both languages: `page.md` (English) and `page.pt.md`
  (Brazilian Portuguese). Update both when you change one.
* Commit messages in English, imperative mood.
