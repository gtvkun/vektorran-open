# Contributing to VektorRAN

[Português (pt-BR)](CONTRIBUTING.pt-BR.md)

Thank you for helping! VektorRAN is a **work in progress** (pre-alpha), so bug reports, standards
checks, new components and calibration data are all very welcome. Please read this whole page
before opening a pull request. Everyone taking part follows the
[Code of Conduct](CODE_OF_CONDUCT.md).

* Questions and study ideas: [Discussions](https://github.com/gtvkun/vektorran-open/discussions).
* Bugs, wrong numbers, standards mismatches, new components:
  [issues](https://github.com/gtvkun/vektorran-open/issues/new/choose) (there is a template for each).
* Security problems: **do not open a public issue**; see [SECURITY.md](SECURITY.md).

## 1. Clean-room rule (mandatory)

VektorRAN is written **from standards (3GPP/ITU) and the literature only**.

* It is **forbidden** to copy, translate or transliterate code, identifiers, comments,
  numeric tables or data files from simulators with restrictive licenses (or anything
  derived from them), and to work with such code open side by side while you write.
  Implement from the standard/spec, with this project's own structure (`docs/INTERFACES.md`).
* Code from compatible open-source projects (Apache-2.0, MIT, BSD) may only be used as a
  **dependency**, never copied into this repository.
* By submitting a contribution you confirm that it complies with this rule and that you
  have the right to license it under Apache-2.0.

## 2. Cite your sources

**Every formula, table and default value cites its source** in the docstring and in the
component card `references`:

* 3GPP / ITU documents with number, **version** and location, for example
  `3GPP TS 38.214 V17.5.0, Table 5.2.2.1-2` or `3GPP TR 38.901 V17.0.0, §7.4.1, Table 7.4.1-1`;
  TDocs with their number and meeting (`R1-165974, RAN1#85`);
* papers with authors, title, venue, year and the equation or figure number.

Values that are not confirmed yet are listed in the FAQ as *to be confirmed*; if you confirm or
correct one, use the *Standards conformance* issue template. Do not paste large parts of
copyrighted documents: a short quote and the precise location are enough.

## 3. Development setup

Python ≥ 3.10.

```bash
git clone https://github.com/gtvkun/vektorran-open && cd vektorran-open
pip install -e ".[dev]"            # light core; ".[dev,all]" for every extra (RL, GUI, MCP, ONNX, ...)
```

Before opening a pull request, run what CI runs:

```bash
ruff check . && ruff format --check .           # lint and format (ruff format . to fix)
pytest -q -m "not slow" -n auto                 # unit + contract tests (pytest-xdist)
pytest -q -m slow                               # long tests (> ~10 s); CI runs them nightly
python scripts/gen_cards.py && mkdocs build --strict   # catalog pages + documentation
```

* The `slow` marker (`pyproject.toml`) marks tests that take more than about 10 s; mark new long
  tests with `@pytest.mark.slow`.
* Tests that need an optional extra skip themselves when the extra is missing; CI installs every
  extra in its `full` job, so install `.[dev,all]` if you touch RL, GUI, MCP or ONNX code.
* `mkdocs serve` shows the site at <http://127.0.0.1:8000> (Portuguese at `/pt/`).
* CI also builds the wheel and tests it in a clean virtual environment (`python -m build &&
  twine check --strict dist/*`).

## 4. Contributing a component or a plugin

Everything (pathloss, fading, scheduler, traffic, metric, observation, reward, ...) is a
**component** of a *kind*; see the table in `docs/ARCHITECTURE.md` and the Protocols in
`src/vektorran/core/interfaces.py` (array shapes and units are fixed there; summarized
per kind in `docs/INTERFACES.md`). Each kind has **contract tests** that every component of that
kind must pass.

1. Generate a skeleton derived from an existing catalog entry:

   ```bash
   vektor new scheduler --from proportional_fair --name my_sched --dir .
   vektor new scenario --from 3gpp_uma --name my_study --set mac.scheduler=mlwdf
   vektor new drl-scheduler my_ddpg            # DRL project: observation, reward, action, agent
   ```

   `vektor new <kind>` creates `my_sched/my_sched.py` (class inheriting the base, with its
   card), `my_sched/test_my_sched.py` (contract tests + smoke run) and `my_sched/example.yaml`
   (scenario `extends: minimal` that uses the new component).
2. Implement the methods. Keep everything **vectorized** (NumPy over cells/UEs/RBs; no
   per-UE Python objects in the hot loop). Draw random numbers only from the `rng`
   argument you receive.
3. Declare parameters in the nested `Params` pydantic model: default, `description`,
   bounds (`ge`, `le`, ...) and unit (`json_schema_extra={"unit": "dB"}`).
4. Fill the card: `summary`, `references` (§2), `author`, `examples` (parameter sets that the
   contract tests also run).
5. Check the contracts: `pytest my_sched/` and
   `vektor test scheduler my_sched --plugin my_sched/my_sched.py`.
6. Choose where it lives:
   * **Plugin package (recommended for new research models).** Publish your own package and
     declare an entry point in group `vektorran.<kind>` (value `module:Class` or a module); see
     `docs/howto/plugins.md` and `examples/plugin_package/`. No change to this repository is needed.
   * **Core catalog.** Move the module into the right subpackage (`src/vektorran/mac/` ...); the
     `@register` decorator is the only declaration. Add specific unit tests (reference values
     from the cited standard/paper) and run `python scripts/gen_cards.py`, which updates the
     built-in index `src/vektorran/core/_builtin_index.py` and regenerates the catalog pages. Open a *New
     component* issue first for anything large.

### Component status

| status | meaning |
|---|---|
| `experimental` | default; works but not verified |
| `tested` | passes all *required* contract tests of its kind (`vektor test`) and has unit tests |
| `validated` | reproduces reference results (3GPP calibration, paper figures) documented in its card |

## 5. Bilingual rule (English + Brazilian Portuguese)

* **Docstrings** are written in English first, followed by a `PT-BR:` paragraph with the full
  Brazilian Portuguese translation.
* **Comments** are `# English text` followed by `# PT: texto`.
* Identifiers, configuration keys, CLI names and error messages stay in English.
* **Documentation pages** exist in both languages: `page.md` (English) and `page.pt.md`
  (Brazilian Portuguese). Update both when you change one, and register new pages in the `nav`
  of `mkdocs.yml`.
* Use the terms of the [glossary](docs/glossary.md).

## 6. Pull requests

* One topic per PR, with tests. Keep the public interfaces in `core/interfaces.py` stable;
  changes there need an issue/discussion first.
* Code style: ruff (line length 120), type hints, docstrings with units.
* Add a line to the `[Unreleased]` section of [CHANGELOG.md](CHANGELOG.md).
* Commit messages in English, imperative mood.
* The PR template has the checklist; a maintainer reviews every PR before it is merged.
