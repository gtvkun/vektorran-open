"""Golden KPI regression tests: short fixed-seed runs of catalog scenarios against ``tests/golden/*.json``.

A silent change of the physics or of the MAC (a modcod that is no longer derived, a wrong
interference mask, a HARQ timing shift, ...) moves the summary KPIs of every affected scenario even
when no unit test fails. These tests pin them.

Tolerance (``scripts/update_golden.py``, ``TOLERANCES``):

* ``exact`` (rtol 1e-9): the run has the same numerical fingerprint (OS, CPU model, Python, NumPy,
  BLAS, SIMD level) as the stored values — the simulator is deterministic, so they must match;
* ``portable`` (rtol 0.1, atol 1e-3): any other platform (the CI runs Linux, Windows and macOS on several
  Python/NumPy versions). libm/SIMD/BLAS rounding is ~1e-8 relative, but it flips a few discrete
  decisions (ACK draws near the BLER threshold, MCS choices) in a 30-slot run, which moves the KPIs
  by up to a few percent (observed: 5 % on a tail percentile, macOS/Accelerate vs Windows/OpenBLAS).
  This tier therefore only catches gross regressions; the exact tier on the reference platform
  catches the subtle ones.

The environment variable ``VEKTORRAN_GOLDEN_TIER`` (``exact`` / ``portable``) forces a tier.

When a change of the results is **intentional**, regenerate the files with
``python scripts/update_golden.py`` and commit the JSON diff together with the change. If one
platform differs beyond the portable tolerance although the reference platform passes, add its own
section with ``python scripts/update_golden.py --platform`` on that platform.

PT-BR: Testes de regressão de KPIs golden: execuções curtas, com semente fixa, de cenários do catálogo
contra ``tests/golden/*.json``.

Uma mudança silenciosa da física ou do MAC (um modcod que deixou de ser derivado, uma máscara de
interferência errada, um deslocamento no tempo do HARQ, ...) move os KPIs de resumo de todo cenário
afetado mesmo quando nenhum teste unitário falha. Estes testes os fixam.

Tolerância (``scripts/update_golden.py``, ``TOLERANCES``):

* ``exact`` (rtol 1e-9): a execução tem a mesma impressão digital numérica (SO, modelo da CPU,
  Python, NumPy, BLAS, nível SIMD) dos valores guardados — o simulador é determinístico, então eles
  devem coincidir;
* ``portable`` (rtol 0.1, atol 1e-3): qualquer outra plataforma (a CI é executada em Linux, Windows e macOS em várias
  versões de Python/NumPy). O arredondamento de libm/SIMD/BLAS é ~1e-8 relativo, mas inverte algumas
  decisões discretas (sorteios de ACK perto do limiar da BLER, escolhas de MCS) numa execução de 30
  slots, o que move os KPIs em até alguns por cento (observado: 5 % num percentil de cauda,
  macOS/Accelerate vs Windows/OpenBLAS). Este nível detecta apenas regressões grosseiras; o nível exato na
  plataforma de referência detecta as sutis.

A variável de ambiente ``VEKTORRAN_GOLDEN_TIER`` (``exact`` / ``portable``) força um nível.

Quando uma mudança dos resultados é **intencional**, regenere os arquivos com
``python scripts/update_golden.py`` e faça o commit do diff dos JSON junto com a mudança. Se uma
plataforma difere além da tolerância portável embora a plataforma de referência passe, adicione a
seção dela com ``python scripts/update_golden.py --platform`` nessa plataforma.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "update_golden.py"


def _load_script():  # type: ignore[no-untyped-def]
    """Import ``scripts/update_golden.py`` (not a package) as a module.

    PT-BR: Importa ``scripts/update_golden.py`` (que não é um pacote) como módulo.
    """
    spec = importlib.util.spec_from_file_location("vektorran_update_golden", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


golden = _load_script()

_HOW_TO_UPDATE = (
    "If this change of the results is intentional (physics/MAC change), regenerate the golden files with\n"
    "    python scripts/update_golden.py\n"
    "and commit the tests/golden/*.json diff together with the change. If only this platform differs, run\n"
    "    python scripts/update_golden.py --platform\n"
    "on it instead.\n"
    "PT: Se esta mudança dos resultados é intencional (mudança de física/MAC), regenere os arquivos golden\n"
    "com `python scripts/update_golden.py` e faça o commit do diff de tests/golden/*.json junto com a\n"
    "mudança. Se só esta plataforma difere, rode `python scripts/update_golden.py --platform` nela."
)


def _tier(default: str) -> str:
    """Comparison tier: ``VEKTORRAN_GOLDEN_TIER`` when set, else ``default``.

    PT-BR: Nível de comparação: ``VEKTORRAN_GOLDEN_TIER`` quando definida, senão ``default``.
    """
    forced = os.environ.get("VEKTORRAN_GOLDEN_TIER", "").strip().lower()
    if forced and forced not in golden.TOLERANCES:
        raise ValueError(f"VEKTORRAN_GOLDEN_TIER must be one of {list(golden.TOLERANCES)}, got {forced!r}")
    return forced or default


def test_golden_files_cover_every_scenario():
    """Every golden scenario has a file, with the run length the script uses.

    PT-BR: Todo cenário golden tem um arquivo, com a duração de execução que o script usa.
    """
    missing = [n for n in golden.SCENARIOS if golden.read_record(n) is None]
    assert not missing, f"missing golden files for {missing}.\n{_HOW_TO_UPDATE}"
    for name, n_slots in golden.SCENARIOS.items():
        rec = golden.read_record(name)
        assert rec["scenario"] == name and rec["n_slots"] == n_slots, f"{name}: stale header.\n{_HOW_TO_UPDATE}"
        assert rec["kpis"], f"{name}: no KPIs stored"


@pytest.mark.parametrize("name", list(golden.SCENARIOS))
def test_golden_kpis(name: str):
    """A fresh run of ``name`` reproduces its stored KPIs within the tolerance of the tier.

    PT-BR: Uma execução nova de ``name`` reproduz os KPIs guardados dentro da tolerância do nível.
    """
    rec = golden.read_record(name)
    if rec is None:
        pytest.fail(f"no golden file for {name}.\n{_HOW_TO_UPDATE}")
    expected, tier, source = golden.expected_for(rec, golden.fingerprint())
    tier = _tier(tier)
    rtol, atol = golden.TOLERANCES[tier]
    actual = golden.compute_kpis(name, rec["n_slots"])
    bad = golden.compare(expected, actual, rtol, atol)
    if bad:
        pytest.fail(
            f"golden KPIs of '{name}' changed ({tier} tier, rtol={rtol:g}, compared with {source}, "
            f"generated on {rec.get('generated_with')}; this run: {golden.fingerprint()}):\n  "
            + "\n  ".join(bad)
            + f"\n{_HOW_TO_UPDATE}"
        )


def test_compare_flags_changes_and_missing_keys():
    """The comparison helper itself: tolerance, NaN (``None``) handling and missing keys.

    PT-BR: O próprio auxiliar de comparação: tolerância, tratamento de NaN (``None``) e chaves ausentes.
    """
    exp = {"a": 1.0, "b": None, "c": 2.0}
    assert golden.compare(exp, {"a": 1.0 + 1e-12, "b": None, "c": 2.0}, 1e-9, 0.0) == []
    bad = golden.compare(exp, {"a": 1.001, "b": 0.0}, 1e-9, 0.0)
    assert [s.split(":")[0] for s in bad] == ["a", "b", "c"]
    fp = golden.fingerprint()
    rec = {"generated_with": fp, "kpis": {"a": 1.0}}
    assert golden.expected_for(rec, fp)[1:] == ("exact", "reference")
    other = {**fp, "numpy": "0.0"}
    assert golden.expected_for(rec, other)[1] == "portable"
    rec["platforms"] = {golden.platform_key(other): {"generated_with": other, "kpis": {"a": 2.0}}}
    assert golden.expected_for(rec, other) == ({"a": 2.0}, "exact", f"platforms[{golden.platform_key(other)}]")
