"""The reference CSVs in validation/reference/ agree with the constants used by the code.

PT-BR: Os CSVs de referência em validation/reference/ correspondem às constantes usadas pelo código.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "validation" / "reference"
PROVENANCE = ("document", "version", "table_clause", "page", "note")


def _rows(name: str) -> list[dict[str, str]]:
    with open(REF / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_eval():
    spec = importlib.util.spec_from_file_location("imt2020_eval_ref", ROOT / "scripts" / "imt2020_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["imt2020_eval_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load_eval()


def _resolve(path: str):
    """Value of a dotted ``script_field`` (``A.b.c``, ``A.b[0]``) in scripts/imt2020_eval.py.

    PT-BR: Valor de um ``script_field`` pontuado (``A.b.c``, ``A.b[0]``) em scripts/imt2020_eval.py.
    """
    m = re.fullmatch(r"([\w.]+)(?:\[(\d+)\])?", path)
    assert m, path
    parts = m.group(1).split(".")
    obj = getattr(ev, parts[0])
    for p in parts[1:]:
        obj = obj[p] if isinstance(obj, dict) else getattr(obj, p)
    return obj[int(m.group(2))] if m.group(2) is not None else obj


@pytest.mark.parametrize(
    "name",
    [
        "itu_m2412_table5_config_a.csv",
        "itu_m2410_dl_requirements.csv",
        "tr37910_oh1_overhead.csv",
        "tr37910_nr_fdd_results.csv",
        "tr38821_dl_calibration.csv",
    ],
)
def test_every_row_has_provenance(name):
    """Each file has the provenance columns and every row names its document, version and table.

    PT-BR: Cada arquivo tem as colunas de procedência e toda linha dá o documento, a versão e a tabela.
    """
    rows = _rows(name)
    assert rows
    assert set(PROVENANCE) <= set(rows[0])
    for r in rows:
        assert r["document"] and r["version"] and r["table_clause"], r


def test_m2412_values_equal_imt2020_eval_constants():
    """M.2412-0 Table 5 values equal the ``ENVIRONMENTS`` / module constants of scripts/imt2020_eval.py.

    PT-BR: Os valores da Tabela 5 da M.2412-0 são iguais às constantes ``ENVIRONMENTS`` / do módulo de
    scripts/imt2020_eval.py.
    """
    rows = _rows("itu_m2412_table5_config_a.csv")
    checked = [r for r in rows if r["script_field"]]
    assert len(checked) >= 25
    for r in checked:
        assert r["script_field"].split(".")[0] in ("ENVIRONMENTS", "BANDWIDTH_MHZ", "UE_NOISE_FIGURE_DB"), r
        if r["script_field"].startswith("ENVIRONMENTS."):
            assert r["script_field"].split(".")[1] == r["environment"], r
        assert float(_resolve(r["script_field"])) == pytest.approx(float(r["value"])), r
    # every environment of the script is covered / PT: todo ambiente do script é coberto
    assert {r["environment"] for r in rows} == set(ev.ENVIRONMENTS)


def test_m2410_values_equal_requirements():
    """M.2410-0 DL requirements equal ``REQUIREMENTS`` (all six values, nothing extra).

    PT-BR: Os requisitos DL da M.2410-0 são iguais a ``REQUIREMENTS`` (os seis valores, nada a mais).
    """
    rows = _rows("itu_m2410_dl_requirements.csv")
    got: dict[str, list[float]] = {}
    for r in rows:
        assert float(_resolve(r["script_field"])) == pytest.approx(float(r["value"])), r
        got.setdefault(r["environment"], [math.nan, math.nan])
        got[r["environment"]][0 if r["metric"].startswith("avg") else 1] = float(r["value"])
    assert {k: tuple(v) for k, v in got.items()} == ev.REQUIREMENTS


def test_tr37910_oh1_gives_n_re_overhead():
    """168 REs minus the OH1 items of TR 37.910 Tab. B.3.1.1-2, rounded down, is ``N_RE_OVERHEAD``.

    PT-BR: 168 REs menos os itens OH1 da TR 37.910 Tab. B.3.1.1-2, arredondado para baixo, é ``N_RE_OVERHEAD``.
    """
    rows = _rows("tr37910_oh1_overhead.csv")
    assert {r["item"] for r in rows} == {"pdcch", "dmrs", "trs", "csi_rs", "ssb"}
    for r in rows:
        # the rounded value matches its expression / PT: o valor arredondado bate com a sua expressão
        assert re.fullmatch(r"[\d\s.*/+-]+", r["expression"]), r  # digits and operators only
        # PT: apenas dígitos e operadores
        assert "**" not in r["expression"], r  # no power operator / PT: sem operador de potência
        expr = eval(r["expression"], {"__builtins__": {}}, {})
        assert float(r["re_per_prb_per_slot"]) == pytest.approx(expr, abs=0.005), r
    total = sum(float(r["re_per_prb_per_slot"]) for r in rows)
    assert math.floor(14 * 12 - total) == ev.N_RE_OVERHEAD


def test_tr37910_results_match_docs_page():
    """Every TR 37.910 value of the CSV appears in the matching row of docs/imt2020.md §4.2.

    PT-BR: Todo valor da TR 37.910 do CSV aparece na linha correspondente de docs/imt2020.md §4.2.
    """
    text = (ROOT / "docs" / "imt2020.md").read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.startswith("| ") and "MU-MIMO" in ln and "(Tab. 5.4" in ln]
    for r in _rows("tr37910_nr_fdd_results.csv"):
        words = r["scheme"].split()  # e.g. "32x4 MU-MIMO Type II" / PT: p. ex. "32x4 MU-MIMO Type II"
        scheme = f"{' '.join(words[:2])}, {' '.join(words[2:])}, {r['gnb_antenna_config']}"
        table = r["table_clause"].split()[1]
        match = [ln for ln in lines if f"| {scheme} | {r['samples']} |" in ln and f"Tab. {table}," in ln]
        assert len(match) == 1, r
        if r["avg_se_bps_hz_trxp"]:
            assert any(f"| {r['avg_se_bps_hz_trxp']} | {r['p5_se_bps_hz']} |" in ln for ln in match), r


def test_tr38821_values_equal_ntn_test_table():
    """TR 38.821 Table 6.1.1.2-1 rows equal ``TR38821_DL`` of tests/test_ntn.py (parsed, not imported).

    PT-BR: As linhas da Tabela 6.1.1.2-1 da TR 38.821 são iguais a ``TR38821_DL`` de tests/test_ntn.py (lido como
    texto, não importado).
    """
    tree = ast.parse((ROOT / "tests" / "test_ntn.py").read_text(encoding="utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "TR38821_DL" for t in n.targets)
    )
    table = ast.literal_eval(node.value)
    rows = _rows("tr38821_dl_calibration.csv")
    assert {r["case"] for r in rows} == set(table)
    for r in rows:
        orbit, pset, reuse, cl, sinr = table[r["case"]]
        assert (r["orbit"], r["param_set"], int(r["frequency_reuse"])) == (orbit, pset, reuse)
        assert tuple(float(r[f"coupling_loss_p{p}_db"]) for p in (5, 50, 95)) == cl
        assert tuple(float(r[f"geometry_sinr_p{p}_db"]) for p in (5, 50, 95)) == sinr


def test_existing_r1_csvs_are_referenced():
    """The README points to the existing R1-165974 / R1-165975 CSVs, which exist.

    PT-BR: O README aponta para os CSVs existentes da R1-165974 / R1-165975, que existem.
    """
    readme = (REF / "README.md").read_text(encoding="utf-8")
    for name in ("r1_165974_large_scale.csv", "r1_165975_full.csv"):
        assert (ROOT / "tests" / "calibration" / name).is_file()
        assert f"tests/calibration/{name}" in readme
