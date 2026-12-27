"""Extract the TR 38.901 §7.8.1 large-scale calibration reference from 3GPP R1-165974.

Source (public): 3GPP TSG RAN WG1 #85, R1-165974, Samsung, "E-mail discussion summary of the
large scale calibration" (Nanjing, May 2016), attachment ``Phase1Calibration_v42_CMCC.xlsx``,
https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip

The workbook has one sheet per scenario/frequency (``UMa-6GHz`` ... ``Indoor-70GHz``) with,
for each company, the x value of the empirical CDF at 0, 1, ..., 100 % of three metrics:
coupling gain (dB, i.e. −coupling loss), geometry SINR with white noise (dB) and geometry SIR
(dB). This script writes, per (scenario, fc, metric, percentile), the across-company mean,
standard deviation (ddof=1), min, max and the number of companies — the form used by
``scripts/calibrate.py`` and ``docs/specs/calibration.md`` (C-3).

Usage (the workbook is untrusted input: run with ``python -I``)::

    python -I scripts/calibrate_extract_r1_165974.py Phase1Calibration_v42_CMCC.xlsx \
        tests/calibration/r1_165974_large_scale.csv

Only the standard library is used (minimal xlsx reader).

PT-BR: Extrai a referência de calibração de grande escala da TR 38.901 §7.8.1 da 3GPP R1-165974.

Fonte (pública): 3GPP TSG RAN WG1 #85, R1-165974, Samsung, "E-mail discussion summary of the large scale
calibration" (Nanjing, maio de 2016), anexo ``Phase1Calibration_v42_CMCC.xlsx``,
https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip

A planilha tem uma aba por cenário/frequência (``UMa-6GHz`` ... ``Indoor-70GHz``) com, para cada empresa, o valor
x da CDF empírica em 0, 1, ..., 100 % de três métricas: ganho de acoplamento (dB, isto é, −perda de
acoplamento), SINR de geometria com ruído branco (dB) e SIR de geometria (dB). Este script escreve, por (cenário,
fc, métrica, percentil), a média entre empresas, o desvio-padrão (ddof=1), mín, máx e o número de empresas — a
forma usada por ``scripts/calibrate.py`` e ``docs/specs/calibration.md`` (C-3).

Uso: ver o comando acima (a planilha é entrada não confiável: execute com ``python -I``). Apenas a biblioteca padrão é
usada (leitor xlsx mínimo).
"""

from __future__ import annotations

import csv
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
import zipfile

_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
SHEETS = {"UMa": "uma", "UMi": "umi", "Indoor": "inh"}
# first company column of each metric block, the "Mean" column ends the block
# PT: primeira coluna de empresa de cada bloco de métrica; a coluna "Mean" encerra o bloco
BLOCKS = {"coupling_gain_db": 1, "geometry_sinr_db": 32, "geometry_sir_db": 63}
HEADER_ROW, FIRST_ROW = 24, 28  # 0-based rows: company names; CDF 0 %
# PT: linhas a partir de 0: nomes das empresas; CDF 0 %


def _col(c: str) -> int:
    n = 0
    for ch in c:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: str) -> dict[str, dict[tuple[int, int], object]]:
    z = zipfile.ZipFile(path)
    strings: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            strings.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out: dict[str, dict[tuple[int, int], object]] = {}
    sheets = wb.find("m:sheets", _NS)
    assert sheets is not None
    for s in sheets:
        tgt = str(rels[s.get(f"{{{_NS['r']}}}id")]).lstrip("/")
        tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
        cells: dict[tuple[int, int], object] = {}
        for c in ET.fromstring(z.read(tgt)).iter(f"{{{_NS['m']}}}c"):
            m = re.match(r"([A-Z]+)(\d+)", c.get("r", ""))
            v = c.find("m:v", _NS)
            if m is None or v is None or v.text is None:
                continue
            val: object = strings[int(v.text)] if c.get("t") == "s" else v.text
            if c.get("t") not in ("s", "str", "e"):
                try:
                    val = float(v.text)
                except ValueError:
                    pass
            cells[(int(m.group(2)) - 1, _col(m.group(1)))] = val
        out[str(s.get("name"))] = cells
    return out


def extract(path: str) -> list[dict[str, object]]:
    rows = []
    for name, cells in read_xlsx(path).items():
        m = re.fullmatch(r"(UMa|UMi|Indoor)-(\d+)GHz", name)
        if not m:
            continue
        scen, fc = SHEETS[m.group(1)], float(m.group(2))
        for metric, c0 in BLOCKS.items():
            cols = []
            c = c0
            while isinstance(cells.get((HEADER_ROW, c)), str) and cells[(HEADER_ROW, c)] != "Mean":
                cols.append(c)
                c += 1
            for i in range(101):
                r = FIRST_ROW + i
                assert cells.get((r, 0)) == float(i), (name, r, cells.get((r, 0)))
                vals = [float(v) for cc in cols if isinstance(v := cells.get((r, cc)), float) and math.isfinite(v)]
                if len(vals) < 2:
                    continue
                rows.append(
                    {
                        "scenario": scen,
                        "fc_ghz": fc,
                        "metric": metric,
                        "percentile": i,
                        "mean": round(statistics.fmean(vals), 4),
                        "std": round(statistics.stdev(vals), 4),
                        "min": round(min(vals), 4),
                        "max": round(max(vals), 4),
                        "n": len(vals),
                    }
                )
    return rows


def main(argv: list[str]) -> None:
    src, dst = argv[1], argv[2]
    rows = extract(src)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        f.write(
            "# TR 38.901 §7.8.1 large-scale calibration reference: across-company statistics of the CDF\n"
            "# x values (dB) at each percentile. Source: 3GPP R1-165974 (RAN1#85, Samsung, 'E-mail discussion\n"
            "# summary of the large scale calibration'), Phase1Calibration_v42_CMCC.xlsx;\n"
            "# https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip . Generated by\n"
            "# scripts/calibrate_extract_r1_165974.py. coupling_gain_db = -coupling loss of the serving cell.\n"
        )
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {dst}")


if __name__ == "__main__":
    main(sys.argv)
