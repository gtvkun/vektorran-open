"""Extract the TR 38.901 §7.8.2 full-calibration reference from 3GPP R1-165975.

Source (public): 3GPP TSG RAN WG1, R1-165975, "Full scale calibration e-mail discussion results"
(RAN1#85 e-mail discussion, 2016), archive
https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip
with the workbooks ``Phase2Config1Calibration_v35_CMCC.xlsx`` (BS antenna config 1) and
``Phase2Config2Calibration_v28_CMCC.xlsx`` (config 2).

Each workbook has one sheet per scenario/frequency (``UMi-6GHz`` … ``InH-70GHz``). Row 25 lists
the companies of every metric block; rows 29..129 give, per company, the x value of the
empirical CDF at 0, 1, …, 100 %:

* config 1: coupling loss (given as a negative number, i.e. coupling gain, dB), wideband SIR
  (dB), DS (ns), ASD, ZSD, ASA, ZSA (degrees);
* config 2: coupling loss, wideband SIR, 10log10 of the 1st and 2nd singular value and of their
  ratio (dB).

DS/AS are converted to log10 (s, degrees) *per company* before the across-company statistics,
because calibration.md §4.3 compares them in log10. Output: per (scenario, fc, config, metric,
percentile) the across-company mean, std (ddof=1), min, max and n.

Usage (untrusted input: ``python -I``)::

    python -I scripts/calibrate_extract_r1_165975.py Phase2Config1Calibration_v35_CMCC.xlsx \
        Phase2Config2Calibration_v28_CMCC.xlsx tests/calibration/r1_165975_full.csv
"""

from __future__ import annotations

import csv
import importlib.util
import math
import re
import statistics
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "calibrate_extract_r1_165974", Path(__file__).resolve().parent / "calibrate_extract_r1_165974.py"
)
assert _spec is not None and _spec.loader is not None
_x = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_x)

SHEETS = {"UMa": "uma", "UMi": "umi", "InH": "inh"}
HEADER_ROW, TITLE_ROW, FIRST_ROW = 24, 27, 28  # 0-based
# block start column -> (metric name, transform of a company value)
_LOG_NS = lambda v: math.log10(v * 1e-9) if v > 0 else math.nan  # noqa: E731
_LOG = lambda v: math.log10(v) if v > 0 else math.nan  # noqa: E731
_ID = lambda v: v  # noqa: E731
BLOCKS = {
    1: {
        1: ("coupling_gain_db", _ID),
        32: ("sir_db", _ID),
        63: ("ds_log10_s", _LOG_NS),
        94: ("asd_log10_deg", _LOG),
        125: ("zsd_log10_deg", _LOG),
        156: ("asa_log10_deg", _LOG),
        187: ("zsa_log10_deg", _LOG),
    },
    2: {
        1: ("coupling_gain_db", _ID),
        32: ("sir_db", _ID),
        63: ("eig_max_db", _ID),
        94: ("eig_min_db", _ID),
        125: ("eig_ratio_db", _ID),
    },
}
TITLES = ("Coupling loss", "Wideband SIR", "Delay Spread", "ASD", "ZSD", "ASA", "ZSA", "1st singular",
          "2nd singular", "Ratio singular")  # fmt: skip


def extract(path: str, config: int) -> list[dict[str, object]]:
    rows = []
    for name, cells in _x.read_xlsx(path).items():
        m = re.fullmatch(r"(UMa|UMi|InH)-(\d+)GHz", name)
        if not m:
            continue
        scen, fc = SHEETS[m.group(1)], float(m.group(2))
        for c0, (metric, tf) in BLOCKS[config].items():
            title = str(cells.get((TITLE_ROW, c0)) or cells.get((TITLE_ROW, c0 - 1), ""))
            assert any(t in title for t in TITLES), (name, c0, title)
            cols = []
            c = c0
            while isinstance(cells.get((HEADER_ROW, c)), str) and cells[(HEADER_ROW, c)] != "Mean":
                cols.append(c)
                c += 1
            for i in range(101):
                r = FIRST_ROW + i
                assert cells.get((r, 0)) == float(i), (name, r, cells.get((r, 0)))
                vals = [tf(float(v)) for cc in cols if isinstance(v := cells.get((r, cc)), float) and math.isfinite(v)]
                vals = [v for v in vals if math.isfinite(v)]
                if len(vals) < 2:
                    continue
                rows.append(
                    {
                        "scenario": scen,
                        "fc_ghz": fc,
                        "config": config,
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
    cfg1, cfg2, dst = argv[1], argv[2], argv[3]
    rows = extract(cfg1, 1) + extract(cfg2, 2)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        f.write(
            "# TR 38.901 §7.8.2 full calibration reference: across-company statistics of the CDF x values at each\n"
            "# percentile. Source: 3GPP R1-165974/R1-165975 e-mail discussion archive, R1-165975.zip\n"
            "# (Phase2Config1Calibration_v35_CMCC.xlsx, Phase2Config2Calibration_v28_CMCC.xlsx),\n"
            "# https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/R1-165975.zip .\n"
            "# Generated by scripts/calibrate_extract_r1_165975.py. coupling_gain_db = -coupling loss (dB);\n"
            "# DS/AS in log10(s) / log10(deg) (converted per company); eig_* = 10log10 of the singular values.\n"
        )
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {dst}")


if __name__ == "__main__":
    main(sys.argv)
