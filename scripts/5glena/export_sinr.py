"""Export the per-UE mean downlink SINR of 5G-LENA calibration runs (SQLite ``sinr`` table) to CSV.

The 5G-LENA example ``cttc-nr-3gpp-calibration-user`` writes one row per received downlink transport block to
the ``sinr`` table of its SQLite output (``CellId, BwpId, Rnti, AvgSinr, Seed, Run``; ``AvgSinr`` = linear SINR
averaged over the data RBs of the TB, trace ``DlDataSinr``). For every (run, cell, RNTI) of BWP 0 this script
writes the number of TBs and the linear mean of ``AvgSinr`` over them, in dB: the quantity compared by
``scripts/cross_sim_5glena.py compare``. Standard library only (``sqlite3``), so it runs next to ns-3.

Usage::

    python3 scripts/5glena/export_sinr.py out/r1/s.db out/r2/s.db ... -o lena_densea.csv

PT-BR: Exporta para CSV a SINR média de enlace de descida (DL) por UE de execuções de calibração do 5G-LENA (tabela
SQLite ``sinr``). O exemplo ``cttc-nr-3gpp-calibration-user`` do 5G-LENA grava uma linha por bloco de transporte de
DL recebido na tabela ``sinr`` da sua saída SQLite (``CellId, BwpId, Rnti, AvgSinr, Seed, Run``;
``AvgSinr`` = SINR linear média sobre os RBs de dados do TB, trace ``DlDataSinr``). Para todo (run, célula, RNTI)
da BWP 0 este script grava o número de TBs e a média linear de ``AvgSinr`` sobre eles, em dB: a grandeza comparada
por ``scripts/cross_sim_5glena.py compare``. Apenas biblioteca padrão (``sqlite3``), para executar junto do ns-3. Uso:
ver o comando acima.
"""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import sys

QUERY = (
    "SELECT Run, CellId, Rnti, COUNT(*), AVG(AvgSinr) FROM sinr WHERE BwpId = ? "
    "GROUP BY Run, CellId, Rnti ORDER BY Run, CellId, Rnti"
)


def export(dbs: list[str], out: str, bwp: int = 0) -> int:
    """Write ``run, cell, rnti, n_tb, mean_dl_sinr_db`` for every UE of the databases; return the row count.

    PT-BR: Grava ``run, cell, rnti, n_tb, mean_dl_sinr_db`` para todo UE dos bancos; retorna o número de linhas.
    """
    n = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "cell", "rnti", "n_tb", "mean_dl_sinr_db"])
        for db in dbs:
            con = sqlite3.connect(db)
            try:
                for run, cell, rnti, n_tb, mean in con.execute(QUERY, (bwp,)):
                    db_val = 10.0 * math.log10(mean) if mean > 0 else float("nan")
                    w.writerow([run, cell, rnti, n_tb, f"{db_val:.4f}"])
                    n += 1
            finally:
                con.close()
    return n


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    PT-BR: Ponto de entrada de linha de comando.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("db", nargs="+", help="SQLite outputs of the runs (one per RngRun)")
    ap.add_argument("-o", "--out", required=True, help="output CSV")
    ap.add_argument("--bwp", type=int, default=0, help="bandwidth part (default 0)")
    a = ap.parse_args(argv)
    n = export(a.db, a.out, a.bwp)
    print(f"{a.out}: {n} UEs from {len(a.db)} database(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
