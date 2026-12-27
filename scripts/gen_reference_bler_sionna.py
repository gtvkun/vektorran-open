"""Reference AWGN BLER points of the NR LDPC chain, simulated with Sionna, for validating the
analytic link abstraction (``docs/specs/link_abstraction.md`` §6.4, ``docs/standards_check.md``
items 31, 33–35).

    pip install "sionna-no-rt==2.2.1"        # CPU is enough; PyTorch backend
    python scripts/gen_reference_bler_sionna.py --shard 0/3 &   # three processes, 2 threads each
    python scripts/gen_reference_bler_sionna.py --shard 1/3 &
    python scripts/gen_reference_bler_sionna.py --shard 2/3
    python scripts/gen_reference_bler_sionna.py --merge
    python scripts/gen_reference_bler_sionna.py --bench --threads 4   # decoding cost per block (idle machine)

Unlike ``gen_curves_sionna.py`` (a full curveset, far too expensive on CPU), this script
simulates a **reduced, representative grid**: 12 modcods of MCS tables 1–3 (QPSK, 16QAM,
64QAM, 256QAM, low/mid/high rate) × n_PRB ∈ {1, 4} (+ n_PRB = 16 for four of them), around
the BLER = 10 % point only. Chain per case (Sionna ``sionna.phy``): TBEncoder (TB CRC,
segmentation, CB CRC, LDPC base graph per TS 38.212 §7.2.2, rate matching RV0, scrambling) →
Gray QAM mapper → AWGN (no = 1/γ) → exact APP demapper → TBDecoder (BP, 20 iterations); block
error = decoded TB bits ≠ transmitted bits. Reference allocation as the curvesets: N'_RE = 132,
ν = 1, TBS of TS 38.214 §5.1.3.2 (:func:`vektorran.phy.tables.tbs_from_rate`). SNR walk on a
0.25 dB grid from the analytic estimate: up until BLER < 3 %, down until BLER > 60 %; each point
stops at ``--min-errors`` block errors or ``--max-blocks`` blocks. Code rates below 1/5 are not
simulated: the Sionna 2.2.1 LDPC encoder rejects them (no repetition), so table-3 rates
30…193/1024 are outside this reference.

Outputs (``validation/results/link_abstraction_sionna/``): ``bler_points.csv`` (one row per
simulated SNR point, with the wall-clock seconds spent), ``meta.json`` (versions, seed, params) and, with
``--bench``, ``timing.csv`` (cost per block and per coded bit).
Sionna (Hoydis et al., arXiv:2203.11854, Apache-2.0) is used as an external tool only; nothing
of it is copied into the package, and it is not a package dependency.

PT-BR: Pontos de BLER AWGN de referência da cadeia LDPC do NR, simulados com o Sionna, para validar a
abstração de enlace analítica (``docs/specs/link_abstraction.md`` §6.4, ``docs/standards_check.md`` itens 31,
33–35) (comandos acima).

Diferente do ``gen_curves_sionna.py`` (um curveset completo, caro demais em CPU), este script simula uma
**grade reduzida e representativa**: 12 modcods das tabelas MCS 1–3 (QPSK, 16QAM, 64QAM, 256QAM, taxa
baixa/média/alta) × n_PRB ∈ {1, 4} (+ n_PRB = 16 para quatro deles), apenas em volta do ponto BLER = 10 %. Cadeia
por caso (Sionna ``sionna.phy``): TBEncoder (CRC do TB, segmentação, CRC do CB, base graph LDPC conforme a
TS 38.212 §7.2.2, rate matching RV0, scrambling) → mapeador QAM Gray → AWGN (no = 1/γ) → demapeador APP exato
→ TBDecoder (BP, 20 iterações); erro de bloco = bits do TB decodificados ≠ transmitidos. Alocação de
referência como nos curvesets: N'_RE = 132, ν = 1, TBS da TS 38.214 §5.1.3.2
(:func:`vektorran.phy.tables.tbs_from_rate`). Varredura de SNR numa grade de 0,25 dB a partir da estimativa
analítica: para cima até BLER < 3 %, para baixo até BLER > 60 %; cada ponto para em ``--min-errors`` erros de
bloco ou ``--max-blocks`` blocos. Taxas de código abaixo de 1/5 não são simuladas: o codificador LDPC do
Sionna 2.2.1 as rejeita (sem repetição), então as taxas 30…193/1024 da tabela 3 ficam fora desta referência.

Saídas (``validation/results/link_abstraction_sionna/``): ``bler_points.csv`` (uma linha por ponto de SNR
simulado, com os segundos de relógio gastos), ``meta.json`` (versões, semente, parâmetros) e, com ``--bench``,
``timing.csv`` (custo por bloco e por bit codificado). O Sionna (Hoydis et
al., arXiv:2203.11854, Apache-2.0) é usado apenas como ferramenta externa; nada dele é copiado para o pacote, e ele
não é dependência do pacote.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.phy.abstraction.analytic import bler_normal_approx
from vektorran.phy.tables import MODCODS, crc_length, tbs_from_rate

OUT = Path(__file__).resolve().parents[1] / "validation" / "results" / "link_abstraction_sionna"
FIELDS = ("modcod", "qm", "r1024", "n_prb", "n_re", "tbs", "snr_db", "blocks", "errors", "seconds")
# (Qm, R×1024) of the reduced grid; the n_PRB = 16 cases are marked True
# PT: (Qm, R×1024) da grade reduzida; os casos com n_PRB = 16 estão marcados com True
CASES_QR: tuple[tuple[int, float, bool], ...] = (
    (2, 251.0, False), (2, 449.0, True), (2, 602.0, False),
    (4, 378.0, False), (4, 616.0, True), (4, 658.0, False),
    (6, 466.0, False), (6, 719.0, True), (6, 873.0, False),
    (8, 682.5, False), (8, 841.0, True), (8, 948.0, False),
)  # fmt: skip
STEP_DB = 0.25
NRE_PRB = 132


def cases() -> list[tuple[int, int, int, float]]:
    """(modcod id, n_PRB, Qm, R×1024) of the reduced grid, in a fixed order.

    PT-BR: (id do modcod, n_PRB, Qm, R×1024) da grade reduzida, numa ordem fixa.
    """
    out = []
    for qm, r, big in CASES_QR:
        m = int(np.flatnonzero((MODCODS[:, 0] == qm) & (MODCODS[:, 1] == r))[0])
        for nprb in (1, 4, 16) if big else (1, 4):
            out.append((m, nprb, qm, r))
    return out


def analytic_snr10(qm: int, n_re: int, tbs: int, gap_db: float) -> float:
    """SNR [dB] where the analytic BLER crosses 10 % (0.01 dB grid).

    PT-BR: SNR [dB] em que a BLER analítica cruza 10 % (grade de 0,01 dB).
    """
    g = np.arange(-15.0, 35.0, 0.01)
    b = bler_normal_approx(g, qm, n_re, tbs + int(crc_length(tbs)), gap_db)
    return float(g[int(np.argmax(b <= 0.1))])


class _Link:
    """One NR PDSCH link of the reference grid: Sionna TB encoder/decoder, Gray QAM, AWGN, APP demapper.

    PT-BR: Um enlace PDSCH do NR da grade de referência: codificador/decodificador de TB do Sionna, QAM Gray, AWGN,
    demapeador APP.
    """

    def __init__(self, qm: int, r1024: float, tbs: int, n_re: int, bp_iter: int, mem_values: float):
        from sionna.phy.channel import AWGN
        from sionna.phy.mapping import BinarySource, Demapper, Mapper
        from sionna.phy.nr import TBDecoder, TBEncoder

        self.enc = TBEncoder(
            target_tb_size=int(tbs), num_coded_bits=int(n_re * qm), target_coderate=float(r1024) / 1024.0,
            num_bits_per_symbol=int(qm), num_layers=1, n_rnti=1, n_id=1, channel_type="PDSCH",
            codeword_index=0, use_scrambler=True,
        )  # fmt: skip
        self.dec = TBDecoder(self.enc, num_bp_iter=bp_iter)
        self.mapper = Mapper("qam", int(qm))
        self.demapper = Demapper("app", "qam", int(qm))
        self.awgn = AWGN()
        self.source = BinarySource()
        self.k = int(self.enc.k)
        # the Sionna chain must carry exactly the TBS and the G = N_RE·Qm coded bits of TS 38.214 §5.1.3.2
        # PT: a cadeia do Sionna deve carregar exatamente o TBS e os G = N_RE·Qm bits codificados da TS 38.214 §5.1.3.2
        assert self.k == int(tbs), (self.k, tbs)
        assert int(self.enc.n) == int(n_re * qm), (self.enc.n, n_re * qm)
        self.num_cbs = int(self.enc.num_cbs)
        self.cb_size = int(self.enc._cb_size)  # K' incl. CB CRC / PT: K' incl. CRC do CB
        self.base_graph = str(getattr(self.enc._encoder, "_bg", "?"))
        # batch bounded by the demapper memory (B·N_RE·2^Qm complex values)
        # PT: lote limitado pela memória do demapeador (B·N_RE·2^Qm valores complexos)
        self.batch = int(np.clip(mem_values // (n_re * 2**qm), 8, 500))

    def errors(self, snr_db: float, batch: int) -> int:
        """Number of erroneous TBs (decoded bits ≠ sent bits) out of ``batch`` at ``snr_db``.

        PT-BR: Número de TBs com erro (bits decodificados ≠ enviados) em ``batch`` blocos a ``snr_db``.
        """
        import torch

        with torch.no_grad():
            no = torch.tensor(10.0 ** (-snr_db / 10.0))
            u = self.source([batch, self.k])
            y = self.awgn(self.mapper(self.enc(u)), no)
            u_hat, _crc = self.dec(self.demapper(y, no))
            return int((u_hat != u).any(dim=-1).sum().item())


def simulate_case(link: _Link, start_db: float, a: argparse.Namespace) -> list[tuple[float, int, int, float]]:
    """SNR walk of one case → [(snr_db, blocks, errors, seconds)] sorted by SNR.

    PT-BR: Varredura de SNR de um caso → [(snr_db, blocos, erros, segundos)] ordenada por SNR.
    """
    done: dict[float, tuple[int, int, float]] = {}

    def run(s: float) -> float:
        s = round(s, 2)
        if s not in done:
            n = e = 0
            t0 = time.perf_counter()
            while e < a.min_errors and n < a.max_blocks:
                b = min(link.batch, a.max_blocks - n)
                e += link.errors(s, b)
                n += b
            done[s] = (n, e, time.perf_counter() - t0)
            print(f"    snr {s:+.2f} dB: {e}/{n} = {e / n:.4f}", flush=True)
        n, e, _ = done[s]
        return e / n

    s = round(round(start_db / STEP_DB) * STEP_DB, 2)
    hi = s
    while run(hi) >= 0.03 and len(done) < a.max_points:  # upwards / PT: para cima
        hi += STEP_DB
    lo = s - STEP_DB
    while run(lo) <= 0.6 and len(done) < a.max_points:  # downwards / PT: para baixo
        lo -= STEP_DB
    return [(k, *done[k]) for k in sorted(done)]


def _versions() -> dict[str, str]:
    import sionna
    import torch

    return {
        "python": platform.python_version(),
        "sionna": str(getattr(sionna, "__version__", "?")),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


BENCH_CASES: tuple[tuple[int, float, int], ...] = ((2, 449.0, 1), (2, 449.0, 4), (4, 616.0, 4), (6, 719.0, 4),
                                                   (8, 841.0, 4), (4, 616.0, 16))  # fmt: skip


def bench(out: Path, threads: int, mem_values: float, bp_iter: int, blocks: int = 200) -> int:
    """Decoding cost per block (whole chain, wall clock, ``threads`` threads) → ``timing.csv``;
    feeds the cost estimate of item 33. Run it on an otherwise idle machine.

    PT-BR: Custo de decodificação por bloco (cadeia inteira, relógio, ``threads`` threads) → ``timing.csv``;
    alimenta a estimativa de custo do item 33. Execute numa máquina sem outra carga.
    """
    import torch

    torch.set_num_threads(threads)
    rows = []
    for qm, r, nprb in BENCH_CASES:
        n_re = NRE_PRB * nprb
        tbs = int(tbs_from_rate(n_re, r / 1024.0, qm, 1))
        link = _Link(qm, r, tbs, n_re, bp_iter, mem_values)
        link.errors(0.0, min(link.batch, blocks))  # warm-up / PT: aquecimento
        t0, n = time.perf_counter(), 0
        while n < blocks:
            b = min(link.batch, blocks - n)
            link.errors(analytic_snr10(qm, n_re, tbs, 1.0), b)
            n += b
        sec = (time.perf_counter() - t0) / n
        rows.append({"qm": qm, "r1024": r, "n_prb": nprb, "coded_bits": n_re * qm, "ms_per_block": round(1e3 * sec, 3),
                     "us_per_coded_bit": round(1e6 * sec / (n_re * qm), 3), "threads": threads})  # fmt: skip
        print(rows[-1], flush=True)
    with open(out / "timing.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'timing.csv'}")
    return 0


def case_structure() -> list[dict[str, Any]]:
    """Deterministic code structure of every case (LDPC base graph, number and size of the code blocks,
    k and n of the TB), read from the Sionna encoder without simulating.

    PT-BR: Estrutura de código determinística de cada caso (base graph LDPC, número e tamanho dos code blocks, k e n
    do TB), lida do codificador do Sionna sem simular.
    """
    out = []
    for m, nprb, qm, r in cases():
        n_re = NRE_PRB * nprb
        tbs = int(tbs_from_rate(n_re, r / 1024.0, qm, 1))
        link = _Link(qm, r, tbs, n_re, 20, 3e6)
        out.append({"modcod": m, "n_prb": nprb, "tbs": tbs, "coded_bits": n_re * qm, "base_graph": link.base_graph,
                    "num_cbs": link.num_cbs, "cb_size": link.cb_size})  # fmt: skip
    return out


def merge(out: Path) -> int:
    """Concatenate the shard CSVs into ``bler_points.csv`` (sorted by modcod, n_PRB, SNR) and add the shard
    layout and the code structure of every case to ``meta.json``.

    PT-BR: Concatena os CSVs dos shards em ``bler_points.csv`` (ordenado por modcod, n_PRB, SNR) e acrescenta ao
    ``meta.json`` a divisão em shards e a estrutura de código de cada caso.
    """
    rows: list[dict[str, str]] = []
    parts = sorted(out.glob("bler_points.part*.csv"))
    for p in parts:
        with open(p, newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    rows.sort(key=lambda r: (int(r["modcod"]), int(r["n_prb"]), float(r["snr_db"])))
    if rows:  # no shard files: keep the merged CSV, refresh meta only / PT: sem shards: mantém o CSV, só o meta
        with open(out / "bler_points.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out / 'bler_points.csv'} ({len(rows)} points)")
    meta_p = out / "meta.json"
    meta: dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    if parts:
        meta["shards"] = {"count": len(parts), "rule": "case i goes to shard i % count"}
    meta["case_structure"] = case_structure()
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {meta_p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI: simulate one shard of the reference grid, or ``--merge`` the shards, or ``--bench`` the cost.

    PT-BR: CLI: simula um shard da grade de referência, ou junta os shards (``--merge``), ou mede o custo
    (``--bench``).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--min-errors", type=int, default=60)
    ap.add_argument("--max-blocks", type=int, default=2000)
    ap.add_argument("--max-points", type=int, default=16)
    ap.add_argument("--bp-iter", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mem-values", type=float, default=3e6, help="batch bound: B·N_RE·2^Qm (memory)")
    ap.add_argument("--shard", default="0/1", help="k/n: run every n-th case starting at k")
    ap.add_argument("--merge", action="store_true", help="only merge the shard CSVs")
    ap.add_argument("--bench", action="store_true", help="only time the decoding chain (timing.csv)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge(a.out)
    if a.bench:
        return bench(a.out, a.threads, a.mem_values, a.bp_iter)
    import sionna
    import torch

    torch.set_num_threads(a.threads)
    k, n = (int(x) for x in a.shard.split("/"))
    todo = [c for i, c in enumerate(cases()) if i % n == k]
    part = a.out / f"bler_points.part{k}.csv"
    # resume: keep the cases already completed in this shard's file
    # PT: retomada: mantém os casos já concluídos no arquivo deste shard
    done: set[tuple[int, int]] = set()
    if part.exists():
        with open(part, newline="", encoding="utf-8") as fh:
            done = {(int(r["modcod"]), int(r["n_prb"])) for r in csv.DictReader(fh)}
    with open(part, "a" if done else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if not done:
            w.writeheader()
        for m, nprb, qm, r in todo:
            if (m, nprb) in done:
                continue
            n_re = NRE_PRB * nprb
            tbs = int(tbs_from_rate(n_re, r / 1024.0, qm, 1))
            # one seed per case, independent of the sharding / PT: uma semente por caso, independente do shard
            sionna.phy.config.seed = a.seed + 1000 * m + nprb
            link = _Link(qm, r, tbs, n_re, a.bp_iter, a.mem_values)
            start = analytic_snr10(qm, n_re, tbs, 1.0)
            print(f"modcod {m} (Qm={qm}, R={r}/1024) n_prb={nprb} TBS={tbs} start {start:+.2f} dB", flush=True)
            for s, blocks, errors, sec in simulate_case(link, start, a):
                w.writerow({"modcod": m, "qm": qm, "r1024": r, "n_prb": nprb, "n_re": n_re, "tbs": tbs,
                            "snr_db": f"{s:.2f}", "blocks": blocks, "errors": errors,
                            "seconds": f"{sec:.2f}"})  # fmt: skip
            fh.flush()
    meta: dict[str, Any] = {
        "generator": "scripts/gen_reference_bler_sionna.py",
        "method": "sionna-ldpc5g-awgn (TBEncoder/TBDecoder, APP demapper)",
        "versions": _versions(),
        "seed": a.seed,
        "params": {
            "n_re_prb": NRE_PRB,
            "layers": 1,
            "rv": 0,
            "demapper": "app",
            "bp_iterations": a.bp_iter,
            "min_errors": a.min_errors,
            "max_blocks": a.max_blocks,
            "step_db": STEP_DB,
            "threads": a.threads,
            "mem_values": a.mem_values,
            "seconds": "wall-clock time per SNR point",
        },
        "cases": [list(c) for c in cases()],
        "shards": {"count": n, "rule": "case i goes to shard i % count"},
        "created_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "license": "CC-BY-4.0 (data generated by the project with Sionna, Apache-2.0)",
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {part}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
