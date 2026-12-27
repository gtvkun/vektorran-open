"""Regenerate the golden KPI files of ``tests/test_golden_kpis.py`` (``tests/golden/*.json``).

Each golden file holds the summary KPIs (mean / 5 % / 50 % user throughput, BLER, mean SINR, RB
use, ...) of a short, fixed-seed run of one catalog scenario, plus a fingerprint of the numerical
platform that produced them (OS, CPU, Python, NumPy, BLAS, SIMD level). The test
compares a fresh run against the file: with a tight tolerance when the fingerprint matches, with a
portable one otherwise (see the module docstring of the test).

Run it **only when a change of the physics/MAC is intentional**, review the diff of the JSON files
and commit them together with the change that explains them::

    python scripts/update_golden.py              # every scenario
    python scripts/update_golden.py minimal qos_mix
    python scripts/update_golden.py --check      # compare only (same rule as the test), exit 1 on a mismatch
    python scripts/update_golden.py --platform   # keep the reference, add this platform's own section

``--platform`` is for an OS/CPU whose results differ from the reference beyond the portable tolerance
(e.g. a discrete decision flips because of a different libm); a plain regeneration drops those
sections, since they belong to the previous physics.

PT-BR: Regenera os arquivos golden de KPIs de ``tests/test_golden_kpis.py`` (``tests/golden/*.json``).

Cada arquivo golden guarda os KPIs de resumo (vazão média / 5 % / 50 % por usuário, BLER, SINR
média, uso de RBs, ...) de uma execução curta, com semente fixa, de um cenário do catálogo, mais uma
impressão digital da plataforma numérica que os produziu (SO, CPU, Python, NumPy, BLAS, nível
SIMD). O teste compara uma execução nova com o arquivo: com tolerância apertada quando
a impressão digital coincide, com uma tolerância portável caso contrário (ver a docstring do teste).

Execute-o **apenas quando uma mudança da física/MAC for intencional**, revise o diff dos JSON e faça o
commit deles junto com a mudança que os explica (comandos acima). ``--platform`` serve para um SO/CPU
cujos resultados diferem da referência além da tolerância portável (p.ex. uma decisão discreta muda por
causa de outra libm); uma regeneração simples descarta essas seções, pois pertencem à física anterior.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "tests" / "golden"

#: Catalog scenarios under golden protection and the number of slots of each run. 30 slots cover the
#: first CQI reports (period 10 + delay 8 slots at mu = 1), HARQ retransmissions and the TDD pattern.
# PT: Cenários do catálogo sob proteção golden e o número de slots de cada execução. 30 slots cobrem os
# primeiros relatórios de CQI (período 10 + atraso 8 slots em mu = 1), retransmissões HARQ e o padrão TDD.
SCENARIOS: dict[str, int] = {
    "minimal": 30,
    "drl_small": 30,
    "3gpp_uma": 30,
    "3gpp_uma_mimo": 30,
    "3gpp_uma_ul": 30,
    "3gpp_uma_tdd": 30,
    "qos_mix": 30,
}

#: Keys of ``Simulator.summary()`` kept in the golden files (only those the scenario produces).
# PT: Chaves de ``Simulator.summary()`` guardadas nos arquivos golden (apenas as que o cenário produz).
SUMMARY_KEYS: tuple[str, ...] = (
    "mean_ue_tput_mbps",
    "p5_ue_tput_mbps",
    "p50_ue_tput_mbps",
    "mean_cell_tput_mbps",
    "jain_index",
    "bler",
    "initial_bler",
    "retx_fraction",
    "mean_effective_sinr_db",
    "mean_wideband_sinr_db",
    "p5_wideband_sinr_db",
    "ul_mean_ue_tput_mbps",
    "ul_p5_ue_tput_mbps",
    "ul_p50_ue_tput_mbps",
    "ul_bler",
    "ul_initial_bler",
    "ul_mean_sinr_eff_db",
    "ul_mean_iot_db",
    "ul_power_limited_frac",
)


def fingerprint() -> dict[str, str]:
    """Numerical platform of this process: results are bit-for-bit reproducible only within it.

    PT-BR: Plataforma numérica deste processo: os resultados são reprodutíveis bit a bit apenas dentro dela.
    """
    try:
        blas = str(np.show_config(mode="dicts")["Build Dependencies"]["blas"].get("name", "?"))  # type: ignore[index]
    except Exception:  # NumPy < 1.26 or an unusual build / PT: NumPy < 1.26 ou um build incomum
        blas = "?"
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats  # NumPy >= 2 / PT: NumPy >= 2
    except ImportError:  # pragma: no cover - NumPy 1.x / PT: NumPy 1.x
        from numpy.core._multiarray_umath import __cpu_features__ as feats  # type: ignore[no-redef]
    simd = "AVX512F" if feats.get("AVX512F") else "AVX2" if feats.get("AVX2") else "baseline"
    fp = {
        "os": platform.system(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "numpy": np.__version__,
        "blas": blas,
        "simd": simd,
    }
    # kernel selection forced by the environment changes the rounding too
    # PT: a seleção de kernels forçada pelo ambiente também muda o arredondamento
    for var in ("NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE"):
        if os.environ.get(var):
            fp[var] = os.environ[var]
    return fp


def _clean(x: Any) -> float | None:
    """Plain float for JSON; NaN/inf become ``None``.

    PT-BR: Float simples para o JSON; NaN/inf se tornam ``None``.
    """
    v = float(x)
    return v if math.isfinite(v) else None


def compute_kpis(name: str, n_slots: int | None = None) -> dict[str, float | None]:
    """Run ``name`` (catalog seed) for ``n_slots`` slots and return its golden KPIs.

    ``rb_use`` is the mean fraction of the RBs of all cells used per slot (the link of the scenario:
    the UL for ``link: ul``); with ``link: both`` the UL fraction is ``ul_rb_use``.

    PT-BR: Executa ``name`` (semente do catálogo) por ``n_slots`` slots e retorna os seus KPIs golden.
    ``rb_use`` é a fração média dos RBs de todas as células usada por slot (o enlace do cenário: o UL
    para ``link: ul``); com ``link: both`` a fração do UL é ``ul_rb_use``.
    """
    from vektorran.core.engine import Simulator

    n = SCENARIOS[name] if n_slots is None else int(n_slots)
    sim = Simulator(name)
    total = sim.info.n_cells * sim.info.n_rb
    rb_dl: list[float] = []
    rb_ul: list[float] = []
    for _ in range(n):
        rep = sim.step()
        rb_dl.append(float(np.sum(rep.cell["rb_used"])) / total)
        ul = rep.extra.get("ul_report")
        if ul is not None:
            rb_ul.append(float(np.sum(ul.cell["rb_used"])) / total)
    summ = sim.summary()
    out: dict[str, float | None] = {k: _clean(summ[k]) for k in SUMMARY_KEYS if k in summ}
    out["rb_use"] = _clean(np.mean(rb_dl))
    if rb_ul:
        out["ul_rb_use"] = _clean(np.mean(rb_ul))
    return out


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.json"


# ----------------------------------------------------------------------------- tolerances / tolerâncias
#: ``(rtol, atol)`` per comparison tier. ``exact``: the fingerprint of the run equals the one stored with
#: the expected values; the simulator is deterministic, so only the last bits of a float sum may move.
#: ``portable``: another OS / CPU / NumPy / BLAS build. Their transcendental functions (libm vs NumPy SIMD,
#: AVX2 vs AVX-512 kernels) and BLAS kernels round differently; measured on this code by disabling the
#: AVX-512 kernels of NumPy and forcing the Haswell kernels of OpenBLAS, the KPIs moved by at most 1.4e-8
#: relative (mean effective SINR), with no discrete decision (MCS, ACK, scheduling) flipping. 1e-6 keeps a
#: ~70x margin over that and is still four orders of magnitude below the effect of a single flipped
#: ACK/MCS decision (~1e-4 relative on a 570-UE mean), so any real physics/MAC change is still caught.
# PT: ``(rtol, atol)`` por nível de comparação. ``exact``: a impressão digital da execução é igual à guardada
# com os valores esperados; o simulador é determinístico, então apenas os últimos bits de uma soma de floats podem
# mudar. ``portable``: outro SO / CPU / NumPy / build de BLAS. As funções transcendentais (libm vs SIMD do
# NumPy, kernels AVX2 vs AVX-512) e os kernels de BLAS arredondam diferente; medido neste código desligando os
# kernels AVX-512 do NumPy e forçando os kernels Haswell do OpenBLAS, os KPIs mudaram no máximo 1,4e-8
# relativo (SINR efetiva média), sem nenhuma decisão discreta (MCS, ACK, escalonamento) mudar. 1e-6 dá uma
# margem de ~70x e ainda fica quatro ordens de grandeza abaixo do efeito de uma única decisão de ACK/MCS
# trocada (~1e-4 relativo numa média de 570 UEs), então qualquer mudança real de física/MAC é detectada.
TOLERANCES: dict[str, tuple[float, float]] = {"exact": (1e-9, 1e-12), "portable": (0.1, 1e-3)}


def platform_key(fp: dict[str, str]) -> str:
    """Key of a per-platform section (``"Linux-x86_64"``).

    PT-BR: Chave de uma seção por plataforma (``"Linux-x86_64"``).
    """
    return f"{fp['os']}-{fp['machine']}"


def expected_for(rec: dict[str, Any], fp: dict[str, str]) -> tuple[dict[str, Any], str, str]:
    """``(kpis, tier, source)`` to compare a run on platform ``fp`` with: the section of this platform
    (``--platform``) when there is one, else the reference; ``exact`` tier only on an identical fingerprint.

    PT-BR: ``(kpis, nível, origem)`` com que comparar uma execução na plataforma ``fp``: a seção desta
    plataforma (``--platform``) quando existe, senão a referência; nível ``exact`` apenas com impressão digital
    idêntica.
    """
    sec = rec.get("platforms", {}).get(platform_key(fp))
    if sec is not None:
        src, ref = f"platforms[{platform_key(fp)}]", sec
    else:
        src, ref = "reference", rec
    tier = "exact" if ref.get("generated_with") == fp else "portable"
    return ref["kpis"], tier, src


def compare(expected: dict[str, Any], actual: dict[str, Any], rtol: float, atol: float) -> list[str]:
    """Human-readable list of the KPIs of ``expected`` that ``actual`` misses or does not match.

    PT-BR: Lista legível dos KPIs de ``expected`` que ``actual`` não tem ou cujo valor não coincide.
    """
    bad: list[str] = []
    for k, v in expected.items():
        if k not in actual:
            bad.append(f"{k}: missing (expected {v})")
            continue
        w = actual[k]
        if v is None or w is None:
            if v is not w:
                bad.append(f"{k}: expected {v}, got {w}")
            continue
        if not math.isclose(w, v, rel_tol=rtol, abs_tol=atol):
            rel = abs(w - v) / max(abs(v), 1e-300)
            bad.append(f"{k}: expected {v!r}, got {w!r} (rel. diff {rel:.3g} > rtol {rtol:g})")
    return bad


# ----------------------------------------------------------------------------- files / arquivos
def build_record(name: str) -> dict[str, Any]:
    """Full content of the reference golden file of ``name`` (no per-platform sections).

    PT-BR: Conteúdo completo do arquivo golden de referência de ``name`` (sem seções por plataforma).
    """
    from vektorran.core.config import load_scenario

    return {
        "scenario": name,
        "n_slots": SCENARIOS[name],
        "seed": int(load_scenario(name).simulation.seed),
        "generated_with": fingerprint(),
        "kpis": compute_kpis(name),
    }


def read_record(name: str) -> dict[str, Any] | None:
    path = golden_path(name)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_record(rec: dict[str, Any]) -> Path:
    path = golden_path(rec["scenario"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("scenarios", nargs="*", help="subset of the golden scenarios (default: all)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only compare, like the test; exit 1 on a mismatch")
    mode.add_argument(
        "--platform",
        action="store_true",
        help="keep the reference; store this platform's KPIs in its own section (for a platform whose "
        "results differ beyond the portable tolerance)",
    )
    args = ap.parse_args(argv)
    names = args.scenarios or list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        ap.error(f"not a golden scenario: {unknown} (choose from {list(SCENARIOS)})")
    fp = fingerprint()
    status = 0
    for name in names:
        old = read_record(name)
        if args.check:
            if old is None:
                print(f"{name}: no golden file")
                status = 1
                continue
            exp, tier, src = expected_for(old, fp)
            bad = compare(exp, compute_kpis(name, old["n_slots"]), *TOLERANCES[tier])
            print(f"{name}: {'ok' if not bad else 'MISMATCH'} ({tier} vs {src})")
            for line in bad:
                print(f"    {line}")
            status |= int(bool(bad))
        elif args.platform:
            if old is None:
                ap.error(f"{name}: no reference golden file; run without --platform first")
            sec = {"generated_with": fp, "kpis": compute_kpis(name, old["n_slots"])}
            old.setdefault("platforms", {})[platform_key(fp)] = sec
            print(f"{name}: wrote platforms[{platform_key(fp)}] in {write_record(old)}")
        else:
            # a new reference makes every per-platform section stale
            # PT: uma referência nova invalida todas as seções por plataforma
            print(f"{name}: wrote {write_record(build_record(name))}")
    return status


if __name__ == "__main__":
    sys.exit(main())
