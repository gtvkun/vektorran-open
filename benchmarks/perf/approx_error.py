"""Speed and KPI error of the opt-in speed/accuracy knobs against the exact default run.

For each variant (a set of scenario overrides) the scenario runs for ``--slots`` slots with the
catalog seed and the summary KPIs are compared with those of the unmodified scenario: relative
error of the mean / 5th-percentile UE throughput, absolute error [dB] of the mean effective and
wideband SINR and the BLER difference, plus the speed-up in slots per second.

Usage::

    python benchmarks/perf/approx_error.py 3gpp_uma --slots 400
    python benchmarks/perf/approx_error.py drl_small --variant channel.fading.params.update_period_slots=4

PT-BR: Velocidade e erro de KPI dos ajustes opcionais de velocidade/precisão contra a execução exata padrão.

Para cada variante (um conjunto de sobrescritas do cenário) o cenário roda por ``--slots`` slots com a semente do
catálogo e os KPIs de resumo são comparados com os do cenário sem modificação: erro relativo da vazão média / do
5º percentil por UE, erro absoluto [dB] da SINR efetiva e wideband médias e a diferença de BLER, mais o ganho de
velocidade em slots por segundo.
"""

from __future__ import annotations

import argparse
from typing import Any

#: Default variants: name -> overrides. / PT: Variantes padrão: nome -> sobrescritas.
VARIANTS: dict[str, dict[str, Any]] = {
    "hold2": {"channel.fading.params.update_period_slots": 2},
    "hold4": {"channel.fading.params.update_period_slots": 4},
    "hold8": {"channel.fading.params.update_period_slots": 8},
    "topk4": {"channel.fading.params.top_k_cells": 4},
    "nsin8": {"channel.fading.params.n_sinusoids": 8},
    "hold4+topk4": {"channel.fading.params.update_period_slots": 4, "channel.fading.params.top_k_cells": 4},
    # reference: another drop (seed) of the exact model = the statistical noise floor of the KPIs
    # PT: referência: outro drop (semente) do modelo exato = o piso de ruído estatístico dos KPIs
    "seed2 (noise floor)": {"simulation.seed": 2},
    # reference: another small-scale realization only (same drop, other fading hash seed)
    # PT: referência: só outra realização de pequena escala (mesmo drop, outra semente de hash do desvanecimento)
    "fading reseed (noise floor)": {"_fading_seed": 12345},
}


def run(name: str, n: int, overrides: dict[str, Any], timing: tuple[int, int]) -> tuple[dict[str, float], float]:
    """(summary of ``n`` slots, slots per second) of ``name`` with ``overrides``. The speed is the best of
    ``timing[1]`` blocks of ``timing[0]`` slots (``bench.measure``), robust to background load.

    PT-BR: (resumo de ``n`` slots, slots por segundo) de ``name`` com ``overrides``. A velocidade é a melhor de
    ``timing[1]`` blocos de ``timing[0]`` slots (``bench.measure``), robusta a carga de fundo.
    """
    from vektorran.core.engine import Simulator

    ov = {k: v for k, v in overrides.items() if not k.startswith("_")}
    sim = Simulator(name, overrides=ov or None)
    if "_fading_seed" in overrides:  # hash seed of the TDL/ray models, drawn on their first call otherwise
        # PT: semente de hash dos modelos TDL/raios, sorteada na primeira chamada caso contrário
        sim.fading._seed = int(overrides["_fading_seed"])
    for _ in range(n):
        sim.step()
    sps = float(_bench().measure(name, timing[0], overrides=ov, repeat=timing[1])["sps"])
    return sim.summary(), sps


def _bench() -> Any:
    """The sibling ``bench.py`` module (benchmarks/perf is not a package).

    PT-BR: O módulo irmão ``bench.py`` (benchmarks/perf não é um pacote).
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("vektorran_perf_bench", Path(__file__).with_name("bench.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare(ref: dict[str, float], var: dict[str, float]) -> dict[str, float]:
    """KPI errors of ``var`` w.r.t. ``ref``.

    PT-BR: Erros de KPI de ``var`` em relação a ``ref``.
    """

    def rel(k: str) -> float:
        return 100.0 * (var[k] - ref[k]) / ref[k] if ref.get(k) else float("nan")

    def dif(k: str) -> float:
        return var[k] - ref[k] if k in ref and k in var else float("nan")

    return {
        "mean_tput_%": rel("mean_ue_tput_mbps"),
        "p5_tput_%": rel("p5_ue_tput_mbps"),
        "eff_sinr_dB": dif("mean_effective_sinr_db"),
        "wb_sinr_dB": dif("mean_wideband_sinr_db"),
        "bler": dif("bler"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--slots", type=int, default=300)
    ap.add_argument("--variant", action="append", default=[], metavar="KEY=VALUE[,KEY=VALUE]")
    ap.add_argument("--time-slots", type=int, default=40, help="slots per timed block")
    ap.add_argument("--repeat", type=int, default=3, help="timed blocks (the fastest is kept)")
    args = ap.parse_args(argv)
    import yaml

    variants = dict(VARIANTS)
    if args.variant:
        variants = {}
        for spec in args.variant:
            variants[spec] = {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in spec.split(","))}
    timing = (args.time_slots, args.repeat)
    ref, sps0 = run(args.scenario, args.slots, {}, timing)
    print(f"{args.scenario}, {args.slots} slots; exact: {sps0:.1f} slots/s")
    print("| variant | speed-up | mean tput [%] | p5 tput [%] | eff. SINR [dB] | WB SINR [dB] | BLER diff |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for vname, ov in variants.items():
        summ, sps = run(args.scenario, args.slots, ov, timing)
        e = compare(ref, summ)
        print(
            f"| {vname} | {sps / sps0:.2f}x | {e['mean_tput_%']:+.2f} | {e['p5_tput_%']:+.2f} | "
            f"{e['eff_sinr_dB']:+.3f} | {e['wb_sinr_dB']:+.3f} | {e['bler']:+.4f} |",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
