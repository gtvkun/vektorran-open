"""Tables (CSV + Markdown) and figures (PNG) of the DRL benchmark from ``results/eval`` and
``results/runs`` (``docs/benchmark_drl.md``).

    python benchmarks/drl/report.py [--results benchmarks/drl/results]

Per benchmark: mean [95 % bootstrap CI] of every metric over the evaluation seeds and the paired
difference to proportional fair [95 % CI] (same seeds = same channels and arrivals), in
``tables/<bench>.csv`` / ``.md``; all rows in ``tables/summary.csv``. Figures: paired
difference of the primary metric to PF (``fig_primary.png``), throughput trade-off
(``fig_tradeoff.png``), QoS metrics (``fig_qos.png``), learning curves on the validation seeds
(``fig_learning_curves.png``).

PT-BR: Tabelas (CSV + Markdown) e figuras (PNG) do benchmark de DRL a partir de ``results/eval`` e ``results/runs``
(``docs/benchmark_drl.md``). Uso: ver o comando acima.

Por benchmark: média [IC bootstrap de 95 %] de cada métrica sobre as sementes de avaliação e a diferença pareada
para o proportional fair [IC de 95 %] (mesmas sementes = mesmos canais e chegadas), em ``tables/<bench>.csv`` /
``.md``; todas as linhas em ``tables/summary.csv``. Figuras: diferença pareada da métrica principal para o PF
(``fig_primary.png``), compromisso de vazão (``fig_tradeoff.png``), métricas de QoS (``fig_qos.png``), curvas de
aprendizado nas sementes de validação (``fig_learning_curves.png``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BENCHES = ["bench_fullbuffer_7", "bench_qos_mixed", "bench_mobility", "bench_multicell"]
REF = "proportional_fair"
DRL = ["ddpg", "td3", "sac", "ppo"]
LABEL = {
    "ddpg": "DDPG",
    "td3": "TD3",
    "sac": "SAC",
    "ppo": "PPO-rule",
    "round_robin": "RR",
    "proportional_fair": "PF",
    "max_ci": "Max C/I",
    "mlwdf": "M-LWDF",
    "exp_rule": "EXP rule",
    "log_rule": "LOG rule",
}
#: Fixed categorical order (reference palette of the dataviz method): DRL agents get the hues,
#: classic rules are neutral grays (identity also by label / marker, never color alone).
#: PT-BR: Ordem categórica fixa (paleta de referência do método de dataviz): os agentes de DRL recebem as cores, as
#: regras
#: clássicas são cinzas neutros (a identidade também vem do rótulo / marcador, nunca só da cor).
COLOR = {"ddpg": "#257de0", "td3": "#f47230", "sac": "#00b894", "ppo": "#f2a600"}
GRAY = "#8c8c8c"
INK, INK2 = "#191919", "#666666"
METRIC_LABEL = {
    "return": "episode return",
    "cell_tput_mbps": "cell throughput [Mbit/s]",
    "tput_mean_mbps": "mean UE throughput [Mbit/s]",
    "tput_p5_mbps": "5 %-ile UE throughput [Mbit/s]",
    "jain": "Jain index",
    "pf_utility": "PF utility (mean log Mbit/s)",
    "bler": "BLER",
    "delay_p95_ms": "packet delay p95 [ms]",
    "plr": "packet loss ratio",
    "pdb_violation_ratio": "PDB violation ratio",
}


def label(pol: str) -> str:
    base, _, suffix = pol.partition("-")
    return LABEL.get(base, base) + (f" ({suffix})" if suffix else "")


def load_eval(res: Path, bench: str) -> tuple[list[int], dict[str, dict[str, list[float]]]]:
    seeds: list[int] | None = None
    metrics: dict[str, dict[str, list[float]]] = {}
    for f in sorted((res / "eval" / bench).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if seeds is None:
            seeds = d["seeds"]
        elif d["seeds"] != seeds:
            raise ValueError(f"{f}: evaluation seeds differ from the other policies (not paired)")
        metrics[d["policy"]] = d["metrics"]
    return seeds or [], metrics


def order(pols: list[str]) -> list[str]:
    drl = [p for p in pols if p.split("-")[0] in DRL]
    base = [p for p in LABEL if p in pols and p not in DRL]
    return sorted(drl, key=lambda p: (DRL.index(p.split("-")[0]), p)) + base + [p for p in pols if p not in drl + base]


def summarize(res: Path) -> dict[str, list[dict]]:
    from vektorran.rl.bench import load_benchmark
    from vektorran.rl.evaluation import EvalResult

    tables = res / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[dict]] = {}
    allrows = []
    for bench in BENCHES:
        seeds, mets = load_eval(res, bench)
        if not mets or REF not in mets:
            continue
        spec = load_benchmark(bench)
        metrics = [m for m in spec.metrics if all(m in v for v in mets.values())]
        pols = order(list(mets))
        r = EvalResult(seeds=seeds, metrics={p: mets[p] for p in pols}, reference=REF)
        rows = r.summary(metrics)
        for row in rows:
            row["bench"] = bench
            row["n_seeds"] = len(seeds)
        out[bench] = rows
        allrows += rows
        _write_csv(tables / f"{bench}.csv", rows)
        (tables / f"{bench}.md").write_text(markdown(bench, rows, pols, metrics, len(seeds)), encoding="utf-8")
    _write_csv(tables / "summary.csv", allrows)
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = ["bench", "policy", "metric", "mean", "ci_low", "ci_high", "diff", "diff_ci_low", "diff_ci_high", "n_seeds"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fmt(x: float) -> str:
    if not np.isfinite(x):
        return "–"
    a = abs(x)
    return f"{x:.3f}" if a < 10 else f"{x:.1f}"


def markdown(bench: str, rows: list[dict], pols: list[str], metrics: list[str], n: int) -> str:
    """Table: mean [CI]; second line Δ vs PF [CI], bold when the CI excludes 0.

    PT-BR: Tabela: média [IC]; segunda linha Δ vs PF [IC], em negrito quando o IC exclui 0.
    """
    idx = {(r["policy"], r["metric"]): r for r in rows}
    head = "| policy | " + " | ".join(METRIC_LABEL.get(m, m) for m in metrics) + " |"
    lines = [head, "|---" * (len(metrics) + 1) + "|"]
    for p in pols:
        cells = []
        for m in metrics:
            r = idx[(p, m)]
            s = f"{_fmt(r['mean'])} [{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            if p != REF and np.isfinite(r["diff"]):
                d = f"Δ {r['diff']:+.3g} [{r['diff_ci_low']:+.3g}, {r['diff_ci_high']:+.3g}]"
                sig = r["diff_ci_low"] > 0 or r["diff_ci_high"] < 0
                s += "<br>" + (f"**{d}**" if sig else d)
            cells.append(s)
        lines.append(f"| {label(p)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- figures / figuras
def _style(ax: object) -> None:
    ax.spines[["top", "right"]].set_visible(False)  # type: ignore[attr-defined]
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")  # type: ignore[attr-defined]
    ax.tick_params(colors=INK2, labelsize=8)  # type: ignore[attr-defined]
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)  # type: ignore[attr-defined]
    ax.set_axisbelow(True)  # type: ignore[attr-defined]


def _color(p: str) -> str:
    return COLOR.get(p.split("-")[0], GRAY)


def fig_primary(res: Path, summ: dict[str, list[dict]], metric: str = "return") -> None:
    import matplotlib.pyplot as plt

    benches = [b for b in BENCHES if b in summ]
    fig, axes = plt.subplots(1, len(benches), figsize=(3.4 * len(benches), 3.6), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        rows = [r for r in summ[b] if r["metric"] == metric and r["policy"] != REF]
        rows = rows[::-1]
        y = np.arange(len(rows))
        for i, r in enumerate(rows):
            lo, hi = r["diff"] - r["diff_ci_low"], r["diff_ci_high"] - r["diff"]
            ax.errorbar(r["diff"], i, xerr=[[lo], [hi]], fmt="o", ms=6, color=_color(r["policy"]),
                        ecolor=_color(r["policy"]), elinewidth=2, capsize=0)  # fmt: skip
        ax.axvline(0, color=INK2, linewidth=1, linestyle="--")
        ax.set_yticks(y, [label(r["policy"]) for r in rows], fontsize=8, color=INK)
        ax.set_title(b, fontsize=9, color=INK)
        ax.set_xlabel(f"Δ {METRIC_LABEL.get(metric, metric)} vs PF", fontsize=8, color=INK2)
        _style(ax)
    fig.suptitle("Paired difference to proportional fair (mean, 95 % bootstrap CI, 20 seeds)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_primary.png", dpi=160)
    plt.close(fig)


def fig_tradeoff(res: Path, summ: dict[str, list[dict]]) -> None:
    import matplotlib.pyplot as plt

    benches = [b for b in ("bench_fullbuffer_7", "bench_mobility", "bench_multicell") if b in summ]
    if not benches:
        return
    fig, axes = plt.subplots(1, len(benches), figsize=(3.8 * len(benches), 3.6), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        idx = {(r["policy"], r["metric"]): r for r in summ[b]}
        pols = order(sorted({r["policy"] for r in summ[b]}))
        # policies with identical means (e.g. a best checkpoint that is PF, M-LWDF without
        # deadlines) are drawn once with a joint label
        # PT: políticas com médias idênticas (ex.: um melhor checkpoint que é o PF, M-LWDF sem prazos) são desenhadas
        # uma vez
        # com um rótulo conjunto
        groups: dict[tuple[float, float], list[str]] = {}
        for p in pols:
            key = (round(idx[(p, "cell_tput_mbps")]["mean"], 9), round(idx[(p, "tput_p5_mbps")]["mean"], 9))
            groups.setdefault(key, []).append(p)
        for members in groups.values():
            p = next((m for m in members if m.split("-")[0] not in DRL), members[0])
            x, y = idx[(p, "cell_tput_mbps")], idx[(p, "tput_p5_mbps")]
            drl = p.split("-")[0] in DRL
            ax.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["ci_low"]], [x["ci_high"] - x["mean"]]],
                        yerr=[[y["mean"] - y["ci_low"]], [y["ci_high"] - y["mean"]]], fmt="o" if drl else "s",
                        ms=7 if drl else 6, color=_color(p), elinewidth=1, alpha=0.95)  # fmt: skip
            text = " = ".join(label(m) for m in members)
            ax.annotate(
                text, (x["mean"], y["mean"]), textcoords="offset points", xytext=(5, 4), fontsize=6.5, color=INK
            )
        ax.set_xlabel("cell throughput [Mbit/s]", fontsize=8, color=INK2)
        ax.set_ylabel("5 %-ile UE throughput [Mbit/s]", fontsize=8, color=INK2)
        ax.set_title(b, fontsize=9, color=INK)
        _style(ax)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    fig.suptitle("Throughput / cell-edge trade-off (mean ± 95 % CI; DRL = circles, rules = squares)", fontsize=10)
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_tradeoff.png", dpi=160)
    plt.close(fig)


def fig_qos(res: Path, summ: dict[str, list[dict]]) -> None:
    import matplotlib.pyplot as plt

    b = "bench_qos_mixed"
    if b not in summ:
        return
    mets = ["delay_p95_ms", "pdb_violation_ratio", "cell_tput_mbps"]
    idx = {(r["policy"], r["metric"]): r for r in summ[b]}
    pols = order(sorted({r["policy"] for r in summ[b]}))[::-1]
    fig, axes = plt.subplots(1, len(mets), figsize=(3.6 * len(mets), 3.6), sharey=True)
    for ax, m in zip(axes, mets, strict=True):
        for i, p in enumerate(pols):
            r = idx.get((p, m))
            if r is None or not np.isfinite(r["mean"]):
                continue
            ax.barh(i, r["mean"], height=0.6, color=_color(p))
            ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]], fmt="none",
                        ecolor=INK, elinewidth=1)  # fmt: skip
        ax.set_yticks(np.arange(len(pols)), [label(p) for p in pols], fontsize=8)
        ax.set_xlabel(METRIC_LABEL[m], fontsize=8, color=INK2)
        _style(ax)
    fig.suptitle("bench_qos_mixed: QoS metrics on the evaluation seeds (mean, 95 % CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_qos.png", dpi=160)
    plt.close(fig)


def fig_learning(res: Path) -> None:
    import matplotlib.pyplot as plt

    sel_file = res / "selected.json"
    sel = json.loads(sel_file.read_text(encoding="utf-8"))["selected"] if sel_file.is_file() else {}
    benches = [b for b in BENCHES if b in sel]
    if not benches:
        return
    fig, axes = plt.subplots(1, len(benches), figsize=(3.6 * len(benches), 3.4), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        pf = None
        for algo in DRL:
            if algo not in sel[b]:
                continue
            f = res / sel[b][algo] / "val_curve.csv"
            if not f.is_file():
                continue
            with open(f, encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            x = np.array([float(r["steps"]) for r in rows]) / 1e3
            y = np.array([float(r["return"]) for r in rows])
            ax.plot(x, y, color=COLOR[algo], linewidth=2, marker="o", ms=3, label=LABEL[algo])
            if algo != "ppo" and pf is None:
                pf = y[0]  # step-0 actor outputs a = 0, i.e. exactly PF
                # PT: no passo 0 o ator produz a = 0, isto é, exatamente o PF
        if pf is not None:
            ax.axhline(pf, color=INK2, linestyle="--", linewidth=1)
            ax.annotate("PF", (ax.get_xlim()[0], pf), textcoords="offset points", xytext=(2, 3), fontsize=7, color=INK2)
        ax.set_title(b, fontsize=9)
        ax.set_xlabel("training steps [×1000]", fontsize=8, color=INK2)
        ax.set_ylabel("validation return (3 seeds)", fontsize=8, color=INK2)
        _style(ax)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Learning curves (deterministic policy on the validation seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_learning_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument(
        "--publish",
        action="store_true",
        help="copy tables to benchmarks/drl/reference/ and figures to docs/assets/benchmark_drl/ (versioned)",
    )
    a = ap.parse_args()
    res = Path(a.results)
    (res / "figures").mkdir(parents=True, exist_ok=True)
    summ = summarize(res)
    fig_primary(res, summ)
    fig_tradeoff(res, summ)
    fig_qos(res, summ)
    fig_learning(res)
    if a.publish:
        import shutil

        ref = HERE / "reference"
        figs = HERE.parents[1] / "docs" / "assets" / "benchmark_drl"
        ref.mkdir(exist_ok=True)
        figs.mkdir(parents=True, exist_ok=True)
        for f in (res / "tables").glob("*.*"):
            shutil.copy2(f, ref / f.name)
        for f in [res / "selected.json"]:
            if f.is_file():
                shutil.copy2(f, ref / f.name)
        for f in (res / "figures").glob("*.png"):
            shutil.copy2(f, figs / f.name)
    for b in summ:
        print(f"\n## {b}\n")
        print((res / "tables" / f"{b}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
