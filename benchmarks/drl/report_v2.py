"""Tables and figures of the DRL benchmark v2 (``docs/benchmark_drl.md``, "Benchmark v2").

    python benchmarks/drl/report_v2.py [--results benchmarks/drl/results/v2] [--publish]

v2 publishes the baselines only (reference protocol; bring your own agent). Agents evaluated into
``eval/<bench>/<algo>-s<seed>.json`` (``evaluate.py --run-dir``) are aggregated over their
training seeds (best validation checkpoint and last checkpoint). Per benchmark:

* ``tables/<bench>.csv`` — every evaluated policy: mean [95 % CI] of every metric and the
  paired difference to PF [95 % CI] (same evaluation seeds = same channels and arrivals);
* ``tables/<bench>_agents.csv`` / ``.md`` — per agent and checkpoint: the paired difference of
  the primary metric to PF of each training seed, their mean, and a 95 % bootstrap CI of the
  pooled paired differences (training seeds × evaluation seeds), next to the baselines.

Figures (``figures/``): ``fig_v2_primary.png`` (paired difference to PF), ``fig_v2_tradeoff.png``,
``fig_v2_sweep.png`` (calibration sweep of the fairness weight) and, with ``--learning``,
``fig_v2_learning.png`` (validation return over training seeds).

PT-BR: Tabelas e figuras do benchmark de DRL v2 (``docs/benchmark_drl.md``, "Benchmark v2"). Uso: ver o comando acima.

O v2 publica só as referências (protocolo de referência; traga seu próprio agente). Agentes avaliados em
``eval/<bench>/<algo>-s<seed>.json`` (``evaluate.py --run-dir``) são agregados sobre suas sementes de treinamento
(melhor checkpoint de validação e último checkpoint). Por benchmark:

* ``tables/<bench>.csv`` — toda política avaliada: média [IC de 95 %] de cada métrica e a diferença pareada para o
  PF [IC de 95 %] (mesmas sementes de avaliação = mesmos canais e chegadas);
* ``tables/<bench>_agents.csv`` / ``.md`` — por agente e checkpoint: a diferença pareada da métrica principal
  para o PF de cada semente de treinamento, a média delas e um IC bootstrap de 95 % das diferenças pareadas agrupadas
  (sementes de treinamento × sementes de avaliação), ao lado das referências.

Figuras (``figures/``): ``fig_v2_primary.png`` (diferença pareada para o PF), ``fig_v2_tradeoff.png``,
``fig_v2_sweep.png`` (varredura de calibração do peso de justiça) e, com ``--learning``, ``fig_v2_learning.png``
(retorno de validação sobre as sementes de treinamento).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from report import GRAY, INK, INK2, METRIC_LABEL, _fmt, _style, _write_csv, load_eval  # noqa: E402

BENCHES = ["bench_fullbuffer_7_v2", "bench_qos_mixed_v2", "bench_mobility_v2", "bench_multicell_v2"]
REF = "proportional_fair"
DRL = ["sac", "td3", "ddpg", "ppo", "maskppo"]
LABEL = {
    "sac": "SAC-set",
    "td3": "TD3-set",
    "ddpg": "DDPG-set",
    "ppo": "PPO-rule",
    "maskppo": "MaskablePPO-RB",
    "round_robin": "RR",
    "proportional_fair": "PF",
    "max_ci": "Max C/I",
    "mlwdf": "M-LWDF",
    "exp_rule": "EXP rule",
    "log_rule": "LOG rule",
}
COLOR = {"ddpg": "#257de0", "td3": "#f47230", "sac": "#00b894", "ppo": "#f2a600", "maskppo": "#8e5bd6"}
RUN_RE = re.compile(r"^(?P<algo>[a-z0-9.]+)-s(?P<seed>\d+)(?P<rest>(-xfer)?(-final)?)$")


def base_label(p: str) -> str:
    if p.startswith("gpf_b"):
        return f"GPF β={p[5:]}"
    return LABEL.get(p, p)


def split_algo(name: str) -> tuple[str, str]:
    """``"sacg0.99"`` → ``("sac", "g0.99")`` (algorithm + tuning-variant tag).

    PT-BR: ``"sacg0.99"`` → ``("sac", "g0.99")`` (algoritmo + tag da variante de ajuste).
    """
    base = next((a for a in sorted(DRL, key=len, reverse=True) if name.startswith(a)), name)
    return base, name[len(base) :]


def group_label(algo: str, variant: str) -> str:
    v = {"best": "", "final": " (final)", "xfer": " (transfer)", "xfer-final": " (transfer, final)"}[variant]
    base, tag = split_algo(algo)
    return LABEL.get(base, base) + (f" [{tag}]" if tag else "") + v


def parse(p: str) -> tuple[str, int, str] | None:
    m = RUN_RE.match(p)
    if not m:
        return None
    rest = m["rest"].lstrip("-") or "best"
    return m["algo"], int(m["seed"]), rest


def _boot(d: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = rng.choice(d, (n, d.size)).mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(res: Path) -> dict[str, dict]:
    from vektorran.rl.bench import load_benchmark
    from vektorran.rl.evaluation import EvalResult

    tables = res / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    for bench in BENCHES:
        seeds, mets = load_eval(res, bench)
        if not mets or REF not in mets:
            continue
        spec = load_benchmark(bench)
        metrics = [m for m in spec.metrics if all(m in v for v in mets.values())]
        r = EvalResult(seeds=seeds, metrics=mets, reference=REF)
        rows = r.summary(metrics)
        for row in rows:
            row["bench"] = bench
            row["n_seeds"] = len(seeds)
        _write_csv(tables / f"{bench}.csv", rows)
        pm = spec.primary_metric
        ref = np.asarray(mets[REF][pm])
        groups: dict[tuple[str, str], dict[int, str]] = {}
        for p in mets:
            g = parse(p)
            if g:
                groups.setdefault((g[0], g[2]), {})[g[1]] = p
        agg = []

        def gkey(kv: tuple) -> tuple:
            return DRL.index(split_algo(kv[0][0])[0]), kv[0][0], kv[0][1]

        for (algo, variant), by_seed in sorted(groups.items(), key=gkey):
            diffs = {s: np.asarray(mets[p][pm]) - ref for s, p in sorted(by_seed.items())}
            pooled = np.concatenate(list(diffs.values()))
            lo, hi = _boot(pooled)
            per = [float(d.mean()) for d in diffs.values()]
            row = {"bench": bench, "agent": algo, "variant": variant, "label": group_label(algo, variant),
                   "n_train_seeds": len(per), "per_seed": per, "mean": float(np.mean(per)),
                   "min": float(np.min(per)), "max": float(np.max(per)), "ci_low": lo, "ci_high": hi}  # fmt: skip
            for m in metrics:
                row[f"{m}_mean"] = float(np.nanmean([np.nanmean(mets[p][m]) for p in by_seed.values()]))
            agg.append(row)
        base = []
        for p in mets:
            if parse(p):
                continue
            d = np.asarray(mets[p][pm]) - ref
            lo, hi = _boot(d) if p != REF else (0.0, 0.0)
            row = {"bench": bench, "agent": p, "variant": "rule", "label": base_label(p), "n_train_seeds": 0,
                   "per_seed": [], "mean": float(d.mean()), "min": float(d.mean()), "max": float(d.mean()),
                   "ci_low": lo, "ci_high": hi}  # fmt: skip
            for m in metrics:
                row[f"{m}_mean"] = float(np.nanmean(mets[p][m]))
            base.append(row)
        order = [*LABEL]
        base.sort(key=lambda r: (order.index(r["agent"]) if r["agent"] in order else 99, r["agent"]))
        out[bench] = {"rows": rows, "agents": agg, "rules": base, "metrics": metrics, "pm": pm, "n": len(seeds)}
        with open(tables / f"{bench}_agents.csv", "w", newline="", encoding="utf-8") as fh:
            keys = ["bench", "label", "agent", "variant", "n_train_seeds", "per_seed", "mean", "min", "max",
                    "ci_low", "ci_high", *[f"{m}_mean" for m in metrics]]  # fmt: skip
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r_ in agg + base:
                w.writerow({**r_, "per_seed": " ".join(f"{x:+.2f}" for x in r_["per_seed"])})
        (tables / f"{bench}_agents.md").write_text(markdown(out[bench]), encoding="utf-8")
    return out


def markdown(s: dict) -> str:
    ms = [m for m in s["metrics"] if m != s["pm"]][:4]
    head = ["policy", f"Δ {s['pm']} vs PF (per training seed)", "mean Δ [pooled 95 % CI]", s["pm"]]
    head += [METRIC_LABEL.get(m, m) for m in ms]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for r in s["agents"] + s["rules"]:
        sig = r["ci_low"] > 0 or r["ci_high"] < 0
        d = f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]" if r["agent"] != REF else "reference"
        per = ", ".join(f"{x:+.1f}" for x in r["per_seed"]) or "–"
        cells = [r["label"], per, f"**{d}**" if sig and r["agent"] != REF else d, _fmt(r[f"{s['pm']}_mean"])]
        cells += [_fmt(r[f"{m}_mean"]) for m in ms]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _color(agent: str) -> str:
    return COLOR.get(split_algo(agent)[0], GRAY)


def fig_primary(res: Path, summ: dict[str, dict]) -> None:
    import matplotlib.pyplot as plt

    benches = [b for b in BENCHES if b in summ]
    fig, axes = plt.subplots(1, len(benches), figsize=(4.0 * len(benches), 4.4), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        s = summ[b]
        rows = [r for r in s["agents"] + s["rules"] if r["agent"] != REF][::-1]
        for i, r in enumerate(rows):
            c = _color(r["agent"])
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, linewidth=2)
            ax.plot(r["mean"], i, "D" if r["n_train_seeds"] else "s", color=c, ms=6)
            for x in r["per_seed"]:
                ax.plot(x, i, "o", mfc="white", mec=c, ms=4)
        ax.axvline(0, color=INK2, linewidth=1, linestyle="--")
        ax.set_yticks(np.arange(len(rows)), [r["label"] for r in rows], fontsize=7.5, color=INK)
        ax.set_title(b, fontsize=9, color=INK)
        ax.set_xlabel(f"Δ {METRIC_LABEL.get(s['pm'], s['pm'])} vs PF", fontsize=8, color=INK2)
        _style(ax)
    agents = any(s["agents"] for s in summ.values())
    fig.suptitle(
        "v2: paired difference to PF (20 eval seeds; DRL: ◇ mean over training seeds, ○ each seed, "
        "bar = pooled 95 % CI)"
        if agents
        else "v2 baselines: paired difference to PF (20 evaluation seeds, bar = 95 % bootstrap CI)",
        fontsize=9.5,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_v2_primary.png", dpi=160)
    plt.close(fig)


def fig_tradeoff(res: Path, summ: dict[str, dict]) -> None:
    import matplotlib.pyplot as plt

    benches = [b for b in ("bench_fullbuffer_7_v2", "bench_mobility_v2", "bench_multicell_v2") if b in summ]
    if not benches:
        return
    fig, axes = plt.subplots(1, len(benches), figsize=(4.2 * len(benches), 3.8), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        for r in summ[b]["agents"] + summ[b]["rules"]:
            if r["variant"] in ("final", "xfer-final"):
                continue
            x, y = r.get("cell_tput_mbps_mean"), r.get("tput_p5_mbps_mean")
            if x is None or y is None:
                continue
            drl = bool(r["n_train_seeds"])
            ax.plot(x, y, "D" if drl else "s", color=_color(r["agent"]), ms=6)
            ax.annotate(r["label"], (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=INK)
        ax.set_xlabel("cell throughput [Mbit/s]", fontsize=8, color=INK2)
        ax.set_ylabel("5 %-ile UE throughput [Mbit/s]", fontsize=8, color=INK2)
        ax.set_title(b, fontsize=9, color=INK)
        _style(ax)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    agents = any(s["agents"] for s in summ.values())
    fig.suptitle(
        "v2: throughput / cell-edge trade-off (means" + ("; DRL = ◇ mean over training seeds)" if agents else ")"),
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_v2_tradeoff.png", dpi=160)
    plt.close(fig)


def fig_learning(res: Path) -> None:
    import matplotlib.pyplot as plt

    benches = [b for b in BENCHES if (res / "runs" / b).is_dir()]
    if not benches:
        return
    fig, axes = plt.subplots(1, len(benches), figsize=(4.2 * len(benches), 3.6), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        pf = None
        for algo in DRL:
            curves = []
            for d in sorted((res / "runs" / b).glob(f"{algo}_s[0-9]*")):
                f = d / "val_curve.csv"
                if f.is_file():
                    with open(f, encoding="utf-8") as fh:
                        rows = list(csv.DictReader(fh))
                    steps = np.array([float(r["steps"]) for r in rows])
                    curves.append((steps, np.array([float(r["return"]) for r in rows])))
            if not curves:
                continue
            n = min(len(c[0]) for c in curves)
            x = curves[0][0][:n] / 1e3
            y = np.stack([c[1][:n] for c in curves])
            ax.fill_between(x, y.min(0), y.max(0), color=COLOR[algo], alpha=0.15, linewidth=0)
            ax.plot(x, y.mean(0), color=COLOR[algo], linewidth=2, label=f"{LABEL[algo]} ({len(curves)} seeds)")
            if algo in ("sac", "td3", "ddpg") and pf is None:
                pf = float(y[:, 0].mean())  # step-0 actor outputs a = 0, i.e. exactly PF
                # PT: no passo 0 o ator produz a = 0, isto é, exatamente o PF
        if pf is not None:
            ax.axhline(pf, color=INK2, linestyle="--", linewidth=1)
            ax.annotate("PF", (ax.get_xlim()[0], pf), textcoords="offset points", xytext=(2, 3), fontsize=7, color=INK2)
        ax.set_title(b, fontsize=9)
        ax.set_xlabel("training steps [×1000]", fontsize=8, color=INK2)
        ax.set_ylabel("validation return (5 seeds)", fontsize=8, color=INK2)
        _style(ax)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("v2 learning curves (mean and range over training seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_v2_learning.png", dpi=160)
    plt.close(fig)


def fig_sweep(res: Path, weights: tuple[float, ...] = (0.6, 1.0, 1.5), chosen: float = 1.0) -> None:
    import matplotlib.pyplot as plt

    f = res / "sweep_bench_fullbuffer_7_v2.json"
    if not f.is_file():
        return
    d = json.loads(f.read_text(encoding="utf-8"))["rows"]
    betas = sorted(float(k[5:]) for k in d if k.startswith("gpf_b"))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    shades = {0.6: "#9fc5f0", 1.0: "#257de0", 1.5: "#0b3d7a"}
    for w in weights:
        ys, los, his = [], [], []
        pf = np.array([r["sum_throughput"] + w * r["sum_jain"] for r in d["gpf_b1"]])
        for b in betas:
            v = np.array([r["sum_throughput"] + w * r["sum_jain"] for r in d[f"gpf_b{b:g}"]]) - pf
            lo, hi = _boot(v)
            ys.append(v.mean())
            los.append(lo)
            his.append(hi)
        c = shades.get(w, GRAY)
        ax.fill_between(betas, los, his, color=c, alpha=0.18, linewidth=0)
        ax.plot(betas, ys, "o-", color=c, linewidth=2.4 if w == chosen else 1.4, ms=4,
                label=f"w = {w:g}" + (" (v2)" if w == chosen else ""))  # fmt: skip
        rr = np.mean([r["sum_throughput"] + w * r["sum_jain"] for r in d["round_robin"]]) - pf.mean()
        ax.plot([betas[-1] * 1.08], [rr], "s", color=c, ms=5)
    ax.axhline(0, color=INK2, linestyle="--", linewidth=1)
    ax.set_xscale("symlog", linthresh=1.0)
    ticks = [b for b in betas if b in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)]
    ax.set_xticks(ticks, [f"{b:g}" for b in ticks], fontsize=7)
    ax.set_xlabel("β of the generalized PF rule r / R̄^β (0 = Max C/I, 1 = PF); ■ = round robin", fontsize=8)
    ax.set_ylabel("Δ return vs PF (paired, 10 calibration seeds)", fontsize=8, color=INK2)
    _style(ax)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Return = Σ throughput + w · Σ Jain on bench_fullbuffer_7_v2", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(res / "figures" / "fig_v2_sweep.png", dpi=160)
    plt.close(fig)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results" / "v2"))
    ap.add_argument(
        "--publish",
        action="store_true",
        help="copy tables to benchmarks/drl/reference/v2/ and figures to docs/assets/benchmark_drl/",
    )
    ap.add_argument("--learning", action="store_true", help="also plot the learning curves of results/v2/runs")
    a = ap.parse_args()
    res = Path(a.results)
    (res / "figures").mkdir(parents=True, exist_ok=True)
    summ = summarize(res)
    if summ:
        fig_primary(res, summ)
        fig_tradeoff(res, summ)
    if a.learning:  # only for your own runs; v2 publishes no trained agents
        # PT: só para as suas execuções; o v2 não publica agentes treinados
        fig_learning(res)
    fig_sweep(res)
    if a.publish:
        import shutil

        ref = HERE / "reference" / "v2"
        figs = HERE.parents[1] / "docs" / "assets" / "benchmark_drl"
        ref.mkdir(parents=True, exist_ok=True)
        figs.mkdir(parents=True, exist_ok=True)
        for f in (res / "tables").glob("*.*"):
            shutil.copy2(f, ref / f.name)
        for f in res.glob("sweep_*.json"):
            shutil.copy2(f, ref / f.name)
        for f in (res / "figures").glob("fig_v2_*.png"):
            if f.name != "fig_v2_learning.png" or a.learning:
                shutil.copy2(f, figs / f.name)
    for b, s in summ.items():
        print(f"\n## {b}\n")
        print(markdown(s))


if __name__ == "__main__":
    main()
