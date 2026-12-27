"""``vektor csi`` — CSI-prediction tooling (``docs/specs/csi_prediction.md``).

* ``vektor csi dataset`` — record aged/fresh CSI pairs for a scenario at several speeds;
* ``vektor csi train`` — train a GRU / LSTM / Transformer (PyTorch) or fit an AR model;
* ``vektor csi evaluate`` — NMSE vs horizon/speed (dataset, and Jakes coefficients) and the
  system-level BLER / throughput with and without prediction, OLLA on/off.

All long runs are resumable (existing files / finished runs are skipped).

PT-BR: ``vektor csi`` — ferramentas de predição de CSI (``docs/specs/csi_prediction.md``).

* ``vektor csi dataset`` — grava pares de CSI envelhecida/fresca de um cenário em várias velocidades;
* ``vektor csi train`` — treina um GRU / LSTM / Transformer (PyTorch) ou ajusta um modelo AR;
* ``vektor csi evaluate`` — NMSE vs horizonte/velocidade (conjunto de dados e coeficientes de Jakes) e BLER / vazão em
  nível de sistema com e sem predição, OLLA ligado/desligado.

Todas as execuções longas são retomáveis (arquivos existentes / execuções terminadas são pulados).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

__all__ = ["register"]


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.replace(";", ",").split(",") if x.strip()]


def _ints(s: str) -> list[int]:
    out: list[int] = []
    for part in s.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":")[:2]
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _overrides(items: list[str] | None) -> dict[str, Any]:
    import yaml

    ov: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise typer.BadParameter(f"--set expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        ov[k.strip()] = yaml.safe_load(v)
    return ov


def _predictors(items: list[str] | None) -> dict[str, Any]:
    """``label=name`` / ``label=name:{json params}`` / ``name`` / ``label=model.npz|.onnx``.

    PT-BR: ``rótulo=nome`` / ``rótulo=nome:{params json}`` / ``nome`` / ``rótulo=modelo.npz|.onnx``.
    """
    out: dict[str, Any] = {}
    for it in items or ["none", "ar", "kalman"]:
        label, _, spec = it.partition("=")
        if not spec:
            spec = label
        if spec.endswith((".npz", ".onnx")):
            out[label] = {"name": "nn", "params": {"model": spec}}
        elif ":" in spec and spec.split(":", 1)[1].lstrip().startswith("{"):
            name, params = spec.split(":", 1)
            out[label] = {"name": name, "params": json.loads(params)}
        else:
            out[label] = {"name": spec, "params": {}}
    return out


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    """Add the ``csi`` command group to the main CLI.

    PT-BR: Acrescenta o grupo de comandos ``csi`` à CLI principal.
    """
    csi_app = typer.Typer(help="CSI prediction: datasets, training and evaluation of csi_predictor models.")
    app.add_typer(csi_app, name="csi")

    @csi_app.command("dataset")
    def csi_dataset(
        scenario: str = typer.Option("3gpp_uma", "--scenario", help="Catalog scenario or YAML."),
        speeds: str = typer.Option("3,30,60,120", "--speeds", help="UE speeds [km/h], comma separated."),
        out: Path = typer.Option(Path("csi_dataset"), "--out", help="Output folder (one .npz per run)."),
        seeds: str = typer.Option("1", "--seeds", help="Seeds: '1,2,3' or '1:4'."),
        n_slots: int = typer.Option(2000, "--slots", help="Slots per run."),
        speed_mode: str = typer.Option("doppler", "--speed-mode", help="doppler (fading only) | mobility."),
        workers: int = typer.Option(1, "--workers", help="Parallel processes."),
        sets: list[str] = typer.Option(None, "--set", help="Scenario override key=value (repeatable)."),
    ) -> None:
        """Record aged/fresh CSI pairs (resumable: existing run files are kept).

        PT-BR: Grava pares de CSI envelhecida/fresca (retomável: arquivos de execução existentes são mantidos).
        """
        from vektorran.phy.prediction.dataset import generate_dataset

        files = generate_dataset(scenario, _floats(speeds), out, seeds=_ints(seeds), n_slots=n_slots,
                                 overrides=_overrides(sets), speed_mode=speed_mode, workers=workers,
                                 progress=typer.echo)  # fmt: skip
        typer.echo(f"{len(files)} run file(s) in {out}")

    @csi_app.command("train")
    def csi_train(
        dataset: Path = typer.Argument(..., help="Dataset folder or run file."),
        out: Path = typer.Option(Path("csi_models/gru"), "--out", help="Model path stem (.onnx/.npz/.json)."),
        arch: str = typer.Option("gru", "--model", help="gru | lstm | transformer | ar."),
        window: int = typer.Option(8, "--window", help="Reports per input sequence."),
        hidden: int = typer.Option(32, "--hidden"),
        layers: int = typer.Option(1, "--layers"),
        epochs: int = typer.Option(30, "--epochs"),
        max_samples: int = typer.Option(400_000, "--max-samples"),
        column: str = typer.Option(None, "--column", help="Train on one feature (e.g. cqi_wb); default all."),
        order: int = typer.Option(4, "--order", help="AR order (--model ar)."),
        threads: int = typer.Option(2, "--threads", help="CPU threads for PyTorch."),
        seed: int = typer.Option(0, "--seed"),
    ) -> None:
        """Train a learned predictor (needs the `ml` extra) or fit AR coefficients (resumable).

        PT-BR: Treina um preditor aprendido (precisa do extra `ml`) ou ajusta coeficientes AR (retomável).
        """
        from vektorran.core import registry

        if arch != "ar" and registry.missing_extra("ml"):
            typer.echo("error: training needs PyTorch: pip install 'vektorran[ml]' (or use --model ar)", err=True)
            raise typer.Exit(1)
        from vektorran.phy.prediction.training import train_predictor

        meta = train_predictor(dataset, out, arch=arch, window=window, hidden=hidden, layers=layers, epochs=epochs,
                               max_samples=max_samples, column=column, order=order, threads=threads, seed=seed,
                               progress=typer.echo)  # fmt: skip
        if "val_gain_db" in meta:
            typer.echo(f"validation gain over last value: {meta['val_gain_db']:.2f} dB")

    @csi_app.command("evaluate")
    def csi_evaluate(
        dataset: Path = typer.Option(None, "--dataset", help="Dataset for NMSE vs horizon (offline)."),
        predictors: list[str] = typer.Option(
            None, "--predictor", "-p", help="label=name | label=name:{json} | label=model.npz (repeatable)."
        ),
        horizons: str = typer.Option("0:24", "--horizons", help="Horizons [slots] for the NMSE curves."),
        column: str = typer.Option("cqi_wb", "--column", help="Feature for the offline NMSE ('all' = every one)."),
        jakes: bool = typer.Option(False, "--jakes/--no-jakes", help="Also NMSE of Jakes channel coefficients."),
        system: bool = typer.Option(False, "--system/--no-system", help="Run the system-level BLER/throughput grid."),
        scenario: str = typer.Option("3gpp_uma", "--scenario"),
        speeds: str = typer.Option("3,30,60,120", "--speeds"),
        olla: str = typer.Option("on,off", "--olla", help="on,off | on | off."),
        seeds: str = typer.Option("1", "--seeds"),
        n_slots: int = typer.Option(2000, "--slots"),
        workers: int = typer.Option(1, "--workers"),
        sets: list[str] = typer.Option(None, "--set", help="Scenario override key=value (repeatable)."),
        out: Path = typer.Option(Path("csi_eval"), "--out", help="Output folder (CSV/JSONL/markdown)."),
    ) -> None:
        """NMSE vs horizon/speed and system-level BLER/throughput (resumable).

        PT-BR: NMSE vs horizonte/velocidade e BLER/vazão em nível de sistema (retomável).
        """
        import csv

        from vektorran.phy.prediction import evaluation as ev

        out.mkdir(parents=True, exist_ok=True)
        preds = _predictors(predictors)
        hz = _ints(horizons)
        md: list[str] = []

        def save(name: str, rows: list[dict[str, Any]], cols: list[str]) -> None:
            if not rows:
                return
            with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            md.extend([f"## {name}", "", _table(rows, cols), ""])
            typer.echo(f"\n{name}:\n" + _table(rows, cols))

        if dataset is not None:
            from vektorran.phy.prediction.dataset import load_csi_dataset

            rows = ev.offline_nmse(load_csi_dataset(dataset), preds, hz, None if column == "all" else column)
            cols = ["predictor", "speed_kmh", "horizon_slots", "nmse", "nmse_db", "rmse"]
            save("nmse_offline", rows, cols + (["cqi_acc", "cqi_over"] if column == "cqi_wb" else []))
        if jakes:
            classical = {k: v for k, v in preds.items() if v["name"] != "nn"}
            rows = ev.coefficient_nmse(classical, _floats(speeds), hz)
            save("nmse_jakes", rows, ["predictor", "speed_kmh", "horizon_slots", "fd_hz", "nmse_db"])
        if system:
            ol = [x.strip() == "on" for x in olla.split(",") if x.strip()]
            rows = ev.system_eval(scenario, preds, _floats(speeds), out / "system.jsonl", olla=ol, seeds=_ints(seeds),
                                  n_slots=n_slots, overrides=_overrides(sets), workers=workers,
                                  progress=typer.echo)  # fmt: skip
            rows = sorted(rows, key=lambda r: (r["speed_kmh"], not r["olla"], r["predictor"], r["seed"]))
            cols = ["predictor", "speed_kmh", "olla", "seed", "initial_bler", "mean_ue_tput_mbps", "p5_ue_tput_mbps",
                    "nmse_cqi_wb_pred", "cqi_acc_pred", "cqi_over_pred"]  # fmt: skip
            save("system", rows, cols)
        if md:
            (out / "report.md").write_text("\n".join(md), encoding="utf-8")
            typer.echo(f"\nwritten: {out / 'report.md'}")
        else:
            typer.echo("nothing to do: give --dataset, --jakes and/or --system")
