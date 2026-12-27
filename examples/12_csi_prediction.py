"""Tutorial 12 — CSI prediction: dataset, (optional) training, NMSE and system-level effect.

Runs the whole study of ``docs/tutorials/12-csi-prediction.md`` with the library API (the
same steps as ``vektor csi dataset / train / evaluate``). Every step is resumable: files in
``--out`` are reused. ``--quick`` runs a reduced version (3 sectors, 2 speeds, 300 slots).

    python examples/12_csi_prediction.py --quick
    python examples/12_csi_prediction.py --workers 2            # full study (~40 min)
    python examples/12_csi_prediction.py --workers 2 --train    # + train a GRU (needs torch)

PT-BR: Tutorial 12 — predição de CSI: conjunto de dados, treinamento (opcional), NMSE e efeito em nível de sistema.

Executa o estudo inteiro de ``docs/tutorials/12-csi-prediction.pt.md`` com a API da biblioteca (os mesmos passos de
``vektor csi dataset / train / evaluate``). Todo passo é retomável: arquivos em ``--out`` são reaproveitados.
``--quick`` executa uma versão reduzida (3 setores, 2 velocidades, 300 slots).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vektorran.core import registry
from vektorran.phy.prediction.dataset import generate_dataset, load_csi_dataset
from vektorran.phy.prediction.evaluation import coefficient_nmse, offline_nmse, system_eval


def table(rows: list[dict], cols: list[str]) -> str:
    def f(v: object) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    out = [" | ".join(cols)]
    out += [" | ".join(f(r.get(c, "")) for c in cols) for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--train", action="store_true", help="Train a GRU on the dataset (needs the `ml` extra).")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/12_csi_prediction")
    a = ap.parse_args()
    out = Path(a.out + ("_quick" if a.quick else ""))
    scen = "3gpp_uma"
    if a.quick:
        ov = {"deployment.params.n_rings": 0, "deployment.params.ue_per_cell": 4}
        speeds, seeds, n_slots = [30.0, 120.0], [1, 2], 300
    else:
        ov = {"deployment.params.n_rings": 1, "deployment.params.ue_per_cell": 4}
        speeds, seeds, n_slots = [3.0, 30.0, 60.0, 120.0], [1, 2], 2000

    # 1. dataset (aged / fresh CSI pairs)
    # PT: 1. conjunto de dados (pares de CSI envelhecida / fresca)
    generate_dataset(scen, speeds, out / "dataset", seeds=seeds, n_slots=n_slots, overrides=ov, workers=a.workers,
                     progress=print)  # fmt: skip
    runs = load_csi_dataset(out / "dataset")

    preds: dict = {"none": "none", "linear": "linear", "ar": "ar", "wiener": "wiener", "kalman": "kalman"}
    # 2. learned predictor: packaged GRU, or one trained here
    # PT: 2. preditor aprendido: GRU do pacote ou treinado aqui
    if a.train and not registry.missing_extra("ml"):
        from vektorran.phy.prediction.training import train_predictor

        train_predictor(out / "dataset", out / "models" / "gru", epochs=2 if a.quick else 30,
                        max_samples=20_000 if a.quick else 400_000, threads=2, progress=print)  # fmt: skip
        preds["gru"] = {"name": "nn", "params": {"model": str(out / "models" / "gru.npz")}}
    else:
        preds["gru"] = "nn"

    # 3. NMSE vs horizon (wideband CQI)
    # PT: 3. NMSE vs horizonte (CQI de banda larga)
    hz = [8, 12, 17] if a.quick else [0, 4, 8, 12, 17, 24]
    rows = offline_nmse(runs, preds, hz, "cqi_wb")
    print("\nwideband-CQI NMSE vs horizon (slots after the measurement)")
    print(table(rows, ["predictor", "speed_kmh", "horizon_slots", "nmse", "rmse", "cqi_acc", "cqi_over"]))

    # 4. channel coefficients (Clarke/Jakes, reports every 5 slots, 20 dB SNR)
    # PT: 4. coeficientes de canal (Clarke/Jakes, relatórios a cada 5 slots, SNR de 20 dB)
    jk = coefficient_nmse({k: v for k, v in preds.items() if k in ("none", "ar", "wiener")}, [3.0, 30.0, 120.0],
                          [5, 10], n_reports=80 if a.quick else 200)  # fmt: skip
    print("\ncoefficient NMSE [dB] (Jakes)")
    print(table(jk, ["predictor", "speed_kmh", "horizon_slots", "nmse_db"]))

    # 5. system level: BLER / throughput, OLLA on and off
    # PT: 5. nível de sistema: BLER / vazão, OLLA ligado e desligado
    sp = {k: preds[k] for k in ("none", "ar", "kalman", "gru")}
    srows = system_eval(scen, sp, speeds, out / "system.jsonl", olla=(True, False), seeds=[1],
                        n_slots=200 if a.quick else 2000, overrides=ov, workers=a.workers)  # fmt: skip
    srows.sort(key=lambda r: (r["speed_kmh"], not r["olla"], r["predictor"]))
    print("\nsystem level (initial BLER, mean / 5 % UE throughput [Mbit/s])")
    print(table(srows, ["predictor", "speed_kmh", "olla", "initial_bler", "mean_ue_tput_mbps", "p5_ue_tput_mbps",
                        "nmse_cqi_wb_pred"]))  # fmt: skip


if __name__ == "__main__":
    main()
