"""Training of CSI predictors from ``vektorran-csi-v1`` datasets (``csi_prediction.md`` §6).

* :func:`build_pairs` — (aged history → fresh report) pairs: the reports are replayed in
  delivery order through a plain history buffer and, after each delivery, the window of the
  last ``window`` reports of every delivering UE is paired with the fresh report ``h`` slots
  after its measurement (``h`` drawn from 0..``h_max``). Univariate: one sample per feature
  column. Cached next to the model (``<out>.pairs.npz``).
* :func:`train_predictor` — ``arch`` = ``gru`` / ``lstm`` / ``transformer`` (PyTorch,
  extra ``ml``; at most ``threads`` CPU threads, checkpoint every epoch in ``<out>.ckpt.pt``
  and resumed when present) or ``ar`` (pooled Yule–Walker, NumPy only). Neural models are
  exported to ``<out>.onnx`` + ``<out>.json`` (ONNX Runtime) and GRUs also to ``<out>.npz``
  (NumPy inference, used by ``csi_predictor/nn``).

PT-BR: Treinamento de preditores de CSI a partir de conjuntos de dados ``vektorran-csi-v1`` (``csi_prediction.md`` §6).

* :func:`build_pairs` — pares (histórico envelhecido → relatório fresco): os relatórios são reproduzidos na ordem de
  entrega por um buffer de histórico simples e, depois de cada entrega, a janela dos últimos ``window`` relatórios de
  todo UE que entregou é pareada com o relatório fresco ``h`` slots depois da sua medição (``h`` sorteado em
  0..``h_max``). Univariado: uma amostra por coluna de atributo. Guardado em cache ao lado do modelo
  (``<out>.pairs.npz``).
* :func:`train_predictor` — ``arch`` = ``gru`` / ``lstm`` / ``transformer`` (PyTorch, extra ``ml``; no máximo
  ``threads`` threads de CPU, checkpoint a cada época em ``<out>.ckpt.pt``, retomado quando existe) ou ``ar`` (Yule–
  Walker agregado, apenas NumPy). Os modelos neurais são exportados para ``<out>.onnx`` + ``<out>.json`` (ONNX Runtime)
  e os GRUs também para ``<out>.npz`` (inferência NumPy, usada por ``csi_predictor/nn``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from vektorran.phy.prediction.base import CsiPredictorBase, solve_toeplitz
from vektorran.phy.prediction.dataset import CsiRun, load_csi_dataset, replay
from vektorran.phy.prediction.learned import make_tokens

__all__ = ["build_pairs", "fit_ar", "train_predictor"]


def build_pairs(
    runs: Sequence[CsiRun],
    window: int = 8,
    history: int = 32,
    h_max: int | None = None,
    per_delivery: int = 3,
    max_samples: int = 400_000,
    columns: Sequence[int] | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Arrays ``xw`` [N,L], ``tw`` [N,L], ``mean`` [N], ``h`` [N], ``y`` [N] (fresh value),
    ``run`` [N] (run index, for splits).

    PT-BR: Arrays ``xw`` [N,L], ``tw`` [N,L], ``mean`` [N], ``h`` [N], ``y`` [N] (valor fresco), ``run`` [N] (índice
    da execução, para divisões).
    """
    rng = np.random.default_rng(seed)
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("xw", "tw", "mean", "h", "y", "run")}
    for ri, run in enumerate(runs):
        hm = (
            h_max
            if h_max is not None
            else int(run.meta.get("delay_slots", 8)) + 2 * int(run.meta.get("period_slots", 10))
        )
        buf = CsiPredictorBase({"history": history})
        cols = np.arange(run.ev_x.shape[1]) if columns is None else np.asarray(columns)

        def cb(slot: int, ue: np.ndarray, tm: np.ndarray, buf: CsiPredictorBase = buf, cols: Any = cols,
               hm: int = hm, ri: int = ri, run: CsiRun = run) -> None:  # fmt: skip
            xw, tw, _ = buf.window(ue, window)
            _, mean = buf.autocov(ue, 0)
            for _ in range(per_delivery):
                h = rng.integers(0, hm + 1, ue.size)
                truth, ok = run.truth_at(tm + h, ue)
                if not ok.any():
                    continue
                k = np.flatnonzero(ok)
                for c in cols:
                    out["xw"].append(xw[k, :, c].astype(np.float32))
                    out["tw"].append(tw[k].astype(np.float32))
                    out["mean"].append(mean[k, c].astype(np.float32))
                    out["h"].append(h[k].astype(np.float32))
                    out["y"].append(truth[k, c].astype(np.float32))
                    out["run"].append(np.full(k.size, ri, dtype=np.int32))

        replay(run, buf, cb)
    arr = {k: np.concatenate(v) if v else np.zeros(0, np.float32) for k, v in out.items()}
    n = arr["y"].size
    if n > max_samples:
        sel = np.sort(rng.choice(n, max_samples, replace=False))
        arr = {k: v[sel] for k, v in arr.items()}
    return arr


def fit_ar(runs: Sequence[CsiRun], order: int = 4, column: int = 0) -> list[float]:
    """Pooled Yule–Walker AR(p) coefficients of the report sequences (per UE, mean removed).

    PT-BR: Coeficientes AR(p) de Yule–Walker agregados das sequências de relatórios (por UE, média removida).
    """
    r = np.zeros(order + 1)
    n_tot = 0
    for run in runs:
        for u in np.unique(run.ev_ue):
            sel = run.ev_ue == u
            x = run.ev_x[sel][np.argsort(run.ev_t_meas[sel]), column].astype(np.float64)
            if x.size <= order + 1:
                continue
            z = x - x.mean()
            for k in range(order + 1):
                r[k] += float(np.dot(z[k:], z[: z.size - k]))
            n_tot += z.size
    if n_tot == 0:
        raise ValueError("not enough reports to fit an AR model")
    r /= n_tot
    a = solve_toeplitz(r[None, :], r[None, 1:], 1e-3)[0]
    return [float(v) for v in a]


def _torch_model(arch: str, window: int, hidden: int, layers: int) -> Any:
    import torch
    from torch import nn

    class Rnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cls = nn.GRU if arch == "gru" else nn.LSTM
            self.rnn = cls(4, hidden, num_layers=layers, batch_first=True)
            self.out = nn.Linear(hidden, 1)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            y, _ = self.rnn(tokens)
            return self.out(y[:, -1])

    class Tfm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(4, hidden)
            self.pos = nn.Parameter(torch.zeros(1, window, hidden))
            enc = nn.TransformerEncoderLayer(hidden, nhead=2, dim_feedforward=2 * hidden, dropout=0.0, batch_first=True)
            self.enc = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
            self.out = nn.Linear(hidden, 1)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            z = self.enc(self.inp(tokens) + self.pos)
            return self.out(z[:, -1])

    if arch in ("gru", "lstm"):
        return Rnn()
    if arch == "transformer":
        return Tfm()
    raise ValueError(f"unknown arch {arch!r} (gru | lstm | transformer | ar)")


def train_predictor(
    dataset: str | Path | Sequence[str | Path],
    out: str | Path,
    *,
    arch: str = "gru",
    window: int = 8,
    history: int = 32,
    hidden: int = 32,
    layers: int = 1,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 2e-3,
    max_samples: int = 400_000,
    h_max: int | None = None,
    column: str | None = None,
    order: int = 4,
    threads: int = 2,
    seed: int = 0,
    progress: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Train a predictor and write it next to ``out`` (see module docstring); returns the
    metadata (paths, scales, validation loss / NMSE).

    PT-BR: Treina um preditor e o grava ao lado de ``out`` (ver a docstring do módulo); retorna os metadados
    (caminhos, escalas, perda / NMSE de validação).
    """
    log = progress or (lambda s: None)
    runs = load_csi_dataset(dataset)
    feats = runs[0].features
    cols = None
    if column is not None:
        cols = [i for i, n in enumerate(feats) if n == column or n.startswith(column + "[")]
        if not cols:
            raise ValueError(f"no feature {column!r} in {feats[:6]}...")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("")
    if arch == "ar":
        a = fit_ar(runs, order, cols[0] if cols else 0)
        meta: dict[str, Any] = {
            "arch": "ar",
            "spec": {"name": "ar", "params": {"order": order, "coeffs": a}},
            "features": feats,
        }
        Path(f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log(f"AR({order}) coefficients: {np.round(a, 4).tolist()}")
        return meta

    import torch

    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(seed)
    cache = Path(f"{stem}.pairs.npz")
    if cache.exists():
        with np.load(cache) as z:
            pairs: dict[str, Any] = {k: z[k] for k in z.files}
        log(f"pairs: cached {cache.name} ({pairs['y'].size} samples)")
    else:
        pairs = build_pairs(runs, window, history, h_max, max_samples=max_samples, columns=cols, seed=seed)
        np.savez_compressed(cache, **cast(dict[str, Any], pairs))
        log(f"pairs: built {pairs['y'].size} samples")
    period = float(runs[0].meta.get("period_slots", 10))
    last = pairs["xw"][:, -1]
    d = pairs["y"] - last
    scale = float(max(np.std(d), 1e-3))
    t_scale = max(period, 1.0)
    tok = make_tokens(pairs["xw"], pairs["tw"], pairs["mean"], pairs["h"], scale, t_scale)
    target = (d / scale).astype(np.float32)[:, None]
    # validation = runs of the largest seed (unseen fading realizations), else a random 10 %
    # PT: validação = execuções da maior semente (realizações de desvanecimento não vistas), senão 10 % aleatórios
    run_seed = np.asarray([int(r.meta.get("seed", 0)) for r in runs])
    if np.unique(run_seed).size > 1:
        val = run_seed[pairs["run"]] == np.max(run_seed)
    else:
        val = np.random.default_rng(seed).random(target.shape[0]) < 0.1
    xt, yt = torch.from_numpy(tok[~val]), torch.from_numpy(target[~val])
    xv, yv = torch.from_numpy(tok[val]), torch.from_numpy(target[val])
    model = _torch_model(arch, window, hidden, layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ckpt = Path(f"{stem}.ckpt.pt")
    start, best, best_state = 0, float("inf"), None
    cfg = {"arch": arch, "window": window, "hidden": hidden, "layers": layers}
    if ckpt.exists():
        # tensors / plain values only: no pickle code execution on resume
        # PT: apenas tensores / valores simples: sem execução de código pickle ao retomar
        st = torch.load(ckpt, weights_only=True)
        if st.get("cfg") == cfg:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            start, best, best_state = st["epoch"], st["best"], st["best_state"]
            log(f"resumed from {ckpt.name} at epoch {start}")
    gen = torch.Generator().manual_seed(seed)
    loss_fn = torch.nn.MSELoss()
    for ep in range(start, epochs):
        model.train()
        perm = torch.randperm(xt.shape[0], generator=gen)
        tot = 0.0
        for i in range(0, xt.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
        model.eval()
        with torch.no_grad():
            sse = sum(
                float(((model(xv[i : i + 8192]) - yv[i : i + 8192]) ** 2).sum()) for i in range(0, xv.shape[0], 8192)
            )
        vl = sse / max(xv.shape[0], 1)
        if vl < best:
            best = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save({"cfg": cfg, "model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                    "best": best, "best_state": best_state}, ckpt)  # fmt: skip
        log(f"epoch {ep + 1}/{epochs}: train {tot / max(xt.shape[0], 1):.4f}  val {vl:.4f}  (last value ~ 1"
            f" relative, best {best:.4f})")  # fmt: skip
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    # validation: MSE relative to the last-value baseline (target = 0)
    # PT: validação: MSE relativo ao baseline do último valor (alvo = 0)
    base_mse = float((target[val] ** 2).mean()) if val.any() else float("nan")
    meta = {
        "arch": arch,
        "window": window,
        "history": history,
        "hidden": hidden,
        "layers": layers,
        "scale": scale,
        "t_scale": t_scale,
        "features": feats,
        "column": column,
        "n_train": int((~val).sum()),
        "n_val": int(val.sum()),
        "val_mse": best,
        "val_mse_last_value": base_mse,
        "val_gain_db": float(10 * np.log10(base_mse / best)) if best > 0 and base_mse > 0 else float("nan"),
        "dataset": [r.meta.get("file") for r in runs],
        "speeds_kmh": sorted({float(r.meta.get("speed_kmh", 0)) for r in runs}),
        "inputs": ["dx/scale", "dt/t_scale", "h/t_scale", "(mean-x_last)/scale"],
    }
    onnx_path = Path(f"{stem}.onnx")
    dummy = torch.zeros(2, window, 4)
    torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["tokens"], output_names=["delta"],
                      dynamic_axes={"tokens": {0: "batch"}, "delta": {0: "batch"}}, opset_version=17,
                      dynamo=False)  # fmt: skip
    meta["onnx"] = str(onnx_path)
    if arch == "gru":
        sd = model.state_dict()
        w = {}
        for k in range(layers):
            w[f"w_ih_{k}"] = sd[f"rnn.weight_ih_l{k}"].numpy()
            w[f"w_hh_{k}"] = sd[f"rnn.weight_hh_l{k}"].numpy()
            w[f"b_ih_{k}"] = sd[f"rnn.bias_ih_l{k}"].numpy()
            w[f"b_hh_{k}"] = sd[f"rnn.bias_hh_l{k}"].numpy()
        w["w_out"] = sd["out.weight"].numpy()
        w["b_out"] = sd["out.bias"].numpy()
        npz = Path(f"{stem}.npz")
        meta["npz"] = str(npz)
        np.savez_compressed(npz, **w, meta=np.asarray(json.dumps(meta)))
    Path(f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"model written: {onnx_path}" + (f", {meta.get('npz')}" if "npz" in meta else ""))
    return meta
