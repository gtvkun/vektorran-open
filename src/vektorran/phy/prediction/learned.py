"""Learned CSI predictors (``docs/specs/csi_prediction.md`` §5.2).

The network is *univariate*: each (UE, feature column) sequence of the last ``window``
reports is turned into ``window`` tokens of 4 inputs (:func:`make_tokens`):

====  ==========================================================
0     (x_k − x_last) / scale
1     (t_k − t_last) / t_scale   (report times, slots)
2     h / t_scale                (horizon from the last report, slots)
3     (mean_W − x_last) / scale  (mean of the ``history`` reports)
====  ==========================================================

and the output is (x̂ − x_last) / scale. ``scale`` / ``t_scale`` are stored with the model.
Models: ``gru`` / ``lstm`` / ``transformer`` (PyTorch, extra ``ml``), trained by
:func:`vektorran.phy.prediction.training.train_predictor` and exported to ONNX (all) and to a
NumPy ``.npz`` (GRU: inference without PyTorch or ONNX Runtime). The ``csi_predictor/nn``
component runs a ``.npz`` GRU with NumPy or any ``.onnx`` model with ONNX Runtime (extra
``onnx``); with no ``model`` it uses the GRU shipped with the package (trained on the
``3gpp_uma`` CQI dataset of the tutorial).

PT-BR: Preditores de CSI aprendidos (``docs/specs/csi_prediction.md`` §5.2).

A rede é *univariada*: cada sequência (UE, coluna de atributo) dos últimos ``window`` relatórios se torna ``window``
tokens de 4 entradas (:func:`make_tokens`, tabela acima: diferença para o último valor / ``scale``, tempo relativo
do relatório / ``t_scale``, horizonte / ``t_scale`` e diferença entre a média do histórico e o último valor /
``scale``), e a saída é (x̂ − x_last) / ``scale``. ``scale`` / ``t_scale`` ficam guardados com o modelo. Modelos:
``gru`` / ``lstm`` / ``transformer`` (PyTorch, extra ``ml``), treinados por
:func:`vektorran.phy.prediction.training.train_predictor` e exportados para ONNX (todos) e para um ``.npz`` NumPy
(GRU: inferência sem PyTorch nem ONNX Runtime). O componente ``csi_predictor/nn`` executa um GRU ``.npz`` com NumPy
ou qualquer modelo ``.onnx`` com o ONNX Runtime (extra ``onnx``); sem ``model`` ele usa o GRU distribuído com o
pacote (treinado no conjunto de dados de CQI do ``3gpp_uma`` do tutorial).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register
from vektorran.phy.prediction.base import CsiPredictorBase

__all__ = ["DEFAULT_MODEL", "NnPredictor", "NumpyGru", "load_model", "make_tokens"]

#: GRU shipped with the package (NumPy weights + JSON metadata inside the ``.npz``).
# PT: GRU distribuído com o pacote (pesos NumPy + metadados JSON dentro do ``.npz``).
DEFAULT_MODEL = Path(__file__).with_name("data") / "gru_cqi_uma.npz"

N_INPUTS = 4


def make_tokens(
    xw: np.ndarray, tw: np.ndarray, x_mean: np.ndarray, h_slots: np.ndarray, scale: float, t_scale: float
) -> np.ndarray:
    """Network input [N,L,4] float32 from univariate windows ``xw`` [N,L] (oldest first),
    their slots ``tw`` [N,L], the history means ``x_mean`` [N] and horizons ``h_slots`` [N].

    PT-BR: Entrada da rede [N,L,4] float32 a partir das janelas univariadas ``xw`` [N,L] (mais antigo primeiro),
    seus slots ``tw`` [N,L], as médias do histórico ``x_mean`` [N] e os horizontes ``h_slots`` [N].
    """
    x_last = xw[:, -1:]
    t_last = tw[:, -1:]
    n, length = xw.shape
    tok = np.empty((n, length, N_INPUTS), dtype=np.float32)
    tok[..., 0] = (xw - x_last) / scale
    tok[..., 1] = (tw - t_last) / t_scale
    tok[..., 2] = (np.asarray(h_slots, dtype=float) / t_scale)[:, None]
    tok[..., 3] = ((np.asarray(x_mean) - x_last[:, 0]) / scale)[:, None]
    return tok


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class NumpyGru:
    """GRU + linear head forward pass in NumPy (PyTorch ``nn.GRU`` gate order r, z, n).

    PT-BR: Passo direto de GRU + cabeça linear em NumPy (ordem das portas do ``nn.GRU`` do PyTorch: r, z, n).
    """

    def __init__(self, weights: dict[str, np.ndarray]):
        self.layers = []
        k = 0
        while f"w_ih_{k}" in weights:
            self.layers.append(
                tuple(np.asarray(weights[f"{n}_{k}"], dtype=np.float64) for n in ("w_ih", "w_hh", "b_ih", "b_hh"))
            )
            k += 1
        self.w_out = np.asarray(weights["w_out"], dtype=np.float64)
        self.b_out = np.asarray(weights["b_out"], dtype=np.float64)

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        seq = np.asarray(tokens, dtype=np.float64)
        for w_ih, w_hh, b_ih, b_hh in self.layers:
            hid = w_hh.shape[1]
            h = np.zeros((seq.shape[0], hid))
            gi_all = seq @ w_ih.T + b_ih  # [N,L,3H]
            outs = []
            for t in range(seq.shape[1]):
                gi = gi_all[:, t]
                gh = h @ w_hh.T + b_hh
                r = _sigmoid(gi[:, :hid] + gh[:, :hid])
                z = _sigmoid(gi[:, hid : 2 * hid] + gh[:, hid : 2 * hid])
                n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])
                h = (1.0 - z) * n + z * h
                outs.append(h)
            seq = np.stack(outs, axis=1)
        return seq[:, -1] @ self.w_out.T + self.b_out


class _OnnxModel:
    """ONNX Runtime session wrapper (input ``tokens`` [N,L,4] → output [N,1]).

    PT-BR: Wrapper de sessão do ONNX Runtime (entrada ``tokens`` [N,L,4] → saída [N,1]).
    """

    def __init__(self, path: Path):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the environment
            # PT: depende do ambiente
            raise ImportError(
                "running an .onnx CSI predictor needs onnxruntime: pip install 'vektorran[onnx]' "
                "(or use the NumPy .npz export of a GRU)"
            ) from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        return np.asarray(self.sess.run(None, {self.inp: np.asarray(tokens, dtype=np.float32)})[0], dtype=np.float64)


def load_model(path: str | Path | None) -> tuple[Any, dict[str, Any]]:
    """Load a predictor network: ``.npz`` (NumPy GRU, metadata in key ``meta``) or ``.onnx``
    (metadata in the sidecar ``<model>.json``). Returns ``(callable tokens -> [N,1], meta)``.

    PT-BR: Carrega uma rede preditora: ``.npz`` (GRU NumPy, metadados na chave ``meta``) ou ``.onnx`` (metadados no
    arquivo lateral ``<modelo>.json``). Retorna ``(callable tokens -> [N,1], meta)``.
    """
    p = Path(path) if path is not None else DEFAULT_MODEL
    if not p.exists():
        raise FileNotFoundError(f"CSI predictor model not found: {p} (train one with `vektor csi train`)")
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files}
        meta = json.loads(str(w.pop("meta")))
        if meta.get("arch") != "gru":
            raise ValueError(f"{p}: NumPy inference supports GRU models only (got {meta.get('arch')!r}); use .onnx")
        return NumpyGru(w), meta
    if p.suffix == ".onnx":
        side = p.with_suffix(".json")
        meta = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
        return _OnnxModel(p), meta
    raise ValueError(f"unknown CSI predictor model format: {p.suffix} (expected .npz or .onnx)")


@register(
    "csi_predictor",
    "nn",
    summary="Learned predictor (GRU / LSTM / Transformer from `vektor csi train`), NumPy .npz or ONNX inference.",
    summary_pt=(
        "Preditor aprendido (GRU / LSTM / Transformer gerado por `vektor csi train`), inferência em NumPy .npz ou ONNX."
    ),
    description=(
        "Univariate sequence model over the last `window` reports of each UE and feature column (tokens: "
        "relative value, relative time, horizon, history mean), output = correction to the last report. "
        "`model`: .npz (GRU, pure NumPy) or .onnx (ONNX Runtime); None = GRU shipped with the package."
    ),
    references=[
        "3GPP TR 38.843 V18.0.0 §5.1, §6.2 (AI/ML for NR air interface: CSI prediction use case)",
        "W. Jiang, H. D. Schotten, 'Deep learning for fading channel prediction', IEEE OJ-COMS 1, 2020",
        "H. Kim et al., 'Massive MIMO channel prediction: Kalman filtering vs. machine learning', "
        "IEEE TCOM 69(1), 2021",
        "K. Cho et al., 'Learning phrase representations using RNN encoder-decoder', EMNLP 2014 (GRU)",
    ],
    status="experimental",
    author="VektorRAN contributors",
)
class NnPredictor(CsiPredictorBase):
    """Neural CSI predictor (see module docstring).

    PT-BR: Preditor neural de CSI (ver a docstring do módulo).
    """

    class Params(CsiPredictorBase.Params):
        model: str | None = Field(
            None,
            description="Model file (.npz GRU or .onnx); None = packaged GRU.",
            json_schema_extra={
                "description_pt": "Arquivo do modelo (.npz GRU ou .onnx); None = GRU incluída no pacote."
            },
        )
        max_horizon_slots: int = Field(
            64,
            ge=0,
            le=1024,
            description="Horizon clamp.",
            json_schema_extra={"description_pt": "Limite do horizonte.", "unit": "slot"},
        )

    params: Params

    def reset(self, info: SystemInfo) -> None:
        self._net, self.meta = load_model(self.params.model)
        super().reset(info)
        self._win = int(self.meta.get("window", 8))
        self._scale = float(self.meta.get("scale", 1.0))
        self._tscale = float(self.meta.get("t_scale", 10.0))
        self.min_history = 2

    def _forecast(self, ue: np.ndarray, t_target: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(self._x):
            raise ValueError("csi_predictor/nn is real-valued (SINR dB / CQI features)")
        xw, tw, _ = self.window(ue, self._win)
        _, mean = self.autocov(ue, 0)
        k, length, n_f = xw.shape
        _, t_last = self.last(ue)
        h = np.minimum(np.maximum(t_target - t_last, 0), self.params.max_horizon_slots).astype(float)
        x2 = xw.transpose(0, 2, 1).reshape(k * n_f, length)
        t2 = np.repeat(tw, n_f, axis=0)
        tok = make_tokens(x2, t2, mean.reshape(-1), np.repeat(h, n_f), self._scale, self._tscale)
        d = np.asarray(self._net(tok), dtype=np.float64).reshape(k, n_f)
        return xw[:, -1, :] + self._scale * d
