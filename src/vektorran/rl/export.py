"""ONNX export of trained policies (``docs/specs/rl.md`` §9; needs ``torch`` + ``onnx`` +
``onnxruntime``).

:func:`to_onnx` exports the **deterministic** actor of a Stable-Baselines3 model (TD3, DDPG,
SAC, PPO, A2C, DQN) or any ``torch.nn.Module`` ``obs -> action`` with a dynamic batch axis
(input ``obs`` ``[N, *obs_shape]`` float32), including the action post-processing of SB3
(unscaling of squashed Box actions, clipping, argmax). The observation normalization of
VektorRAN is fixed and physical, so no statistics have to be embedded. The export is validated
with ONNX Runtime on ``n_check`` observations (``|a_torch − a_onnx|_∞ ≤ atol``) and a JSON
sidecar ``<path>.json`` stores the observation/action specs and ``u_max`` that
``scheduler/onnx`` (:class:`~vektorran.rl.onnx_scheduler.OnnxScheduler`) needs to run the policy
without PyTorch.

PT-BR: Exportação ONNX de políticas treinadas (``docs/specs/rl.md`` §9; precisa de ``torch`` + ``onnx`` +
``onnxruntime``).

:func:`to_onnx` exporta o ator **determinístico** de um modelo Stable-Baselines3 (TD3, DDPG, SAC, PPO, A2C, DQN)
ou qualquer ``torch.nn.Module`` ``obs -> action`` com eixo de batch dinâmico (entrada ``obs`` ``[N, *obs_shape]``
float32), incluindo o pós-processamento de ação do SB3 (desescalonamento de ações Box comprimidas, clipping,
argmax). A normalização de observação do VektorRAN é fixa e física, então nenhuma estatística precisa ser
embutida. A exportação é validada com o ONNX Runtime em ``n_check`` observações (``|a_torch − a_onnx|_∞ ≤ atol``)
e um arquivo JSON auxiliar ``<path>.json`` guarda as especificações de observação/ação e o ``u_max`` de que o
``scheduler/onnx`` (:class:`~vektorran.rl.onnx_scheduler.OnnxScheduler`) precisa para executar a política sem
PyTorch.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from vektorran.rl.onnx_scheduler import sidecar_path


def _module(model: Any, action_space: Any) -> Any:
    import torch
    from gymnasium import spaces

    if isinstance(model, torch.nn.Module) and not hasattr(model, "_predict"):
        return model
    policy = getattr(model, "policy", model)
    policy.set_training_mode(False)

    class SB3Actor(torch.nn.Module):
        low: torch.Tensor
        high: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.policy = policy
            self.box = isinstance(action_space, spaces.Box)
            if self.box:
                self.register_buffer("low", torch.as_tensor(action_space.low, dtype=torch.float32))
                self.register_buffer("high", torch.as_tensor(action_space.high, dtype=torch.float32))

        def forward(self, obs: Any) -> Any:
            a = self.policy._predict(obs, deterministic=True)
            if self.box:
                if getattr(self.policy, "squash_output", False):
                    a = self.low + 0.5 * (a + 1.0) * (self.high - self.low)
                else:
                    a = torch.maximum(torch.minimum(a, self.high), self.low)
            return a

    return SB3Actor()


def to_onnx(
    model: Any,
    env: Any,
    path: str | Path,
    *,
    opset: int = 17,
    n_check: int = 100,
    atol: float = 1e-5,
    seed: int = 0,
) -> dict[str, Any]:
    """Export ``model`` for ``env`` (a ``VektorRanEnv``, single agent cell, array observation)
    to ``path``; returns ``{"path", "sidecar", "max_abs_err", "n_check"}``.

    PT-BR: Exporta ``model`` para ``env`` (um ``VektorRanEnv``, uma célula agente, observação em array) em ``path``;
    retorna ``{"path", "sidecar", "max_abs_err", "n_check"}``.
    """
    import torch
    from gymnasium import spaces

    base = env.unwrapped
    obs_space, act_space = base.observation_space, base.action_space
    if not isinstance(obs_space, spaces.Box):
        raise TypeError("to_onnx supports Box observations (flatten Dict observations first)")
    mod = _module(model, act_space).eval()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, *obs_space.shape), dtype=torch.float32)
    with warnings.catch_warnings():  # legacy (TorchScript) exporter: deprecation / tracer notices
        # PT: exportador legado (TorchScript): avisos de depreciação / do tracer
        warnings.simplefilter("ignore")
        torch.onnx.export(
            mod,
            (dummy,),
            str(path),
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    obs_space.seed(seed)
    x = np.stack([obs_space.sample() for _ in range(n_check)]).astype(np.float32)
    with torch.no_grad():
        ref = mod(torch.as_tensor(x)).cpu().numpy()
    got = sess.run(None, {"obs": x})[0]
    err = float(np.max(np.abs(np.asarray(ref, dtype=float) - np.asarray(got, dtype=float)))) if ref.size else 0.0
    if err > atol:
        raise AssertionError(f"ONNX export mismatch: max |a_torch - a_onnx| = {err:.3g} > {atol}")
    core = base.core
    meta = {
        "observation": core.conf["observation"],
        "action": core.conf["action"],
        "u_max": core.u_max,
        # UE-slot mode, so scheduler/onnx reproduces the training view ordering.
        # PT: Modo de posições de UE, para o scheduler/onnx reproduzir a ordem da visão do treinamento.
        "ue_slots": core.ue_slots,
        "obs_shape": list(obs_space.shape),
        "action_space": repr(act_space),
        "opset": opset,
        "max_abs_err": err,
    }
    sc = sidecar_path(path)
    sc.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return {"path": str(path), "sidecar": str(sc), "max_abs_err": err, "n_check": n_check}
