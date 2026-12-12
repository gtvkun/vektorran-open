"""Stable-Baselines3 helpers behind ``vektor rl`` (extra ``[rl]``).

* :func:`load_model` loads an SB3 ``.zip`` checkpoint. It works around an incompatibility
  between recent PyTorch releases (2.15) and SB3 2.9: ``torch.load`` fails with
  *"PytorchStreamReader failed reading file .data/serialization_id ... checkpoint file is
  corrupted"* when it reads a ``.pth`` member straight from the SB3 zip archive. The file is
  not corrupted; the members are read into memory first.
* :func:`make_model` / :func:`train` build and train an SB3 agent on a
  :class:`~vektorran.rl.env.VektorRanEnv` with the defaults of the DDPG example
  (``examples/rl/train_ddpg_scores.py``).
"""

from __future__ import annotations

import contextlib
import inspect
import io
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

#: SB3 algorithms usable from ``vektor rl train`` (``sb3_contrib`` is not required).
ALGOS = ("ddpg", "td3", "sac", "ppo", "a2c")
OFF_POLICY = ("ddpg", "td3", "sac")
#: ``sb3_contrib`` algorithms that :func:`load_model` also knows (``maskppo`` = MaskablePPO).
CONTRIB_ALGOS = {"maskppo": "MaskablePPO"}


def algo_class(algo: str) -> type:
    """SB3 class for ``algo`` (case-insensitive name from :data:`ALGOS`, or ``maskppo`` for
    ``sb3_contrib.MaskablePPO``)."""
    import stable_baselines3 as sb3

    name = algo.lower()
    if name in CONTRIB_ALGOS:
        import sb3_contrib

        return getattr(sb3_contrib, CONTRIB_ALGOS[name])
    if name not in ALGOS:
        raise ValueError(f"unknown algorithm {algo!r}; choose from {', '.join(ALGOS)}")
    return getattr(sb3, name.upper())


@contextlib.contextmanager
def _in_memory_torch_load() -> Iterator[None]:
    """Make SB3's ``th.load(<zip member>)`` read the member into a BytesIO first."""
    from stable_baselines3.common import save_util

    th = save_util.th
    orig = th.load

    def load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if hasattr(f, "read") and not isinstance(f, io.BytesIO):
            f = io.BytesIO(f.read())
        return orig(f, *args, **kwargs)

    th.load = load
    try:
        yield
    finally:
        th.load = orig


def infer_algo(path: str | Path) -> str | None:
    """Algorithm guessed from the file name (``ddpg_scores.zip`` -> ``ddpg``), else None."""
    stem = Path(path).stem.lower()
    for a in (*CONTRIB_ALGOS, *ALGOS):
        if stem == a or stem.startswith(a + "_") or stem.endswith("_" + a):
            return a
    return None


def load_model(path: str | Path, algo: str | None = None, env: Any = None, **kwargs: Any) -> Any:
    """Load an SB3 checkpoint (``algo`` inferred from the file name when omitted)."""
    algo = algo or infer_algo(path)
    if algo is None:
        raise ValueError(f"cannot infer the algorithm of {path}; pass algo= (one of {', '.join(ALGOS)})")
    cls = algo_class(algo)
    with _in_memory_torch_load():
        return cls.load(str(path), env=env, **kwargs)


def make_model(
    algo: str,
    env: Any,
    *,
    seed: int = 0,
    gamma: float | None = None,
    noise: float = 0.1,
    learning_rate: float = 3e-4,
    net_arch: tuple[int, ...] = (128, 128),
    verbose: int = 0,
    **kwargs: Any,
) -> Any:
    """SB3 model with the example defaults: off-policy algorithms use a 50k replay buffer,
    300 learning-start steps, batch 128, ``gamma=0`` (immediate reward) and Gaussian exploration
    noise ``noise`` (DDPG/TD3); on-policy ones use SB3 defaults with ``gamma=0.95``."""
    cls = algo_class(algo)
    a = algo.lower()
    opts: dict[str, Any] = {"learning_rate": learning_rate, "policy_kwargs": {"net_arch": list(net_arch)}}
    if a in OFF_POLICY:
        opts.update(buffer_size=50_000, learning_starts=300, batch_size=128, train_freq=1, gradient_steps=1)
        opts["gamma"] = 0.0 if gamma is None else gamma
        if a in ("ddpg", "td3"):
            from stable_baselines3.common.noise import NormalActionNoise

            n_act = int(np.prod(env.action_space.shape))
            opts["action_noise"] = NormalActionNoise(np.zeros(n_act), noise * np.ones(n_act))
    else:
        opts["gamma"] = 0.95 if gamma is None else gamma
    opts.update(kwargs)
    return cls("MlpPolicy", env, seed=seed, verbose=verbose, **opts)


def seeded_env(env_kwargs: Mapping[str, Any], seeds: range = range(0, 1000)) -> Any:
    """``Monitor(VektorRanEnv(**env_kwargs))`` whose successive episodes use ``seeds`` (training
    seeds disjoint from the evaluation seeds 1000+)."""
    from stable_baselines3.common.monitor import Monitor

    from vektorran.rl.env import VektorRanEnv

    env = Monitor(VektorRanEnv(**dict(env_kwargs)))
    it = iter(seeds)
    reset = env.reset
    env.reset = lambda **kw: reset(**{**kw, "seed": next(it)})  # type: ignore[method-assign]
    return env


def train(
    env_kwargs: Mapping[str, Any],
    algo: str = "ddpg",
    steps: int = 5000,
    out: str | Path | None = None,
    *,
    seed: int = 0,
    gamma: float | None = None,
    noise: float = 0.1,
    onnx: bool = True,
    **model_kwargs: Any,
) -> dict[str, Any]:
    """Train ``algo`` for ``steps`` environment steps; save ``<out>/<algo>.zip`` (and
    ``<out>/actor.onnx`` when ``onnx`` and the ``[onnx]`` extra is installed). Returns
    ``{"model", "path", "onnx", "seconds"}``."""
    import torch

    torch.set_num_threads(1)
    env = seeded_env(env_kwargs)
    model = make_model(algo, env, seed=seed, gamma=gamma, noise=noise, **model_kwargs)
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(steps), progress_bar=False)
    info: dict[str, Any] = {"model": model, "path": None, "onnx": None, "seconds": time.perf_counter() - t0}
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / algo.lower())
        info["path"] = out / f"{algo.lower()}.zip"
        if onnx:
            try:
                from vektorran.rl.env import VektorRanEnv
                from vektorran.rl.export import to_onnx

                info["onnx"] = to_onnx(model, VektorRanEnv(**dict(env_kwargs)), out / "actor.onnx")
            except (ImportError, TypeError) as exc:  # no [onnx] extra / unsupported policy
                info["onnx_error"] = str(exc)
    return info


class NormalizedPolicy:
    """An SB3 model with fixed observation normalization ``clip((obs − μ)/√(σ² + ε), ±c)`` (the
    statistics of ``VecNormalize`` frozen at the end of training, stored as ``obs_norm.npz``).
    ``predict(obs, deterministic=True)`` accepts one observation (or a batch) like SB3;
    ``action_masks`` is passed on to models that take it (``MaskablePPO``)."""

    def __init__(self, model: Any, mean: np.ndarray | None = None, var: np.ndarray | None = None,
                 clip: float = 10.0, eps: float = 1e-8):  # fmt: skip
        self.model = model
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.var = None if var is None else np.asarray(var, dtype=np.float32)
        self.clip = float(clip)
        self.eps = float(eps)

    def normalize(self, obs: Any) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        if self.mean is None or self.var is None:
            return o
        return np.clip((o - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip).astype(np.float32)

    def predict(
        self, obs: Any, state: Any = None, episode_start: Any = None, deterministic: bool = True,
        action_masks: Any = None,
    ) -> Any:  # fmt: skip
        kw: dict[str, Any] = {}
        if action_masks is not None and "action_masks" in inspect.signature(self.model.predict).parameters:
            kw["action_masks"] = action_masks
        return self.model.predict(self.normalize(obs), state, episode_start, deterministic=deterministic, **kw)

    @property
    def policy(self) -> Any:
        return self.model.policy


def save_obs_norm(path: str | Path, vecnormalize: Any) -> None:
    """Store the observation statistics of an SB3 ``VecNormalize`` as ``npz`` (no pickle)."""
    rms = vecnormalize.obs_rms
    np.savez(path, mean=rms.mean, var=rms.var, clip=vecnormalize.clip_obs, eps=vecnormalize.epsilon)


def load_policy(model_path: str | Path, algo: str | None = None, obs_norm: str | Path | None = None) -> Any:
    """:func:`load_model` + the frozen observation normalization (``obs_norm.npz`` next to the
    model, when present) → :class:`NormalizedPolicy` (usable by :func:`vektorran.rl.evaluate`)."""
    model_path = Path(model_path)
    model = load_model(model_path, algo=algo)
    if obs_norm is not None:
        norm = Path(obs_norm)
    else:  # <stem>_obs_norm.npz (e.g. td3_best_obs_norm.npz), else obs_norm.npz in the same folder
        norm = model_path.with_name(model_path.stem + "_obs_norm.npz")
        if not norm.is_file():
            norm = model_path.with_name("obs_norm.npz")
    if norm.is_file():
        d = np.load(norm)
        return NormalizedPolicy(model, d["mean"], d["var"], float(d["clip"]), float(d["eps"]))
    return NormalizedPolicy(model)
