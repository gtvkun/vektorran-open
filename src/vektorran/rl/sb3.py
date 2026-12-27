"""Stable-Baselines3 helpers behind ``vektor rl`` (extra ``[rl]``).

* :func:`load_model` loads an SB3 ``.zip`` checkpoint. It works around an incompatibility
  between recent PyTorch releases (2.15) and SB3 2.9: ``torch.load`` fails with
  *"PytorchStreamReader failed reading file .data/serialization_id ... checkpoint file is
  corrupted"* when it reads a ``.pth`` member straight from the SB3 zip archive. The file is
  not corrupted: :func:`readable_checkpoint` rewrites the members in memory in the sequential
  (non-zip) torch format, which reads fine from a zip member, and SB3 loads that copy. No global
  state is patched (thread-safe).
* :func:`make_model` / :func:`train` build and train an SB3 agent on a
  :class:`~vektorran.rl.env.VektorRanEnv` with the defaults of the DDPG example
  (``examples/rl/train_ddpg_scores.py``).

PT-BR: Auxiliares do Stable-Baselines3 por trás de ``vektor rl`` (extra ``[rl]``).

* :func:`load_model` carrega um checkpoint ``.zip`` do SB3. Contorna uma incompatibilidade entre versões recentes
  do PyTorch (2.15) e o SB3 2.9: ``torch.load`` falha (erro de "checkpoint file is corrupted") ao ler um membro
  ``.pth`` direto do arquivo zip do SB3. O arquivo não está corrompido: :func:`readable_checkpoint` reescreve os
  membros na memória no formato sequencial (não zip) do torch, que é lido sem problema de um membro de zip, e o SB3
  carrega essa cópia. Nenhum estado global é alterado (seguro entre threads).
* :func:`make_model` / :func:`train` montam e treinam um agente SB3 num :class:`~vektorran.rl.env.VektorRanEnv`
  com os padrões do exemplo DDPG (``examples/rl/train_ddpg_scores.py``).
"""

from __future__ import annotations

import inspect
import io
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

#: SB3 algorithms usable from ``vektor rl train`` (``sb3_contrib`` is not required).
#: PT-BR: Algoritmos SB3 utilizáveis a partir de ``vektor rl train`` (``sb3_contrib`` não é necessário).
ALGOS = ("ddpg", "td3", "sac", "ppo", "a2c")
OFF_POLICY = ("ddpg", "td3", "sac")
#: ``sb3_contrib`` algorithms that :func:`load_model` also knows (``maskppo`` = MaskablePPO).
#: PT-BR: Algoritmos do ``sb3_contrib`` que :func:`load_model` também conhece (``maskppo`` = MaskablePPO).
CONTRIB_ALGOS = {"maskppo": "MaskablePPO"}


def algo_class(algo: str) -> type:
    """SB3 class for ``algo`` (case-insensitive name from :data:`ALGOS`, or ``maskppo`` for
    ``sb3_contrib.MaskablePPO``).

    PT-BR: Classe SB3 para ``algo`` (nome de :data:`ALGOS` sem diferenciar maiúsculas, ou ``maskppo`` para
    ``sb3_contrib.MaskablePPO``).
    """
    import stable_baselines3 as sb3

    name = algo.lower()
    if name in CONTRIB_ALGOS:
        import sb3_contrib

        return getattr(sb3_contrib, CONTRIB_ALGOS[name])
    if name not in ALGOS:
        raise ValueError(f"unknown algorithm {algo!r}; choose from {', '.join(ALGOS)}")
    return getattr(sb3, name.upper())


def readable_checkpoint(path: str | Path) -> io.BytesIO:
    """In-memory copy of the SB3 checkpoint ``path`` whose ``.pth`` members use the sequential torch
    format (``_use_new_zipfile_serialization=False``), loadable by ``cls.load`` on every PyTorch
    release. Members are read with ``weights_only=True`` (tensors and plain values only, as SB3).

    PT-BR: Cópia em memória do checkpoint SB3 ``path`` cujos membros ``.pth`` usam o formato sequencial do torch
    (``_use_new_zipfile_serialization=False``), carregável por ``cls.load`` em toda versão do PyTorch. Os membros são
    lidos com ``weights_only=True`` (apenas tensores e valores simples, como no SB3).
    """
    import torch as th

    out = io.BytesIO()
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(out, "w") as zout:
        for member in zin.infolist():
            raw = zin.read(member.filename)
            if member.filename.endswith(".pth"):
                obj = th.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                buf = io.BytesIO()
                th.save(obj, buf, _use_new_zipfile_serialization=False)
                raw = buf.getvalue()
            zout.writestr(member, raw)
    out.seek(0)
    return out


def infer_algo(path: str | Path) -> str | None:
    """Algorithm guessed from the file name (``ddpg_scores.zip`` -> ``ddpg``), else None.

    PT-BR: Algoritmo deduzido do nome do arquivo (``ddpg_scores.zip`` -> ``ddpg``), senão None.
    """
    stem = Path(path).stem.lower()
    for a in (*CONTRIB_ALGOS, *ALGOS):
        if stem == a or stem.startswith(a + "_") or stem.endswith("_" + a):
            return a
    return None


def load_model(path: str | Path, algo: str | None = None, env: Any = None, **kwargs: Any) -> Any:
    """Load an SB3 checkpoint (``algo`` inferred from the file name when omitted).

    PT-BR: Carrega um checkpoint SB3 (``algo`` deduzido do nome do arquivo quando omitido).
    """
    algo = algo or infer_algo(path)
    if algo is None:
        raise ValueError(f"cannot infer the algorithm of {path}; pass algo= (one of {', '.join(ALGOS)})")
    cls: Any = algo_class(algo)
    # Try the checkpoint as saved first; fall back to the sequential-format copy only when this
    # PyTorch release cannot read the zip members directly. Releases that reject the sequential
    # format under ``weights_only=True`` read the original file.
    # PT: Tenta primeiro o checkpoint como salvo; usa apenas a cópia em formato sequencial quando esta
    # versão do PyTorch não consegue ler os membros do zip. Versões que recusam o formato sequencial
    # com ``weights_only=True`` leem o arquivo original.
    try:
        return cls.load(path, env=env, **kwargs)
    except Exception as first:
        try:
            return cls.load(readable_checkpoint(path), env=env, **kwargs)
        except Exception:
            raise first from None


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
    noise ``noise`` (DDPG/TD3); on-policy ones use SB3 defaults with ``gamma=0.95``.

    PT-BR: Modelo SB3 com os padrões do exemplo: algoritmos off-policy usam replay buffer de 50k, 300 passos antes de
    aprender, batch 128, ``gamma=0`` (recompensa imediata) e ruído de exploração gaussiano ``noise`` (DDPG/TD3); os
    on-policy usam os padrões do SB3 com ``gamma=0.95``.
    """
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


def seeded_env(env_kwargs: Mapping[str, Any], seeds: Any = range(0, 1000)) -> Any:
    """``Monitor(SeedCycle(VektorRanEnv(**env_kwargs)))`` whose successive episodes use ``seeds``
    (training seeds disjoint from the evaluation seeds 1000+), cycling when exhausted. With a small
    seed pool and ``reset_cache=len(seeds)`` in ``env_kwargs`` every reset after the first round is
    restored from a post-warm-up snapshot.

    PT-BR: ``Monitor(SeedCycle(VektorRanEnv(**env_kwargs)))`` cujos episódios sucessivos usam ``seeds`` (sementes de
    treinamento disjuntas das sementes de avaliação 1000+), recomeçando quando acabam. Com um conjunto pequeno de
    sementes e ``reset_cache=len(seeds)`` em ``env_kwargs`` todo reset após a primeira volta é restaurado de um snapshot
    pós-aquecimento.
    """
    from stable_baselines3.common.monitor import Monitor

    from vektorran.rl.env import VektorRanEnv
    from vektorran.rl.wrappers import SeedCycle

    return Monitor(SeedCycle(VektorRanEnv(**dict(env_kwargs)), seeds))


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
    n_envs: int = 1,
    **model_kwargs: Any,
) -> dict[str, Any]:
    """Train ``algo`` for ``steps`` environment steps; save ``<out>/<algo>.zip`` (and
    ``<out>/actor.onnx`` when ``onnx`` and the ``[onnx]`` extra is installed). Returns
    ``{"model", "path", "onnx", "seconds"}``.

    ``n_envs > 1`` collects experience from ``n_envs`` subprocess environments
    (:func:`vektorran.rl.vec.make_vec_env`, SB3 backend, ``<out>/monitor.csv``): the seeds
    ``0..999`` are dealt in order (env ``i`` gets ``i, i + N, ...``, not shuffled), so the
    episodes cover the same seeds as one env, in another order. ``steps`` still counts
    environment steps of all envs; SB3 collects in whole vector steps, and on-policy algorithms
    in whole rollouts of ``n_steps × n_envs``, so ``model.num_timesteps`` can exceed ``steps``.
    Off-policy algorithms then default to ``gradient_steps=-1`` (one gradient step per collected
    transition, the same update-to-data ratio as one env). The workers are closed on return, so
    ``info["model"].env`` is closed: give the model a new env (``model.set_env``) to continue
    training. Call it under ``if __name__ == "__main__":`` on Windows / macOS (``spawn``).

    PT-BR: Treina ``algo`` por ``steps`` passos de ambiente; salva ``<out>/<algo>.zip`` (e ``<out>/actor.onnx`` quando
    ``onnx`` e o extra ``[onnx]`` estão instalados). Retorna ``{"model", "path", "onnx", "seconds"}``.
    ``n_envs > 1`` coleta experiência de ``n_envs`` ambientes em subprocessos (:func:`vektorran.rl.vec.make_vec_env`,
    backend SB3, ``<out>/monitor.csv``): as sementes ``0..999`` são distribuídas em ordem (o ambiente ``i`` recebe
    ``i, i + N, ...``, sem embaralhar), então os episódios cobrem as mesmas sementes de um ambiente, em outra ordem.
    ``steps`` continua contando passos de ambiente de todos os ambientes; o SB3 coleta em passos vetoriais inteiros, e
    os algoritmos on-policy em rollouts inteiros de ``n_steps × n_envs``, então ``model.num_timesteps`` pode passar de
    ``steps``. Algoritmos off-policy passam a usar ``gradient_steps=-1`` por padrão (um passo de gradiente por
    transição coletada, a mesma razão atualização/dados de um ambiente). Os workers são fechados no retorno, então
    ``info["model"].env`` está fechado: dê um novo ambiente ao modelo (``model.set_env``) para continuar treinando.
    Chame sob ``if __name__ == "__main__":`` no Windows / macOS (``spawn``).
    """
    import torch

    torch.set_num_threads(1)
    if int(n_envs) > 1:
        from vektorran.rl.vec import make_vec_env

        kw = dict(env_kwargs)
        scenario = kw.pop("scenario", "drl_small")
        mon = None
        if out is not None:
            Path(out).mkdir(parents=True, exist_ok=True)
            mon = str(Path(out) / "monitor.csv")
        env = make_vec_env(scenario, int(n_envs), seed, backend="sb3", seeds=range(0, 1000), shuffle=False,
                           monitor=mon or True, **kw)  # fmt: skip
        if algo.lower() in OFF_POLICY:
            model_kwargs.setdefault("gradient_steps", -1)
    else:
        env = seeded_env(env_kwargs)
    model = make_model(algo, env, seed=seed, gamma=gamma, noise=noise, **model_kwargs)
    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=int(steps), progress_bar=False)
    finally:
        if int(n_envs) > 1:
            env.close()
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
                # PT: sem o extra [onnx] / política não suportada
                info["onnx_error"] = str(exc)
    return info


class NormalizedPolicy:
    """An SB3 model with fixed observation normalization ``clip((obs − μ)/√(σ² + ε), ±c)`` (the
    statistics of ``VecNormalize`` frozen at the end of training, stored as ``obs_norm.npz``).
    ``predict(obs, deterministic=True)`` accepts one observation (or a batch) like SB3;
    ``action_masks`` is passed on to models that take it (``MaskablePPO``). The statistics may
    also come from :meth:`vektorran.rl.wrappers.RunningObsNorm.save` (same ``npz`` keys).

    PT-BR: Um modelo SB3 com normalização de observação fixa ``clip((obs − μ)/√(σ² + ε), ±c)`` (as estatísticas do
    ``VecNormalize`` congeladas no fim do treinamento, guardadas em ``obs_norm.npz``). ``predict(obs,
    deterministic=True)`` aceita uma observação (ou um lote) como o SB3; ``action_masks`` é repassado aos modelos que o
    aceitam (``MaskablePPO``). As estatísticas também podem vir de :meth:`vektorran.rl.wrappers.RunningObsNorm.save`
    (mesmas chaves no ``npz``).
    """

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
    """Store the observation statistics of an SB3 ``VecNormalize`` as ``npz`` (no pickle).

    PT-BR: Guarda as estatísticas de observação de um ``VecNormalize`` do SB3 em ``npz`` (sem pickle).
    """
    rms = vecnormalize.obs_rms
    np.savez(path, mean=rms.mean, var=rms.var, clip=vecnormalize.clip_obs, eps=vecnormalize.epsilon)


def load_policy(model_path: str | Path, algo: str | None = None, obs_norm: str | Path | None = None) -> Any:
    """:func:`load_model` + the frozen observation normalization (``obs_norm.npz`` next to the
    model, when present) → :class:`NormalizedPolicy` (usable by :func:`vektorran.rl.evaluate`).

    PT-BR: :func:`load_model` + a normalização de observação congelada (``obs_norm.npz`` ao lado do modelo, quando
    existe) → :class:`NormalizedPolicy` (utilizável por :func:`vektorran.rl.evaluate`).
    """
    model_path = Path(model_path)
    model = load_model(model_path, algo=algo)
    if obs_norm is not None:
        norm = Path(obs_norm)
    else:  # <stem>_obs_norm.npz (e.g. td3_best_obs_norm.npz), else obs_norm.npz in the same folder
        # PT: <stem>_obs_norm.npz (ex.: td3_best_obs_norm.npz), senão obs_norm.npz na mesma pasta
        norm = model_path.with_name(model_path.stem + "_obs_norm.npz")
        if not norm.is_file():
            norm = model_path.with_name("obs_norm.npz")
    if norm.is_file():
        d = np.load(norm)
        return NormalizedPolicy(model, d["mean"], d["var"], float(d["clip"]), float(d["eps"]))
    return NormalizedPolicy(model)


def pf_residual_init(model: Any, algo: str | None = None) -> Any:
    """Zero the last actor layer so the initial deterministic action is ``a = 0``.

    With an action whose neutral value reproduces proportional fair (``scores``/``pf_mult``,
    :class:`~vektorran.rl.extend.PfModulationAction`) the untrained agent *is* PF, and learning
    starts from a good scheduler instead of a random one. DDPG/TD3: actor and target; SAC: mean
    to 0 and a small initial std; PPO/A2C: small logits (near-uniform choice). Returns ``model``.

    PT-BR: Zera a última camada do ator para que a ação determinística inicial seja ``a = 0``.
    Com uma ação cuja neutra reproduz o proportional fair, o agente não treinado *é* o PF e o
    aprendizado começa de um bom escalonador em vez de um aleatório. DDPG/TD3: ator e alvo; SAC:
    média 0 e desvio inicial pequeno; PPO/A2C: logits pequenos. Retorna ``model``.
    """
    import torch as th

    a = (algo or type(model).__name__).lower()
    with th.no_grad():
        if a in ("ddpg", "td3"):
            for actor in (model.actor, model.actor_target):
                last = [m for m in actor.mu.modules() if isinstance(m, th.nn.Linear)][-1]
                last.weight.zero_()
                last.bias.zero_()
        elif a == "sac":
            mu = model.actor.mu if isinstance(model.actor.mu, th.nn.Linear) else model.actor.mu.linear
            ls = model.actor.log_std if isinstance(model.actor.log_std, th.nn.Linear) else model.actor.log_std.linear
            mu.weight.zero_()
            mu.bias.zero_()
            ls.bias.fill_(-1.0)  # initial std ≈ 0.37 before tanh / PT: desvio inicial ≈ 0,37 antes do tanh
        elif hasattr(model, "policy") and hasattr(model.policy, "action_net"):
            an = model.policy.action_net
            an.weight.mul_(0.01)
            an.bias.zero_()
    return model
