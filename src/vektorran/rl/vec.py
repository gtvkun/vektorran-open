"""Parallel (vectorized) scheduling environments for DRL training (``docs/specs/rl.md`` §2).

::

    from vektorran.rl import make_vec_env

    if __name__ == "__main__":  # required with the ``spawn`` start method (Windows, macOS)
        venv = make_vec_env("drl_small", n_envs=4, seed=0)                  # gymnasium AsyncVectorEnv
        venv = make_vec_env("drl_small", n_envs=4, seed=0, backend="sb3")   # SB3 SubprocVecEnv

Every sub-environment is ``VektorRanEnv`` wrapped by :class:`EpisodeSeeds` and
:class:`GuardEnv`, built in its worker by a picklable :class:`EnvFactory` (no lambdas: works
with ``spawn``, ``forkserver`` and ``fork``).

Seeding (reproducible, distinct): the training seed pool (default ``0..999``, disjoint from the
evaluation seeds ``1000+``) is shuffled by a generator from ``SeedSequence(seed).spawn``
(child 0) and dealt round-robin into ``n_envs`` disjoint shards; env ``i`` cycles its own shard
(one simulator seed per episode), so no two envs simulate the same channel realization within
a cycle. Its action/observation spaces are seeded from child ``i + 1``, which does not depend
on ``n_envs``. The whole run is a deterministic function of ``seed``; seeds passed to
``reset`` (e.g. by SB3's ``VecEnv.seed`` or gymnasium's ``reset(seed=s)`` → ``s + i``) are
ignored (with one warning per process) unless ``honor_reset_seed=True``. Seeds must not repeat;
seeds >= 1000 (the evaluation seeds) raise a warning. ``seed_pool=P`` keeps only ``P`` seeds and restores
every reset after the first cycle from a post-warm-up snapshot (``reset_cache``: the opt-in way
to skip the simulator rebuild and the warm-up of a static scenario).

Workers: with ``worker_threads=1`` (default) each env is meant to use one BLAS thread (it is a
single-threaded NumPy simulation; ``N`` workers × ``M`` BLAS threads oversubscribe the CPU).
Two mechanisms, best effort: the BLAS/OpenMP thread variables are set (only where not already
set) while the workers start, which is reliable with ``spawn`` (Windows, macOS default); with
``fork`` the BLAS library of the parent is already initialized and ignores them, and a
``forkserver`` keeps the values it was started with. In every worker (never in the calling
process) ``threadpoolctl`` (``[rl]`` extra) also caps the threads when it is installed, which
covers ``fork``. The SB3 backend runs its own torch-free worker loop (same
protocol as SB3's ``SubprocVecEnv``, of which it is a subclass), so workers do not import
PyTorch (seconds of start-up and hundreds of MB per worker). An exception in a worker is
re-raised in the main process as :class:`VecEnvWorkerError` with the env index, scenario,
episode seed and worker traceback (SB3's own workers die with an ``EOFError`` in the parent);
an ``AttributeError`` stays one (:class:`VecEnvAttributeError`), and every worker's reply is read
before the error is raised, so the pipes stay in sync.
``close()`` joins and, if needed, terminates every worker.

Gymnasium versions: ``monitor=True`` (``RecordEpisodeStatistics`` for vector envs) needs
gymnasium >= 1.0, and autoreset differs: gymnasium 1.x resets a finished env on its *next* step
(that step returns the reset observation and reward 0), 0.29 resets in the same step.

IPC: gymnasium's ``AsyncVectorEnv`` passes ``Box``/``Dict`` observations through shared memory
(``shared_memory=True``); the SB3 backend pickles them. Observations of the scheduling
environment are a few kB and a step costs milliseconds, so the transport is not the bottleneck
(``docs/tutorials/10-drl-from-scratch.md``, scaling table).

PT-BR: Ambientes de escalonamento paralelos (vetorizados) para treinamento de DRL (``docs/specs/rl.md`` §2). Exemplo:
ver acima.

Cada subambiente é um ``VektorRanEnv`` envolvido por :class:`EpisodeSeeds` e :class:`GuardEnv`, construído no seu
worker por uma :class:`EnvFactory` serializável (sem lambdas: funciona com ``spawn``, ``forkserver`` e ``fork``).

Sementes (reprodutíveis, distintas): o conjunto de sementes de treinamento (padrão ``0..999``, disjunto das sementes de
avaliação ``1000+``) é embaralhado por um gerador de ``SeedSequence(seed).spawn`` (filho 0) e distribuído em
rodízio em ``n_envs`` fatias disjuntas; o ambiente ``i`` percorre a sua própria fatia (uma semente de simulador
por episódio), de modo que dois ambientes nunca simulam a mesma realização de canal num ciclo. Seus espaços de
ação/observação são semeados pelo filho ``i + 1``, que não depende de ``n_envs``. A execução inteira é função
determinística de ``seed``; sementes passadas a ``reset`` (p.ex. pelo ``VecEnv.seed`` do SB3 ou pelo
``reset(seed=s)`` do gymnasium → ``s + i``) são ignoradas (com um aviso por processo), salvo com
``honor_reset_seed=True``. As sementes não podem se repetir; sementes >= 1000 (as de avaliação) geram um aviso.
``seed_pool=P`` mantém apenas ``P`` sementes e restaura todo reset após o primeiro ciclo de um snapshot pós-aquecimento
(``reset_cache``: o modo opcional de pular a reconstrução do simulador e o aquecimento de um cenário estático).

Workers: com ``worker_threads=1`` (padrão) cada ambiente deve usar uma thread de BLAS (é uma simulação NumPy de
thread única; ``N`` workers × ``M`` threads de BLAS sobrecarregam a CPU). Dois mecanismos, por melhor esforço: as
variáveis de threads de BLAS/OpenMP são definidas (apenas onde ainda não estão) enquanto os workers iniciam, o que é
confiável com ``spawn`` (padrão no Windows e no macOS); com ``fork`` a biblioteca BLAS do pai já está inicializada
e as ignora, e um ``forkserver`` mantém os valores com que foi iniciado. Em cada worker (nunca no processo que
chama) o ``threadpoolctl`` (extra ``[rl]``) também limita as threads quando instalado, o que cobre o ``fork``. O
backend SB3 executa o seu próprio laço de worker sem torch (mesmo protocolo do
``SubprocVecEnv`` do SB3, do qual é subclasse), então os workers não importam o PyTorch (segundos de partida e
centenas de MB por worker). Uma exceção num worker é relançada no processo principal como
:class:`VecEnvWorkerError` com o índice do ambiente, o cenário, a semente do episódio e o traceback do worker (os
workers do próprio SB3 morrem com um ``EOFError`` no processo pai); um ``AttributeError`` continua sendo um
(:class:`VecEnvAttributeError`), e a resposta de cada worker é lida antes de levantar o erro, então os pipes ficam
sincronizados. ``close()`` aguarda e, se preciso, termina
todo worker.

Versões do gymnasium: ``monitor=True`` (``RecordEpisodeStatistics`` para ambientes vetoriais) precisa do
gymnasium >= 1.0, e o autoreset difere: o gymnasium 1.x reinicia um ambiente terminado no seu *próximo* passo (esse
passo retorna a observação do reset e recompensa 0), o 0.29 reinicia no mesmo passo.

IPC: o ``AsyncVectorEnv`` do gymnasium passa observações ``Box``/``Dict`` por memória compartilhada
(``shared_memory=True``); o backend SB3 as serializa com pickle. As observações do ambiente de escalonamento têm
poucos kB e um passo custa milissegundos, então o transporte não é o gargalo
(``docs/tutorials/10-drl-from-scratch.pt.md``, tabela de escalabilidade).
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import time
import traceback
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vektorran.rl.wrappers import SeedCycle

__all__ = [
    "TRAIN_SEEDS",
    "EnvFactory",
    "EpisodeSeeds",
    "GuardEnv",
    "VecEnvAttributeError",
    "VecEnvWorkerError",
    "bench_markdown",
    "bench_vec_env",
    "make_env_fns",
    "make_vec_env",
    "seed_shards",
]

#: default training seed pool (evaluation uses 1000+) / PT: conjunto padrão de sementes de treinamento
TRAIN_SEEDS = range(0, 1000)
#: first evaluation seed of the project's convention / PT: primeira semente de avaliação da convenção do projeto
EVAL_SEED_START = 1000
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS")  # fmt: skip
_PIPE_ERRORS = (EOFError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class VecEnvWorkerError(RuntimeError):
    """An exception raised inside a sub-environment (message: env index, scenario, episode seed
    and the worker traceback), or a worker process that died.

    PT-BR: Exceção levantada dentro de um subambiente (mensagem: índice do ambiente, cenário, semente do episódio e
    traceback do worker), ou um processo worker que morreu.
    """


class VecEnvAttributeError(VecEnvWorkerError, AttributeError):
    """A worker's ``AttributeError`` (``get_attr`` / ``env_method``): still an ``AttributeError``,
    as SB3 and gymnasium expect.

    PT-BR: Um ``AttributeError`` de um worker (``get_attr`` / ``env_method``): continua sendo um ``AttributeError``,
    como o SB3 e o gymnasium esperam.
    """


# ============================================================================ seeds / sementes
def seed_shards(
    n_envs: int, seed: int = 0, seeds: Iterable[int] | None = None, shuffle: bool = True
) -> list[list[int]]:
    """Disjoint per-env episode-seed shards: the pool ``seeds`` (default ``0..999``), shuffled
    by ``SeedSequence(seed).spawn`` child 0 when ``shuffle``, dealt round-robin to ``n_envs``.

    PT-BR: Fatias disjuntas de sementes de episódio por ambiente: o conjunto ``seeds`` (padrão ``0..999``),
    embaralhado pelo filho 0 de ``SeedSequence(seed).spawn`` quando ``shuffle``, distribuído em rodízio a ``n_envs``.
    """
    n = int(n_envs)
    if n < 1:
        raise ValueError(f"n_envs must be >= 1, got {n_envs}")
    pool = _pool(seed, seeds, shuffle)
    if len(pool) < n:
        raise ValueError(f"need at least n_envs={n} training seeds, got {len(pool)}")
    return [pool[i::n] for i in range(n)]


def _pool(seed: int, seeds: Iterable[int] | None, shuffle: bool, check: bool = False) -> list[int]:
    pool = np.asarray(list(TRAIN_SEEDS if seeds is None else seeds), dtype=np.int64)
    if check:
        if np.unique(pool).size != pool.size:
            raise ValueError("training seeds must not repeat (each env would replay the same episodes)")
        top = int(np.max(pool)) if pool.size else -1
        if top >= EVAL_SEED_START:
            warnings.warn(
                f"training seeds reach {top}: seeds >= {EVAL_SEED_START} are the evaluation seeds of "
                "the benchmarks and of `vektor rl evaluate`; train on disjoint seeds",
                stacklevel=3,
            )
    if shuffle:
        pool = pool[np.random.default_rng(_child(seed, 0)).permutation(pool.size)]
    return [int(s) for s in pool]


def _child(seed: int, i: int) -> np.random.SeedSequence:
    # spawn children only depend on their index, not on how many are spawned
    # PT: filhos de spawn dependem apenas do índice, não de quantos são gerados
    return np.random.SeedSequence(int(seed), spawn_key=(int(i),))


def _space_seed(seed: int, rank: int) -> int:
    return int(_child(seed, rank + 1).generate_state(1)[0])


# ============================================================================ wrappers / invólucros
class EpisodeSeeds(SeedCycle):
    """:class:`SeedCycle` over this env's shard; ``honor_reset_seed=True`` uses an explicit
    ``reset(seed=...)`` as the simulator seed (the shard continues on the next seedless reset).
    ``episode_seed`` is the simulator seed of the current episode.

    PT-BR: :class:`SeedCycle` sobre a fatia deste ambiente; ``honor_reset_seed=True`` usa um ``reset(seed=...)``
    explícito como semente do simulador (a fatia continua no próximo reset sem semente). ``episode_seed`` é a
    semente do simulador do episódio atual.
    """

    def __init__(self, env: gym.Env, seeds: Any, start: int = 0, honor_reset_seed: bool = False):
        super().__init__(env, seeds, start)
        self.honor_reset_seed = bool(honor_reset_seed)
        self.episode_seed: int | None = None

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        if kwargs.get("seed") is not None:
            if self.honor_reset_seed:
                self.episode_seed = int(kwargs["seed"])
                return self.env.reset(**kwargs)
            _warn_seed_dropped()
        self.episode_seed = self.seeds[self.k % len(self.seeds)]
        return super().reset(**kwargs)


_SEED_WARNED = False


def _warn_seed_dropped() -> None:
    """Warn once per process that ``reset(seed=...)`` is ignored. PT-BR: Avisa uma vez por processo."""
    global _SEED_WARNED
    if not _SEED_WARNED:
        _SEED_WARNED = True
        warnings.warn(
            "reset(seed=...) is ignored: episodes use this env's seed shard (deterministic in the base seed of "
            "make_vec_env); pass honor_reset_seed=True to use explicit seeds",
            stacklevel=4,
        )


class GuardEnv(gym.Wrapper):
    """Re-raises any exception of ``reset``/``step`` as :class:`VecEnvWorkerError` carrying the
    env index, scenario, episode seed and traceback.

    PT-BR: Relança qualquer exceção de ``reset``/``step`` como :class:`VecEnvWorkerError` com o índice do ambiente,
    o cenário, a semente do episódio e o traceback.
    """

    def __init__(self, env: gym.Env, rank: int, scenario: Any):
        super().__init__(env)
        self.rank, self.scenario = int(rank), scenario

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        try:
            return self.env.reset(**kwargs)
        except Exception as exc:
            raise _worker_error(self.rank, self.scenario, "reset()", exc, self._seed()) from exc

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, dict]:
        try:
            return self.env.step(action)
        except Exception as exc:
            raise _worker_error(self.rank, self.scenario, "step()", exc, self._seed()) from exc

    def _seed(self) -> int | None:
        try:
            return self.env.get_wrapper_attr("episode_seed")
        except AttributeError:
            return None


def _worker_error(rank: int, scenario: Any, where: str, exc: BaseException, seed: int | None) -> VecEnvWorkerError:
    if isinstance(exc, VecEnvWorkerError):
        return exc
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return VecEnvWorkerError(
        f"VektorRAN sub-environment {rank} (scenario {scenario!r}, episode seed {seed}) failed in {where}: "
        f"{type(exc).__name__}: {exc}\n--- worker traceback ---\n{tb}"
    )


# ============================================================================ factory / fábrica
@dataclass(frozen=True)
class EnvFactory:
    """Picklable zero-argument callable building sub-environment ``rank``:
    ``GuardEnv(wrappers(EpisodeSeeds(VektorRanEnv(scenario, **env_kwargs), seeds)))``.

    PT-BR: Chamável serializável sem argumentos que constrói o subambiente ``rank``:
    ``GuardEnv(wrappers(EpisodeSeeds(VektorRanEnv(scenario, **env_kwargs), seeds)))``.
    """

    scenario: Any
    rank: int
    seeds: tuple[int, ...]
    space_seed: int
    env_kwargs: dict[str, Any] = field(default_factory=dict)
    start: int = 0
    honor_reset_seed: bool = False
    wrappers: tuple[Callable[[gym.Env], gym.Env], ...] = ()
    threads: int | None = None
    creator_pid: int | None = None

    def __call__(self) -> gym.Env:
        from vektorran.rl.env import VektorRanEnv

        if self.threads and self.creator_pid is not None and os.getpid() != self.creator_pid:
            # only in a worker, never in the process that made the factories (gymnasium builds env 0 there)
            # PT: apenas num worker, nunca no processo que fez as fábricas (o gymnasium constrói o ambiente 0 nele)
            _limit_threads(self.threads)
        try:
            env: gym.Env = VektorRanEnv(self.scenario, **self.env_kwargs)
            env = EpisodeSeeds(env, self.seeds, start=self.start, honor_reset_seed=self.honor_reset_seed)
            env.action_space.seed(self.space_seed)
            env.observation_space.seed(self.space_seed)
            for w in self.wrappers:
                env = w(env)
        except Exception as exc:
            raise _worker_error(self.rank, self.scenario, "construction", exc, None) from exc
        return GuardEnv(env, self.rank, self.scenario)


def make_env_fns(
    scenario: Any = "drl_small",
    n_envs: int = 1,
    seed: int = 0,
    *,
    overrides: dict[str, Any] | None = None,
    seeds: Iterable[int] | None = None,
    shuffle: bool = True,
    seed_pool: int | None = None,
    start: int | Sequence[int] = 0,
    honor_reset_seed: bool = False,
    wrappers: Sequence[Callable[[gym.Env], gym.Env]] = (),
    threads: int | None = None,
    **env_kwargs: Any,
) -> list[EnvFactory]:
    """The ``n_envs`` picklable factories behind :func:`make_vec_env` (arguments as there), for
    any other vectorization library (``gymnasium.vector``, SB3, RLlib, your own loop).
    ``threads`` caps the BLAS threads of a worker process that builds the env (with
    ``threadpoolctl``, part of the ``[rl]`` extra; never in the calling process).

    PT-BR: As ``n_envs`` fábricas serializáveis por trás de :func:`make_vec_env` (argumentos como lá), para
    qualquer outra biblioteca de vetorização (``gymnasium.vector``, SB3, RLlib, o seu próprio laço). ``threads``
    limita as threads de BLAS de um processo worker que constrói o ambiente (com o ``threadpoolctl``, parte do
    extra ``[rl]``; nunca no processo que chama).
    """
    pool = _pool(seed, seeds, shuffle, check=True)
    if seed_pool is not None:
        if int(seed_pool) < int(n_envs):
            raise ValueError(f"seed_pool={seed_pool} must be >= n_envs={n_envs}")
        pool = pool[: int(seed_pool)]
    shards = seed_shards(n_envs, seed, pool, shuffle=False)
    starts = [int(start)] * len(shards) if isinstance(start, int | np.integer) else [int(s) for s in start]
    if len(starts) != len(shards):
        raise ValueError(f"start needs {len(shards)} values, got {len(starts)}")
    kw = dict(env_kwargs)
    if overrides:
        kw["overrides"] = overrides
    fns = []
    for i, shard in enumerate(shards):
        ekw = dict(kw)
        if seed_pool is not None and ekw.get("reset_cache") is None:
            ekw["reset_cache"] = len(shard)
        fns.append(
            EnvFactory(
                scenario,
                i,
                tuple(shard),
                _space_seed(seed, i),
                env_kwargs=ekw,
                start=starts[i],
                honor_reset_seed=honor_reset_seed,
                wrappers=tuple(wrappers),
                threads=threads,
                creator_pid=os.getpid(),
            )
        )
    return fns


def _limit_threads(n: int) -> None:
    """Cap BLAS/OpenMP threads in this process with ``threadpoolctl`` when it is installed (covers
    ``fork``, where the environment variables come too late).

    PT-BR: Limita as threads de BLAS/OpenMP neste processo com o ``threadpoolctl`` quando instalado (cobre o
    ``fork``, em que as variáveis de ambiente chegam tarde demais).
    """
    try:
        import importlib

        tpc = importlib.import_module("threadpoolctl")
    except ImportError:
        return
    # kept alive for the whole worker / PT: mantido vivo durante todo o worker
    global _THREAD_LIMIT
    _THREAD_LIMIT = tpc.threadpool_limits(limits=int(n))


_THREAD_LIMIT: Any = None


@contextlib.contextmanager
def _worker_threads(n: int | None) -> Iterator[None]:
    """Temporarily set the BLAS/OpenMP thread variables (inherited by new worker processes).

    PT-BR: Define temporariamente as variáveis de threads de BLAS/OpenMP (herdadas pelos novos processos worker).
    """
    if not n:
        yield
        return
    old = {k: os.environ.get(k) for k in _THREAD_VARS}
    for k in _THREAD_VARS:
        os.environ.setdefault(k, str(int(n)))
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ============================================================================ vector env / ambiente vetorial
def make_vec_env(
    scenario: Any = "drl_small",
    n_envs: int = 1,
    seed: int = 0,
    *,
    backend: str = "gymnasium",
    vectorization: str = "auto",
    start_method: str | None = None,
    overrides: dict[str, Any] | None = None,
    seeds: Iterable[int] | None = None,
    shuffle: bool = True,
    seed_pool: int | None = None,
    start: int | Sequence[int] = 0,
    honor_reset_seed: bool = False,
    monitor: str | Path | bool | None = None,
    monitor_append: bool = False,
    info_keywords: tuple[str, ...] = (),
    wrappers: Sequence[Callable[[gym.Env], gym.Env]] = (),
    worker_threads: int | None = 1,
    shared_memory: bool = True,
    **env_kwargs: Any,
) -> Any:
    """``n_envs`` scheduling environments in a vector env (see the module docstring).

    * ``backend``: ``"gymnasium"`` (``AsyncVectorEnv`` / ``SyncVectorEnv``) or ``"sb3"``
      (``SubprocVecEnv`` subclass / ``DummyVecEnv``, needs ``stable-baselines3``);
    * ``vectorization``: ``"async"`` (subprocesses), ``"sync"`` (in-process, sequential) or
      ``"auto"`` (async when ``n_envs > 1``);
    * ``start_method``: ``"spawn"`` | ``"forkserver"`` | ``"fork"`` (default: gymnasium's /
      SB3's choice for the platform; with spawn call this under ``if __name__ == "__main__":``);
    * ``overrides`` / ``**env_kwargs``: scenario overrides and ``VektorRanEnv`` keywords
      (``episode_slots``, ``reward``, ``reset_cache``, ...);
    * ``seeds``, ``shuffle``, ``seed_pool``, ``start`` (episode counter(s), to resume),
      ``honor_reset_seed``: episode seeds (module docstring);
    * ``monitor``: SB3 — a ``monitor.csv`` path (``VecMonitor``, read by the GUI training
      monitor; ``monitor_append`` keeps an existing file) or ``True`` (no file); gymnasium —
      ``True`` adds ``RecordEpisodeStatistics``;
    * ``wrappers``: callables ``env -> env`` applied in every worker (picklable with
      ``cloudpickle``);
    * ``worker_threads``: BLAS threads per worker (``None`` = leave the environment as is);
    * ``shared_memory``: observation transport of gymnasium's ``AsyncVectorEnv``.

    PT-BR: ``n_envs`` ambientes de escalonamento num ambiente vetorial (ver a docstring do módulo).
    ``backend``: ``"gymnasium"`` (``AsyncVectorEnv`` / ``SyncVectorEnv``) ou ``"sb3"`` (subclasse de
    ``SubprocVecEnv`` / ``DummyVecEnv``, precisa do ``stable-baselines3``); ``vectorization``: ``"async"``
    (subprocessos), ``"sync"`` (no processo, sequencial) ou ``"auto"`` (async quando ``n_envs > 1``);
    ``start_method``: ``"spawn"`` | ``"forkserver"`` | ``"fork"`` (padrão: a escolha do gymnasium / SB3 para a
    plataforma; com spawn chame sob ``if __name__ == "__main__":``); ``overrides`` / ``**env_kwargs``: sobrescritas
    do cenário e argumentos do ``VektorRanEnv``; ``seeds``, ``shuffle``, ``seed_pool``, ``start`` (contador(es) de
    episódios, para retomar), ``honor_reset_seed``: sementes dos episódios; ``monitor``: SB3 — caminho
    ``monitor.csv`` (``VecMonitor``, lido pelo monitor de treinamento da GUI; ``monitor_append`` preserva um arquivo
    existente) ou ``True`` (sem arquivo); gymnasium — ``True`` acrescenta ``RecordEpisodeStatistics``;
    ``wrappers``: chamáveis ``env -> env`` aplicados em cada worker (serializáveis com ``cloudpickle``);
    ``worker_threads``: threads de BLAS por worker (``None`` = não mexe); ``shared_memory``: transporte das
    observações no ``AsyncVectorEnv`` do gymnasium.
    """
    if backend not in ("gymnasium", "sb3"):
        raise ValueError(f"backend must be 'gymnasium' or 'sb3', got {backend!r}")
    if vectorization not in ("auto", "async", "sync"):
        raise ValueError(f"vectorization must be 'auto', 'async' or 'sync', got {vectorization!r}")
    mode = ("async" if int(n_envs) > 1 else "sync") if vectorization == "auto" else vectorization
    fns = make_env_fns(
        scenario, n_envs, seed, overrides=overrides, seeds=seeds, shuffle=shuffle, seed_pool=seed_pool,
        start=start, honor_reset_seed=honor_reset_seed, wrappers=wrappers,
        threads=worker_threads if mode == "async" else None, **env_kwargs,
    )  # fmt: skip
    if backend == "gymnasium":
        if monitor not in (None, False, True):
            raise ValueError("monitor files need backend='sb3'; with gymnasium use monitor=True")
        if mode == "sync":
            venv: Any = gym.vector.SyncVectorEnv(fns)
        else:
            with _worker_threads(worker_threads):
                venv = gym.vector.AsyncVectorEnv(fns, shared_memory=shared_memory, context=start_method, daemon=True)
        if info_keywords:
            warnings.warn("info_keywords is only used by the SB3 backend (VecMonitor)", stacklevel=2)
        if monitor:
            rec = getattr(getattr(gym.wrappers, "vector", None), "RecordEpisodeStatistics", None)
            if rec is None:
                venv.close()
                raise ImportError("monitor=True with the gymnasium backend needs gymnasium >= 1.0")
            venv = rec(venv)
        return venv
    if mode == "sync":
        from stable_baselines3.common.vec_env import DummyVecEnv

        venv = DummyVecEnv(list(fns))
    else:
        with _worker_threads(worker_threads):
            venv = _guarded_subproc_class()(list(fns), start_method=start_method)
    if monitor:
        from stable_baselines3.common.vec_env import VecMonitor

        fname = None if monitor is True else _monitor_file(str(monitor))
        if fname is not None and monitor_append and Path(fname).is_file():
            # VecMonitor would truncate the file: attach an appending writer instead
            # PT: o VecMonitor truncaria o arquivo: anexa um escritor que acrescenta
            from stable_baselines3.common.monitor import ResultsWriter

            venv = VecMonitor(venv, None, info_keywords=info_keywords)
            venv.results_writer = ResultsWriter(
                fname, header={"t_start": venv.t_start}, extra_keys=info_keywords, override_existing=False
            )
        else:
            venv = VecMonitor(venv, fname, info_keywords=info_keywords)
    return venv


def _monitor_file(name: str) -> str:
    """The file SB3's ``ResultsWriter`` writes for ``name`` (it appends ``.monitor.csv``, or uses
    ``<dir>/monitor.csv`` for a folder).

    PT-BR: O arquivo que o ``ResultsWriter`` do SB3 grava para ``name`` (acrescenta ``.monitor.csv``, ou usa
    ``<pasta>/monitor.csv`` para uma pasta).
    """
    ext = "monitor.csv"
    if name.endswith(ext):
        return name
    if os.path.isdir(name):
        return os.path.join(name, ext)
    return f"{name}.{ext}"


# ============================================================================ SB3 workers / workers do SB3
class _RemoteError:
    """Error message sent by a worker in place of a result (``attr``: it was an ``AttributeError``).

    PT-BR: Mensagem de erro enviada no lugar de um resultado (``attr``: era um ``AttributeError``).
    """

    __slots__ = ("attr", "msg")

    def __init__(self, msg: str, attr: bool = False):
        self.msg, self.attr = msg, attr


class _Pickled:
    """``cloudpickle`` transport of a factory (user wrappers may be lambdas under ``spawn``).

    PT-BR: Transporte por ``cloudpickle`` de uma fábrica (wrappers do usuário podem ser lambdas sob ``spawn``).
    """

    def __init__(self, fn: Callable[[], gym.Env]):
        self.fn = fn

    def __getstate__(self) -> bytes:
        import importlib

        # a gymnasium dependency, without type stubs / PT: dependência do gymnasium, sem stubs de tipos
        return bytes(importlib.import_module("cloudpickle").dumps(self.fn))

    def __setstate__(self, state: bytes) -> None:
        import pickle

        self.fn = pickle.loads(state)


def _is_wrapped(env: gym.Env, cls: type) -> bool:
    e: Any = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, cls):
            return True
        e = e.env
    return False


def _command(env: gym.Env, cmd: str, data: Any) -> Any:
    """One command of SB3's ``SubprocVecEnv`` worker protocol (SB3 2.x).

    PT-BR: Um comando do protocolo de worker do ``SubprocVecEnv`` do SB3 (SB3 2.x).
    """
    if cmd == "step":
        observation, reward, terminated, truncated, info = env.step(data)
        done = terminated or truncated
        info["TimeLimit.truncated"] = truncated and not terminated
        reset_info: dict[str, Any] = {}
        if done:
            # save the final observation, then reset / PT: guarda a observação final e reinicia
            info["terminal_observation"] = observation
            observation, reset_info = env.reset()
        return observation, reward, done, info, reset_info
    if cmd == "reset":
        maybe_options = {"options": data[1]} if data[1] else {}
        return env.reset(seed=data[0], **maybe_options)
    if cmd == "render":
        return env.render()
    if cmd == "get_spaces":
        return env.observation_space, env.action_space
    if cmd == "env_method":
        return env.get_wrapper_attr(data[0])(*data[1], **data[2])
    if cmd == "get_attr":
        return env.get_wrapper_attr(data)
    if cmd == "has_attr":
        try:
            env.get_wrapper_attr(data)
            return True
        except AttributeError:
            return False
    if cmd == "set_attr":
        setattr(env, data[0], data[1])
        return None
    if cmd == "is_wrapped":
        return _is_wrapped(env, data)
    raise NotImplementedError(f"`{cmd}` is not implemented in the worker")


def _sb3_worker(remote: Any, parent_remote: Any, env_fn: _Pickled, rank: int = 0) -> None:
    """Torch-free worker loop: errors are sent back as :class:`_RemoteError`.

    PT-BR: Laço de worker sem torch: erros são enviados de volta como :class:`_RemoteError`.
    """
    parent_remote.close()
    scenario = getattr(env_fn.fn, "scenario", "?")
    env: gym.Env | None = None
    failure: str | None = None
    try:
        env = env_fn.fn()
    except Exception as exc:
        failure = str(_worker_error(rank, scenario, "construction", exc, None))
    while True:
        try:
            cmd, data = remote.recv()
        except (*_PIPE_ERRORS, KeyboardInterrupt):
            break
        if cmd == "close":
            with contextlib.suppress(Exception):
                if env is not None:
                    env.close()
            remote.close()
            break
        try:
            if env is None:
                raise VecEnvWorkerError(failure or "construction failed")
            out: Any = _command(env, cmd, data)
        except Exception as exc:
            out = _RemoteError(
                str(_worker_error(rank, scenario, repr(cmd), exc, None)), isinstance(exc, AttributeError)
            )
        try:
            remote.send(out)
        except _PIPE_ERRORS:
            break
        except Exception as exc:  # unpicklable result / PT: resultado não serializável
            remote.send(_RemoteError(f"cannot send the result of {cmd!r} to the main process: {exc}"))


class _Conn:
    """Parent end of a worker pipe: raises :class:`VecEnvWorkerError` for worker errors / deaths
    and counts unanswered requests (so ``close`` can drain them).

    PT-BR: Ponta do processo pai do pipe de um worker: levanta :class:`VecEnvWorkerError` para erros / mortes do
    worker e conta pedidos sem resposta (para que ``close`` possa drená-los).
    """

    def __init__(self, conn: Any, rank: int, process: Any):
        self.conn, self.rank, self.process, self.pending = conn, rank, process, 0

    def send(self, obj: Any) -> None:
        try:
            self.conn.send(obj)
        except _PIPE_ERRORS as exc:
            raise self._died() from exc
        if obj[0] != "close":
            self.pending += 1

    def recv(self) -> Any:
        try:
            out = self.conn.recv()
        except _PIPE_ERRORS as exc:
            self.pending = 0
            raise self._died() from exc
        self.pending -= 1
        if isinstance(out, _RemoteError):
            raise (VecEnvAttributeError if out.attr else VecEnvWorkerError)(out.msg)
        return out

    def poll(self, timeout: float = 0.0) -> bool:
        return bool(self.conn.poll(timeout))

    def close(self) -> None:
        self.conn.close()

    def _died(self) -> VecEnvWorkerError:
        self.process.join(timeout=5)
        return VecEnvWorkerError(
            f"VektorRAN worker {self.rank} died without a Python exception (exit code {self.process.exitcode}); "
            "out of memory, or killed?"
        )


_GUARDED: Any = None


def _guarded_subproc_class() -> Any:
    """``SubprocVecEnv`` subclass running :func:`_sb3_worker` (built lazily: SB3 is optional).

    PT-BR: Subclasse de ``SubprocVecEnv`` que executa :func:`_sb3_worker` (construída sob demanda: o SB3 é opcional).
    """
    global _GUARDED
    if _GUARDED is not None:
        return _GUARDED
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv
    from stable_baselines3.common.vec_env.subproc_vec_env import _stack_obs

    def _recv_all(remotes: Sequence[_Conn]) -> list[Any]:
        """Receive one reply from every remote, then raise the first error: a failing worker never
        leaves the replies of the others unread in their pipes.

        PT-BR: Recebe uma resposta de cada remoto e apenas então levanta o primeiro erro: um worker com falha nunca
        deixa as respostas dos outros sem ler nos seus pipes.
        """
        out: list[Any] = []
        first: VecEnvWorkerError | None = None
        for r in remotes:
            try:
                out.append(r.recv())
            except VecEnvWorkerError as exc:
                first = first or exc
                out.append(None)
        if first is not None:
            raise first
        return out

    class GuardedSubprocVecEnv(SubprocVecEnv):
        """SB3 ``SubprocVecEnv`` with torch-free workers that report their exceptions.

        PT-BR: ``SubprocVecEnv`` do SB3 com workers sem torch que relatam as suas exceções.
        """

        def __init__(self, env_fns: list[Callable[[], gym.Env]], start_method: str | None = None):
            self.waiting = False
            self.closed = False
            if start_method is None:
                # SB3's default / PT: padrão do SB3
                start_method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
            ctx: Any = mp.get_context(start_method)
            pipes = [ctx.Pipe() for _ in env_fns]
            self.processes = []
            remotes = []
            for i, ((remote, work), fn) in enumerate(zip(pipes, env_fns, strict=True)):
                # daemon: workers never outlive a crashed main process / PT: workers nunca sobrevivem ao pai
                p = ctx.Process(target=_sb3_worker, args=(work, remote, _Pickled(fn), i), daemon=True)
                p.start()
                work.close()
                self.processes.append(p)
                remotes.append(_Conn(remote, i, p))
            self.remotes = remotes
            self.work_remotes = ()
            try:
                self.remotes[0].send(("get_spaces", None))
                observation_space, action_space = self.remotes[0].recv()
            except BaseException:
                self.close()
                raise
            VecEnv.__init__(self, len(env_fns), observation_space, action_space)

        # every reply is read before an error is raised / PT: toda resposta é lida antes de levantar um erro
        def step_wait(self) -> Any:
            try:
                results = _recv_all(self.remotes)
            finally:
                self.waiting = False
            obs, rews, dones, infos, resets = zip(*results, strict=True)
            self.reset_infos = list(resets)
            return _stack_obs(obs, self.observation_space), np.stack(rews), np.stack(dones), infos

        def reset(self) -> Any:
            for i, remote in enumerate(self.remotes):
                remote.send(("reset", (self._seeds[i], self._options[i])))
            results = _recv_all(self.remotes)
            obs, resets = zip(*results, strict=True)
            self.reset_infos = list(resets)
            self._reset_seeds()
            self._reset_options()
            return _stack_obs(obs, self.observation_space)

        def _ask(self, cmd: str, data: Any, indices: Any = None) -> list[Any]:
            remotes = self._get_target_remotes(indices)
            for remote in remotes:
                remote.send((cmd, data))
            return _recv_all(remotes)

        def get_images(self) -> Sequence[np.ndarray | None]:
            if self.render_mode != "rgb_array":
                warnings.warn(f"render mode {self.render_mode}: get_images needs `rgb_array`", stacklevel=2)
                return [None for _ in self.remotes]
            return self._ask("render", None)

        def has_attr(self, attr_name: str) -> bool:
            return all(self._ask("has_attr", attr_name))

        def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
            return self._ask("get_attr", attr_name, indices)

        def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
            self._ask("set_attr", (attr_name, value), indices)

        def env_method(
            self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any
        ) -> list[Any]:
            return self._ask("env_method", (method_name, method_args, method_kwargs), indices)

        def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
            return self._ask("is_wrapped", wrapper_class, indices)

        def close(self, timeout: float = 30.0) -> None:
            """Drain pending replies, stop the workers (terminate them when the shared ``timeout``
            runs out), close the pipes.

            PT-BR: Drena respostas pendentes, para os workers (termina-os quando o ``timeout`` comum se esgota) e fecha
            os pipes.
            """
            if self.closed:
                return
            deadline = time.monotonic() + float(timeout)

            def left() -> float:
                return max(0.0, deadline - time.monotonic())

            for r in self.remotes:
                while r.pending > 0 and r.process.is_alive():
                    try:
                        if not r.poll(left()):
                            break
                        r.recv()
                    except VecEnvWorkerError:
                        continue
                with contextlib.suppress(*_PIPE_ERRORS, OSError, VecEnvWorkerError):
                    r.send(("close", None))
            for p in self.processes:
                p.join(timeout=left())
            for p in self.processes:
                if p.is_alive():  # hung worker / PT: worker travado
                    p.terminate()
                    p.join(timeout=5)
            for r in self.remotes:
                with contextlib.suppress(OSError):
                    r.close()
            self.waiting = False
            self.closed = True

    _GUARDED = GuardedSubprocVecEnv
    return _GUARDED


# ============================================================================ throughput / vazão
def bench_vec_env(
    scenario: Any = "drl_small",
    n_envs: Sequence[int] = (1, 2, 4, 8),
    *,
    seconds: float = 10.0,
    warmup_steps: int = 5,
    backend: str = "gymnasium",
    vectorization: str = "auto",
    seed: int = 0,
    callback: Callable[[dict[str, Any]], None] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Environment throughput with random actions: for each ``n`` in ``n_envs`` build
    :func:`make_vec_env` (``**kwargs``), reset, run ``warmup_steps`` vector steps, then step for
    ``seconds``. Rows: ``n_envs``, ``steps_per_s`` (environment steps of all envs), ``speedup``
    and ``efficiency`` (vs the first row), ``startup_s`` (construction + first reset),
    ``step_ms`` (wall time of one vector step), ``episodes`` (finished while measuring).

    PT-BR: Vazão do ambiente com ações aleatórias: para cada ``n`` em ``n_envs`` constrói :func:`make_vec_env`
    (``**kwargs``), reinicia, executa ``warmup_steps`` passos vetoriais e depois passos por ``seconds``. Linhas:
    ``n_envs``, ``steps_per_s`` (passos de ambiente de todos os ambientes), ``speedup`` e ``efficiency`` (contra a
    primeira linha), ``startup_s`` (construção + primeiro reset), ``step_ms`` (tempo de um passo vetorial),
    ``episodes`` (terminados durante a medição).
    """
    rows: list[dict[str, Any]] = []
    for n in (int(x) for x in n_envs):
        t0 = time.perf_counter()
        venv = make_vec_env(scenario, n, seed, backend=backend, vectorization=vectorization, **kwargs)
        try:
            venv.reset()
            startup = time.perf_counter() - t0
            space = venv.action_space
            space.seed(int(seed))

            def act(space: Any = space, n: int = n) -> Any:
                if backend == "gymnasium":
                    return space.sample()
                return np.stack([np.asarray(space.sample()) for _ in range(n)])

            for _ in range(int(warmup_steps)):
                venv.step(act())
            steps, episodes, t1 = 0, 0, time.perf_counter()
            while True:
                out = venv.step(act())
                steps += 1
                done = out[2] if backend == "sb3" else np.logical_or(out[2], out[3])
                episodes += int(np.sum(done))
                elapsed = time.perf_counter() - t1
                if elapsed >= seconds:
                    break
        finally:
            venv.close()
        row: dict[str, Any] = {"n_envs": n, "steps_per_s": steps * n / elapsed, "startup_s": startup,
                               "step_ms": 1e3 * elapsed / steps, "episodes": episodes}  # fmt: skip
        base = rows[0] if rows else row
        row["speedup"] = row["steps_per_s"] / base["steps_per_s"]
        row["efficiency"] = row["speedup"] * base["n_envs"] / n
        rows.append(row)
        if callback is not None:
            callback(row)
    return rows


def bench_markdown(rows: Sequence[dict[str, Any]], title: str = "") -> str:
    """Markdown table of :func:`bench_vec_env` rows.

    PT-BR: Tabela Markdown das linhas de :func:`bench_vec_env`.
    """
    out = [f"**{title}**", ""] if title else []
    out += ["| n_envs | env steps/s | speedup | efficiency | vector step (ms) | startup (s) |",
            "|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for r in rows:
        out.append(
            f"| {r['n_envs']} | {r['steps_per_s']:.1f} | {r['speedup']:.2f}x | {100 * r['efficiency']:.0f} % | "
            f"{r['step_ms']:.1f} | {r['startup_s']:.1f} |"
        )
    return "\n".join(out)
