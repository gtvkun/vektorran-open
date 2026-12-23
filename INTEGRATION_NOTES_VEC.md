# Integration notes — WP-VEC (parallel DRL training environments)

## CHANGELOG lines (Unreleased → Added / Changed)

- Added `vektorran.rl.make_vec_env` / `make_env_fns` (`vektorran/rl/vec.py`): N parallel
  scheduling environments as gymnasium `AsyncVectorEnv`/`SyncVectorEnv` or SB3
  `SubprocVecEnv`/`DummyVecEnv`. Picklable factories (works with `spawn`), disjoint per-env
  training-seed shards from `SeedSequence(seed)` (deterministic given the base seed), optional
  `seed_pool` with per-env post-warm-up snapshots, BLAS threads = 1 per worker, worker
  exceptions re-raised as `VecEnvWorkerError` (env index, scenario, episode seed, traceback),
  clean `close()`. The SB3 backend uses a torch-free worker loop (same protocol, subclass of
  `SubprocVecEnv`): workers no longer import PyTorch.
- Added `vektor rl bench --n-envs 1,2,4,8`: environment steps/s scaling table.
- Added `vektor rl train --n-envs N` and `vektorran.rl.sb3.train(..., n_envs=N)` (off-policy
  algorithms default to `gradient_steps=-1` with N > 1; `monitor.csv` via `VecMonitor`).
- `vektor new drl-scheduler` template: `train.py --n-envs N` (SB3 algorithms; per-env episode
  counters in `ckpt.json` for resume; `monitor.csv` appended on resume).
- Docs: tutorial 10 "Train with N parallel environments" (EN + PT) with the measured scaling
  table; tutorial 8 pointer.

## mkdocs.yml nav

No new page. The new section lives inside `tutorials/10-drl-from-scratch.md` (already in nav).

## Interface notes (INTERFACE_VERSION)

Additive only: new module `vektorran.rl.vec`; new lazy exports `vektorran.rl.make_vec_env`,
`make_env_fns`, `VecEnvWorkerError`; new keyword `n_envs` of `vektorran.rl.sb3.train`
(default 1 = previous behavior, unchanged code path). `vektorran.rl.env.make_env` unchanged.
Suggest a minor bump if the policy counts additive public API.

## Engine hooks requested (not implemented; engine.py untouched)

Reset cost measured (`VektorRanEnv.reset`, laptop i5-1135G7): `drl_small` ≈ 1.4–2.1 s =
`Simulator.reset` + component setup ≈ 0.66 s + 100 warm-up slots ≈ 0.93 s; `3gpp_uma` ≈ 4.3–4.8 s
= ≈ 0.43 s rebuild + ≈ 4.85 s warm-up. With 1000-step episodes the rebuild is < 5 % of an
episode, and the warm-up dominates. The existing opt-in `reset_cache` (exposed per env through
`make_vec_env(seed_pool=P)`) already skips both for a fixed seed pool.

Optional hook, only if a later profile shows the rebuild matters (e.g. short episodes):
`Simulator.reset(seed, keep=("deployment", "antenna"))` — rebuild every component except the
listed static ones (site/UE drop + antenna patterns reused, new RNG streams for everything else),
so `SchedulingCore` could offer `reuse_deployment=True` for static scenarios. It changes which
random numbers feed the deployment, so it must stay opt-in and outside the golden tests.

## Notes for the integrator

- The editable install points to the main checkout: run tests of this branch with
  `PYTHONPATH=<worktree>/src`. Spawned workers inherit the parent's `sys.path` (multiprocessing
  `spawn` preparation data), so they import the worktree code too.
- New slow tests (spawn workers, ~1–2 min in total): `tests/test_rl_vec.py` (`-m slow` ones) and
  an extra `--n-envs 2` run in `tests/test_rl_devkit.py::test_scaffold_end_to_end`.
- Benchmark numbers in the tutorial were measured with the engine of `main` at b2830f4; the
  engine-speed work package will change the absolute steps/s (re-run
  `vektor rl bench -s drl_small` / `-s 3gpp_uma` and update the table after merging both).
