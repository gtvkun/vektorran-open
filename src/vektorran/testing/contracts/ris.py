"""Contracts of the kind ``ris_control`` (interfaces v1.8, ``docs/specs/ris.md`` §4).

PT-BR: Contratos do kind ``ris_control`` (interfaces v1.8, ``docs/specs/ris.md`` §4).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.testing.contracts.base import ContractEnv, contract


def _view(env: ContractEnv, version: int = 1) -> Any:
    from vektorran.ris.geometry import synthetic_view

    v = synthetic_view(n_cells=env.info.n_cells, n_ues=env.info.n_ues, seed=7, n_panels=2, n_h=4, n_v=3)
    v.version = version
    return v


def _check(out: Any, view: Any) -> None:
    assert isinstance(out, list | tuple), "configure() must return a list of phase arrays (or None)"
    assert len(out) == view.n_panels, f"{len(out)} phase arrays for {view.n_panels} panels"
    for p, th in enumerate(out):
        th = np.asarray(th)
        n = view.panels[p].n_elements
        assert th.shape in ((n,), (view.n_ues, n)), f"panel {p}: shape {th.shape}, expected [N] or [U,N] (N={n})"
        assert np.isrealobj(th) and np.all(np.isfinite(th)), f"panel {p}: phases must be finite real radians"


@contract("ris_control")
def ris_control_shapes_finite(env: ContractEnv) -> None:
    """The first call configures every panel with finite ``[N]`` / ``[U,N]`` phases.

    PT-BR: A primeira chamada configura todo painel com fases finitas ``[N]`` / ``[U,N]``.
    """
    c = env.make()
    view = _view(env)
    out = c.configure(0, view, env.rng(0))
    assert out is not None, "configure() must return phases on the first call"
    _check(out, view)


@contract("ris_control")
def ris_control_deterministic(env: ContractEnv) -> None:
    """Same view sequence and same stream → same phases (common random numbers).

    PT-BR: Mesma sequência de visões e mesmo stream → mesmas fases (números aleatórios comuns).
    """
    runs = []
    for _ in range(2):
        c, rng = env.make(), env.rng(3)
        seq = []
        for slot, ver in ((0, 1), (1, 1), (2, 2), (3, 2)):
            out = c.configure(slot, _view(env, ver), rng)
            if out is not None:
                _check(out, _view(env, ver))
            seq.append(None if out is None else [np.asarray(x) for x in out])
        runs.append(seq)
    for a, b in zip(*runs, strict=True):
        assert (a is None) == (b is None), "non-deterministic None/phases sequence"
        if a is not None and b is not None:
            assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True)), "non-deterministic phases"


@contract("ris_control", severity="recommended")
def ris_control_idle_when_unchanged(env: ContractEnv) -> None:
    """A second call for the same slot and view changes nothing (``None`` or the same phases).

    PT-BR: Uma segunda chamada para o mesmo slot e a mesma visão não muda nada (``None`` ou as mesmas fases).
    """
    c, rng = env.make(), env.rng(0)
    first = c.configure(0, _view(env), rng)
    again = c.configure(0, _view(env), rng)
    if again is not None and first is not None:
        assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(first, again, strict=True))
