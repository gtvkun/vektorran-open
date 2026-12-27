"""Bit-exactness check of the default simulation path: hash every slot report and the summary.

Each scenario runs for a fixed number of slots with its catalog seed; the SHA-256 digest covers the
raw bytes of every array of every :class:`SlotReport` (``ue``, ``cell``, the allocation) and of the
summary, so any change of a single bit of any KPI changes it. ``3gpp_uma_mobility`` (400 slots) covers
mobility and handover. The RL environment step path of ``drl_small`` and ``drl_slicing``
(observations, rewards) is hashed too.

Usage::

    python benchmarks/perf/check_bitexact.py --save ref.json     # before an optimization
    python benchmarks/perf/check_bitexact.py --check ref.json    # after: exit code 1 on mismatch

``bitexact_reference.json`` (next to this script) holds the digests of the code before the
performance work package, for the platform recorded in its ``fingerprint`` entry; floating-point
results are only bit-reproducible on the same platform (CPU, BLAS, NumPy), so ``--check`` against
a reference of another platform only warns.

PT-BR: Verificação de exatidão bit a bit do caminho padrão da simulação: hash de todo relatório de slot e
do resumo.

Cada cenário roda por um número fixo de slots com a semente do catálogo; o digest SHA-256 cobre os
bytes crus de todo array de todo :class:`SlotReport` (``ue``, ``cell``, a alocação) e do resumo, de
modo que a mudança de um único bit de qualquer KPI o altera. ``3gpp_uma_mobility`` (400 slots) cobre
mobilidade e handover. O caminho de passo do ambiente de RL do ``drl_small`` e do ``drl_slicing``
(observações, recompensas) também entra no hash.

``bitexact_reference.json`` (ao lado deste script) guarda os digests do código anterior ao pacote de
trabalho de desempenho, para a plataforma registrada na sua entrada ``fingerprint``; resultados de
ponto flutuante só são reprodutíveis bit a bit na mesma plataforma (CPU, BLAS, NumPy), então
``--check`` contra uma referência de outra plataforma só avisa.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

#: Scenario -> slots hashed. / PT: Cenário -> slots no hash.
SCENARIOS: dict[str, int] = {
    "minimal": 100,
    "drl_small": 100,
    "3gpp_uma": 100,
    "3gpp_uma_mimo": 40,
    "3gpp_uma_cdl": 40,
    "3gpp_uma_ca": 40,
    "slicing_embb_urllc": 100,
    "3gpp_umi_fr2": 60,
    "3gpp_uma_mobility": 400,
}
#: RL step path: scenario -> steps hashed. / PT: Caminho de passo de RL: cenário -> passos no hash.
RL_SCENARIOS: dict[str, int] = {"drl_small": 60, "drl_slicing": 60}

REFERENCE = Path(__file__).with_name("bitexact_reference.json")


def _feed(h: Any, x: Any) -> None:
    """Feed ``x`` (arrays, scalars, dicts, lists, dataclass-like objects) into the hash ``h``.

    PT-BR: Alimenta o hash ``h`` com ``x`` (arrays, escalares, dicts, listas, objetos tipo dataclass).
    """
    if x is None:
        h.update(b"N")
    elif isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        h.update(f"A{a.dtype.str}{a.shape}".encode())
        if a.dtype != object:
            h.update(a.tobytes())
        else:
            for v in a.ravel():
                _feed(h, v)
    elif isinstance(x, bool | int | float | complex | np.generic):
        h.update(repr(np.asarray(x).tobytes()).encode())
    elif isinstance(x, str | bytes):
        h.update(x.encode() if isinstance(x, str) else x)
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            h.update(f"K{k}".encode())
            _feed(h, x[k])
    elif isinstance(x, list | tuple):
        h.update(f"L{len(x)}".encode())
        for v in x:
            _feed(h, v)
    elif hasattr(x, "__dict__"):
        _feed(h, {k: v for k, v in vars(x).items() if not k.startswith("_")})
    else:
        h.update(repr(x).encode())


def sim_digest(name: str, n: int) -> str:
    """Digest of ``n`` slot reports + summary of catalog scenario ``name``.

    PT-BR: Digest de ``n`` relatórios de slot + resumo do cenário de catálogo ``name``.
    """
    from vektorran.core.engine import Simulator

    sim = Simulator(name)
    h = hashlib.sha256()
    for _ in range(n):
        rep = sim.step()
        _feed(h, rep.ue)
        _feed(h, rep.cell)
        al = rep.allocation
        _feed(h, {k: v for k, v in vars(al).items() if isinstance(v, np.ndarray)} if al is not None else None)
        ul = rep.extra.get("ul_report")
        if ul is not None:
            _feed(h, ul.ue)
    _feed(h, sim.summary())
    return h.hexdigest()


def rl_digest(name: str, n: int) -> str:
    """Digest of ``n`` RL environment steps (random actions with a fixed seed) of ``name``.

    PT-BR: Digest de ``n`` passos do ambiente de RL (ações aleatórias com semente fixa) de ``name``.
    """
    from vektorran.rl.env import VektorRanEnv

    env = VektorRanEnv(name)
    obs, _ = env.reset(seed=7)
    h = hashlib.sha256()
    _feed(h, obs)
    rng = np.random.default_rng(3)
    for _ in range(n):
        act = rng.uniform(-1.0, 1.0, env.action_space.shape).astype(np.float32)
        obs, rew, _, _, _ = env.step(act)
        _feed(h, obs)
        _feed(h, float(rew))
    return h.hexdigest()


def fingerprint() -> dict[str, str]:
    """Platform of the digests (same keys as the golden tests use).

    PT-BR: Plataforma dos digests (as mesmas chaves que os testes golden usam).
    """
    return {
        "os": platform.system(),
        "cpu": platform.processor(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "numpy": np.__version__,
    }


def compute(only: list[str] | None = None) -> dict[str, str]:
    """All digests (``sim:<name>`` / ``rl:<name>``), optionally restricted to ``only`` names.

    PT-BR: Todos os digests (``sim:<nome>`` / ``rl:<nome>``), opcionalmente restritos aos nomes ``only``.
    """
    out: dict[str, str] = {}
    for name, n in SCENARIOS.items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        out[f"sim:{name}"] = sim_digest(name, n)
        print(f"  sim:{name:20s} {out[f'sim:{name}'][:16]}  ({time.perf_counter() - t0:.1f} s)", flush=True)
    for name, n in RL_SCENARIOS.items():
        if only and name not in only:
            continue
        out[f"rl:{name}"] = rl_digest(name, n)
        print(f"  rl:{name:21s} {out[f'rl:{name}'][:16]}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--save", type=Path, help="write the digests to this JSON file")
    g.add_argument("--check", type=Path, nargs="?", const=REFERENCE, help="compare with this JSON file")
    ap.add_argument("scenarios", nargs="*", help="subset of the scenarios")
    args = ap.parse_args(argv)
    digests = compute(args.scenarios or None)
    if args.save:
        args.save.write_text(json.dumps({"fingerprint": fingerprint(), "digests": digests}, indent=2) + "\n")
        print(f"saved {len(digests)} digests to {args.save}")
        return 0
    if args.check:
        ref = json.loads(args.check.read_text())
        same_platform = ref.get("fingerprint") == fingerprint()
        bad = [k for k, v in digests.items() if k in ref["digests"] and ref["digests"][k] != v]
        missing = [k for k in digests if k not in ref["digests"]]
        for k in bad:
            print(f"MISMATCH {k}: {ref['digests'][k][:16]} != {digests[k][:16]}")
        for k in missing:
            print(f"no reference for {k}")
        if bad and not same_platform:
            print("warning: the reference was recorded on another platform; bit-exactness is not expected")
            return 0
        print("bit-exact: OK" if not bad else f"bit-exact: FAILED ({len(bad)} of {len(digests)})")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
