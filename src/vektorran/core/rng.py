"""Independent random streams per purpose (common random numbers).

Every purpose (``"deployment"``, ``"fading"``, ``"traffic"``, ...) gets its own
``numpy.random.Generator`` derived from the master seed with
``SeedSequence(seed, spawn_key=(stable_hash(purpose),))``. Consequences:

* streams are statistically independent of each other;
* adding a new purpose (or drawing more numbers in one stream) never changes the
  numbers of the other streams — so two runs that only differ in the scheduler see
  exactly the same deployment, channel and traffic realisations;
* the mapping is stable across Python sessions/platforms (no use of ``hash()``).
"""

from __future__ import annotations

import hashlib

import numpy as np

#: Purposes used by the engine. Components may use any other string.
PURPOSES: tuple[str, ...] = (
    "deployment",
    "mobility",
    "channel",  # LOS draws, large-scale
    "shadowing",
    "fading",
    "traffic",
    "csi",
    "link",  # ACK/NACK draws
    "harq",
    "scheduler",
    "association",
    "rl",
)


def _stable_key(purpose: str) -> int:
    return int.from_bytes(hashlib.sha256(purpose.encode("utf-8")).digest()[:4], "little")


class RngStreams:
    """Factory/cache of independent generators keyed by purpose."""

    def __init__(self, seed: int | None):
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**63))  # type: ignore[operator]
        self.seed = int(seed)
        self._cache: dict[tuple[str, int], np.random.Generator] = {}

    def seed_sequence(self, purpose: str, index: int = 0) -> np.random.SeedSequence:
        key: tuple[int, ...] = (_stable_key(purpose),)
        if index:
            key = (*key, int(index))
        return np.random.SeedSequence(self.seed, spawn_key=key)

    def get(self, purpose: str, index: int = 0) -> np.random.Generator:
        """The (cached) generator for ``purpose`` (and optional sub-index)."""
        k = (purpose, index)
        g = self._cache.get(k)
        if g is None:
            g = np.random.Generator(np.random.PCG64(self.seed_sequence(purpose, index)))
            self._cache[k] = g
        return g

    __getitem__ = get

    def fresh(self, purpose: str, index: int = 0) -> np.random.Generator:
        """A new generator at the start of the stream (not cached)."""
        return np.random.Generator(np.random.PCG64(self.seed_sequence(purpose, index)))

    def describe(self) -> dict[str, object]:
        return {
            "master_seed": self.seed,
            "bit_generator": "PCG64",
            "derivation": "SeedSequence(seed, spawn_key=(sha256(purpose)[:4] LE,))",
            "purposes_used": sorted({p for p, _ in self._cache}),
        }
