"""Independent random streams per purpose (common random numbers).

Every purpose (``"deployment"``, ``"fading"``, ``"traffic"``, ...) gets its own
``numpy.random.Generator`` derived from the master seed with
``SeedSequence(seed, spawn_key=(stable_hash(purpose),))``. Consequences:

* streams are statistically independent of each other;
* adding a new purpose (or drawing more numbers in one stream) never changes the
  numbers of the other streams — so two runs that only differ in the scheduler see
  exactly the same deployment, channel and traffic realisations;
* the mapping is stable across Python sessions/platforms (no use of ``hash()``).

PT-BR: Streams aleatórios independentes por finalidade (números aleatórios comuns).

Toda finalidade (``"deployment"``, ``"fading"``, ``"traffic"``, ...) recebe o seu próprio
``numpy.random.Generator`` derivado da semente mestre com ``SeedSequence(seed, spawn_key=(stable_hash(purpose),))``.
Consequências:

* os streams são estatisticamente independentes entre si;
* adicionar uma nova finalidade (ou sortear mais números num stream) nunca muda os números dos outros streams —
  então duas execuções que diferem apenas no escalonador veem exatamente as mesmas realizações de implantação, canal
  e tráfego;
* o mapeamento é estável entre sessões/plataformas Python (sem uso de ``hash()``).
"""

from __future__ import annotations

import hashlib
from typing import cast

import numpy as np

#: Purposes used by the engine. Components may use any other string.
# PT: Finalidades usadas pelo motor. Os componentes podem usar qualquer outra string.
PURPOSES: tuple[str, ...] = (
    "deployment",
    "mobility",
    "channel",  # LOS draws, large-scale / PT: sorteios de LOS, larga escala
    "shadowing",
    "fading",
    "traffic",
    "csi",
    "link",  # ACK/NACK draws / PT: sorteios de ACK/NACK
    "harq",
    "scheduler",
    "association",
    "rl",
    "oran",  # one stream per xApp, index = position / PT: um stream por xApp, índice = posição
)


def _stable_key(purpose: str) -> int:
    return int.from_bytes(hashlib.sha256(purpose.encode("utf-8")).digest()[:4], "little")


class RngStreams:
    """Factory/cache of independent generators keyed by purpose.

    PT-BR: Fábrica/cache de geradores independentes indexados por finalidade.
    """

    def __init__(self, seed: int | None):
        if seed is None:
            entropy = np.random.SeedSequence().entropy  # an int when drawn from the OS / PT: um int quando vem do SO
            seed = int(cast(int, entropy) % (2**63))
        self.seed = int(seed)
        self._cache: dict[tuple[str, int], np.random.Generator] = {}

    def seed_sequence(self, purpose: str, index: int = 0) -> np.random.SeedSequence:
        key: tuple[int, ...] = (_stable_key(purpose),)
        if index:
            key = (*key, int(index))
        return np.random.SeedSequence(self.seed, spawn_key=key)

    def get(self, purpose: str, index: int = 0) -> np.random.Generator:
        """The (cached) generator for ``purpose`` (and optional sub-index).

        PT-BR: O gerador (em cache) para ``purpose`` (e subíndice opcional).
        """
        k = (purpose, index)
        g = self._cache.get(k)
        if g is None:
            g = np.random.Generator(np.random.PCG64(self.seed_sequence(purpose, index)))
            self._cache[k] = g
        return g

    __getitem__ = get

    def fresh(self, purpose: str, index: int = 0) -> np.random.Generator:
        """A new generator at the start of the stream (not cached).

        PT-BR: Um gerador novo no início do stream (sem cache).
        """
        return np.random.Generator(np.random.PCG64(self.seed_sequence(purpose, index)))

    def describe(self) -> dict[str, object]:
        return {
            "master_seed": self.seed,
            "bit_generator": "PCG64",
            "derivation": "SeedSequence(seed, spawn_key=(sha256(purpose)[:4] LE,))",
            "purposes_used": sorted({p for p, _ in self._cache}),
        }
