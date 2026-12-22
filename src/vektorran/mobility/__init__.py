"""Mobility models (kind `mobility`).

``static`` and ``models`` (linear, random walk, random direction, Gauss-Markov) are in
``core.registry.BUILTIN_MODULES``; importing the package also registers ``trajectory``.

PT-BR: Modelos de mobilidade (kind `mobility`).

``static`` e ``models`` (linear, random walk, random direction, Gauss-Markov) estão em
``core.registry.BUILTIN_MODULES``; importar o pacote também registra ``trajectory``.
"""

from vektorran.mobility import trajectory  # noqa: F401  (registration)
