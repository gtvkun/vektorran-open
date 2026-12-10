"""Mobility models (kind `mobility`).

``static`` and ``models`` (linear, random walk, random direction, Gauss-Markov) are in
``core.registry.BUILTIN_MODULES``; importing the package also registers ``trajectory``.
"""

from vektorran.mobility import trajectory  # noqa: F401  (registration)
