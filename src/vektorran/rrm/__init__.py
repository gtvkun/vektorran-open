"""Radio resource management: association, A3 handover / RLF, handover statistics.

``vektorran.rrm.association`` is in ``core.registry.BUILTIN_MODULES``; importing the package
registers the handover component and the handover metric as well.
"""

from vektorran.rrm import association, handover, metrics  # noqa: F401  (registration)
