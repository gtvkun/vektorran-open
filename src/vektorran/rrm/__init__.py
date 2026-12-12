"""Radio resource management: association, A3 handover / RLF, handover statistics.

``vektorran.rrm.association`` is in ``core.registry.BUILTIN_MODULES``; importing the package
registers the handover component and the handover metric as well.

PT-BR: Gerenciamento de recursos de rádio: associação, handover A3 / RLF, estatísticas de handover.

``vektorran.rrm.association`` está em ``core.registry.BUILTIN_MODULES``; importar o pacote também registra o
componente de handover e a métrica de handover.
"""

from vektorran.rrm import association, handover, metrics  # noqa: F401  (registration)
