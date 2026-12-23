"""Reconfigurable intelligent surfaces (RIS), interfaces v1.8 (``docs/specs/ris.md``).

* :mod:`~vektorran.ris.geometry` — panel geometry, steering phases and the :class:`RisView` handed to the
  phase-control policies;
* :mod:`~vektorran.ris.model` — far-field cascaded BS→RIS→UE power gain (free-space plate-scattering model of
  Tang et al., IEEE TWC 2021, on top of the TR 38.901 direct link);
* :mod:`~vektorran.ris.control` — kind ``ris_control``: ``random``, ``aligned``, ``codebook``, ``external``
  (agent-controlled);
* :mod:`~vektorran.ris.path` — :class:`RisPath`, the engine helper (large-scale combination, small-scale mixing,
  run-time reconfiguration);
* :mod:`~vektorran.ris.rl_action` — RL action ``ris_phase`` (scheduling action + RIS phases).

Nothing here is imported unless a scenario has a ``ris:`` section (or a component of this package is asked for).

PT-BR: Superfícies inteligentes reconfiguráveis (RIS), interfaces v1.8 (``docs/specs/ris.md``).

* :mod:`~vektorran.ris.geometry` — geometria do painel, fases de apontamento e a :class:`RisView` entregue às
  políticas de controle de fase;
* :mod:`~vektorran.ris.model` — ganho de potência em cascata BS→RIS→UE em campo distante (modelo de espalhamento
  por placa no espaço livre de Tang et al., IEEE TWC 2021, sobre o enlace direto do TR 38.901);
* :mod:`~vektorran.ris.control` — kind ``ris_control``: ``random``, ``aligned``, ``codebook``, ``external``
  (controlado por agente);
* :mod:`~vektorran.ris.path` — :class:`RisPath`, o auxiliar do motor (combinação de grande escala, mistura de
  pequena escala, reconfiguração em tempo de execução);
* :mod:`~vektorran.ris.rl_action` — ação de RL ``ris_phase`` (ação de escalonamento + fases da RIS).

Nada aqui é importado a menos que um cenário tenha uma seção ``ris:`` (ou que um componente deste pacote seja
pedido).
"""
