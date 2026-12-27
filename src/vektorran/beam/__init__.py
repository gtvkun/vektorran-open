"""Analog beamforming and beam management for FR2 (``docs/specs/beam_management.md``).

* :mod:`vektorran.beam.codebook` — beam grids, beam gains of TR 38.901 panels, L1-RSRP quantization, blockage;
* :mod:`vektorran.beam.scheduler` — kind ``beam_scheduler`` (which beams every cell points in a slot);
* :mod:`vektorran.beam.path` — engine helper :class:`~vektorran.beam.path.BeamPath` (built only when the scenario
  has a ``beam_management:`` section);
* :mod:`vektorran.beam.rl_action` — RL action ``beam_select``.

PT-BR: Conformação de feixe analógica e gerenciamento de feixes para FR2 (``docs/specs/beam_management.md``).

* :mod:`vektorran.beam.codebook` — grades de feixes, ganhos de feixe de painéis TR 38.901, quantização do L1-RSRP,
  bloqueio;
* :mod:`vektorran.beam.scheduler` — kind ``beam_scheduler`` (quais feixes toda célula aponta num slot);
* :mod:`vektorran.beam.path` — auxiliar do motor :class:`~vektorran.beam.path.BeamPath` (construído apenas quando o
  cenário tem uma seção ``beam_management:``);
* :mod:`vektorran.beam.rl_action` — ação de RL ``beam_select``.
"""
