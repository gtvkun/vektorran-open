"""Size of GUI controls shared by the app and :mod:`vektorran.gui.rl_monitor` (no Panel or Bokeh import).

PT-BR: Tamanho dos controles da GUI, compartilhado pela aplicação e por :mod:`vektorran.gui.rl_monitor` (não
importa o Panel nem o Bokeh).
"""

from __future__ import annotations

#: Minimum button width and button height, in px. PT: largura mínima e altura dos botões, em px.
BUTTON_MIN_WIDTH = 140
BUTTON_HEIGHT = 36


def button_width(label: str) -> int:
    """Width in px of a button with ``label`` (14px/500 text, 16px side padding, at least 140 px).

    PT-BR: Largura em px de um botão com o rótulo ``label`` (texto 14px/500, margem interna lateral de 16 px, no
    mínimo 140 px).
    """
    return max(BUTTON_MIN_WIDTH, int(7.2 * len(label)) + 36)


__all__ = ["BUTTON_HEIGHT", "BUTTON_MIN_WIDTH", "button_width"]
