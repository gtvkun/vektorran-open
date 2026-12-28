"""Look of the GUI plots: :func:`style_figure` and the categorical palette :data:`PALETTE`.

The palette follows Okabe-Ito (colour-blind safe) in a fixed order. :func:`series_style` never cycles silently: past
the seventh series the colours repeat with another line dash, so two curves never look the same. This module only
needs Bokeh (it never imports Panel), so :mod:`vektorran.gui.rl_monitor` can use it on its own.

PT-BR: Aparência dos gráficos da GUI: :func:`style_figure` e a paleta categórica :data:`PALETTE`.

A paleta segue a de Okabe-Ito (segura para daltonismo), em ordem fixa. :func:`series_style` nunca repete cores em
silêncio: a partir da oitava série, as cores voltam com outro tracejado, de modo que duas curvas nunca ficam
iguais. Este módulo depende apenas do Bokeh (nunca importa o Panel), de modo que :mod:`vektorran.gui.rl_monitor`
pode usá-lo isoladamente.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

#: Categorical palette based on Okabe-Ito, in a fixed order: blue first (the main series), the yellow #F0E442 left
#: out (too little contrast on white) and black replaced by grey #6E6E6E (so it does not read as the axis or the
#: cell markers).
# PT: paleta categórica baseada na de Okabe-Ito, em ordem fixa: o azul primeiro (série principal), sem o amarelo
# PT: #F0E442 (pouco contraste sobre o branco) e com o preto trocado por cinza #6E6E6E (para não se confundir com os
# PT: eixos nem com os marcadores das células).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#6E6E6E"]
#: Line dashes used once the palette is exhausted. PT: tracejados usados quando a paleta se esgota.
DASHES = ["solid", "dashed", "dotted", "dotdash"]
#: Neutral grey for raw / background series. PT: cinza neutro para séries brutas ou de fundo.
NEUTRAL = "#9AA4B2"

FONT = 'Inter, "Segoe UI", system-ui, sans-serif'
TEXT = "#1B2430"
MUTED = "#5B6675"
GRID = "#EEF1F5"


def series_style(i: int) -> dict[str, Any]:
    """``color`` and ``line_dash`` of the ``i``-th series: the palette in order, then the palette again with the next
    dash (never a silent repetition).

    PT-BR: ``color`` e ``line_dash`` da ``i``-ésima série: a paleta em ordem e, depois, a paleta de novo com o
    tracejado seguinte (nunca uma repetição silenciosa).
    """
    n = len(PALETTE)
    return {"color": PALETTE[i % n], "line_dash": DASHES[(i // n) % len(DASHES)]}


class StyleRegistry:
    """Session-stable series styles: each new name takes the next free :func:`series_style` the first time it is
    plotted and keeps it afterwards, so removing or failing a series never repaints the others, and the first seven
    names always get solid lines.

    PT-BR: Estilos de série estáveis na sessão: cada nome novo recebe o próximo :func:`series_style` livre na
    primeira vez em que é plotado e o mantém depois; assim, remover uma série ou vê-la falhar nunca repinta as
    demais, e os sete primeiros nomes sempre recebem linhas contínuas.
    """

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def styles(self, names: Iterable[str]) -> dict[str, dict[str, Any]]:
        """``{name: series_style}`` for ``names``, registering the new ones in the order given.

        PT-BR: ``{nome: series_style}`` para ``names``, registrando os novos na ordem dada.
        """
        out = {}
        for n in names:
            if n not in self._index:
                self._index[n] = len(self._index)
            out[n] = series_style(self._index[n])
        return out


def style_figure(fig: Any) -> Any:
    """Apply the GUI look to a Bokeh figure (UI font, muted axes, light grid, no outline, transparent legend that
    hides a series on click, toolbar shown on hover) and return it. Call it again after adding glyphs with
    ``legend_label`` so the legend gets the style too.

    PT-BR: Aplica a aparência da GUI a uma figura Bokeh (fonte da interface, eixos discretos, grade clara, sem
    contorno, legenda transparente que oculta uma série com um clique e barra de ferramentas exibida ao passar o
    mouse) e a devolve. Chame-a de novo depois de adicionar glifos com ``legend_label``, para que a legenda também
    receba o estilo.
    """
    fig.background_fill_color = "#FFFFFF"
    fig.border_fill_color = "#FFFFFF"
    fig.outline_line_color = None
    fig.toolbar.autohide = True
    fig.title.text_font = FONT
    fig.title.text_font_size = "13px"
    fig.title.text_font_style = "bold"
    fig.title.text_color = TEXT
    for ax in (*fig.xaxis, *fig.yaxis):
        ax.axis_label_text_font = FONT
        ax.axis_label_text_font_size = "12px"
        ax.axis_label_text_font_style = "normal"
        ax.axis_label_text_color = MUTED
        ax.major_label_text_font = FONT
        ax.major_label_text_font_size = "11px"
        ax.major_label_text_color = MUTED
        ax.axis_line_color = "#D0D7DE"
        ax.major_tick_line_color = "#D0D7DE"
        ax.minor_tick_line_color = None
    for g in (*fig.xgrid, *fig.ygrid):
        g.grid_line_color = GRID
    for leg in fig.legend:
        leg.background_fill_alpha = 0.0
        leg.border_line_color = None
        leg.label_text_font = FONT
        leg.label_text_font_size = "12px"
        leg.label_text_color = TEXT
        leg.click_policy = "hide"
    return fig


__all__ = ["DASHES", "NEUTRAL", "PALETTE", "StyleRegistry", "series_style", "style_figure"]
