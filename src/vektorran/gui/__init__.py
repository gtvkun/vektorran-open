"""Graphical interface (optional extra ``[gui]``).

* :mod:`vektorran.gui.backend` — all the logic (catalog listing, widget specs from the
  ``Params`` models, scenario drafts, background runs, comparison, results loading). It
  depends only on the core and is testable without Panel.
* :mod:`vektorran.gui.app` — the Panel application (``build_app()``, ``serve()``); needs
  ``pip install 'vektorran[gui]'``.

Importing this package never imports Panel.

PT-BR: Interface gráfica (extra opcional ``[gui]``).

* :mod:`vektorran.gui.backend` — toda a lógica (listagem do catálogo, especificações de widgets a partir dos
  modelos ``Params``, rascunhos de cenário, execuções em segundo plano, comparação, carregamento de resultados).
  Depende apenas do núcleo e pode ser testado sem o Panel.
* :mod:`vektorran.gui.app` — a aplicação Panel (``build_app()``, ``serve()``); requer
  ``pip install 'vektorran[gui]'``.

Importar este pacote nunca importa o Panel.
"""

from __future__ import annotations

__all__ = ["backend"]
