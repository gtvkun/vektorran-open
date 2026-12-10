"""Graphical interface (optional extra ``[gui]``).

* :mod:`vektorran.gui.backend` — all the logic (catalog listing, widget specs from the
  ``Params`` models, scenario drafts, background runs, comparison, results loading). It
  depends only on the core and is testable without Panel.
* :mod:`vektorran.gui.app` — the Panel application (``build_app()``, ``serve()``); needs
  ``pip install 'vektorran[gui]'``.

Importing this package never imports Panel.
"""

from __future__ import annotations

__all__ = ["backend"]
