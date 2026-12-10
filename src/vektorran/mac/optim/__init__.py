"""Optimization-based schedulers (extra ``[optim]``: ``pip install vektorran[optim]``), used as
upper bounds / optimal references for heuristic and DRL schedulers (``docs/specs/schedulers.md`` §7).

CVXPY (and the solver) is imported **only inside** the functions that solve a problem, so the
rest of VektorRAN never needs it. :func:`require_cvxpy` raises :class:`MissingExtraError` with
an install hint when it is absent.
"""

from __future__ import annotations

import importlib
from typing import Any

from vektorran.core.registry import MissingExtraError, missing_extra

__all__ = ["MissingExtraError", "has_cvxpy", "require_cvxpy"]


def has_cvxpy() -> bool:
    """True if ``cvxpy`` is importable (checked without importing it)."""
    return not missing_extra("optim")


def require_cvxpy() -> Any:
    """Import and return the ``cvxpy`` module or raise :class:`MissingExtraError("optim")`."""
    try:
        return importlib.import_module("cvxpy")
    except ImportError as exc:
        raise MissingExtraError("optim", "cvxpy") from exc
