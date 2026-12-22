"""Validation tests. Tests marked ``slow`` (full-calibration campaigns, minutes) run only
with ``VEKTORRAN_SLOW=1`` (e.g. ``VEKTORRAN_SLOW=1 pytest tests/validation``)."""

from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: long calibration campaign (set VEKTORRAN_SLOW=1 to run)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("VEKTORRAN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow calibration campaign: set VEKTORRAN_SLOW=1")
    for it in items:
        if "slow" in it.keywords:
            it.add_marker(skip)
