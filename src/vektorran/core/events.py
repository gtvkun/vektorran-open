"""Minimal slot-granular event queue (heapq).

Events are processed at the *start* of the slot they are scheduled for, ordered by
``(slot, priority, insertion order)``. Typical uses: delayed feedback (ACK/NACK, CSI),
handover execution, traffic bursts, scenario changes during a run.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=True)
class Event:
    slot: int
    priority: int
    seq: int
    callback: Callable[..., Any] = field(compare=False)
    payload: Any = field(default=None, compare=False)
    tag: str = field(default="", compare=False)


class EventQueue:
    def __init__(self) -> None:
        self._heap: list[Event] = []
        self._counter = itertools.count()

    def schedule(
        self,
        slot: int,
        callback: Callable[..., Any],
        payload: Any = None,
        priority: int = 0,
        tag: str = "",
    ) -> Event:
        """Schedule ``callback(sim, payload)`` at the start of ``slot``."""
        ev = Event(int(slot), int(priority), next(self._counter), callback, payload, tag)
        heapq.heappush(self._heap, ev)
        return ev

    def pop_due(self, slot: int) -> list[Event]:
        """Remove and return every event with ``event.slot <= slot`` (in order)."""
        out: list[Event] = []
        while self._heap and self._heap[0].slot <= slot:
            out.append(heapq.heappop(self._heap))
        return out

    def peek_slot(self) -> int | None:
        return self._heap[0].slot if self._heap else None

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)
