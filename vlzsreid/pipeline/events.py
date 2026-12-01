from __future__ import annotations

import threading
import time
from collections import deque


class EventBus:
    """Thread-safe, bounded event log for the dashboard/WebSocket."""

    def __init__(self, maxlen: int = 5000):
        self._events: deque[dict] = deque(maxlen=maxlen)
        self._seq = 0
        self._lock = threading.Lock()

    def publish(self, event: dict) -> dict:
        with self._lock:
            self._seq += 1
            item = dict(event)
            item["seq"] = self._seq
            item.setdefault("ts", round(time.time(), 3))
            self._events.append(item)
            return item

    def since(self, seq: int, limit: int = 300) -> list[dict]:
        with self._lock:
            items = [e for e in self._events if int(e.get("seq", 0)) > int(seq)]
            return items[-limit:]

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._seq
