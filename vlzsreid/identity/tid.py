from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from math import inf


@dataclass
class TIDEntry:
    global_id: str
    last_ts: float


class TIDCache:
    """Tracking-ID Discriminator cache (paper Eq. 11-14), local-track scoped.

    A hit avoids re-running the fast-path embedding + GIM association for the
    same (camera, local track). Cross-camera continuity is handled by GIM, not
    by this cache.
    """

    def __init__(self, tau: float = inf, max_entries: int = 20000):
        self.tau = float(tau)
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[str, int], TIDEntry] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, camera_id: str, track_id: int, now: float | None = None) -> str | None:
        key = (camera_id, int(track_id))
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if self.tau != inf and now is not None and (now - entry.last_ts) > self.tau:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return entry.global_id

    def put(self, camera_id: str, track_id: int, global_id: str, now: float | None = None) -> None:
        key = (camera_id, int(track_id))
        with self._lock:
            self._entries[key] = TIDEntry(global_id=global_id, last_ts=float(now if now is not None else time.time()))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def remove(self, camera_id: str, track_id: int) -> None:
        with self._lock:
            self._entries.pop((camera_id, int(track_id)), None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
