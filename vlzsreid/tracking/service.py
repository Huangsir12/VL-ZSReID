from __future__ import annotations

import time

from vlzsreid.core.types import Frame, Track
from vlzsreid.tracking.tracker import TrackingBackend


class TrackingService:
    """Maintains per-camera track lifecycle on top of a tracking backend."""

    def __init__(self, camera_id: str, backend: TrackingBackend, max_age: int = 30):
        self.camera_id = camera_id
        self.backend = backend
        self.max_age = int(max_age)
        self.tracks: dict[int, Track] = {}

    def process(self, frame: Frame) -> tuple[list[Track], list[dict]]:
        observations = self.backend.process(frame)
        events: list[dict] = []
        seen: set[int] = set()
        now = frame.timestamp

        for obs in observations:
            seen.add(obs.track_id)
            track = self.tracks.get(obs.track_id)
            if track is None:
                track = Track(
                    camera_id=self.camera_id,
                    track_id=obs.track_id,
                    bbox=obs.bbox,
                    score=obs.score,
                    first_ts=now,
                    last_ts=now,
                )
                self.tracks[obs.track_id] = track
                events.append(self._event("track_started", track, now))
            else:
                track.bbox = obs.bbox
                track.score = obs.score
                track.last_ts = now
                track.hits += 1
                track.age += 1
                track.missed = 0
                if track.state != "active":
                    track.state = "active"
                    events.append(self._event("track_resumed", track, now))

        for track_id, track in list(self.tracks.items()):
            if track_id in seen:
                continue
            track.missed += 1
            track.age += 1
            if track.state == "active":
                track.state = "lost"
                events.append(self._event("track_lost", track, now))
            if track.missed > self.max_age:
                track.state = "ended"
                events.append(self._event("track_ended", track, now))
                del self.tracks[track_id]

        return list(self.tracks.values()), events

    def _event(self, kind: str, track: Track, now: float) -> dict:
        return {
            "type": kind,
            "ts": round(time.time(), 3),
            "frame_ts": round(float(now), 3),
            "camera_id": self.camera_id,
            "track": track.to_dict(),
        }
