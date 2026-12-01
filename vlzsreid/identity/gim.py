from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vlzsreid.core.config import GIMConfig
from vlzsreid.identity.topology import Topology
from vlzsreid.retrieval.tcfg import time_kernel, spatial_kernel
from vlzsreid.retrieval.vector_store import NumpyVectorStore


@dataclass
class IdentityRecord:
    global_id: str
    embedding: np.ndarray
    first_ts: float
    last_ts: float
    last_camera: str
    cameras_visited: list[str] = field(default_factory=list)
    active_tracks: dict[str, int] = field(default_factory=dict)
    state: str = "active"
    confidence: float = 1.0
    observations: int = 1
    caption: str | None = None
    is_staff: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "first_ts": round(float(self.first_ts), 3),
            "last_ts": round(float(self.last_ts), 3),
            "last_camera": self.last_camera,
            "cameras_visited": list(self.cameras_visited),
            "active_tracks": {k: int(v) for k, v in self.active_tracks.items()},
            "state": self.state,
            "confidence": round(float(self.confidence), 4),
            "observations": int(self.observations),
            "caption": self.caption,
            "is_staff": bool(self.is_staff),
        }


@dataclass
class MatchResult:
    global_id: str
    state: str  # assigned | new | confirming
    score: float
    score_parts: dict[str, float]
    source: dict[str, Any] | None
    latency_ms: float
    candidates: int


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector.astype(np.float32, copy=False)


class GlobalIdentityManager:
    """Online cross-camera identity association (fast path).

    M1 is greedy per new tracklet: appearance ANN top-k -> topology/time filter
    -> score = cosine * kappa_t * kappa_s -> assign/confirm/new. Batch
    association and Tier-2 VLM refinement are later milestones.
    """

    def __init__(self, config: GIMConfig, topology: Topology, dim: int):
        self.config = config
        self.topology = topology
        self.dim = int(dim)
        self.store = NumpyVectorStore(dim)
        self.records: dict[str, IdentityRecord] = {}
        self._next_id = 1
        self._associations = 0
        self._lock = threading.RLock()
        self._name_prefix = config.name_prefix

    def associate(
        self,
        camera_id: str,
        track_id: int,
        timestamp: float,
        embedding: np.ndarray,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> MatchResult:
        t0 = time.perf_counter()
        embedding = _normalize(embedding)
        with self._lock:
            self._associations += 1
            if self._associations % 200 == 0:
                self._cleanup_locked(timestamp)

            scored: list[tuple[float, IdentityRecord, dict[str, float], dict[str, Any]]] = []
            for hit in self.store.search(embedding, top_k=self.config.candidate_k):
                record = self.records.get(hit.identity_id)
                if record is None:
                    continue
                existing_track = record.active_tracks.get(camera_id)
                if existing_track is not None and existing_track != int(track_id):
                    # Same camera cannot show one identity on two live tracks.
                    continue
                if existing_track == int(track_id):
                    return MatchResult(
                        global_id=record.global_id,
                        state="assigned",
                        score=1.0,
                        score_parts={"appearance": 1.0, "temporal": 1.0, "spatial": 1.0},
                        source={"last_camera": record.last_camera, "last_ts": record.last_ts},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        candidates=1,
                    )
                if not self.config.allow_concurrent_cameras and record.active_tracks:
                    if camera_id not in record.active_tracks:
                        continue

                prior = self.topology.prior(record.last_camera or camera_id, camera_id)
                dt = float(timestamp) - float(record.last_ts)
                kt = time_kernel(
                    dt,
                    prior.min_time,
                    prior.max_time,
                    prior.sigma_time,
                    slack=self.topology.config.time_slack_s,
                )
                if kt <= 0.0:
                    continue
                ks = spatial_kernel(prior.distance_m, mu_s=self.topology.config.mu_s, sigma_s=self.topology.config.sigma_s)
                score = float(hit.score) * kt * ks
                parts = {
                    "appearance": round(float(hit.score), 6),
                    "temporal": round(float(kt), 6),
                    "spatial": round(float(ks), 6),
                    "dt_s": round(dt, 3),
                    "distance_m": -1.0 if prior.distance_m is None else round(float(prior.distance_m), 3),
                }
                scored.append((score, record, parts, {"last_camera": record.last_camera, "last_ts": record.last_ts}))

            scored.sort(key=lambda x: x[0], reverse=True)
            top1 = scored[0] if scored else None
            top2 = scored[1] if len(scored) > 1 else None

            if top1 is None or top1[0] < self.config.tau_new:
                return self._create_new(embedding, camera_id, track_id, timestamp, t0, len(scored))

            score, record, parts, source = top1
            margin = score - (top2[0] if top2 else 0.0)
            if score >= self.config.tau_accept and margin >= self.config.margin:
                state = "assigned"
            elif score >= self.config.tau_uncertain:
                state = "confirming"
            else:
                return self._create_new(embedding, camera_id, track_id, timestamp, t0, len(scored))

            self._update_record(record, embedding, camera_id, track_id, timestamp, score)
            return MatchResult(
                global_id=record.global_id,
                state=state,
                score=round(float(score), 6),
                score_parts={**parts, "margin": round(float(margin), 6)},
                source={**source, "global_id": record.global_id},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                candidates=len(scored),
            )

    def _create_new(
        self,
        embedding: np.ndarray,
        camera_id: str,
        track_id: int,
        timestamp: float,
        t0: float,
        candidates: int,
    ) -> MatchResult:
        global_id = f"{self._name_prefix}{self._next_id:04d}"
        self._next_id += 1
        record = IdentityRecord(
            global_id=global_id,
            embedding=embedding,
            first_ts=float(timestamp),
            last_ts=float(timestamp),
            last_camera=camera_id,
            cameras_visited=[camera_id],
            active_tracks={camera_id: int(track_id)},
            state="active",
            confidence=1.0,
        )
        self.records[global_id] = record
        self.store.add(global_id, embedding, self._meta(record))
        return MatchResult(
            global_id=global_id,
            state="new",
            score=0.0,
            score_parts={},
            source=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            candidates=candidates,
        )

    def _update_record(
        self,
        record: IdentityRecord,
        embedding: np.ndarray,
        camera_id: str,
        track_id: int,
        timestamp: float,
        score: float,
    ) -> None:
        alpha = float(self.config.ema_alpha)
        record.embedding = _normalize(alpha * record.embedding + (1.0 - alpha) * embedding)
        record.last_ts = float(timestamp)
        record.last_camera = camera_id
        record.active_tracks[camera_id] = int(track_id)
        record.state = "active"
        record.observations += 1
        record.confidence = float(0.9 * record.confidence + 0.1 * score)
        if camera_id not in record.cameras_visited:
            record.cameras_visited.append(camera_id)
        self.store.upsert(record.global_id, record.embedding, self._meta(record))

    def _meta(self, record: IdentityRecord) -> dict[str, Any]:
        return {
            "global_id": record.global_id,
            "last_camera": record.last_camera,
            "last_ts": record.last_ts,
            "state": record.state,
            "is_staff": record.is_staff,
        }

    def on_track_end(self, camera_id: str, track_id: int) -> None:
        with self._lock:
            for record in self.records.values():
                if record.active_tracks.get(camera_id) == int(track_id):
                    del record.active_tracks[camera_id]
                    if not record.active_tracks:
                        record.state = "lost"
                    self.store.update_meta(record.global_id, self._meta(record))

    def cleanup(self, now: float | None = None) -> None:
        with self._lock:
            self._cleanup_locked(float(now if now is not None else time.time()))

    def _cleanup_locked(self, now: float) -> None:
        ttl = float(self.config.identity_ttl_s)
        if ttl <= 0:
            return
        expired = [
            gid
            for gid, record in self.records.items()
            if not record.active_tracks and (now - record.last_ts) > ttl
        ]
        for gid in expired:
            self.records.pop(gid, None)
            self.store.remove(gid)

    def get(self, global_id: str) -> IdentityRecord | None:
        with self._lock:
            return self.records.get(global_id)

    def identities_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [record.to_dict() for record in self.records.values()]
        items.sort(key=lambda r: r["last_ts"], reverse=True)
        return items

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active = sum(1 for r in self.records.values() if r.state == "active")
            lost = sum(1 for r in self.records.values() if r.state == "lost")
            return {
                "identities": len(self.records),
                "active": active,
                "lost": lost,
                "observations": sum(r.observations for r in self.records.values()),
            }
