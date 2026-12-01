from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from vlzsreid.core.config import TopologyConfig
from vlzsreid.core.types import CameraConfig


@dataclass
class TransitionPrior:
    min_time: float
    max_time: float
    sigma_time: float
    distance_m: float | None
    known: bool


@dataclass
class _Edge:
    a: str
    b: str
    distance_m: float
    time_min: float
    time_max: float
    sigma_time: float
    overlap: bool = False


class Topology:
    """Camera graph + per-edge transition priors.

    If no explicit edges are provided and ``auto_line`` is true, cameras are
    connected in config order as a straight line (the current site layout).
    Unknown pairs fall back to a broad universal prior, so GIM still works when
    the topology is incomplete.
    """

    def __init__(self, cameras: list[CameraConfig], config: TopologyConfig):
        self.cameras = {c.camera_id: c for c in cameras}
        self.config = config
        self._order = [c.camera_id for c in cameras]
        self._edges: dict[tuple[str, str], _Edge] = {}
        self._adj: dict[str, list[_Edge]] = {cid: [] for cid in self._order}
        self._coords: dict[str, tuple[float, float]] = {}

        for idx, cam in enumerate(cameras):
            if cam.location is not None:
                self._coords[cam.camera_id] = (float(cam.location[0]), float(cam.location[1]))
            elif config.enabled and config.auto_line:
                self._coords[cam.camera_id] = (idx * float(config.line_distance_m), 0.0)

        if config.enabled:
            if config.edges:
                for raw in config.edges:
                    self._add_edge(
                        _Edge(
                            a=str(raw["from"]),
                            b=str(raw["to"]),
                            distance_m=float(raw.get("distance_m", config.line_distance_m)),
                            time_min=float(raw.get("time_min", config.line_time_min)),
                            time_max=float(raw.get("time_max", config.line_time_max)),
                            sigma_time=float(raw.get("sigma_time", config.line_sigma_s)),
                            overlap=bool(raw.get("overlap", False)),
                        )
                    )
            elif config.auto_line:
                for a, b in zip(self._order, self._order[1:]):
                    self._add_edge(
                        _Edge(
                            a=a,
                            b=b,
                            distance_m=float(config.line_distance_m),
                            time_min=float(config.line_time_min),
                            time_max=float(config.line_time_max),
                            sigma_time=float(config.line_sigma_s),
                            overlap=True,
                        )
                    )

    def _add_edge(self, edge: _Edge) -> None:
        if edge.a not in self.cameras or edge.b not in self.cameras:
            return
        self._edges[(edge.a, edge.b)] = edge
        self._edges[(edge.b, edge.a)] = edge
        self._adj[edge.a].append(edge)
        self._adj[edge.b].append(edge)

    def prior(self, from_camera: str, to_camera: str) -> TransitionPrior:
        if from_camera == to_camera:
            return TransitionPrior(
                min_time=0.0,
                max_time=float(self.config.same_camera_max_gap_s),
                sigma_time=float(self.config.unknown_sigma_s),
                distance_m=0.0,
                known=True,
            )

        path = self._shortest_path(from_camera, to_camera)
        if path:
            distance = sum(e.distance_m for e in path)
            time_min = sum(e.time_min for e in path)
            time_max = sum(e.time_max for e in path)
            sigma = math.sqrt(sum(e.sigma_time * e.sigma_time for e in path))
            return TransitionPrior(
                min_time=time_min,
                max_time=time_max,
                sigma_time=sigma,
                distance_m=distance,
                known=True,
            )

        # Unknown pair: use a broad window and, if possible, a straight-line
        # coordinate distance. GIM degrades gracefully instead of failing.
        distance = self.distance(from_camera, to_camera)
        return TransitionPrior(
            min_time=0.0,
            max_time=float(self.config.unknown_max_gap_s),
            sigma_time=float(self.config.unknown_sigma_s),
            distance_m=distance,
            known=False,
        )

    def distance(self, a: str, b: str) -> float | None:
        if a in self._coords and b in self._coords:
            (x1, y1), (x2, y2) = self._coords[a], self._coords[b]
            return math.hypot(x1 - x2, y1 - y2)
        return None

    def _shortest_path(self, start: str, goal: str) -> list[_Edge] | None:
        if start not in self._adj or goal not in self._adj:
            return None
        # Small graph: BFS by hops. If multiple paths, shortest by distance.
        queue: deque[tuple[str, list[_Edge]]] = deque([(start, [])])
        seen = {start}
        best: list[_Edge] | None = None
        while queue:
            node, path = queue.popleft()
            if node == goal:
                if best is None or sum(e.distance_m for e in path) < sum(e.distance_m for e in best):
                    best = path
                continue
            for edge in self._adj.get(node, []):
                nxt = edge.b if edge.a == node else edge.a
                if nxt in seen:
                    continue
                seen.add(nxt)
                queue.append((nxt, path + [edge]))
        return best

    def describe(self) -> list[dict]:
        seen: set[tuple[str, str]] = set()
        out = []
        for (a, b), edge in self._edges.items():
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "from": a,
                    "to": b,
                    "distance_m": edge.distance_m,
                    "time_min": edge.time_min,
                    "time_max": edge.time_max,
                    "sigma_time": edge.sigma_time,
                    "overlap": edge.overlap,
                }
            )
        return out
