from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from vlzsreid.core.config import AppConfig
from vlzsreid.pipeline.orchestrator import Orchestrator

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
logger = logging.getLogger(__name__)


def create_app(orchestrator: Orchestrator, config: AppConfig) -> FastAPI:
    app = FastAPI(title=config.dashboard.title, version="0.1.0")
    app.state.orchestrator = orchestrator
    app.state.config = config

    if (DASHBOARD_DIR / "static").exists():
        app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR / "static")), name="static")

    @app.get("/")
    async def index():
        index_path = DASHBOARD_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="dashboard/index.html missing")
        return FileResponse(str(index_path))

    @app.get("/health")
    async def health():
        metrics = orchestrator.metrics_snapshot()
        return {
            "status": "ok",
            "started": metrics["started"],
            "cameras": metrics["cameras"],
            "online_cameras": metrics["online_cameras"],
            "identities": metrics.get("identities", 0),
            "uptime_s": metrics["uptime_s"],
        }

    @app.get("/api/cameras")
    async def cameras():
        return {"cameras": orchestrator.cameras_snapshot()}

    @app.get("/api/tracks")
    async def tracks():
        return {"tracks": orchestrator.tracks_snapshot()}

    @app.get("/api/identities")
    async def identities():
        return {
            "identities": orchestrator.identities_snapshot(),
            "stats": orchestrator.identity_stats(),
        }

    @app.get("/api/metrics")
    async def metrics():
        return orchestrator.metrics_snapshot()

    @app.get("/api/events")
    async def events(
        since: int = Query(default=0, ge=0),
        limit: int = Query(default=300, ge=1, le=2000),
    ):
        items = orchestrator.events_since(since, limit=limit)
        return {"events": items, "last_seq": items[-1]["seq"] if items else since}

    @app.get("/api/snapshot")
    async def snapshot():
        return JSONResponse(orchestrator.dashboard_snapshot())

    @app.get("/snapshot/{camera_id}.jpg")
    async def snapshot_jpeg(camera_id: str):
        jpeg = orchestrator.get_jpeg(camera_id)
        if jpeg is None:
            raise HTTPException(status_code=404, detail=f"No frame for camera {camera_id}")
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/video/{camera_id}.mjpg")
    async def video(camera_id: str, request: Request):
        if camera_id not in config.camera_ids:
            raise HTTPException(status_code=404, detail=f"Unknown camera {camera_id}")
        fps = max(1.0, float(config.dashboard.tile_fps))

        async def frame_generator():
            boundary = b"--frame\r\n"
            while True:
                if await request.is_disconnected():
                    break
                jpeg = orchestrator.get_jpeg(camera_id)
                if jpeg:
                    yield (
                        boundary
                        + b"Content-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(1.0 / fps)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @app.get("/rawvideo/{camera_id}.mjpg")
    async def raw_video(camera_id: str, request: Request):
        """Display stream for selected cameras.

        Each JPEG is the newest raw frame with the latest boxes burned in by
        the server, so the boxes always belong to the image being displayed.
        Only selected cameras are streamed, so the browser's 6-connection
        HTTP limit is not an issue.
        """
        if camera_id not in config.camera_ids:
            raise HTTPException(status_code=404, detail=f"Unknown camera {camera_id}")
        fps = max(1.0, float(config.dashboard.display_fps))

        async def frame_generator():
            boundary = b"--frame\r\n"
            period = 1.0 / fps
            next_t = time.perf_counter()
            sent = 0
            logger.info("display stream start camera=%s", camera_id)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        jpeg, frame_id = await asyncio.to_thread(
                            orchestrator.get_display_jpeg, camera_id
                        )
                    except Exception:  # noqa: BLE001 - one bad frame must not kill the stream
                        logger.exception("display encode failed camera=%s", camera_id)
                        jpeg, frame_id = None, -1
                    if jpeg:
                        orchestrator.note_display_frame(camera_id, frame_id, len(jpeg))
                        sent += 1
                        yield (
                            boundary
                            + b"Content-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                    next_t += period
                    sleep_for = next_t - time.perf_counter()
                    if sleep_for > 0:
                        await asyncio.sleep(sleep_for)
                    else:
                        next_t = time.perf_counter()
            finally:
                logger.info("display stream end camera=%s sent=%d", camera_id, sent)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket):
        await websocket.accept()
        last_seq = 0
        last_snapshot = 0.0
        try:
            while True:
                now = time.time()
                events = orchestrator.events_since(last_seq)
                if events:
                    last_seq = int(events[-1]["seq"])
                    await websocket.send_json({"type": "events", "events": events})
                if now - last_snapshot >= 1.0:
                    await websocket.send_json(
                        {"type": "snapshot", **orchestrator.dashboard_snapshot()}
                    )
                    last_snapshot = now
                await asyncio.sleep(0.2)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app
