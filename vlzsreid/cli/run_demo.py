from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from vlzsreid.api.server import create_app
from vlzsreid.core.config import load_config
from vlzsreid.pipeline.orchestrator import Orchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VL-ZSReID M0 demo: multi-camera tracking dashboard")
    parser.add_argument(
        "--config",
        default="configs/demo.yaml",
        help="Path to YAML config (default: configs/demo.yaml)",
    )
    parser.add_argument("--host", default=None, help="Override dashboard host")
    parser.add_argument("--port", type=int, default=None, help="Override dashboard port")
    parser.add_argument("--target-fps", type=float, default=None, help="Override per-camera target FPS")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Run the pipeline without the HTTP dashboard (useful for smoke tests)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    config = load_config(config_path)

    if args.host:
        config.dashboard.host = args.host
    if args.port:
        config.dashboard.port = args.port
    if args.target_fps:
        config.runtime.target_fps = float(args.target_fps)

    orchestrator = Orchestrator(config)
    orchestrator.start()

    print("\nVL-ZSReID · M0")
    print(f"  config : {config.config_path}")
    print(f"  cameras: {', '.join(config.camera_ids)}")
    print(f"  backend: {config.tracking.backend}")
    print(f"  dashboard: http://{config.dashboard.host}:{config.dashboard.port}")
    print("  press Ctrl+C to stop\n")

    if args.no_dashboard:
        try:
            while True:
                import time

                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            orchestrator.stop()
        return 0

    app = create_app(orchestrator, config)
    try:
        uvicorn.run(
            app,
            host=config.dashboard.host,
            port=int(config.dashboard.port),
            log_level=args.log_level,
            access_log=False,
        )
    finally:
        orchestrator.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
