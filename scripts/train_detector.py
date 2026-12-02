from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def count_split(dataset_yaml: dict, split: str) -> int:
    value = dataset_yaml.get(split)
    if not value:
        return 0
    path = Path(value)
    if not path.is_absolute():
        path = Path(dataset_yaml.get("path", ".")) / path
    if path.is_file():
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if path.is_dir():
        return len(list(path.glob("*.jpg")))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n on DaJiXiang detection labels")
    parser.add_argument("--data", default="data/label/Dajixiang_detect/dataset.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="site_det")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export", default="none", choices=["none", "onnx", "engine"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"Dataset YAML not found: {data_path}. Run `python -m scripts.prepare_detector_dataset` on this machine first."
        )
    dataset = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    counts = {split: count_split(dataset, split) for split in ("train", "val", "test")}
    print(json.dumps({"data": str(data_path), "counts": counts, "names": dataset.get("names")}, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    if counts["train"] == 0 or counts["val"] == 0:
        raise SystemExit("Empty train/val split; check dataset.yaml and splits.")

    from ultralytics import YOLO  # lazy optional dependency

    device = None if args.device == "auto" else args.device
    model = YOLO(args.model)
    train_result = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        pretrained=True,
        cos_lr=True,
        close_mosaic=10,
    )

    run_dir = Path(getattr(model.trainer, "save_dir", Path(args.project) / args.name))
    best_path = run_dir / "weights" / "best.pt"
    metrics = {}
    if best_path.exists():
        best_model = YOLO(str(best_path))
        val_metrics = best_model.val(data=str(data_path), split="val", imgsz=args.imgsz, batch=args.batch, device=device)
        metrics["val"] = getattr(val_metrics, "results_dict", {})
        test_metrics = best_model.val(data=str(data_path), split="test", imgsz=args.imgsz, batch=args.batch, device=device)
        metrics["test"] = getattr(test_metrics, "results_dict", {})
        if args.export != "none":
            export_path = best_model.export(format=args.export, imgsz=args.imgsz, device=device)
            metrics["export"] = str(export_path)

    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "best": str(best_path), "metrics": metrics}, ensure_ascii=False, indent=2, default=str))
    print("\nUse it in configs/site6.yaml:")
    print(f"  tracking:\n    detector: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
