from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from vlzsreid.core.config import EmbeddingConfig
from vlzsreid.embedding.base import build_embedder


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def resolve(path: str) -> str:
    # abspath avoids stat-ing every file on slow network drives (WSL /mnt/f).
    return os.path.abspath(path)


def collect_paths(manifests: list[Path], pair_files: list[Path]) -> list[str]:
    paths: dict[str, None] = {}
    for manifest in manifests:
        for item in load_jsonl(manifest):
            path = item.get("path")
            if path:
                paths[resolve(path)] = None
    for pair_file in pair_files:
        data = json.loads(pair_file.read_text(encoding="utf-8"))
        for group in ("positives", "negatives"):
            for item in data.get(group, []):
                for side in ("a_crops", "b_crops"):
                    for path in item.get(side, []):
                        paths[resolve(path)] = None
    return list(paths.keys())


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract CLIP features for ReID/link training")
    parser.add_argument(
        "--manifests",
        nargs="*",
        default=[
            "data/label/reid_splits/reid_train.jsonl",
            "data/label/reid_splits/reid_val.jsonl",
            "data/label/reid_splits/reid_test.jsonl",
        ],
    )
    parser.add_argument(
        "--pair-files",
        nargs="*",
        default=[
            "data/label/reid_splits/link_train.json",
            "data/label/reid_splits/link_val.json",
        ],
    )
    parser.add_argument("--out-dir", default="data/label/reid_features")
    parser.add_argument("--backend", default="auto", choices=["auto", "clip", "mock"])
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--use-safetensors", default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--name", default="features")
    args = parser.parse_args()
    use_safetensors = (
        None if args.use_safetensors == "auto" else args.use_safetensors == "true"
    )

    paths = collect_paths([Path(p) for p in args.manifests], [Path(p) for p in args.pair_files])
    if args.max_images:
        paths = paths[: args.max_images]
    print(f"unique images: {len(paths)}")

    embedder = build_embedder(
        EmbeddingConfig(
            backend=args.backend,
            model=args.model,
            device=args.device,
            batch_size=args.batch_size,
            allow_mock=True,
            use_safetensors=use_safetensors,
            local_files_only=args.local_files_only,
        )
    )
    print(f"embedder={embedder.name} dim={embedder.dim}")
    if args.backend == "clip" and embedder.name.startswith("mock"):
        raise SystemExit(
            "CLIP was requested but the mock fallback was used. Check torch/transformers install, "
            "HF_HOME/HF_ENDPOINT, and model access."
        )

    kept_paths: list[str] = []
    features: list[np.ndarray] = []
    chunk_size = max(8, args.batch_size)
    for start in range(0, len(paths), chunk_size):
        chunk = paths[start : start + chunk_size]
        images = []
        valid = []
        for path in chunk:
            image = cv2.imread(path)
            if image is None:
                continue
            images.append(image)
            valid.append(path)
        if not images:
            continue
        vecs = embedder.encode_images(images)
        features.append(np.asarray(vecs, dtype=np.float32))
        kept_paths.extend(valid)
        if (start // chunk_size) % 10 == 0:
            print(f"  {min(start + chunk_size, len(paths))}/{len(paths)}")

    if not features:
        raise SystemExit("No images could be read")
    feature_matrix = np.concatenate(features, axis=0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}.npz"
    np.savez_compressed(
        out_path,
        paths=np.array(kept_paths),
        features=feature_matrix,
        embedder=embedder.name,
        dim=int(feature_matrix.shape[1]),
    )
    meta = {
        "embedder": embedder.name,
        "dim": int(feature_matrix.shape[1]),
        "images": len(kept_paths),
        "missing": len(paths) - len(kept_paths),
        "npz": str(out_path),
    }
    (out_dir / f"{args.name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
