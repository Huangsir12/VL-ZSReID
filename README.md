# VL-ZSReID

Zero-shot multi-camera pedestrian ReID, engineering implementation of the paper
*Zero-Shot Real-Time Pedestrian Re-Identification Services via Edge-to-Edge Cooperation* (IEEE TSC 2026).

Current milestones:

- **M0** — multi-camera real-time tracking + dashboard.
- **M1** — CLIP fast path + Global Identity Manager (cross-camera global IDs) + topology/time gating + dashboard identity view.
- M2/M3 — batch association and VLM/ACG Tier-2 refinement.

Architecture document: [`docs/ALGORITHM_ARCHITECTURE.md`](docs/ALGORITHM_ARCHITECTURE.md)
Data audit: [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md)
Training guide: [`docs/TRAINING.md`](docs/TRAINING.md)

---

## M0 scope

- [x] Multi-camera video / synthetic sources, frame pacing, frame skipping
- [x] Pluggable tracking backend:
  - `synthetic` — synthetic scene + IoU tracker (no weights, no GPU)
  - `auto` / `ultralytics` — YOLO11n + ByteTrack
  - `mock` — motion detector + IoU tracker (CPU fallback)
- [x] Per-camera track lifecycle, local track IDs, lost/ended handling
- [x] Dashboard: all cameras track in the background; click up to 2 to view
- [x] Dual-rate display: 5 FPS detection/tracking + 20 FPS raw frames, boxes interpolated in the browser
- [x] WebSocket events, 5 Hz track feed + REST API
- [x] Tests for config, tracking, API

## M1 scope

- [x] CLIP image encoder (ViT-B/32 default) with lazy loading and mock fallback
- [x] High-quality crop selection (`best_after_k`) before embedding
- [x] TID cache per (camera, local track)
- [x] Numpy cosine vector store for identities
- [x] Global Identity Manager: appearance top-k → topology/time filter → exclusivity → assign/confirm/new
- [x] Topology graph with per-edge transition priors; straight-line auto layout
- [x] TCFG-style temporal/spatial Gaussian kernels
- [x] Dashboard: global ID on boxes, identity panel, cross-camera events
- [x] Offline link-label audit + pairwise evaluation scripts
- [x] Detector training split preparation

Not yet in M1: VLM/ACG captions and Tier-2 fusion (M3), batch association (M2),
edge hardware deployment.

---

## Quickstart: 6-camera site

The repo contains the provided videos under `data/demo/` and two M1 configs
(straight-line topology, camera order 00..05):

| Config | Models | Port |
|---|---|---|
| `configs/site6.yaml` | pretrained `yolo11n.pt` + zero-shot CLIP | 6006 |
| `configs/site6_trained.yaml` | fine-tuned detector + ReID head | 6007 |

```bash
# AutoDL / GPU box
pip install -r requirements-full.txt
export YOLO_CONFIG_DIR=/root/autodl-tmp/ultralytics
export HF_HOME=/root/autodl-tmp/hf
# If huggingface.co is slow/blocked (mainland AutoDL), use the mirror:
# export HF_ENDPOINT=https://hf-mirror.com
# If Xet download stalls, disable it:
# export HF_HUB_DISABLE_XET=1

# baseline (untrained)
python -m vlzsreid.cli.run_demo --config configs/site6.yaml --host 0.0.0.0 --port 6006

# trained run (separate shell; uses the detector + ReID head paths in the config)
python -m vlzsreid.cli.run_demo --config configs/site6_trained.yaml --host 0.0.0.0 --port 6007
```

For side-by-side comparison, run both with `--target-fps 3` to reduce GPU/CPU
load; otherwise run them sequentially and compare screenshots/events.
`site6_trained.yaml` uses `embedding.allow_mock: false`, so it fails fast if the
ReID head or CLIP cache is unavailable instead of silently falling back.

Then forward the port:

```bash
ssh -L 6006:127.0.0.1:6006 user@autodl-host
# browser: http://localhost:6006
```

On a CPU-only box, `tracking.backend=auto` falls back to motion/IoU and
`embedding.backend=auto` falls back to the mock colour descriptor. It will show
global IDs, but **mock embeddings are not an accuracy path**:

```bash
python -m vlzsreid.cli.run_demo --config configs/site6.yaml --target-fps 1
```

If the physical camera order differs from 00..05, edit the `cameras` order and
`time_offset` values in `configs/site6.yaml`; topology edges follow that order.

## Data and training usability

See `docs/DATA_AUDIT.md` for the generated audit. Summary:

| Label set | Contents | Usability |
|---|---|---|
| `Dajixiang_detect` | 1,711 frames / 9,177 person boxes, YOLO format, 1 fps, adjacent two videos | **Yes** for detector fine-tuning/domain adaptation; split by segment/time (script provided); does not cover all 6 views |
| `DaJixiang_reid` | 7,740 crops / 315 IDs, all camera_001; train/test/query | **Single-camera closed-set**; train/query IDs overlap test IDs; not a cross-camera generalization benchmark |
| `Dajixiang_link` | 20,805 crops, 5 adjacent-camera JSON maps, 1,016 entries | **953 time-consistent positive pairs** after ±40s filter; good for pairwise evaluation/threshold calibration; direct union-find global closure has conflicts (28 duplicate value mappings, 26 components with duplicate camera nodes) |

Commands:

```bash
python -m scripts.audit_labels
# Run this on the machine that will train (it writes absolute paths):
python -m scripts.prepare_detector_dataset
# train detector (after installing ultralytics):
# yolo detect train model=yolo11n.pt data=data/label/Dajixiang_detect/dataset.yaml imgsz=640 epochs=50 batch=16
```

Pairwise CLIP/GIM evaluation on the link labels (run on GPU for real CLIP):

```bash
python -m scripts.eval_link_pairs --backend clip \
  --max-positives 953 --max-negatives 1900 \
  --out docs/LINK_EVAL.md --json-out docs/LINK_EVAL.json \
  --pairs-out docs/LINK_PAIRS.json   # optional: positive/negative pairs for link-model training
```

Use the reported best threshold / TPR@FPR to set `gim.tau_accept`,
`gim.tau_uncertain` and `gim.margin` in `configs/site6.yaml`.

## Training

Both detector and ReID training are implemented; see
[`docs/TRAINING.md`](docs/TRAINING.md) for the full runbook.

```bash
# 1) Detection: fine-tune YOLO11n
python -m scripts.prepare_detector_dataset       # run on the training machine
python -m scripts.train_detector \
  --data data/label/Dajixiang_detect/dataset.yaml \
  --model yolo11n.pt --epochs 50 --imgsz 960 --batch 8 --device 0 --export onnx

# 2) ReID: prepare splits, extract frozen-CLIP features, train a site ReID head
python -m scripts.prepare_reid_data
python -m scripts.extract_clip_features \
  --backend clip --device cuda --batch-size 32 \
  --use-safetensors false --local-files-only \
  --out-dir data/label/reid_features --name features
python -m scripts.train_reid \
  --features data/label/reid_features/features.npz \
  --epochs 30 --batch-size 128 --device 0 --out-dir runs/reid_head
```

- Detection output: `runs/detect/site_det/weights/best.pt`; set `tracking.detector`.
- ReID output: `runs/reid_head/best.pt`; set `embedding.head_checkpoint`
  (relative to `configs/`: `../runs/reid_head/best.pt`).
- ReID training is deliberately **frozen CLIP + small head** because the provided
  ReID labels are single-camera closed-set; the head is trained with camera_001
  ID classification plus cross-camera link pairs. A full OSNet/CNN trainer can
  reuse the same manifests later.
- Compare zero-shot vs head on link pairs:
  ```bash
  python -m scripts.eval_link_pairs --backend clip --out docs/LINK_EVAL_zero_shot.md
  python -m scripts.eval_link_pairs --backend clip --head-checkpoint runs/reid_head/best.pt \
    --out docs/LINK_EVAL_head.md
  ```

## Configuration

Key fields (see `configs/site6.yaml`):

| Field | Meaning |
|---|---|
| `runtime.target_fps` | Processing FPS per camera |
| `runtime.device` | `auto` / `cpu` / `cuda` for YOLO and CLIP |
| `tracking.backend` | `synthetic` / `auto` / `ultralytics` / `mock` |
| `tracking.max_age` | Frames before a lost track is ended |
| `embedding.backend` | `auto` / `clip` / `mock` |
| `embedding.model` | CLIP model id (ViT-B/32 default) |
| `crop.policy` | `best_after_k` / `first` |
| `topology.auto_line` | Connect cameras in config order (current site) |
| `topology.line_time_min/max` | Per-edge transition window (negative = simultaneous/overlap) |
| `gim.tau_accept` | Score threshold for confirmed assignment |
| `gim.tau_uncertain` | Score threshold for "confirming" |
| `gim.candidate_k` | Appearance ANN top-k before topology/time filtering |
| `gim.identity_ttl_s` | How long a lost global ID is retained |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | dashboard |
| GET | `/health` | health |
| GET | `/api/cameras` | camera list + runtime metrics |
| GET | `/api/tracks` | active/lost tracks (with global IDs) |
| GET | `/api/identities` | global identities + stats |
| GET | `/api/metrics` | global metrics |
| GET | `/api/events?since=` | event log (track + identity events) |
| GET | `/api/snapshot` | cameras + tracks + identities + metrics |
| GET | `/snapshot/{camera_id}.jpg` | latest annotated frame |
| GET | `/video/{camera_id}.mjpg` | annotated MJPEG stream (detection FPS) |
| GET | `/rawvideo/{camera_id}.mjpg` | raw MJPEG stream (`display_fps`, default 20) |
| WS | `/ws/events` | events + 5 Hz tracks (`bbox_norm`) + 1 Hz snapshot |

## Verification status

Verified in the current CPU-only WSL session:

- 3-camera synthetic demo: stable local track IDs, dashboard selection/MJPEG,
  WebSocket snapshot/events/tracks.
- 2-camera video replay: frame pacing, motion fallback.
- M1 6-camera site replay with mock embeddings: tracks receive global IDs,
  `/api/identities` and dashboard identity panel work, cross-camera events are
  emitted.
- Dual-rate replay on the real 6 videos: raw 20 FPS stream + 5 Hz track feed +
  canvas interpolation; CPU-only motion fallback measured ~13 FPS display and
  ~3 FPS detection while saturated (GPU/YOLO is the intended deployment path).
- Data prep scripts: `audit_labels`, `prepare_detector_dataset`,
  `prepare_reid_data`, `extract_clip_features` (mock smoke), trainer `--dry-run`.
- API smoke tests and unit tests: **35 passed, 1 skipped** (ReID-head test
  requires torch).

Not yet executed in this session:

- YOLO11n + ByteTrack (`tracking.backend: auto`) needs `ultralytics` + torch.
- Real CLIP embeddings (`embedding.backend: clip`) need `transformers` + torch
  and model weights; run `scripts/eval_link_pairs.py --backend clip` on AutoDL
  to calibrate GIM thresholds.
- Actual detector/ReID training needs a GPU; run the commands in
  `docs/TRAINING.md` on AutoDL.
- VLM/ACG Tier-2 is M3.

## Troubleshooting: transformers 5.x re-downloads `model.safetensors`

transformers 5.x prefers `model.safetensors` for a **repo id** even when
`pytorch_model.bin` is already cached; it only falls back to `.bin` if the
safetensors lookup returns nothing. If your cache only has
`pytorch_model.bin`/`flax_model.msgpack`/`tf_model.h5`, either force `.bin` or
point `--model` at the local snapshot directory:

```bash
export HF_HOME=/root/autodl-tmp/hf
MODEL_ROOT=$HF_HOME/hub/models--openai--clip-vit-base-patch32
SNAP=$MODEL_ROOT/snapshots/$(cat "$MODEL_ROOT/refs/main")
ls -lah "$SNAP"

python -m scripts.extract_clip_features \
  --backend clip --model "$SNAP" \
  --use-safetensors false --local-files-only \
  --device cuda --batch-size 32 \
  --out-dir data/label/reid_features --name features
```

Or keep the repo id and force the bin from cache:

```bash
export HF_HOME=/root/autodl-tmp/hf
python -m scripts.extract_clip_features \
  --backend clip --model openai/clip-vit-base-patch32 \
  --use-safetensors false --local-files-only \
  --device cuda --batch-size 32 \
  --out-dir data/label/reid_features --name features
```

`configs/site6.yaml` already sets `embedding.use_safetensors: false` for the
current cache. The `HF_HUB_ENABLE_HF_TRANSFER` warning is unrelated; prefer
`HF_XET_HIGH_PERFORMANCE=1`, or `HF_HUB_DISABLE_XET=1` if Xet downloads stall.

## Troubleshooting: black camera tiles

- If a tile is black and shows the camera id as text, the `<img>` failed to
  load. The dashboard now keeps at most 2 long-lived streams (selected
  cameras), so the browser's ~6 HTTP/1.1 connections-per-host limit is no
  longer the cause. Hard-refresh (`Ctrl+F5`) after updating the static files.
- Test the server directly:
  ```bash
  curl -o /tmp/cam.jpg http://127.0.0.1:6006/snapshot/cam_01.jpg
  # annotated 5 FPS stream:
  #   http://127.0.0.1:6006/video/cam_01.mjpg
  # raw 20 FPS stream:
  #   http://127.0.0.1:6006/rawvideo/cam_01.mjpg
  ```
- If the snapshot is black while metrics/tracks are updating, the source frame
  itself is dark/black; check the original video at that timestamp.
- If `/snapshot/...` returns 404, the worker has not produced a frame yet
  (model loading, wrong source path, or camera error). Check the server log and
  `/api/cameras` `error` field.

## Tests

```bash
pytest -q
```

Tests do not require ultralytics, torch, CLIP, or a GPU.

## Layout

```
vlzsreid/
├── core/        config + data types
├── io/          video/synthetic sources
├── tracking/    detectors, IoU/ByteTrack backends, crop selector, lifecycle
├── embedding/   CLIP / mock embedders, ReID head
├── retrieval/   vector store, TCFG kernels
├── identity/    topology, TID cache, Global Identity Manager
├── eval/        ReID metrics (Rank-1/mAP, pair AUC)
├── pipeline/    orchestrator, drawing, event bus
├── api/         FastAPI + MJPEG + WebSocket
├── dashboard/   static HTML/CSS/JS
└── cli/         run_demo
configs/         6-camera baseline and trained configs
scripts/         audit, link eval, data prep, detector/ReID training, synthetic videos
tests/           unit + API tests
docs/            architecture, data audit, training guide
```

## Notes / limitations

- M1 uses CLIP-only fast-path embeddings; VLM/ACG fusion and Tier-2 refinement
  are M3. Thresholds in `configs/site6.yaml` are initial guesses; calibrate on
  `docs/LINK_EVAL.md`.
- The CPU `mock` embedder is only for plumbing/demo; it is not a ReID model.
- `Dajixiang_link` has ambiguous many-to-one mappings; the offline evaluator
  filters by time consistency and can exclude conflicts, but path-level GT still
  needs cleaning.
- The dashboard decouples detection from display: detection runs at
  `runtime.target_fps` (5), while selected cameras stream raw frames at
  `dashboard.display_fps` (20) and the browser draws boxes interpolated from a
  5 Hz WebSocket feed. This adds ~200 ms of box latency but keeps video smooth.
  At most 2 cameras are streamed, avoiding the browser's ~6 HTTP/1.1
  connections-per-host limit. `dashboard.display_width/quality` control the
  bandwidth/CPU trade-off; the measured raw-stream FPS is shown in the UI.
- Camera order/time offsets in `configs/site6.yaml` assume videos 00..05 map to
  cam_01..cam_06 in a straight line; adjust if the physical layout differs.
