# 检测 / ReID 训练指南

目标：在现有 DaJiXiang 标注上训练 **YOLO11n 检测器** 和 **站点 ReID 头**，再把权重接回
`configs/site6.yaml`。

> 数据实况（详见 `docs/DATA_AUDIT.md`）：
> - 检测：1,711 张 1fps 帧 / 9,177 个 person 框，来自相邻两路视频。
> - ReID：4,220 张唯一 crop / 315 ID，全部 camera_001；原 train/query 是 test 的子集。
> - Link：953 对时间一致跨镜正样本，但存在 many-to-one 歧义。
>
> 因此 ReID 训练采用 **冻结 CLIP + 站点 ReID 头**：CLIP 特征提取一次，头很小，
> 用 camera_001 的 ID 分类 + link 跨镜 pair 做度量学习。这样比在 3k 张单相机 crop 上
> 从头训 CNN 更稳，也能直接接回 M1 的 fast path。若后续要训 OSNet/ResNet，可复用同一
> 份 pair/ID manifest。

---

## 0. 在 AutoDL 上准备

```bash
cd /root/.../VL-zsReID
pip install -r requirements-full.txt
export HF_HOME=/root/autodl-tmp/hf
export YOLO_CONFIG_DIR=/root/autodl-tmp/ultralytics
# If huggingface.co is slow/blocked (mainland AutoDL), use the mirror:
# export HF_ENDPOINT=https://hf-mirror.com
# If Xet download stalls, disable it:
# export HF_HUB_DISABLE_XET=1
```

数据在 `data/label/`。检测 dataset.yaml 的路径是本机绝对路径，换机器后请重新生成：

```bash
python -m scripts.prepare_detector_dataset
```

---

## 1. 检测训练（YOLO11n）

```bash
python -m scripts.train_detector \
  --data data/label/Dajixiang_detect/dataset.yaml \
  --model yolo11n.pt \
  --epochs 50 --imgsz 960 --batch 8 --device 0 \
  --project runs/detect --name site_det \
  --export onnx
```

- 输出：`runs/detect/site_det/weights/best.pt`（+ ONNX）。
- `scripts/train_detector.py` 会自动在 val/test 上 `model.val()`，写
  `runs/detect/site_det/metrics.json`。
- 训练数据只覆盖相邻两路（视频 01 与 00 的 1fps 帧），主要作用是**领域适配**；
  6 路完整覆盖需要补另外 4 路标注。
- 接回系统：

```yaml
tracking:
  detector: runs/detect/site_det/weights/best.pt
```

- 如果显存紧张：`--imgsz 640 --batch 16`；如果小目标多：`--imgsz 1280 --batch 4`。
- 训练后仍要跑 M1 的 link 评测，不能只看检测 mAP。

---

## 2. ReID 训练（冻结 CLIP + 站点 ReID 头）

### 2.1 准备 ReID / link 数据

```bash
python -m scripts.prepare_reid_data
```

默认 `--mode id-disjoint`：
- 4,220 张唯一 crop 按 **ID 不相交** 划分为 train/val/test（约 221/47/47 ID）。
- link 正样本按组件划分 train/val；歧义组件不进入 val。
- 生成：
  - `data/label/reid_splits/reid_{train,val,test}.jsonl`
  - `data/label/reid_splits/link_{train,val}.json`
  - `data/label/reid_splits/link_crops.jsonl`
  - `docs/REID_TRAINING_DATA.md`

### 2.2 提取 CLIP 特征（只提一次）

```bash
python -m scripts.extract_clip_features \
  --backend clip --model openai/clip-vit-base-patch32 \
  --use-safetensors false --local-files-only \
  --device cuda --batch-size 32 \
  --out-dir data/label/reid_features --name features
```

- 如果缓存里只有 `pytorch_model.bin`、没有 `model.safetensors`，必须加
  `--use-safetensors false`；否则 transformers 5.x 会优先尝试下载
  `model.safetensors`。也可以把 `--model` 直接指向本地 snapshot 目录。
- 确保 `HF_HOME` 指向模型缓存，例如 `export HF_HOME=/root/autodl-tmp/hf`。
- 输出 `data/label/reid_features/features.npz`（路径 + 512-d 特征）。
- 如果只是本地冒烟：`--backend mock --max-images 200`；mock 特征不能用于真实精度。

### 2.3 训练 ReID 头

```bash
python -m scripts.train_reid \
  --features data/label/reid_features/features.npz \
  --epochs 30 --batch-size 128 --pair-batch-size 64 \
  --lr 1e-3 --device 0 \
  --out-dir runs/reid_head
```

- 损失：ArcFace（camera_001 ID 分类）+ batch-hard triplet + link 跨镜 pair 对比损失。
- 验证：
  - `val_reid`：camera_001 的 ID-disjoint 查询/图库 Rank-1/mAP；
  - `pair_auc`：link val 跨镜正/负 pair 的 AUC；
  - 保存综合分最高的 `runs/reid_head/best.pt`，以及 `metrics.json` / `history.json`。
- 接回系统：

```yaml
embedding:
  backend: clip
  model: openai/clip-vit-base-patch32
  head_checkpoint: ../runs/reid_head/best.pt   # 相对 configs/ 目录
```

- **head 必须和提取特征时用的 CLIP 模型一致**（默认 `openai/clip-vit-base-patch32`）；
  换 ViT-L/14 需要重新提取特征、重新训练 head。
- 不启用 head 时就是原来的 zero-shot CLIP；可以 A/B：
  ```bash
  python -m scripts.eval_link_pairs --backend clip \
    --out docs/LINK_EVAL_zero_shot.md --json-out docs/LINK_EVAL_zero_shot.json
  python -m scripts.eval_link_pairs --backend clip \
    --head-checkpoint runs/reid_head/best.pt \
    --out docs/LINK_EVAL_head.md --json-out docs/LINK_EVAL_head.json
  ```
- 用评测得到的阈值同步设置 `gim.tau_accept / tau_uncertain / margin`。

---

## 3. 训练数据注意事项

1. **ReID 是单相机闭集**：camera_001 的 315 个 ID；ID-disjoint 只证明单相机泛化，
   跨相机泛化看 link pair AUC，不要混为一谈。
2. **检测只覆盖两路**：train/val/test 已按视频分段+时间切分，不能随机按帧切。
3. **link 有歧义**：`prepare_reid_data` 默认过滤冲突并按组件划分；如果 val pair 太少，
   可调 `--link-val-ratio`，或对 val 组件做人工复核。
4. **不要用 test 调参**：阈值/epoch 用 val；test 只报最终结果。
5. **数据量小**：检测建议 `yolo11n`/`yolo11s` 而非大模型；ReID 头保持小容量，
   CLIP backbone 冻结，避免过拟合。

---

## 4. 预期产物

| 产物 | 路径 |
|---|---|
| 检测权重 | `runs/detect/site_det/weights/best.pt` |
| 检测指标 | `runs/detect/site_det/metrics.json` |
| ReID 头 | `runs/reid_head/best.pt` |
| ReID 指标/历史 | `runs/reid_head/metrics.json`、`history.json` |
| 数据划分报告 | `docs/REID_TRAINING_DATA.md` |

训练完成后，M1 的 Dashboard 会在 footer 显示 `clip:..._reid_head`，并且框上的全局 ID
来自站点适配后的特征；用 link 评测对比 head 前后的 AUC/阈值。
