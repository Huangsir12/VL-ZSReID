# 检测 / ReID / Link 结果分析

基于 `docs/metrics.json`（检测）、`docs/metrics-Copy1.json` / `history.json`（ReID head）、
`docs/LINK_EVAL_zero_shot.json`、`docs/LINK_EVAL_head.json`。

## 1. 已有结果

### 检测（YOLO11n, site_det）

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val | 0.917 | 0.888 | 0.950 | 0.776 |
| test | 0.930 | 0.924 | 0.974 | 0.830 |

- 结论：在 2 路有标注视频的留出集上，检测精度很好；但 test 仍是同两路视频的时间切分，
  **不能代表另外 4 路未见机位的 mAP**。
- 注意：`metrics/precision(B)`/`recall(B)` 是 Ultralytics 在最优 F1 置信度附近的值，
  不是线上 `conf=0.35` 的值；线上需要单独测 P/R/F1@0.35。

### ReID head（冻结 CLIP ViT-B/32 + 站点 head）

| 指标 | 数值 |
|---|---:|
| train / val / test | 3,033 / 487 / 700 图 |
| train / val / test IDs | 221 / 47 / 47 |
| best val Rank-1 | 0.7897 (epoch 14) |
| best val mAP | 0.5277 (epoch 26) |
| best test Rank-1 | 0.8496 (epoch 24/25) |
| best test mAP | 0.5652 (epoch 25) |
| best pair AUC | 0.9913 (epoch 28) |
| best combined score | 0.8891 (epoch 14) |

- 结论：单相机闭集 Rank-1/mAP 不是跨镜指标；它说明 head 在 camera_001 上可学，
  但 val/test 每类仅 47 ID，方差较大，建议报 bootstrap 95% CI。
- 训练 history 里的 pair threshold 约 0.29–0.33，而 link 推理评测的 best τ 约 0.91：
  两者不是同一个特征顺序（训练是 head(平均 CLIP)，推理是平均(head(CLIP))），
  **不能把 0.3 当作线上的 GIM 阈值**。

### 跨镜 Link pair（953 正 / 2,000 负，±40s，未排除冲突）

| 方法 | AUC | best acc | best τ | TPR@τ | FPR@τ | TPR@FPR1% | TPR@FPR5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero-shot CLIP | 0.9199 | 0.856 | 0.947 | 0.837 | 0.135 | 0.476 | 0.698 |
| + ReID head | **0.9805** | **0.932** | 0.911 | 0.942 | 0.0735 | **0.768** | **0.906** |

- 结论：head 把跨镜 AUC 从 0.920 提到 0.981，FPR@best 从 13.5% 降到 7.35%；
  **head 是有效的，应作为线上默认**。
- 但即使 head，FPR=1% 时 TPR 只有 0.768；如果业务不能接受误合并，
  需要接受约 23% 的真跨镜 pair 被拒绝（表现为新建 ID/重复 ID），或引入 Top-k 人工确认。

## 2. 关键风险 / 需要立刻修正

0. **当前 `configs/site6.yaml` 没有启用训练出来的权重！**
   - `tracking.detector` 仍是 `yolo11n.pt`（预训练），不是 `runs/detect/.../weights/best.pt`；
   - `embedding.head_checkpoint` 仍是注释状态，线上跑的是 zero-shot CLIP；
   - 所以你看板的在线结果**没有用**检测微调权重和 ReID head，link eval 里的 head 提升没有进线上。
   - 必须先把这两个路径填对，再谈阈值和路径指标。
1. **`configs/site6.yaml` 当前 GIM 阈值太低**
   - 现在：`tau_accept=0.78`，`tau_uncertain=0.68`，`tau_new=0.55`。
   - head 的负样本均值约 0.847；0.78 的阈值会接受大量负 pair，跨镜误合并风险很高。
   - 建议起点（用 link 推理评测）：
     - 保守（FPR≈1%）：`tau_accept≈0.932`，`tau_uncertain≈0.90`，`tau_new≈0.85`，`margin≈0.02`
     - 均衡（FPR≈5%）：`tau_accept≈0.918`，`tau_uncertain≈0.89`，`tau_new≈0.84`
     - 召回优先（FPR≈7%）：`tau_accept≈0.911`
   - **必须用线上单 crop 表示再校准一次**（见下）。
2. **Link 评测是“4-crop 平均”表示，线上 GIM 用的是单 crop**
   - `evallink_pairs` 默认每 tracklet 最多 4 个 crop 取平均；
   - M1 的 CropSelector 每个 track 只发一个 best crop；
   - head 的 link AUC/阈值会偏乐观，线上实际会更低。
   - 需要：`--max-crops-per-tracklet 1` 再跑一遍（近似线上），或给 GIM 加 tracklet 多 crop 聚合。
3. **TCFG 还没有被真正评测**
   - `time_aware` 与 `raw_cosine` 完全相同，因为正负样本都已经在 ±40s 内，且相邻相机距离 10m
     在 `mu_s=10` 下 spatial=1。
   - 需要加入 **stale negatives**（时间/拓扑不可行的 pair）才能测出 TCFG 的贡献。
4. **Link 标签有歧义**
   - 本次 `exclude_conflicts=False`；953 正样本里包含 many-to-one 的噪声。
   - 需要用 `--exclude-conflicts` 再跑，比较干净子集；valuation 和训练都要用干净子集。
5. **检测只证明了两路**
   - 另外 4 路没有标注，无法算 mAP；需要每路抽 50–100 帧人工标框，或用现有 track 结果做抽检。
6. **业务指标还缺**
   - 路径连续率、handoff 延迟、ID switch、碎片化、false merge、重复 ID、gallery 增长速度。

## 3. 下一步该测的指标（按优先级）

### P0：线上 GIM / 路径级

在 6 路视频上跑 `site6.yaml`（带 head），记录 10–30 分钟：

| 指标 | 定义 | 目标（建议） |
|---|---|---|
| 路径连续率 | 一条 GT 路线经过 k 个相机，全局 ID 全一致的比例 | ≥85%（按现场校准） |
| Handoff P50/P95 | 新相机首次检测到正确 ID 的时间 | P95 ≤1s |
| ID switch / 100 transitions | 每 100 次相机转移的 ID 切换次数 | 越低越好 |
| Fragmentation | 每人每 session 的平均全局 ID 数 | ≤1.5 |
| False merge | 不同人被合并到同一 ID 的比例 | ≤1–2% |
| Duplicate ID | 同一人被分配多个 ID 的比例 | ≤10–15% |
| Confirming rate | 需要“确认中”的比例/平均时间 | 越低越好 |
| Gallery growth | 每小时新建 ID 数 | 与人数匹配，突增告警 |

数据怎么来：
- 用 link 标注的 tracklet 做离线 query/gallery（pairwise 已有）；
- 线上路径级最好做 5–10 条脚本化路线 + 20–50 人次的过镜测试；
- 或者用 link 标注帧 + 人工抽检，建立小规模路径 GT。

### P0：检测线上工作点

- 用 `conf=0.25/0.35/0.50` 各跑一次 `model.val`，输出 P/R/F1、mAP50、mAP50-95；
- 分 segment（视频 01 / 视频 00）分别报，不要只看合并 test；
- 小目标/遮挡/低照度子集 recall；
- 每帧误检数、漏检数；检测 conf 对 ByteTrack ID switch 的影响。

### P1：Link 评测补强

```bash
# 1crop 近似线上
python -m scripts.eval_link_pairs --backend clip \
  --head-checkpoint runs/reid_head/best.pt \
  --max-crops-per-tracklet 1 \
  --out docs/LINK_EVAL_head_1crop.md --json-out docs/LINK_EVAL_head_1crop.json

# 干净子集
python -m scripts.eval_link_pairs --backend clip \
  --head-checkpoint runs/reid_head/best.pt --exclude-conflicts \
  --out docs/LINK_EVAL_head_clean.md --json-out docs/LINK_EVAL_head_clean.json
```

报告：AUC、TPR@FPR1/5、best τ、bootstrap 95% CI；比较 zero-shot / head / 1crop / 4crop / clean。

### P1：TCFG 贡献

构造 **stale negatives**：
- 时间差在 [40s, 300s] 的跨镜 pair；
- 或非相邻相机（拓扑不可达）的 pair。
对比 raw cosine 与 time/spatial-aware 的 AUC，才能说明 TCFG 是否有效。

### P1：系统性能

- 6 路检测 FPS、端到端延迟、GPU/VRAM；
- Dashboard 显示 FPS、带宽、浏览器连接数；
- 双率显示（检测 3–5 FPS + 显示 10–15 FPS）后的实际流畅度。

### P2：ReID 泛化

- 按相机/机位分组的 pair AUC（目前 link 只有相邻 pair）；
- hard negative（相似制服/颜色）错误分析；
- 训练/验证 loss 与 rank1 的过拟合曲线（当前 val 47 ID，方差大）。

## 4. 我需要你补充的文件/信息

1. `runs/detect/site_det/` 下的 PR curve、confusion matrix、val batch 图；以及 `best.pt` 的真实路径。
2. `runs/reid_head/` 里的 `best.pt`、`metrics.json`、`history.json`（docs 里已有 copy，但最好确认是同一份）。
3. 两份 LINK_EVAL 的完整命令（是否 `--exclude-conflicts`、crop 数、head checkpoint）。
4. 6 路线上跑 10–30 分钟的 `/api/identities` + `/api/events` 日志，或截图/录屏。
5. 是否有脚本化路线/人工 GT；没有的话我可以给你一个轻量标注/评测工具。

## 5. 建议的下一版配置（待线上校准）

```yaml
embedding:
  backend: clip
  head_checkpoint: ../runs/reid_head/best.pt
  use_safetensors: false

gim:
  tau_accept: 0.93        # FPR≈1%；若接受 FPR≈5% 可降到 0.918
  tau_uncertain: 0.90
  tau_new: 0.85
  margin: 0.02
```

注意：这只是 link 4crop 表示的起点；上线前必须用 1crop/线上日志再校准，
并监控 false merge 与 duplicate ID。
