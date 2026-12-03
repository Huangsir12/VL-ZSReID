# 跨镜 pairwise 评测（link labels）

- Embedder: `clip:clip-vit-base-patch32+reid_head` (dim=512)
- Positives: 953；Negatives: 2000；时间窗: ±40.0s
- exclude_conflicts: False

| score | pos mean | neg mean | AUC | best τ | acc | TPR | FPR | TPR@FPR1% | TPR@FPR5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw_cosine | 0.9422 | 0.8469 | 0.9805 | 0.911 | 0.932 | 0.942 | 0.073 | 0.768 | 0.906 |
| time_aware | 0.9422 | 0.8469 | 0.9805 | 0.911 | 0.932 | 0.942 | 0.073 | 0.768 | 0.906 |

> 这是相邻相机 pairwise 评测；路径级连续率还需要在视频在线跑通后按 GT 路线统计。
