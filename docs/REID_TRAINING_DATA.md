# ReID 训练数据准备

- ReID 唯一图像：4220；唯一 ID：315
- 划分模式：`id-disjoint`；train/val/test：3033 / 487 / 700 图，221 / 47 / 47 ID
- Link 正样本：897；组件：293
- Link train：716 正 / 2000 负；val：177 正 / 501 负；crops：4830

生成文件：

- `reid_train.jsonl` / `reid_val.jsonl` / `reid_test.jsonl`
- `link_train.json` / `link_val.json`
- `link_crops.jsonl`（去重后的跨镜 crop，供特征提取）

注意：

1. ReID 标注全部来自 camera_001；ID-disjoint 模式用于单相机泛化，不是跨相机。
2. Link 正样本按时间窗过滤，并按组件划分 train/val；存在歧义的组件不放入 val。
3. 训练跨镜匹配时请把 `link_train.json` 作为监督，`link_val.json` 只做验证。
