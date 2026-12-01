# 检测训练数据准备

- 数据目录：`/mnt/f/work_nlp/案场视觉算法/VL-zsReID/data/label/Dajixiang_detect`
- 图像/标签：1711 / 1711
- 总框数：9177；非法标签：0
- 每图平均框数：5.36
- 分段：['0:896', '896:1711']；split 间隔：10 张
- train/val/test：1177 / 216 / 238

生成：`data/label/Dajixiang_detect/dataset.yaml` 和 `/mnt/f/work_nlp/案场视觉算法/VL-zsReID/data/label/Dajixiang_detect/splits/*.txt`。

用法：

```bash
yolo detect train model=yolo11n.pt data=data/label/Dajixiang_detect/dataset.yaml imgsz=640 epochs=50 batch=16
```

注意：

1. 数据由 1fps 抽帧得到、只覆盖相邻两路视频；不要随机按帧切分，本脚本按分段+时间切分。
2. 若要覆盖全部 6 路，需要补充另外 4 路的检测标注。
3. 训练后仍需在 6 路视频上验证跨镜关联，而不是只看检测 mAP。
