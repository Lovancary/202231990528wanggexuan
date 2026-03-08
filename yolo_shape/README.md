## yolo_shape：多细胞可变形能力检测（YOLOv8，2类）

目标：在一张图里检测所有红细胞，并将其分为两类：
- `rbc_normal`：形变能力正常
- `rbc_stiff`：形变能力受损（stiff）

你的数据位于 `yolo_shape/data/`（Roboflow 导出 YOLO 格式）。目前目录里只有 `train/`，因此本模块会在训练前自动生成 `train/valid/test` 划分到 `yolo_shape/datasets/.../` 下（不修改原始数据）。

### 一键训练

```bash
python yolo_shape/run_train.py
```

### 一键评估

```bash
python yolo_shape/run_eval.py
```

评估输出会写到：
- `yolo_shape/det_eval/eval_*/det/`（曲线、示例预测图等）

