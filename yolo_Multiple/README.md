## YOLO 多红细胞识别模块（Chula RBC-12）

### 数据集说明（原始）
- 原始图像：`data/Chula-RBC-12-Dataset-1.0/Dataset/*.jpg`
- 原始标注：`data/Chula-RBC-12-Dataset-1.0/Label/*.txt`
- 每行标注为：`x y class_id`（点标注，像素坐标）

### 路线A：点标注 -> 固定小框 bbox -> YOLO 检测
本模块会把点标注自动转换为 YOLO bbox 标签（以点为中心生成固定大小的框），从而训练 YOLO 多目标检测模型。

### 一键运行（无参）
- 训练：直接运行 `yolo_Multiple/run_train.py`
- 评估：直接运行 `yolo_Multiple/run_eval.py`

所有参数都在对应文件顶部“配置区”修改。

