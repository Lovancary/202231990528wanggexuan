## 可视化平台（多合一，当前阶段：ResNet 单红细胞）

### 安装依赖
在项目根目录执行：

```bash
"C:\Users\Lovancair\AppData\Local\Programs\Python\Python312\python.exe" -m pip install -r "platform\requirements.txt"
```

### 启动平台
在项目根目录执行：

```bash
"C:\Users\Lovancair\AppData\Local\Programs\Python\Python312\python.exe" "platform\app.py"
```

浏览器会打开本地页面，你可以：
- 选择 `resnet/outputs/run_*/best.pth` 的模型权重
- 上传单张 segmented 红细胞图像
- 得到预测类别与 top5 概率

YOLO 与可变形模块后续在这个平台里加 Tab 接入。

