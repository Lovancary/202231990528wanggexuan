## shape：红细胞可变形能力（可行性验证：DPI）

本模块用于在**只有掩膜（mask）图像**的情况下，提取典型形态学特征，并以“Normal RBC 作为参照”构建一个**变形潜力指数**（DPI, Deformability Potential Index），用于关联探索与粗略预测的可行性验证。

### 核心思想（DPI）

- 从 Normal RBC 的 mask 中提取一组特征，得到每个特征的均值 \(\mu\) 与标准差 \(\sigma\)。
- 对任意 RBC 的特征 \(x\) 计算 z-score：\(z=(x-\mu)/\sigma\)。
- 用 z-score 的“整体偏离度” \(D\) 表示“与 Normal 的距离”：
  - 默认：\(D=\sqrt{\mathrm{mean}(z^2)}\)（RMS z-score，特征数变化时尺度更稳定）
- 把距离映射到 \((0,1]\) 的指数分数：
  - \(DPI=\exp(-D)\)

解释：越接近 Normal 的形态特征分布，D 越小、DPI 越大；越偏离 Normal，DPI 越低。

### 一键运行

1) 安装依赖：

```bash
python -m pip install -r shape/requirements.txt
```

2) 运行（无参，修改脚本顶部配置区）：

```bash
python shape/run_dpi.py
```

输出会写入 `shape/outputs/run_YYYYMMDD_HHMMSS/`：
- `baseline.json`：Normal 基线（均值/方差、样本数、使用的特征列表）
- `features_with_dpi.csv`：每个 mask 的特征 + z-score + D + DPI
- `summary_by_class.csv`：按类别文件夹汇总（数量、DPI 均值/中位数等）
- 若干可视化图（DPI 分布、各类对比）

