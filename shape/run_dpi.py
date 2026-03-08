from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Make project root importable when running as a script: `python shape/run_dpi.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shape.scripts.mask_features import build_row, parse_class_from_folder, row_to_dict


# =========================
# 配置区（无参运行时生效）
# 直接运行：python shape/run_dpi.py
# =========================

# mask 数据根目录（包含多个 “Masks - Class X - ...” 文件夹）
CFG_DATA_ROOT = "shape/data"

# 输出目录
CFG_OUTPUTS_DIR = "shape/outputs"

# 哪些文件夹被视为 Normal（用于建立基线分布）
# 你现在的数据里：Class 1 - Rounded RBCs 通常可作为“正常形态”参照
CFG_NORMAL_FOLDER_KEYWORDS = ["Class 1", "Rounded"]

# 扫描上限（每类最多取多少张 mask；0 表示全量，240k 可能很久）
# 建议先用小规模做可行性验证；需要全量时再改成 0
CFG_MAX_MASKS_PER_CLASS = 1500

# 当启用上限采样时使用的随机种子（保证可复现）
CFG_SEED = 42

# 建立 Normal 基线时最多使用多少张（0 表示同上限/全量）
CFG_MAX_NORMAL_FOR_BASELINE = 5000

# DPI 使用哪些特征（都来自 mask）
CFG_DPI_FEATURES = [
    "area",
    "circularity",
    "aspect_ratio",
    "solidity",
    "eccentricity",
    "extent",
]

# DPI 公式：
# z = (x - mu) / sigma
# D = sqrt(mean(z^2))          # 多特征整体偏离度（RMS z-score）
# DPI = 1 / (1 + (D / S)^P)    # 映射到 (0, 1]，并让 Normal 更接近高分
# 解释：D≈1（与 Normal 同分布的典型样本）时，exp(-D) 会落在 ~0.37，观感偏低；
#      用 logistic-like 映射可让 Normal 落在 0.8~0.95 区间，同时保留区分度。
CFG_DPI_SCALE_S = 3.0
CFG_DPI_POWER_P = 2.0
CFG_EPS = 1e-8


def is_normal_folder(folder_name: str) -> bool:
    name = folder_name.lower()
    return all(k.lower() in name for k in CFG_NORMAL_FOLDER_KEYWORDS)


def iter_mask_paths(data_root: Path) -> dict[str, list[Path]]:
    # group by class-folder
    groups: dict[str, list[Path]] = {}
    rng = random.Random(int(CFG_SEED))
    for d in sorted(data_root.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("._"):
            continue
        if not d.name.lower().startswith("masks - class"):
            continue
        pngs = sorted([p for p in d.glob("*.png") if p.is_file() and (not p.name.startswith("._"))])
        if CFG_MAX_MASKS_PER_CLASS and len(pngs) > int(CFG_MAX_MASKS_PER_CLASS):
            # random sample to avoid bias to early filenames
            pngs = rng.sample(pngs, int(CFG_MAX_MASKS_PER_CLASS))
            pngs = sorted(pngs)
        groups[d.name] = pngs
    return groups


def compute_baseline(normal_rows: list[dict[str, Any]], features: list[str]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for f in features:
        vals = [float(r.get(f)) for r in normal_rows if r.get(f) is not None and math.isfinite(float(r.get(f)))]
        if not vals:
            stats[f] = {"mean": 0.0, "std": 1.0}
            continue
        arr = np.array(vals, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=0))
        stats[f] = {"mean": mu, "std": (sd if sd > CFG_EPS else 1.0)}
    return stats


def compute_z(row: dict[str, Any], baseline: dict[str, dict[str, float]], features: list[str]) -> list[float]:
    zs: list[float] = []
    for f in features:
        x = float(row.get(f))
        mu = float(baseline[f]["mean"])
        sd = float(baseline[f]["std"])
        z = (x - mu) / (sd + CFG_EPS)
        zs.append(float(z))
    return zs


def compute_dpi_from_z(zs: list[float]) -> tuple[float, float]:
    # RMS of z-scores for scale stability across feature counts
    z2 = [z * z for z in zs]
    D = float(math.sqrt(float(np.mean(z2)))) if z2 else 0.0
    # logistic-like mapping: DPI = 1 / (1 + (D/S)^P)
    s = float(CFG_DPI_SCALE_S)
    p = float(CFG_DPI_POWER_P)
    dpi = float(1.0 / (1.0 + float((D / max(s, CFG_EPS)) ** p)))
    return D, dpi


def save_plots(rows: list[dict[str, Any]], out_dir: Path) -> None:
    # DPI distribution per class (top-k by count)
    by_class: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_class[r["folder"]].append(float(r["DPI"]))

    # choose top 6 classes by count
    top = sorted(by_class.items(), key=lambda kv: len(kv[1]), reverse=True)[:6]

    plt.figure(figsize=(10, 5))
    for name, vals in top:
        vals = [v for v in vals if math.isfinite(v)]
        if not vals:
            continue
        plt.hist(vals, bins=50, alpha=0.35, density=True, label=f"{name} (n={len(vals)})")
    plt.title("DPI 分布（按样本数 Top 类）")
    plt.xlabel("DPI")
    plt.ylabel("Density")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "dpi_hist_top_classes.png", dpi=200)
    plt.close()

    # Normal vs Others
    normals = [float(r["DPI"]) for r in rows if is_normal_folder(str(r["folder"])) and math.isfinite(float(r["DPI"]))]
    others = [float(r["DPI"]) for r in rows if (not is_normal_folder(str(r["folder"]))) and math.isfinite(float(r["DPI"]))]
    plt.figure(figsize=(8, 4))
    plt.hist(normals, bins=60, alpha=0.6, density=True, label=f"Normal (n={len(normals)})")
    plt.hist(others, bins=60, alpha=0.6, density=True, label=f"Others (n={len(others)})")
    plt.title("DPI 分布：Normal vs Others")
    plt.xlabel("DPI")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "dpi_hist_normal_vs_others.png", dpi=200)
    plt.close()


def _folder_to_class(folder: str) -> dict[str, Any]:
    cid, cname = parse_class_from_folder(folder)
    return {"class_id": cid, "class_name": cname}


def save_reference_ranges(rows_for_summary: list[dict[str, Any]], out_dir: Path) -> None:
    """
    输出“参考表”：每类 DPI 的分位数范围（推荐论文引用）。
    """
    import pandas as pd

    df = pd.DataFrame(rows_for_summary)
    if df.empty:
        return

    g = df.groupby("folder")["DPI"]
    # Use agg to guarantee column names (avoid MultiIndex surprises across pandas versions)
    ref = g.agg(
        count="count",
        mean="mean",
        std=lambda s: float(s.std(ddof=0)) if int(s.count()) > 1 else 0.0,
        min="min",
        p05=lambda s: float(s.quantile(0.05)),
        p25=lambda s: float(s.quantile(0.25)),
        p50=lambda s: float(s.quantile(0.50)),
        p75=lambda s: float(s.quantile(0.75)),
        p95=lambda s: float(s.quantile(0.95)),
        max="max",
    ).reset_index()
    # add class_id/name columns
    cls = ref["folder"].apply(_folder_to_class).apply(pd.Series)
    ref = pd.concat([ref, cls], axis=1)
    # reorder
    cols = ["folder", "class_id", "class_name", "count", "mean", "std", "min", "p05", "p25", "p50", "p75", "p95", "max"]
    ref = ref[cols].sort_values("count", ascending=False)

    ref.to_csv(out_dir / "reference_ranges_by_class.csv", index=False, encoding="utf-8")
    (out_dir / "reference_ranges_by_class.json").write_text(
        json.dumps(ref.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def main() -> int:
    project_root = PROJECT_ROOT
    data_root = project_root / CFG_DATA_ROOT
    if not data_root.exists():
        raise SystemExit(f"data_root not found: {data_root}")

    out_root = project_root / CFG_OUTPUTS_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / time.strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    groups = iter_mask_paths(data_root)
    if not groups:
        raise SystemExit(f"No class folders found under: {data_root}")

    # 1) baseline from normal folders
    normal_rows: list[dict[str, Any]] = []
    for folder, paths in groups.items():
        if not is_normal_folder(folder):
            continue
        cap = int(CFG_MAX_NORMAL_FOR_BASELINE) if int(CFG_MAX_NORMAL_FOR_BASELINE) > 0 else 0
        use_paths = paths[:cap] if cap and len(paths) > cap else paths
        for p in use_paths:
            r = build_row(p)
            if r is None:
                continue
            normal_rows.append(row_to_dict(r))

    if not normal_rows:
        raise SystemExit(
            "未找到 Normal 基线样本。请检查 CFG_NORMAL_FOLDER_KEYWORDS 是否能匹配你的 Normal mask 文件夹名。"
        )

    baseline = compute_baseline(normal_rows, CFG_DPI_FEATURES)
    baseline_payload = {
        "normal_folder_keywords": CFG_NORMAL_FOLDER_KEYWORDS,
        "dpi_features": CFG_DPI_FEATURES,
        "formula": {"D": "sqrt(mean(z^2))", "DPI": "1/(1+(D/S)^P)", "z": "(x-mu)/sigma"},
        "mapping": {"S": float(CFG_DPI_SCALE_S), "P": float(CFG_DPI_POWER_P)},
        "counts": {"normal_used": len(normal_rows)},
        "baseline": baseline,
    }
    (run_dir / "baseline.json").write_text(json.dumps(baseline_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) process all masks and write CSV
    out_csv = run_dir / "features_with_dpi.csv"
    fieldnames = [
        "path",
        "folder",
        "class_id",
        "class_name",
        "slide_id",
        "height",
        "width",
        "area",
        "perimeter",
        "equiv_diameter",
        "major_axis",
        "minor_axis",
        "aspect_ratio",
        "eccentricity",
        "solidity",
        "extent",
        "circularity",
        "compactness",
        "D",
        "DPI",
    ] + [f"z_{f}" for f in CFG_DPI_FEATURES]

    rows_for_summary: list[dict[str, Any]] = []
    total_seen = 0
    total_written = 0
    total_failed = 0

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for folder, paths in groups.items():
            for p in paths:
                total_seen += 1
                r = build_row(p)
                if r is None:
                    total_failed += 1
                    continue
                d = row_to_dict(r)
                zs = compute_z(d, baseline, CFG_DPI_FEATURES)
                D, dpi = compute_dpi_from_z(zs)
                d["D"] = float(D)
                d["DPI"] = float(dpi)
                for fi, z in zip(CFG_DPI_FEATURES, zs):
                    d[f"z_{fi}"] = float(z)
                w.writerow({k: d.get(k) for k in fieldnames})
                rows_for_summary.append({"folder": d["folder"], "DPI": d["DPI"]})
                total_written += 1

                if total_written % 5000 == 0:
                    print(f"[shape] wrote {total_written} rows (seen={total_seen}, failed={total_failed})")

    # 3) summary by class
    import pandas as pd

    df = pd.DataFrame(rows_for_summary)
    summary = (
        df.groupby("folder")["DPI"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .sort_values("count", ascending=False)
        .reset_index()
    )
    summary.to_csv(run_dir / "summary_by_class.csv", index=False, encoding="utf-8")

    # 4) plots
    save_plots([{"folder": r["folder"], "DPI": r["DPI"]} for r in rows_for_summary], run_dir)
    save_reference_ranges([{"folder": r["folder"], "DPI": r["DPI"]} for r in rows_for_summary], run_dir)

    meta = {
        "data_root": data_root.as_posix(),
        "outputs_dir": run_dir.as_posix(),
        "counts": {"seen": total_seen, "written": total_written, "failed": total_failed},
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("done.")
    print("wrote:", str(run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

