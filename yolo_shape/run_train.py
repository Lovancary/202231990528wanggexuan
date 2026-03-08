from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


# =========================
# 配置区（无参运行时生效）
# 直接运行：python yolo_shape/run_train.py
# =========================

# 原始数据集目录（Roboflow 导出，位于 yolo_shape/data）
CFG_SRC_ROOT = "yolo_shape/data"

# 转换/划分后的输出数据集目录（不会修改原始数据）
CFG_OUT_DATASET = "yolo_shape/datasets/rbc_deform_v1"

# 训练集旋转扩增（只对 train 生效；val/test 不旋转）
CFG_AUG_ROTATIONS_CCW = "0,90,180,270"

# 划分比例（按图像划分）
CFG_SEED = 42
CFG_TRAIN_RATIO = 0.8
CFG_VAL_RATIO = 0.1
CFG_MIN_VAL_IMAGES = 3
CFG_MIN_TEST_IMAGES = 3

# 训练参数
CFG_MODEL = "yolov8s.pt"
CFG_EPOCHS = 100
CFG_IMGSZ = 640
CFG_BATCH = 8
CFG_DEVICE = 0  # GPU: 0；CPU: "cpu"
CFG_WORKERS = 4

# 输出目录
CFG_OUTPUTS_DIR = "yolo_shape/outputs"


def run(cmd: list[str], cwd: Path) -> int:
    print("Run:", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd)).returncode


def args_from_config() -> list[str]:
    return [
        "--src-root",
        CFG_SRC_ROOT,
        "--out-dataset",
        CFG_OUT_DATASET,
        "--augment-rotations",
        str(CFG_AUG_ROTATIONS_CCW),
        "--seed",
        str(CFG_SEED),
        "--train-ratio",
        str(CFG_TRAIN_RATIO),
        "--val-ratio",
        str(CFG_VAL_RATIO),
        "--min-val-images",
        str(CFG_MIN_VAL_IMAGES),
        "--min-test-images",
        str(CFG_MIN_TEST_IMAGES),
        "--model",
        str(CFG_MODEL),
        "--epochs",
        str(CFG_EPOCHS),
        "--imgsz",
        str(CFG_IMGSZ),
        "--batch",
        str(CFG_BATCH),
        "--device",
        str(CFG_DEVICE),
        "--workers",
        str(CFG_WORKERS),
        "--outputs-dir",
        str(CFG_OUTPUTS_DIR),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="多细胞可变形能力检测（YOLOv8，2类）：一键训练")
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out-dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--min-val-images", type=int, default=3)
    ap.add_argument("--min-test-images", type=int, default=3)
    ap.add_argument("--augment-rotations", default="0,90,180,270")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--outputs-dir", default="yolo_shape/outputs")
    args = ap.parse_args(args_from_config() if len(sys.argv) == 1 else None)

    project_root = Path(__file__).resolve().parents[1]
    src_root = project_root / args.src_root
    out_dataset = project_root / args.out_dataset
    outputs_dir = project_root / args.outputs_dir
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1) Prepare dataset splits + data.yaml
    prep_py = project_root / "yolo_shape" / "scripts" / "prepare_yolo_shape_dataset.py"
    # use src data.yaml names if present
    src_yaml = src_root / "data.yaml"
    cmd_prep = [
        sys.executable,
        str(prep_py),
        "--src-root",
        str(src_root),
        "--out-root",
        str(out_dataset),
        "--augment-rotations",
        str(args.augment_rotations),
        "--seed",
        str(args.seed),
        "--train-ratio",
        str(args.train_ratio),
        "--val-ratio",
        str(args.val_ratio),
        "--min-val-images",
        str(args.min_val_images),
        "--min-test-images",
        str(args.min_test_images),
    ]
    if src_yaml.exists():
        cmd_prep += ["--names-yaml", str(src_yaml)]
    rc = run(cmd_prep, cwd=project_root)
    if rc != 0:
        return rc

    data_yaml = out_dataset / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")

    # 2) Train YOLO
    train_run_dir = outputs_dir / time.strftime("run_%Y%m%d_%H%M%S")
    train_run_dir.mkdir(parents=True, exist_ok=True)

    code = (
        "from ultralytics import YOLO\n"
        f"model=YOLO(r'''{args.model}''')\n"
        "model.train("
        f"data=r'''{data_yaml}''',"
        f"epochs={args.epochs},imgsz={args.imgsz},batch={args.batch},device=r'''{args.device}''',"
        f"workers={args.workers},project=r'''{train_run_dir}''',name='train',exist_ok=True)\n"
    )
    return run([sys.executable, "-c", code], cwd=project_root)


if __name__ == "__main__":
    raise SystemExit(main())

