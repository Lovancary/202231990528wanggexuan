from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


# =========================
# 配置区（无参运行时生效）
# 直接运行：python yolo_Multiple/run_train.py
# =========================

# 模式：
# - "two_stage_b1": YOLO(单类RBC检测) + ResNet(12类分类patch)
# - "yolo_only":    只训练 YOLO（按当前 CFG_*）
CFG_MODE = "two_stage_b1"

# two_stage_b1 的阶段控制：
# - "all":      先训练检测 YOLO，再训练分类 ResNet
# - "det_only": 只做检测 YOLO（不训练分类）
# - "cls_only": 只训练分类 ResNet（复用现有 out_dataset_rbc 的 splits.csv，不重训 YOLO）
CFG_B1_STAGE = "all"

# 原始数据集根目录
CFG_SRC_ROOT = "yolo_Multiple/data/Chula-RBC-12-Dataset-1.0"

# 数据划分：标准互斥 train/val/test
CFG_DATA_PROFILE = "standard"

# 转换输出目录（会生成 images/labels/data.yaml + splits.csv）
# two_stage_b1 会自动改为单类RBC数据集输出目录（见 CFG_OUT_DATASET_RBC）
CFG_OUT_DATASET = "yolo_Multiple/datasets/chula_rbc12_yolo_box50"
CFG_OUT_DATASET_RBC = "yolo_Multiple/datasets/chula_rbc_detect_rbc_box50"

# 点 -> bbox 的固定框大小（像素）
CFG_BOX_SIZE_PX = 50

# 划分比例（按图像划分，不按细胞）
CFG_SEED = 42
CFG_TRAIN_RATIO = 0.8
CFG_VAL_RATIO = 0.1

# 训练参数
# 更强的模型通常能显著降低漏检（召回更好），但训练更慢、占显存更高
CFG_MODEL = "yolov8s.pt"  # 如果本地没有，会尝试下载；可改成本地路径
CFG_EPOCHS = 100
CFG_IMGSZ = 640
# 3060 Laptop 6GB 下，yolov8s + imgsz=640 建议先保守一点，避免 OOM（不够快再逐步加大）
CFG_BATCH = 8
CFG_DEVICE = 0  # GPU: 0；CPU: "cpu"
CFG_WORKERS = 4

# 输出目录
CFG_OUTPUTS_DIR = "yolo_Multiple/outputs"

# =========================
# 分类（ResNet patch）配置（two_stage_b1 生效）
# =========================
CFG_CLS_PATCH_SIZE_PX = 128
CFG_CLS_BACKBONE = "resnet18"
CFG_CLS_EPOCHS = 10
CFG_CLS_BATCH = 64
CFG_CLS_LR = 3e-4
CFG_CLS_WORKERS = 4
CFG_CLS_OUTPUTS_DIR = "yolo_Multiple/cls_outputs"
CFG_CLS_CSV_DIR = "yolo_Multiple/cls_splits/chula_points_csv"


def run(cmd: list[str], cwd: Path) -> int:
    print("Run:", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd)).returncode


def args_from_config() -> list[str]:
    return [
        "--mode",
        CFG_MODE,
        "--b1-stage",
        CFG_B1_STAGE,
        "--src-root",
        CFG_SRC_ROOT,
        "--out-dataset",
        CFG_OUT_DATASET,
        "--out-dataset-rbc",
        CFG_OUT_DATASET_RBC,
        "--box",
        str(CFG_BOX_SIZE_PX),
        "--seed",
        str(CFG_SEED),
        "--train-ratio",
        str(CFG_TRAIN_RATIO),
        "--val-ratio",
        str(CFG_VAL_RATIO),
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
        "--cls-patch-size",
        str(CFG_CLS_PATCH_SIZE_PX),
        "--cls-backbone",
        str(CFG_CLS_BACKBONE),
        "--cls-epochs",
        str(CFG_CLS_EPOCHS),
        "--cls-batch",
        str(CFG_CLS_BATCH),
        "--cls-lr",
        str(CFG_CLS_LR),
        "--cls-workers",
        str(CFG_CLS_WORKERS),
        "--cls-outputs-dir",
        str(CFG_CLS_OUTPUTS_DIR),
        "--cls-csv-dir",
        str(CFG_CLS_CSV_DIR),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="多红细胞识别：一键训练（支持 two-stage B1）")
    ap.add_argument("--mode", default="two_stage_b1", choices=["two_stage_b1", "yolo_only"])
    ap.add_argument("--b1-stage", default="all", choices=["all", "det_only", "cls_only"])
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out-dataset", required=True)
    ap.add_argument("--out-dataset-rbc", required=True)
    ap.add_argument("--box", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)

    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--outputs-dir", default="yolo_Multiple/outputs")

    ap.add_argument("--cls-patch-size", type=int, default=128)
    ap.add_argument("--cls-backbone", default="resnet18")
    ap.add_argument("--cls-epochs", type=int, default=10)
    ap.add_argument("--cls-batch", type=int, default=64)
    ap.add_argument("--cls-lr", type=float, default=3e-4)
    ap.add_argument("--cls-workers", type=int, default=4)
    ap.add_argument("--cls-outputs-dir", default="yolo_Multiple/cls_outputs")
    ap.add_argument("--cls-csv-dir", default="yolo_Multiple/cls_splits/chula_points_csv")

    args = ap.parse_args(args_from_config() if len(sys.argv) == 1 else None)

    project_root = Path(__file__).resolve().parents[1]
    src_root = project_root / args.src_root
    out_dataset = project_root / args.out_dataset
    out_dataset_rbc = project_root / args.out_dataset_rbc
    outputs_dir = project_root / args.outputs_dir
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in {"yolo_only", "two_stage_b1"}:
        need_det = (args.mode == "yolo_only") or (args.b1_stage in {"all", "det_only"})
        need_cls = (args.mode == "two_stage_b1") and (args.b1_stage in {"all", "cls_only"})

        # 1) Convert to YOLO dataset (single-class RBC for two-stage)
        convert_py = project_root / "yolo_Multiple" / "scripts" / "convert_chula_points_to_yolo.py"
        out_for_yolo = out_dataset_rbc if args.mode == "two_stage_b1" else out_dataset

        # cls_only 也需要 splits.csv；如果不存在就先做一次转换（但不训练 YOLO）
        must_convert = need_det or need_cls
        if must_convert:
            cmd_convert = [
                sys.executable,
                str(convert_py),
                "--src-root",
                str(src_root),
                "--out-root",
                str(out_for_yolo),
                "--box",
                str(args.box),
                "--seed",
                str(args.seed),
                "--train-ratio",
                str(args.train_ratio),
                "--val-ratio",
                str(args.val_ratio),
            ]
            if args.mode == "two_stage_b1":
                cmd_convert.append("--single-class")
            rc = run(cmd_convert, cwd=project_root)
            if rc != 0:
                return rc

        data_yaml = out_for_yolo / "data.yaml"
        if (need_det or need_cls) and (not data_yaml.exists()):
            raise SystemExit(f"data.yaml not found: {data_yaml}")

        # 2) Train with Ultralytics YOLO
        if need_det:
            train_run_dir = outputs_dir / time.strftime("run_%Y%m%d_%H%M%S")
            train_run_dir.mkdir(parents=True, exist_ok=True)

            # We run ultralytics from a small inline snippet to avoid requiring extra files.
            code = (
                "from ultralytics import YOLO\n"
                f"model=YOLO(r'''{args.model}''')\n"
                "model.train("
                f"data=r'''{data_yaml}''',"
                f"epochs={args.epochs},imgsz={args.imgsz},batch={args.batch},device=r'''{args.device}''',"
                f"workers={args.workers},project=r'''{train_run_dir}''',name='train',exist_ok=True)\n"
            )
            cmd_train = [sys.executable, "-c", code]
            rc = run(cmd_train, cwd=project_root)
            if rc != 0:
                return rc

    if args.mode == "two_stage_b1":
        if args.b1_stage == "det_only":
            return 0

        # 3) Build classification CSVs from original points (aligned to YOLO RBC dataset splits)
        cls_csv_dir = project_root / args.cls_csv_dir
        cls_outputs_dir = project_root / args.cls_outputs_dir
        cls_outputs_dir.mkdir(parents=True, exist_ok=True)

        build_csv_py = project_root / "yolo_Multiple" / "scripts" / "build_cls_csv_from_points.py"
        cmd_build_csv = [
            sys.executable,
            str(build_csv_py),
            "--src-root",
            str(src_root),
            "--yolo-dataset-out",
            str(out_dataset_rbc),
            "--out-dir",
            str(cls_csv_dir),
        ]
        rc = run(cmd_build_csv, cwd=project_root)
        if rc != 0:
            return rc

        # 4) Train classifier (ResNet on patches)
        cls_run_dir = cls_outputs_dir / time.strftime("run_%Y%m%d_%H%M%S")
        cls_run_dir.mkdir(parents=True, exist_ok=True)
        cls_train_py = project_root / "yolo_Multiple" / "scripts" / "train_patch_resnet.py"
        cmd_cls_train = [
            sys.executable,
            str(cls_train_py),
            "--train-csv",
            str((cls_csv_dir / "train.csv")),
            "--val-csv",
            str((cls_csv_dir / "val.csv")),
            "--out-dir",
            str(cls_run_dir),
            "--backbone",
            str(args.cls_backbone),
            "--epochs",
            str(args.cls_epochs),
            "--batch-size",
            str(args.cls_batch),
            "--lr",
            str(args.cls_lr),
            "--num-workers",
            str(args.cls_workers),
            "--seed",
            str(args.seed),
            "--patch-size-px",
            str(args.cls_patch_size),
        ]
        rc = run(cmd_cls_train, cwd=project_root)
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

