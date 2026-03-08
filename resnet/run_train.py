from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from random import Random
import sys


# =========================
# 配置区（无参运行时生效）
# 直接运行：python resnet/run_train.py
# =========================
CFG_MODE = "standard_full"
# 可选：
# - "standard_full": 全量图片 -> 正常 train/val/test（不泄漏）-> 训练时均匀采样（balanced sampler）
# - "per_class": 训练集每类抽 N 张（不足会自动重分割到 resnet/splits/）
# - "all_data_train": 全量训练 + 从训练池抽 val/test（泄漏，仅看效果）
# - "custom_csv": 使用下方 CFG_TRAIN_CSV/CFG_VAL_CSV 直接训练

CFG_EPOCHS = 10
CFG_BATCH_SIZE = 64
CFG_NUM_WORKERS = 4
CFG_BACKBONE = "resnet18"  # resnet18 / resnet34 / resnet50

# per_class 模式
CFG_PER_CLASS = 3000

# standard_full / per_class 模式下的分割比例（按 Slide 分组）
CFG_SEED = 42
CFG_TRAIN_RATIO = 0.9
CFG_VAL_RATIO = 0.05
CFG_TEST_RATIO = 0.05
CFG_SCAN_CAP_PER_CLASS = 0  # 0=全量扫描

# all_data_train 模式（泄漏评估用）
CFG_LEAKY_VAL_PER_CLASS = 500
CFG_LEAKY_TEST_PER_CLASS = 500

# custom_csv 模式
CFG_TRAIN_CSV = "resnet/splits/train.csv"
CFG_VAL_CSV = "resnet/splits/val.csv"


def count_min_per_class(csv_path: Path) -> int:
    counts: dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y = row.get("label", "")
            if not y:
                continue
            counts[y] = counts.get(y, 0) + 1
    return min(counts.values()) if counts else 0


def run(cmd: list[str], cwd: Path) -> int:
    print("Run:", " ".join(cmd))
    return subprocess.run(cmd, cwd=os.fspath(cwd)).returncode


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip().strip("\"'").strip()


def build_all_train_and_leaky_eval(
    project_root: Path,
    out_dir: Path,
    val_per_class: int,
    test_per_class: int,
    seed: int,
) -> tuple[Path, Path]:
    """
    Create:
      - out_dir/train.csv  (ALL samples; used for training)
      - out_dir/val.csv    (subset sampled from train.csv; used only for monitoring)
      - out_dir/test.csv   (subset sampled from train.csv; used for quick "effect" check)

    NOTE: val/test are NOT held-out (they are contained in train.csv). Metrics will be optimistic.
    Returns (train_csv_path, val_csv_path).
    """
    resnet_data_path_file = project_root / "resnet" / "resnet_data_path.txt"
    data_root = Path(read_text(resnet_data_path_file))
    if not data_root.exists():
        raise SystemExit(f"dataset not found: {data_root}")

    # list all samples
    classes = sorted([p.name for p in data_root.iterdir() if p.is_dir()])
    by_cls: dict[str, list[str]] = {}
    for cls in classes:
        cdir = data_root / cls
        files = [str(p) for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        by_cls[cls] = files
        if not files:
            raise SystemExit(f"class has no images: {cdir}")

    # training CSV = all images
    out_dir.mkdir(parents=True, exist_ok=True)
    train_csv = out_dir / "train.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "label"])
        for cls in classes:
            for p in by_cls[cls]:
                w.writerow([p, cls])

    rng = Random(seed)
    # sample val/test from the training pool, without overlap between val and test
    val_rows: list[tuple[str, str]] = []
    test_rows: list[tuple[str, str]] = []
    for cls in classes:
        items = by_cls[cls][:]
        rng.shuffle(items)
        k_val = min(val_per_class, len(items))
        k_test = min(test_per_class, max(0, len(items) - k_val))
        val_items = items[:k_val]
        test_items = items[k_val : k_val + k_test]
        val_rows.extend([(p, cls) for p in val_items])
        test_rows.extend([(p, cls) for p in test_items])

    val_csv = out_dir / "val.csv"
    test_csv = out_dir / "test.csv"
    for path, rows in [(val_csv, val_rows), (test_csv, test_rows)]:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerows(rows)

    # print quick summary
    def summarize(rows: list[tuple[str, str]]) -> tuple[int, int]:
        c = defaultdict(int)
        for _p, y in rows:
            c[y] += 1
        return sum(c.values()), (min(c.values()) if c else 0)

    total_val, min_val = summarize(val_rows)
    total_test, min_test = summarize(test_rows)
    print(f"all-data train.csv written: {train_csv}")
    print(f"leaky val.csv: total={total_val}, per_class(min)={min_val} -> {val_csv}")
    print(f"leaky test.csv: total={total_test}, per_class(min)={min_test} -> {test_csv}")
    return train_csv, val_csv


def main() -> int:
    ap = argparse.ArgumentParser(description="ResNet 单红细胞分类：一键训练启动器")

    ap.add_argument("--train-csv", default="resnet/splits/train.csv")
    ap.add_argument("--val-csv", default="resnet/splits/val.csv")
    ap.add_argument("--out-dir", default="resnet/outputs")

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--backbone", choices=["resnet18", "resnet34", "resnet50"], default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-amp", action="store_true")

    # Leaky evaluation mode: train on ALL data, but sample val/test from the same pool for quick "effect" check.
    ap.add_argument(
        "--all-data-train",
        action="store_true",
        help="Train on ALL images under resnet/data/Resnet_Data. (val/test will be sampled from the training pool; optimistic.)",
    )
    ap.add_argument("--leaky-val-per-class", type=int, default=500, help="When --all-data-train: samples per class for val.csv")
    ap.add_argument("--leaky-test-per-class", type=int, default=500, help="When --all-data-train: samples per class for test.csv")

    # Standard full-data mode: generate normal train/val/test using ALL images, and train with uniform sampling.
    ap.add_argument(
        "--standard-full",
        action="store_true",
        help="Generate standard splits from ALL images (no leakage) and train using --balanced-sampler.",
    )

    # Optional: create a smaller balanced train csv on-the-fly
    ap.add_argument(
        "--per-class",
        type=int,
        default=0,
        help=(
            "If >0, generate resnet/splits/train_<N>.csv with N samples per class and train on it. "
            "If current train.csv has fewer than N per class, it will auto-regenerate splits (still grouped by slide) "
            "into resnet/splits/ and then create the subset."
        ),
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tries", type=int, default=25, help="Auto-regenerate splits tries when per-class is too large.")
    ap.add_argument("--train-ratio", type=float, default=0.9, help="Used when auto-regenerating splits.")
    ap.add_argument("--val-ratio", type=float, default=0.05, help="Used when auto-regenerating splits.")
    ap.add_argument("--test-ratio", type=float, default=0.05, help="Used when auto-regenerating splits.")
    ap.add_argument(
        "--scan-cap-per-class",
        type=int,
        default=0,
        help="Pass-through to prepare_resnet_splits.py. 0 means scan all images per class.",
    )

    def args_from_config() -> list[str]:
        args_list: list[str] = [
            "--epochs",
            str(CFG_EPOCHS),
            "--batch-size",
            str(CFG_BATCH_SIZE),
            "--num-workers",
            str(CFG_NUM_WORKERS),
            "--backbone",
            str(CFG_BACKBONE),
            "--seed",
            str(CFG_SEED),
            "--train-ratio",
            str(CFG_TRAIN_RATIO),
            "--val-ratio",
            str(CFG_VAL_RATIO),
            "--test-ratio",
            str(CFG_TEST_RATIO),
            "--scan-cap-per-class",
            str(CFG_SCAN_CAP_PER_CLASS),
        ]

        if CFG_MODE == "standard_full":
            args_list.insert(0, "--standard-full")
        elif CFG_MODE == "per_class":
            args_list += ["--per-class", str(CFG_PER_CLASS)]
        elif CFG_MODE == "all_data_train":
            args_list.insert(0, "--all-data-train")
            args_list += [
                "--leaky-val-per-class",
                str(CFG_LEAKY_VAL_PER_CLASS),
                "--leaky-test-per-class",
                str(CFG_LEAKY_TEST_PER_CLASS),
            ]
        elif CFG_MODE == "custom_csv":
            args_list += ["--train-csv", CFG_TRAIN_CSV, "--val-csv", CFG_VAL_CSV]
        else:
            raise SystemExit(f"Unknown CFG_MODE: {CFG_MODE}")
        return args_list

    # 无参运行时使用配置区；有参则按命令行参数
    args = ap.parse_args(args_from_config() if len(sys.argv) == 1 else None)

    project_root = Path(__file__).resolve().parents[1]
    train_csv = project_root / args.train_csv
    val_csv = project_root / args.val_csv
    out_dir = project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    python_exe = os.fspath(Path(os.sys.executable))

    if args.all_data_train:
        if args.per_class and args.per_class > 0:
            raise SystemExit("--all-data-train cannot be combined with --per-class")
        if args.standard_full:
            raise SystemExit("--all-data-train cannot be combined with --standard-full")
        # Put prepared splits under outputs so it doesn't overwrite resnet/splits/
        prep_dir = out_dir / "_prepared_splits" / time.strftime("all_data_%Y%m%d_%H%M%S")
        train_csv, val_csv = build_all_train_and_leaky_eval(
            project_root=project_root,
            out_dir=prep_dir,
            val_per_class=args.leaky_val_per_class,
            test_per_class=args.leaky_test_per_class,
            seed=args.seed,
        )
    else:
        if not train_csv.exists():
            raise SystemExit(f"train csv not found: {train_csv}")
        if not val_csv.exists():
            raise SystemExit(f"val csv not found: {val_csv}")

    # Standard full-data: regenerate resnet/splits using ALL images (no downsampling) before any per-class subset.
    if args.standard_full:
        if args.per_class and args.per_class > 0:
            raise SystemExit("--standard-full cannot be combined with --per-class")
        splits_dir = project_root / "resnet" / "splits"
        prepare_py = project_root / "resnet" / "scripts" / "prepare_resnet_splits.py"
        data_path_file = project_root / "resnet" / "resnet_data_path.txt"
        cmd_prepare = [
            python_exe,
            os.fspath(prepare_py),
            "--resnet-data-path-file",
            os.fspath(data_path_file),
            "--out-dir",
            os.fspath(splits_dir),
            "--seed",
            str(args.seed),
            "--train-ratio",
            str(args.train_ratio),
            "--val-ratio",
            str(args.val_ratio),
            "--test-ratio",
            str(args.test_ratio),
            "--scan-cap-per-class",
            "0",
            "--no-balance-train",
        ]
        rc = run(cmd_prepare, cwd=project_root)
        if rc != 0:
            return rc
        train_csv = splits_dir / "train.csv"
        val_csv = splits_dir / "val.csv"

    # If requested, generate a smaller train csv (and auto-regenerate splits if needed)
    if args.per_class and args.per_class > 0:
        splits_dir = project_root / "resnet" / "splits"
        subset_csv = splits_dir / f"train_{args.per_class}.csv"
        subset_csv.parent.mkdir(parents=True, exist_ok=True)

        # If current train has insufficient samples per class, regenerate splits in-place.
        min_cnt = count_min_per_class(train_csv)
        if min_cnt < args.per_class:
            prepare_py = project_root / "resnet" / "scripts" / "prepare_resnet_splits.py"
            data_path_file = project_root / "resnet" / "resnet_data_path.txt"

            ratio_candidates = [
                (args.train_ratio, args.val_ratio, args.test_ratio),
                (0.92, 0.04, 0.04),
                (0.94, 0.03, 0.03),
            ]

            ok = False
            for tr, vr, te in ratio_candidates:
                for i in range(args.max_tries):
                    seed = args.seed + i
                    cmd_prepare = [
                        python_exe,
                        os.fspath(prepare_py),
                        "--resnet-data-path-file",
                        os.fspath(data_path_file),
                        "--out-dir",
                        os.fspath(splits_dir),
                        "--seed",
                        str(seed),
                        "--train-ratio",
                        str(tr),
                        "--val-ratio",
                        str(vr),
                        "--test-ratio",
                        str(te),
                        "--scan-cap-per-class",
                        str(args.scan_cap_per_class),
                        "--no-balance-train",
                    ]
                    rc = run(cmd_prepare, cwd=project_root)
                    if rc != 0:
                        continue

                    # refresh pointers
                    train_csv = splits_dir / "train.csv"
                    val_csv = splits_dir / "val.csv"
                    min_cnt = count_min_per_class(train_csv)
                    print(f"train min per-class = {min_cnt} (seed={seed}, ratios={tr}/{vr}/{te})")
                    if min_cnt >= args.per_class:
                        ok = True
                        break
                if ok:
                    break

            if not ok:
                raise SystemExit(
                    f"当前 train.csv 每类最少只有 {min_cnt}，无法生成每类 {args.per_class} 的训练集。\n"
                    f"你可以：降低 --per-class，或增大 --max-tries，或提高 --train-ratio（同时降低 val/test），或确保 --scan-cap-per-class=0 扫全量。"
                )

        make_subset_py = project_root / "resnet" / "scripts" / "make_train_subset.py"
        cmd_subset = [
            python_exe,
            os.fspath(make_subset_py),
            "--in-train-csv",
            os.fspath(train_csv),
            "--out-train-csv",
            os.fspath(subset_csv),
            "--per-class",
            str(args.per_class),
            "--seed",
            str(args.seed),
        ]
        rc = run(cmd_subset, cwd=project_root)
        if rc != 0:
            return rc
        train_csv = subset_csv

    train_py = project_root / "resnet" / "scripts" / "train_resnet.py"
    cmd = [
        python_exe,
        os.fspath(train_py),
        "--train-csv",
        os.fspath(train_csv),
        "--val-csv",
        os.fspath(val_csv),
        "--out-dir",
        os.fspath(out_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--img-size",
        str(args.img_size),
        "--backbone",
        args.backbone,
    ]
    if args.standard_full:
        cmd.append("--balanced-sampler")
    if args.no_pretrained:
        cmd.append("--no-pretrained")
    if args.no_amp:
        cmd.append("--no-amp")

    print("Run train:", " ".join(cmd))
    p = subprocess.run(cmd, cwd=os.fspath(project_root))
    return p.returncode


if __name__ == "__main__":
    raise SystemExit(main())

