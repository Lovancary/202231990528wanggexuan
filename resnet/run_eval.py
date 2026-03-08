from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import sys


# =========================
# 配置区（无参运行时生效）
# 直接运行：python resnet/run_eval.py
# =========================
# 选择评估哪个集合：test / val / both
CFG_EVAL_SPLIT = "test"

# 选择评估使用的模型：
# - "latest": 自动找 resnet/outputs/run_*/best.pth 最近的一个
# - 或者填一个相对路径，例如 "resnet/outputs/run_20260223_102052/best.pth"
CFG_CKPT = "latest"

CFG_BATCH_SIZE = 128
CFG_NUM_WORKERS = 4

# 输出目录（空字符串表示输出到 ckpt 同目录下 eval_val/eval_test）
CFG_OUT_DIR = ""


def find_latest_best(outputs_dir: Path) -> Path | None:
    if not outputs_dir.exists():
        return None
    bests = sorted(outputs_dir.glob("run_*/best.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    return bests[0] if bests else None


def resolve_split_csvs(project_root: Path, ckpt_path: Path) -> tuple[Path, Path]:
    """
    Prefer the split snapshot saved alongside the checkpoint:
      <run_dir>/splits_used/{val.csv,test.csv}
    Fallback:
      resnet/splits/{val.csv,test.csv}
    """
    run_dir = ckpt_path.parent
    snap_dir = run_dir / "splits_used"
    snap_val = snap_dir / "val.csv"
    snap_test = snap_dir / "test.csv"
    if snap_val.exists() and snap_test.exists():
        return snap_val, snap_test

    # If we have config.json but no snapshot, try to infer test.csv next to val.csv path
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        try:
            import json

            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            val_csv = Path(cfg.get("val_csv", ""))
            if val_csv.exists():
                test_csv = val_csv.parent / "test.csv"
                if test_csv.exists():
                    return val_csv, test_csv
        except Exception:
            pass

    return (
        project_root / "resnet" / "splits" / "val.csv",
        project_root / "resnet" / "splits" / "test.csv",
    )


def run_one(eval_py: Path, python_exe: str, project_root: Path, ckpt: Path, csv_path: Path, out_dir: Path, batch_size: int, num_workers: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_exe,
        str(eval_py),
        "--ckpt",
        str(ckpt),
        "--csv",
        str(csv_path),
        "--out-dir",
        str(out_dir),
        "--batch-size",
        str(batch_size),
        "--num-workers",
        str(num_workers),
    ]
    print("Run:", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(project_root)).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="ResNet 一键评估（默认同时评估 val + test，并输出混淆矩阵等文件）")
    ap.add_argument("--ckpt", default="", help="best.pth 路径；不填则自动用最新一次训练的 best.pth")
    ap.add_argument(
        "--split",
        choices=["test", "val", "both"],
        default="both",
        help="评估哪个集合：test / val / both（默认 both）",
    )
    ap.add_argument(
        "--out-dir",
        default="",
        help="输出目录；不填则输出到 ckpt 同目录下的 eval_val / eval_test 子目录",
    )
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)

    def args_from_config() -> list[str]:
        args_list: list[str] = [
            "--split",
            str(CFG_EVAL_SPLIT),
            "--batch-size",
            str(CFG_BATCH_SIZE),
            "--num-workers",
            str(CFG_NUM_WORKERS),
        ]
        if CFG_OUT_DIR:
            args_list += ["--out-dir", str(CFG_OUT_DIR)]
        if CFG_CKPT and CFG_CKPT != "latest":
            args_list += ["--ckpt", str(CFG_CKPT)]
        return args_list

    args = ap.parse_args(args_from_config() if len(sys.argv) == 1 else None)

    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = project_root / "resnet" / "outputs"
    if args.ckpt:
        ckpt = Path(args.ckpt)
        if not ckpt.is_absolute():
            ckpt = project_root / ckpt
    else:
        ckpt = find_latest_best(outputs_dir) or Path()
    if not ckpt or not ckpt.exists():
        raise SystemExit(f"找不到 best.pth。请先训练，或用 --ckpt 指定。输出目录: {outputs_dir}")

    eval_py = project_root / "resnet" / "scripts" / "eval_resnet.py"
    python_exe = str(Path(__import__("sys").executable))

    # Resolve outputs
    base_out = (project_root / args.out_dir) if args.out_dir else ckpt.parent

    val_csv_default, test_csv_default = resolve_split_csvs(project_root, ckpt)

    # Run selected splits
    tasks: list[tuple[str, Path, Path]] = []
    if args.split in ("val", "both"):
        tasks.append(("val", val_csv_default, base_out / "eval_val"))
    if args.split in ("test", "both"):
        tasks.append(("test", test_csv_default, base_out / "eval_test"))

    for name, csv_path, out_dir in tasks:
        if not csv_path.exists():
            raise SystemExit(f"找不到 {name} csv: {csv_path}")
        rc = run_one(
            eval_py=eval_py,
            python_exe=python_exe,
            project_root=project_root,
            ckpt=ckpt,
            csv_path=csv_path,
            out_dir=out_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        if rc != 0:
            return rc

    print("done. ckpt:", ckpt)
    print("outputs:", base_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

