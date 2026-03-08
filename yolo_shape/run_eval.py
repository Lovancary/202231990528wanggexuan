from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


# =========================
# 配置区（无参运行时生效）
# 直接运行：python yolo_shape/run_eval.py
# =========================

CFG_DATASET_DIR = "yolo_shape/datasets/rbc_deform_v1"
CFG_WEIGHTS = "latest"  # "latest" or a path to *.pt
CFG_SPLIT = "val"  # val / test
CFG_IMG_SIZE = 640
CFG_DEVICE = 0

# 把 Ultralytics 的评估输出收敛到 yolo_shape 目录下
CFG_DET_EVAL_DIR = "yolo_shape/det_eval"


def find_latest_weights(outputs_dir: Path) -> Path | None:
    bests = sorted(outputs_dir.glob("run_*/train/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return bests[0] if bests else None


def args_from_config() -> list[str]:
    return [
        "--dataset-dir",
        CFG_DATASET_DIR,
        "--weights",
        CFG_WEIGHTS,
        "--split",
        CFG_SPLIT,
        "--imgsz",
        str(CFG_IMG_SIZE),
        "--device",
        str(CFG_DEVICE),
        "--det-eval-dir",
        CFG_DET_EVAL_DIR,
    ]


def run(cmd: list[str], cwd: Path) -> int:
    print("Run:", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd)).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO 形变能力（2类）：一键评估（ultralytics val）")
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--weights", default="latest")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--det-eval-dir", default="yolo_shape/det_eval")
    args = ap.parse_args(args_from_config() if len(sys.argv) == 1 else None)

    project_root = Path(__file__).resolve().parents[1]
    dataset_dir = project_root / args.dataset_dir
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")

    outputs_dir = project_root / "yolo_shape" / "outputs"
    weights_path: Path
    if args.weights == "latest":
        w = find_latest_weights(outputs_dir)
        if not w:
            raise SystemExit(f"No weights found under {outputs_dir}. Please train first.")
        weights_path = w
    else:
        weights_path = Path(args.weights)
        if not weights_path.is_absolute():
            weights_path = project_root / weights_path
        if not weights_path.exists():
            raise SystemExit(f"weights not found: {weights_path}")

    det_eval_root = project_root / args.det_eval_dir
    det_eval_root.mkdir(parents=True, exist_ok=True)
    det_eval_run = det_eval_root / time.strftime("eval_%Y%m%d_%H%M%S")
    det_eval_run.mkdir(parents=True, exist_ok=True)

    code = (
        "from ultralytics import YOLO\n"
        f"model=YOLO(r'''{weights_path}''')\n"
        "model.val("
        f"data=r'''{data_yaml}''',split=r'''{args.split}''',imgsz={args.imgsz},device=r'''{args.device}''',"
        f"project=r'''{det_eval_run}''',name='det',exist_ok=True)\n"
    )
    return run([sys.executable, "-c", code], cwd=project_root)


if __name__ == "__main__":
    raise SystemExit(main())

