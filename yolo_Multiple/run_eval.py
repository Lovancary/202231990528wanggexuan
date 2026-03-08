from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


# =========================
# 配置区（无参运行时生效）
# 直接运行：python yolo_Multiple/run_eval.py
# =========================
CFG_MODE = "two_stage_b1"  # "yolo_only" / "two_stage_b1"

CFG_DATASET_DIR = "yolo_Multiple/datasets/chula_rbc_detect_rbc_box50"
CFG_WEIGHTS = "latest"  # "latest" or a path to *.pt
CFG_SPLIT = "test"  # val / test
CFG_IMG_SIZE = 640
CFG_DEVICE = 0

# 把 Ultralytics 的评估输出收敛到 yolo_Multiple 目录下（避免根目录出现 runs/）
CFG_DET_EVAL_DIR = "yolo_Multiple/det_eval"

# 分类（two_stage_b1 生效）
CFG_CLS_CKPT = "latest"  # "latest" or a path to *.pth
CFG_CLS_CSV_DIR = "yolo_Multiple/cls_splits/chula_points_csv" 
CFG_CLS_BATCH = 256
# Windows + "python -c" 评估时，DataLoader 多进程会触发 pickling 问题（DS 在 __main__ 中不可被子进程导入）。
# 为稳定起见默认用 0；如果你想加速，后续我会把分类评估拆成独立脚本再支持 >0。
CFG_CLS_WORKERS = 0
CFG_CLS_EVAL_DIR = "yolo_Multiple/cls_eval"


def find_latest_weights(outputs_dir: Path) -> Path | None:
    # look for ultralytics runs weights/best.pt
    bests = sorted(outputs_dir.glob("run_*/train/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return bests[0] if bests else None


def find_latest_cls_ckpt(cls_outputs_dir: Path) -> Path | None:
    bests = sorted(cls_outputs_dir.glob("run_*/best.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    return bests[0] if bests else None


def args_from_config() -> list[str]:
    return [
        "--mode",
        CFG_MODE,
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
        "--cls-ckpt",
        CFG_CLS_CKPT,
        "--cls-csv-dir",
        CFG_CLS_CSV_DIR,
        "--cls-batch",
        str(CFG_CLS_BATCH),
        "--cls-workers",
        str(CFG_CLS_WORKERS),
        "--cls-eval-dir",
        CFG_CLS_EVAL_DIR,
    ]


def run(cmd: list[str], cwd: Path) -> int:
    print("Run:", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd)).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO 多红细胞：一键评估（ultralytics val）")
    ap.add_argument("--mode", default="two_stage_b1", choices=["yolo_only", "two_stage_b1"])
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--weights", default="latest")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--det-eval-dir", default="yolo_Multiple/det_eval")
    ap.add_argument("--cls-ckpt", default="latest")
    ap.add_argument("--cls-csv-dir", default="yolo_Multiple/cls_splits/chula_points_csv")
    ap.add_argument("--cls-batch", type=int, default=256)
    ap.add_argument("--cls-workers", type=int, default=0)
    ap.add_argument("--cls-eval-dir", default="yolo_Multiple/cls_eval")
    args = ap.parse_args(args_from_config() if len(sys.argv) == 1 else None)

    project_root = Path(__file__).resolve().parents[1]
    dataset_dir = project_root / args.dataset_dir
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")

    outputs_dir = project_root / "yolo_Multiple" / "outputs"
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
    rc = run([sys.executable, "-c", code], cwd=project_root)
    if rc != 0:
        return rc

    if args.mode == "two_stage_b1":
        # Evaluate classifier on the same split CSV
        cls_outputs_dir = project_root / "yolo_Multiple" / "cls_outputs"
        if args.cls_ckpt == "latest":
            ckpt = find_latest_cls_ckpt(cls_outputs_dir)
            if not ckpt:
                raise SystemExit(f"No classifier ckpt found under {cls_outputs_dir}. Please run yolo_Multiple/run_train.py first.")
            cls_ckpt = ckpt
        else:
            cls_ckpt = Path(args.cls_ckpt)
            if not cls_ckpt.is_absolute():
                cls_ckpt = project_root / cls_ckpt
            if not cls_ckpt.exists():
                raise SystemExit(f"classifier ckpt not found: {cls_ckpt}")

        cls_csv_dir = project_root / args.cls_csv_dir
        csv_path = cls_csv_dir / f"{args.split}.csv"
        if not csv_path.exists():
            raise SystemExit(f"classifier split csv not found: {csv_path}")

        cls_eval_root = project_root / args.cls_eval_dir
        cls_eval_root.mkdir(parents=True, exist_ok=True)
        cls_eval_run = cls_eval_root / time.strftime("eval_%Y%m%d_%H%M%S")
        cls_eval_run.mkdir(parents=True, exist_ok=True)

        eval_code = (
            "import json\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "from PIL import Image\n"
            "from torch.utils.data import Dataset, DataLoader\n"
            "from torchvision import transforms\n"
            "import torchvision\n"
            "import csv\n"
            "from sklearn.metrics import classification_report\n"
            f"ckpt=torch.load(r'''{cls_ckpt}''',map_location='cpu')\n"
            "classes=ckpt['classes']\n"
            "backbone=ckpt.get('backbone','resnet18')\n"
            "img_size=int(ckpt.get('img_size',224))\n"
            "patch=int(ckpt.get('patch_size_px',128))\n"
            "def build(backbone_name,nc):\n"
            "  if backbone_name=='resnet18': m=torchvision.models.resnet18(weights=None)\n"
            "  elif backbone_name=='resnet34': m=torchvision.models.resnet34(weights=None)\n"
            "  elif backbone_name=='resnet50': m=torchvision.models.resnet50(weights=None)\n"
            "  else: raise ValueError(backbone_name)\n"
            "  m.fc=nn.Linear(m.fc.in_features,nc)\n"
            "  return m\n"
            "m=build(backbone,len(classes))\n"
            "m.load_state_dict(ckpt['model_state_dict'])\n"
            "m.eval()\n"
            "tf=transforms.Compose([transforms.Resize(img_size+32),transforms.CenterCrop(img_size),transforms.ToTensor(),transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])\n"
            "class DS(Dataset):\n"
            "  def __init__(self,p):\n"
            "    self.rows=[]\n"
            "    with open(p,'r',encoding='utf-8',newline='') as f:\n"
            "      r=csv.DictReader(f)\n"
            "      for row in r:\n"
            "        self.rows.append((row['image_path'],int(float(row['x'])),int(float(row['y'])),int(float(row['label_id']))))\n"
            "  def __len__(self): return len(self.rows)\n"
            "  def __getitem__(self,i):\n"
            "    p,x,y,c=self.rows[i]\n"
            "    im=Image.open(p).convert('RGB')\n"
            "    w,h=im.size\n"
            "    half=patch//2\n"
            "    l=max(0,x-half); t=max(0,y-half); r=min(w,x+half); b=min(h,y+half)\n"
            "    im=im.crop((l,t,r,b))\n"
            "    return tf(im), c\n"
            f"ds=DS(r'''{csv_path}''')\n"
            f"dl=DataLoader(ds,batch_size={int(args.cls_batch)},shuffle=False,num_workers=0)\n"
            "y_true=[]; y_pred=[]\n"
            "with torch.no_grad():\n"
            "  for xb,yb in dl:\n"
            "    logits=m(xb)\n"
            "    pred=logits.argmax(1).tolist()\n"
            "    y_pred.extend([int(v) for v in pred])\n"
            "    y_true.extend([int(v) for v in yb])\n"
            "rep=classification_report(y_true,y_pred,target_names=classes,digits=4,zero_division=0)\n"
            f"open(r'''{(cls_eval_run / f'classification_report_{args.split}.txt').as_posix()}''','w',encoding='utf-8').write(rep)\n"
            "print(rep)\n"
        )
        return run([sys.executable, "-c", eval_code], cwd=project_root)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

