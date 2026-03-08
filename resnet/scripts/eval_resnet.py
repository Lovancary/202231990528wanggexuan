from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from rbc_csv_dataset import RbcCsvDataset
from train_resnet import build_model, plot_confusion_matrix


@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    ys = []
    preds = []
    for x, y, _paths in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        yhat = torch.argmax(logits, dim=1)
        ys.extend(y.numpy().tolist())
        preds.extend(yhat.cpu().numpy().tolist())
    return np.array(ys, dtype=np.int64), np.array(preds, dtype=np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best.pth/last.pth")
    ap.add_argument("--csv", required=True, help="val.csv or test.csv")
    ap.add_argument("--out-dir", default="", help="If empty, write next to ckpt")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]
    backbone = ckpt.get("backbone", "resnet18")
    img_size = int(ckpt.get("img_size", 224))

    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    tf = transforms.Compose(
        [
            transforms.Resize(img_size + 32),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    ds = RbcCsvDataset(args.csv, classes=classes, transform=tf)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    ys, preds = run_eval(model, loader, device)
    cm = confusion_matrix(ys, preds, labels=list(range(len(classes))))
    # Always save matrix data for later analysis
    np.savetxt(out_dir / "confusion_matrix.csv", cm.astype(np.int64), delimiter=",", fmt="%d")
    # Try to save a PNG heatmap (nice for thesis)
    try:
        plot_confusion_matrix(cm, classes, out_dir / "confusion_matrix.png", "Confusion Matrix")
    except Exception as e:
        (out_dir / "confusion_matrix_error.txt").write_text(repr(e), encoding="utf-8")
    report = classification_report(ys, preds, target_names=classes, digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

