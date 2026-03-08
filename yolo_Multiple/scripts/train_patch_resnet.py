from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision


try:
    from sklearn.metrics import classification_report, confusion_matrix
except Exception:  # pragma: no cover
    classification_report = None
    confusion_matrix = None


CHULA_CLASSES = [
    "Normal cell",  # 0
    "Macrocyte",  # 1
    "Microcyte",  # 2
    "Spherocyte",  # 3
    "Target cell",  # 4
    "Stomatocyte",  # 5
    "Ovalocyte",  # 6
    "Teardrop",  # 7
    "Burr cell",  # 8
    "Schistocyte",  # 9
    "uncategorised",  # 10
    "Hypochromia",  # 11
]


@dataclass
class TrainCfg:
    train_csv: str
    val_csv: str
    out_dir: str
    backbone: str = "resnet18"
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 42
    patch_size_px: int = 128  # crop square size around point
    img_size: int = 224  # model input
    amp: bool = True


class PointPatchCsvDataset(Dataset):
    def __init__(self, csv_path: Path, tf: transforms.Compose, patch_size_px: int):
        self.csv_path = csv_path
        self.tf = tf
        self.patch_size_px = int(patch_size_px)
        self.rows: list[tuple[str, int, int, int]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                img = (row.get("image_path") or "").strip()
                if not img:
                    continue
                x = int(float(row.get("x") or 0))
                y = int(float(row.get("y") or 0))
                c = int(float(row.get("label_id") or 0))
                self.rows.append((img, x, y, c))
        if not self.rows:
            raise RuntimeError(f"Empty dataset: {csv_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        img_path, x, y, c = self.rows[idx]
        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        half = self.patch_size_px // 2
        left = max(0, x - half)
        top = max(0, y - half)
        right = min(w, x + half)
        bottom = min(h, y + half)
        patch = im.crop((left, top, right, bottom))
        x_t = self.tf(patch)
        y_t = torch.tensor(int(c), dtype=torch.long)
        return x_t, y_t


def build_model(backbone: str, num_classes: int) -> nn.Module:
    if backbone == "resnet18":
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    elif backbone == "resnet34":
        model = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT)
    elif backbone == "resnet50":
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


@torch.no_grad()
def eval_loop(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += float(loss.item()) * int(yb.shape[0])
        total += int(yb.shape[0])
        pred = logits.argmax(dim=1)
        correct += int((pred == yb).sum().item())
        y_true.extend([int(v) for v in yb.detach().cpu().tolist()])
        y_pred.extend([int(v) for v in pred.detach().cpu().tolist()])

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    out: dict[str, Any] = {"loss": avg_loss, "acc": acc, "total": total}
    if classification_report is not None:
        out["report"] = classification_report(y_true, y_pred, target_names=CHULA_CLASSES, digits=4, zero_division=0)
    if confusion_matrix is not None:
        out["cm"] = confusion_matrix(y_true, y_pred).tolist()
    return out


def seed_all(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ResNet on point-centered patches (Chula RBC 12).")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patch-size-px", type=int, default=128)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    cfg = TrainCfg(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        out_dir=args.out_dir,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        patch_size_px=args.patch_size_px,
        img_size=args.img_size,
        amp=not bool(args.no_amp),
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")

    seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf_train = transforms.Compose(
        [
            transforms.Resize(cfg.img_size + 32),
            transforms.CenterCrop(cfg.img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tf_val = transforms.Compose(
        [
            transforms.Resize(cfg.img_size + 32),
            transforms.CenterCrop(cfg.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    ds_train = PointPatchCsvDataset(Path(cfg.train_csv), tf=tf_train, patch_size_px=cfg.patch_size_px)
    ds_val = PointPatchCsvDataset(Path(cfg.val_csv), tf=tf_val, patch_size_px=cfg.patch_size_px)

    dl_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=max(1, cfg.batch_size),
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(cfg.backbone, num_classes=len(CHULA_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    scaler = None
    if cfg.amp and torch.cuda.is_available():
        try:
            scaler = torch.amp.GradScaler("cuda")
        except Exception:
            scaler = torch.cuda.amp.GradScaler()

    best_acc = -math.inf
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        total = 0
        correct = 0

        for xb, yb in dl_train:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            if scaler is not None:
                try:
                    with torch.amp.autocast("cuda"):
                        logits = model(xb)
                        loss = loss_fn(logits, yb)
                except Exception:
                    with torch.cuda.amp.autocast():
                        logits = model(xb)
                        loss = loss_fn(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()

            total_loss += float(loss.item()) * int(yb.shape[0])
            total += int(yb.shape[0])
            pred = logits.argmax(dim=1)
            correct += int((pred == yb).sum().item())

        train_loss = total_loss / max(1, total)
        train_acc = correct / max(1, total)
        val = eval_loop(model, dl_val, device=device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
            "time_s": round(time.time() - t0, 2),
        }
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        if "report" in val:
            (out_dir / "classification_report_val.txt").write_text(str(val["report"]), encoding="utf-8")
        if "cm" in val:
            (out_dir / "confusion_matrix_val.json").write_text(json.dumps(val["cm"], ensure_ascii=False, indent=2), encoding="utf-8")

        if float(val["acc"]) > best_acc:
            best_acc = float(val["acc"])
            ckpt = {
                "model_state_dict": model.state_dict(),
                "classes": CHULA_CLASSES,
                "backbone": cfg.backbone,
                "img_size": cfg.img_size,
                "patch_size_px": cfg.patch_size_px,
                "trained_on": {"train_csv": cfg.train_csv, "val_csv": cfg.val_csv},
                "best_val_acc": best_acc,
                "epoch": epoch,
            }
            torch.save(ckpt, out_dir / "best.pth")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "classes": CHULA_CLASSES,
                "backbone": cfg.backbone,
                "img_size": cfg.img_size,
                "patch_size_px": cfg.patch_size_px,
            },
            out_dir / "last.pth",
        )

        print(
            f"epoch {epoch}/{cfg.epochs} "
            f"train_acc={train_acc:.4f} val_acc={val['acc']:.4f} "
            f"train_loss={train_loss:.4f} val_loss={val['loss']:.4f}"
        )

    print("done. best_val_acc:", best_acc)
    print("wrote:", str((out_dir / "best.pth").resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

