from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from rbc_csv_dataset import RbcCsvDataset


@dataclass
class TrainConfig:
    train_csv: str
    val_csv: str
    out_dir: str
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 42
    img_size: int = 224
    max_train_samples: int = 0
    max_val_samples: int = 0
    backbone: str = "resnet18"
    pretrained: bool = True
    amp: bool = True


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    preds: list[int] = []
    probs_max: list[float] = []

    for x, y, _paths in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        p = torch.softmax(logits, dim=1)
        yhat = torch.argmax(p, dim=1)
        ys.extend(y.cpu().numpy().tolist())
        preds.extend(yhat.cpu().numpy().tolist())
        probs_max.extend(torch.max(p, dim=1).values.cpu().numpy().tolist())

    ys_arr = np.array(ys, dtype=np.int64)
    preds_arr = np.array(preds, dtype=np.int64)
    acc = float((ys_arr == preds_arr).mean()) if len(ys_arr) else 0.0
    macro_f1 = float(f1_score(ys_arr, preds_arr, average="macro")) if len(ys_arr) else 0.0
    return acc, macro_f1, ys_arr, preds_arr


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path, title: str) -> None:
    fig = plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90, fontsize=8)
    plt.yticks(tick_marks, classes, fontsize=8)
    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_model(backbone: str, num_classes: int, pretrained: bool) -> nn.Module:
    if backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
    elif backbone == "resnet34":
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.resnet34(weights=weights)
    elif backbone == "resnet50":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = torchvision.models.resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=str(Path("resnet/splits/train.csv")))
    ap.add_argument("--val-csv", default=str(Path("resnet/splits/val.csv")))
    ap.add_argument("--out-dir", default=str(Path("resnet/outputs")))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--max-val-samples", type=int, default=0)
    ap.add_argument("--backbone", choices=["resnet18", "resnet34", "resnet50"], default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument(
        "--balanced-sampler",
        action="store_true",
        default=False,
        help="Use WeightedRandomSampler (inverse class frequency) for uniform class sampling without discarding data.",
    )
    args = ap.parse_args()

    cfg = TrainConfig(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        img_size=args.img_size,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        amp=not args.no_amp,
    )

    set_seed(cfg.seed)

    out_root = Path(cfg.out_dir)
    run_name = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")

    # Snapshot split CSVs used in this run for reproducibility.
    # This avoids later confusion if resnet/splits/ gets regenerated.
    splits_used_dir = run_dir / "splits_used"
    splits_used_dir.mkdir(parents=True, exist_ok=True)
    try:
        train_csv_path = Path(cfg.train_csv)
        val_csv_path = Path(cfg.val_csv)
        if train_csv_path.exists():
            shutil.copy2(train_csv_path, splits_used_dir / "train.csv")
        if val_csv_path.exists():
            shutil.copy2(val_csv_path, splits_used_dir / "val.csv")
            test_candidate = val_csv_path.parent / "test.csv"
            if test_candidate.exists():
                shutil.copy2(test_candidate, splits_used_dir / "test.csv")
    except Exception as e:
        (run_dir / "splits_used_error.txt").write_text(repr(e), encoding="utf-8")

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(cfg.img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(cfg.img_size + 32),
            transforms.CenterCrop(cfg.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    # Build datasets (use train classes as canonical)
    train_ds = RbcCsvDataset(cfg.train_csv, classes=None, transform=train_tf)
    classes = train_ds.classes
    val_ds = RbcCsvDataset(cfg.val_csv, classes=classes, transform=eval_tf)

    if cfg.max_train_samples and cfg.max_train_samples > 0:
        train_ds.samples = train_ds.samples[: cfg.max_train_samples]
    if cfg.max_val_samples and cfg.max_val_samples > 0:
        val_ds.samples = val_ds.samples[: cfg.max_val_samples]

    if args.balanced_sampler:
        # Uniform class sampling using all data (with replacement).
        y_list = [train_ds.class_to_idx[s.label] for s in train_ds.samples]
        class_counts = np.bincount(np.array(y_list, dtype=np.int64), minlength=len(classes)).astype(np.float64)
        class_counts[class_counts == 0] = 1.0
        weights = (1.0 / class_counts)[np.array(y_list, dtype=np.int64)]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=True,
            persistent_workers=cfg.num_workers > 0,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=True,
            persistent_workers=cfg.num_workers > 0,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.backbone, num_classes=len(classes), pretrained=cfg.pretrained).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # torch.cuda.amp.* is deprecated; prefer torch.amp.* (PyTorch 2.0+).
    # Keep a fallback for older versions.
    amp_enabled = bool(cfg.amp and device.type == "cuda")
    if hasattr(torch, "amp"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        autocast_ctx = lambda: torch.amp.autocast("cuda", enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=amp_enabled)

    best_macro_f1 = -1.0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        n = 0
        t0 = time.time()

        for x, y, _paths in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast_ctx():
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            n += bs

        train_loss = running_loss / max(1, n)
        val_acc, val_macro_f1, ys, preds = evaluate(model, val_loader, device)
        dt = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "seconds": dt,
            "device": device.type,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_path = run_dir / "best.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "backbone": cfg.backbone,
                    "img_size": cfg.img_size,
                    "config": asdict(cfg),
                },
                best_path,
            )
            if not best_path.exists():
                raise RuntimeError(f"Failed to write checkpoint: {best_path}")

            # Save confusion matrix + report for best
            cm = confusion_matrix(ys, preds, labels=list(range(len(classes))))
            plot_confusion_matrix(cm, classes, run_dir / "confusion_matrix_val.png", f"Val Confusion Matrix (epoch {epoch})")
            report = classification_report(ys, preds, target_names=classes, digits=4, zero_division=0)
            (run_dir / "classification_report_val.txt").write_text(report, encoding="utf-8")

    # Save final checkpoint + history
    last_path = run_dir / "last.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "backbone": cfg.backbone,
            "img_size": cfg.img_size,
            "config": asdict(cfg),
        },
        last_path,
    )
    if not last_path.exists():
        raise RuntimeError(f"Failed to write checkpoint: {last_path}")
    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done. best_val_macro_f1={best_macro_f1:.4f}  run_dir={run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

