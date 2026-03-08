from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from train_resnet import build_model


@torch.no_grad()
def predict_one(model, tf, classes, device, image_path: Path):
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    logits = model(x)
    prob = torch.softmax(logits, dim=1).squeeze(0).cpu()
    score, idx = torch.max(prob, dim=0)
    return classes[int(idx)], float(score), prob.numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best.pth/last.pth")
    ap.add_argument("--image", default="", help="Single image path")
    ap.add_argument("--image-dir", default="", help="Batch predict all images under directory")
    ap.add_argument("--out-csv", default="", help="Write results to CSV")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    classes = ckpt["classes"]
    backbone = ckpt.get("backbone", "resnet18")
    img_size = int(ckpt.get("img_size", 224))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    tf = transforms.Compose(
        [
            transforms.Resize(img_size + 32),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    images: list[Path] = []
    if args.image:
        images = [Path(args.image)]
    elif args.image_dir:
        p = Path(args.image_dir)
        images = [x for x in p.rglob("*") if x.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
    else:
        raise SystemExit("Provide --image or --image-dir")

    rows = []
    for ip in images:
        label, score, _probs = predict_one(model, tf, classes, device, ip)
        rows.append((str(ip), label, score))
        print(f"{ip} -> {label} ({score:.4f})")

    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "pred_label", "score"])
            w.writerows(rows)
        print(f"wrote: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

