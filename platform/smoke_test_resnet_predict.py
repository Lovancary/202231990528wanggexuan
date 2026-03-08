from __future__ import annotations

from pathlib import Path

from PIL import Image

from app import PROJECT_ROOT, predict_single


def main() -> int:
    ckpt = "resnet/outputs/run_20260221_113031/best.pth"
    img_path = PROJECT_ROOT / "resnet" / "data" / "Resnet_Data" / "SEGMENTED - Class 1 - Rounded RBCs" / "Slide 1 (1,220,356,245,381).png"
    if not img_path.exists():
        print("image_not_found:", img_path)
        return 1
    img = Image.open(img_path).convert("RGB")
    label, detail = predict_single(img, ckpt)
    print("label:", label)
    print(detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

