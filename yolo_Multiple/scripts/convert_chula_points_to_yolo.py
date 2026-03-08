from __future__ import annotations

import csv
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


CLASSES = [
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


@dataclass(frozen=True)
class BoxCfg:
    box_w_px: int = 32
    box_h_px: int = 32


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def point_to_yolo_box(x: float, y: float, w_img: int, h_img: int, cfg: BoxCfg) -> tuple[float, float, float, float]:
    half_w = cfg.box_w_px / 2.0
    half_h = cfg.box_h_px / 2.0
    x0 = clamp(x - half_w, 0.0, float(w_img))
    y0 = clamp(y - half_h, 0.0, float(h_img))
    x1 = clamp(x + half_w, 0.0, float(w_img))
    y1 = clamp(y + half_h, 0.0, float(h_img))
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    cx = (x0 + x1) / 2.0 / w_img
    cy = (y0 + y1) / 2.0 / h_img
    nw = bw / w_img
    nh = bh / h_img
    return cx, cy, nw, nh


def read_points(label_txt: Path) -> list[tuple[int, int, int]]:
    pts: list[tuple[int, int, int]] = []
    # Some datasets contain non-UTF8 metadata/hidden files; decode robustly.
    data = label_txt.read_bytes()
    text = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = data.decode("utf-8", errors="ignore")

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        x, y, c = int(parts[0]), int(parts[1]), int(parts[2])
        pts.append((x, y, c))
    return pts


def ensure_all_classes_present(image_ids: list[str], id_to_classes: dict[str, set[int]], num_classes: int) -> bool:
    seen = set()
    for iid in image_ids:
        seen |= id_to_classes.get(iid, set())
    return all(i in seen for i in range(num_classes))


def split_ids(
    all_ids: list[str],
    id_to_classes: dict[str, set[int]],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    *,
    num_classes: int,
) -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(seed)
    ids = all_ids[:]
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = ids[:n_train]
    val = ids[n_train : n_train + n_val]
    test = ids[n_train + n_val :]

    # Fix-up: ensure train has all classes; if not, move some from val/test into train.
    if num_classes > 1 and (not ensure_all_classes_present(train, id_to_classes, num_classes)):
        pool = val + test
        rng.shuffle(pool)
        missing = [i for i in range(num_classes) if i not in set().union(*(id_to_classes.get(t, set()) for t in train))]
        for cls in missing:
            donor = next((iid for iid in pool if cls in id_to_classes.get(iid, set())), None)
            if donor is None:
                continue
            train.append(donor)
            if donor in val:
                val.remove(donor)
            elif donor in test:
                test.remove(donor)

    return train, val, test


def write_data_yaml(out_root: Path, names: list[str]) -> None:
    # Ultralytics YOLO data.yaml
    text = "\n".join(
        [
            f"path: {out_root.as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            f"nc: {len(names)}",
            "names:",
        ]
        + [f"  {i}: {n}" for i, n in enumerate(names)]
        + [""]
    )
    (out_root / "data.yaml").write_text(text, encoding="utf-8")


def convert(
    src_root: Path,
    out_root: Path,
    box_cfg: BoxCfg,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    single_class: bool,
) -> None:
    img_dir = src_root / "Dataset"
    lbl_dir = src_root / "Label"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError("Expected src_root/Dataset and src_root/Label")

    # Skip macOS/AppleDouble hidden files like "._9.jpg"
    ids = sorted(
        [
            p.stem
            for p in img_dir.glob("*.jpg")
            if p.is_file() and not p.name.startswith("._")
        ]
    )
    if not ids:
        raise RuntimeError(f"No .jpg found in {img_dir}")

    id_to_classes: dict[str, set[int]] = {}
    for iid in ids:
        txt = lbl_dir / f"{iid}.txt"
        if not txt.exists() or txt.name.startswith("._"):
            id_to_classes[iid] = set()
            continue
        if single_class:
            # Any point => class 0 exists
            pts = read_points(txt)
            id_to_classes[iid] = ({0} if pts else set())
        else:
            id_to_classes[iid] = {c for _x, _y, c in read_points(txt)}

    train_ids, val_ids, test_ids = split_ids(
        ids,
        id_to_classes,
        seed,
        train_ratio,
        val_ratio,
        num_classes=(1 if single_class else len(CLASSES)),
    )

    # Prepare dirs
    for sp in ("train", "val", "test"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Copy images + write yolo labels
    def process_split(split: str, ids_in_split: list[str]) -> None:
        for iid in ids_in_split:
            src_img = img_dir / f"{iid}.jpg"
            dst_img = out_root / "images" / split / f"{iid}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)

            with Image.open(src_img) as im:
                w_img, h_img = im.size

            txt_path = lbl_dir / f"{iid}.txt"
            if not txt_path.exists() or txt_path.name.startswith("._"):
                pts = []
            else:
                pts = read_points(txt_path)
            lines = []
            for x, y, c in pts:
                if single_class:
                    cls_id = 0
                else:
                    if c < 0 or c >= len(CLASSES):
                        continue
                    cls_id = c
                cx, cy, bw, bh = point_to_yolo_box(x, y, w_img, h_img, box_cfg)
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            (out_root / "labels" / split / f"{iid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    process_split("train", train_ids)
    process_split("val", val_ids)
    process_split("test", test_ids)

    write_data_yaml(out_root, ["RBC"] if single_class else CLASSES)

    # save split lists for reproducibility
    (out_root / "splits.csv").write_text(
        "id,split\n" + "\n".join([*(f"{i},train" for i in train_ids), *(f"{i},val" for i in val_ids), *(f"{i},test" for i in test_ids)]) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    # This script is designed to be called by run_train.py; keep it simple.
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--box", type=int, default=32, help="box size in pixels (square)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--single-class", action="store_true", help="Convert to single-class detection dataset (RBC).")
    args = ap.parse_args()

    convert(
        src_root=Path(args.src_root),
        out_root=Path(args.out_root),
        box_cfg=BoxCfg(box_w_px=args.box, box_h_px=args.box),
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        single_class=bool(args.single_class),
    )
    print("wrote:", args.out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

