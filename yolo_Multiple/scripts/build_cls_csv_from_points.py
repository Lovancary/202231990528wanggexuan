from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from convert_chula_points_to_yolo import CLASSES, read_points


@dataclass(frozen=True)
class Split:
    image_id: str
    split: str  # train/val/test


def read_splits_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"splits.csv not found: {path}")
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            iid = (row.get("id") or row.get("image_id") or "").strip()
            sp = (row.get("split") or "").strip()
            if not iid or sp not in {"train", "val", "test"}:
                continue
            mapping[iid] = sp
    if not mapping:
        raise RuntimeError(f"splits.csv parsed empty: {path}")
    return mapping


def build_csvs(src_root: Path, yolo_dataset_out: Path, out_dir: Path) -> None:
    # Chula-RBC-12-Dataset-1.0 structure:
    # - Dataset/*.jpg
    # - Label/*.txt  (x y class_id)
    img_dir = src_root / "Dataset"
    lbl_dir = src_root / "Label"
    if not img_dir.exists():
        raise FileNotFoundError(f"Dataset dir not found: {img_dir}")
    if not lbl_dir.exists():
        raise FileNotFoundError(f"Label dir not found: {lbl_dir}")

    splits_csv = yolo_dataset_out / "splits.csv"
    id_to_split = read_splits_csv(splits_csv)

    out_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, tuple[csv.writer, object]] = {}
    paths = {}
    for sp in ("train", "val", "test"):
        p = out_dir / f"{sp}.csv"
        f = p.open("w", encoding="utf-8", newline="")
        w = csv.writer(f)
        w.writerow(["image_path", "x", "y", "label_id"])
        writers[sp] = (w, f)
        paths[sp] = p

    total_pts = 0
    total_imgs = 0
    for iid, sp in id_to_split.items():
        img_path = img_dir / f"{iid}.jpg"
        if not img_path.exists():
            # keep it simple: conversion script assumes .jpg too
            continue
        txt = lbl_dir / f"{iid}.txt"
        if (not txt.exists()) or txt.name.startswith("._"):
            continue
        pts = read_points(txt)
        if not pts:
            continue

        w, _f = writers[sp]
        total_imgs += 1
        for x, y, c in pts:
            if c < 0 or c >= len(CLASSES):
                continue
            w.writerow([img_path.as_posix(), int(x), int(y), int(c)])
            total_pts += 1

    for _sp, (_w, f) in writers.items():
        try:
            f.close()
        except Exception:
            pass

    meta = {
        "src_root": src_root.as_posix(),
        "yolo_dataset_out": yolo_dataset_out.as_posix(),
        "classes": CLASSES,
        "counts": {"images_with_points": total_imgs, "points": total_pts},
        "csvs": {k: v.as_posix() for k, v in paths.items()},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build patch-classification CSVs from Chula point labels, using YOLO dataset splits.csv")
    ap.add_argument("--src-root", required=True, help="Chula-RBC-12-Dataset-1.0 root")
    ap.add_argument("--yolo-dataset-out", required=True, help="Converted YOLO dataset output root (must contain splits.csv)")
    ap.add_argument("--out-dir", required=True, help="Output dir for train/val/test.csv")
    args = ap.parse_args()

    build_csvs(
        src_root=Path(args.src_root),
        yolo_dataset_out=Path(args.yolo_dataset_out),
        out_dir=Path(args.out_dir),
    )
    print("done. wrote:", str(Path(args.out_dir).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

