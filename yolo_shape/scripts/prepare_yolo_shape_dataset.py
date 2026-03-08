from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image


NAMES_DEFAULT = ["rbc_normal", "rbc_stiff"]


def read_names_from_yaml(yaml_path: Path) -> list[str] | None:
    try:
        import yaml  # type: ignore
    except Exception:
        return None
    try:
        obj = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names = obj.get("names")
        if isinstance(names, list) and all(isinstance(x, str) for x in names):
            return [str(x) for x in names]
        return None
    except Exception:
        return None


def write_data_yaml(out_root: Path, names: list[str]) -> None:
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


def _copy_pair(src_img: Path, src_lbl: Path, dst_img: Path, dst_lbl: Path) -> None:
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    if not dst_img.exists():
        shutil.copy2(src_img, dst_img)
    if not dst_lbl.exists():
        shutil.copy2(src_lbl, dst_lbl)


def _read_yolo_labels(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    out: list[tuple[int, float, float, float, float]] = []
    text = lbl_path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            c = int(float(parts[0]))
            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            out.append((c, x, y, w, h))
        except Exception:
            continue
    return out


def _write_yolo_labels(lbl_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    lines = []
    for c, x, y, w, h in boxes:
        # clamp
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        w = min(max(w, 0.0), 1.0)
        h = min(max(h, 0.0), 1.0)
        lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _rotate_box_ccw(x: float, y: float, w: float, h: float, deg_ccw: int) -> tuple[float, float, float, float]:
    """
    Rotate a YOLO box around image center by deg_ccw (0/90/180/270), with normalized coords.
    For 90/270, width/height swap; normalization remains valid because image dims swap too.
    """
    d = int(deg_ccw) % 360
    if d == 0:
        return x, y, w, h
    if d == 90:
        # 90° CCW
        return 1.0 - y, x, h, w
    if d == 180:
        return 1.0 - x, 1.0 - y, w, h
    if d == 270:
        # 270° CCW == 90° CW
        return y, 1.0 - x, h, w
    raise ValueError(f"deg_ccw must be 0/90/180/270, got {deg_ccw}")


def _rotate_image_ccw(im: Image.Image, deg_ccw: int) -> Image.Image:
    d = int(deg_ccw) % 360
    if d == 0:
        return im
    if d == 90:
        return im.transpose(Image.Transpose.ROTATE_90)
    if d == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if d == 270:
        return im.transpose(Image.Transpose.ROTATE_270)
    raise ValueError(f"deg_ccw must be 0/90/180/270, got {deg_ccw}")


def _copy_or_rotate_pair(
    src_im: Path,
    src_lbl: Path,
    out_root: Path,
    dst_split: str,
    *,
    deg_ccw: int,
) -> None:
    im = Image.open(src_im).convert("RGB")
    im2 = _rotate_image_ccw(im, deg_ccw)
    boxes = _read_yolo_labels(src_lbl)
    boxes2 = []
    for c, x, y, w, h in boxes:
        x2, y2, w2, h2 = _rotate_box_ccw(x, y, w, h, deg_ccw)
        boxes2.append((c, x2, y2, w2, h2))

    suffix = "" if int(deg_ccw) == 0 else f"_r{int(deg_ccw)}"
    dst_name = f"{src_im.stem}{suffix}{src_im.suffix.lower()}"
    dst_im = out_root / "images" / dst_split / dst_name
    dst_lbl = out_root / "labels" / dst_split / f"{src_im.stem}{suffix}.txt"
    dst_im.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    im2.save(dst_im)
    _write_yolo_labels(dst_lbl, boxes2)

def prepare(
    src_root: Path,
    out_root: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    names: list[str],
    *,
    augment_rotations_ccw: list[int] | None = None,
    min_val_images: int = 2,
    min_test_images: int = 2,
) -> Path:
    """
    Prepare a YOLO dataset with train/val/test splits under out_root.
    Supports Roboflow-exported src_root that may only contain train/ (and no valid/test).
    """
    src_root = src_root.resolve()
    out_root = out_root.resolve()

    # Fresh rebuild: avoid stale files when user adds/removes images.
    # We only delete generated folders under out_root (images/labels) and generated metadata files.
    for rel in ("images", "labels"):
        p = out_root / rel
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    for rel in ("data.yaml", "meta.json"):
        p = out_root / rel
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    # If Roboflow export already provides valid/test, prefer using them as-is (more stable evaluation).
    def _has_split(split_name: str) -> bool:
        return (src_root / split_name / "images").exists() and (src_root / split_name / "labels").exists()

    has_valid = _has_split("valid")
    has_test = _has_split("test")

    # Always require train split
    train_img_dir = src_root / "train" / "images"
    train_lbl_dir = src_root / "train" / "labels"
    if not train_img_dir.exists() or not train_lbl_dir.exists():
        raise FileNotFoundError(f"Expected {train_img_dir} and {train_lbl_dir}")

    imgs = sorted(
        [p for p in train_img_dir.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("._")]
    )
    if not imgs:
        raise RuntimeError(f"No images found under: {train_img_dir}")

    pairs: list[tuple[Path, Path]] = []
    for im in imgs:
        # Roboflow uses txt labels matching image stem, may include ".jpg" inside stem; but label file name matches image file name (with .txt)
        lbl = train_lbl_dir / f"{im.stem}.txt"
        if not lbl.exists():
            # fallback: replace dots with underscores as sometimes Roboflow uses ..._jpg.rf... in stem already
            lbl2 = train_lbl_dir / (im.name.rsplit(".", 1)[0] + ".txt")
            lbl = lbl2 if lbl2.exists() else lbl
        if not lbl.exists():
            continue
        pairs.append((im, lbl))

    if not pairs:
        raise RuntimeError("No image/label pairs found (check labels naming).")

    rng = random.Random(int(seed))
    rng.shuffle(pairs)
    n = len(pairs)

    # Build output layout first (paths must exist)
    for sp in ("train", "val", "test"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    if has_valid and has_test:
        # Use provided splits (copy them). Do NOT resplit.
        def _copy_split(src_split: str, dst_split: str) -> int:
            img_dir = src_root / src_split / "images"
            lbl_dir = src_root / src_split / "labels"
            count = 0
            for im in sorted([p for p in img_dir.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("._")]):
                lbl = lbl_dir / f"{im.stem}.txt"
                if not lbl.exists():
                    lbl2 = lbl_dir / (im.name.rsplit(".", 1)[0] + ".txt")
                    lbl = lbl2 if lbl2.exists() else lbl
                if not lbl.exists():
                    continue
                _copy_pair(im, lbl, out_root / "images" / dst_split / im.name, out_root / "labels" / dst_split / f"{im.stem}.txt")
                count += 1
            return count

        # Train split may be augmented
        if augment_rotations_ccw:
            n_train_out = 0
            img_dir = src_root / "train" / "images"
            lbl_dir = src_root / "train" / "labels"
            for im in sorted([p for p in img_dir.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("._")]):
                lbl = lbl_dir / f"{im.stem}.txt"
                if not lbl.exists():
                    lbl2 = lbl_dir / (im.name.rsplit(".", 1)[0] + ".txt")
                    lbl = lbl2 if lbl2.exists() else lbl
                if not lbl.exists():
                    continue
                for deg in augment_rotations_ccw:
                    _copy_or_rotate_pair(im, lbl, out_root, "train", deg_ccw=int(deg))
                n_train_out += 1
        else:
            n_train_out = _copy_split("train", "train")
        n_val_out = _copy_split("valid", "val")
        n_test_out = _copy_split("test", "test")
        train_pairs = pairs  # only for metadata compatibility
        val_pairs = []
        test_pairs = []
        counts = {"total_pairs": n, "train": int(n_train_out), "val": int(n_val_out), "test": int(n_test_out), "used_existing_splits": True}
    else:
        # Fallback: resplit from train only.
        # robust split: ensure train>=1, val>=1 when possible (Ultralytics requires val path exists)
        n_train = int(n * float(train_ratio))
        n_val = int(n * float(val_ratio))
        n_test = n - n_train - n_val

        mv = max(0, int(min_val_images))
        mt = max(0, int(min_test_images))
        if n >= (1 + mv + mt):
            n_val = max(n_val, mv)
            n_test = max(n_test, mt)
            n_train = n - n_val - n_test
        if n_train < 1:
            n_train = 1
        if n_val < 1 and n >= 2:
            n_val = 1
        if n_train + n_val > n:
            n_train = max(1, n - n_val)
        if n_train + n_val + n_test > n:
            n_test = max(0, n - n_train - n_val)
        train_pairs = pairs[:n_train]
        val_pairs = pairs[n_train : n_train + n_val]
        test_pairs = pairs[n_train + n_val :]

        # If val ended up empty (extremely small n), steal one from train
        if not val_pairs and len(train_pairs) > 1:
            val_pairs = [train_pairs.pop()]

        for sp, sp_pairs in (("train", train_pairs), ("val", val_pairs), ("test", test_pairs)):
            for src_im, src_lbl in sp_pairs:
                if sp == "train" and augment_rotations_ccw:
                    for deg in augment_rotations_ccw:
                        _copy_or_rotate_pair(src_im, src_lbl, out_root, sp, deg_ccw=int(deg))
                else:
                    dst_im = out_root / "images" / sp / src_im.name
                    dst_lbl = out_root / "labels" / sp / f"{src_im.stem}.txt"
                    _copy_pair(src_im, src_lbl, dst_im, dst_lbl)
        counts = {"total_pairs": n, "train": len(train_pairs), "val": len(val_pairs), "test": len(test_pairs), "used_existing_splits": False}

    write_data_yaml(out_root, names)

    meta = {
        "src_root": src_root.as_posix(),
        "out_root": out_root.as_posix(),
        "seed": int(seed),
        "ratios": {"train": float(train_ratio), "val": float(val_ratio), "test": float(1.0 - float(train_ratio) - float(val_ratio))},
        "counts": counts,
        "names": names,
    }
    (out_root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_root


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare yolo_shape dataset (train/val/test) from Roboflow YOLO export.")
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--names-yaml", default="", help="Optional: read class names from this data.yaml")
    ap.add_argument("--augment-rotations", default="0,90,180,270", help="Train split rotation augmentation degrees CCW, comma-separated. Empty to disable.")
    ap.add_argument("--min-val-images", type=int, default=2, help="When auto-splitting from train only, ensure val has at least this many images (if possible).")
    ap.add_argument("--min-test-images", type=int, default=2, help="When auto-splitting from train only, ensure test has at least this many images (if possible).")
    args = ap.parse_args()

    names = None
    if args.names_yaml:
        names = read_names_from_yaml(Path(args.names_yaml))
    names = names or NAMES_DEFAULT

    aug = []
    s = str(args.augment_rotations).strip()
    if s:
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            aug.append(int(part))
    else:
        aug = []

    prepare(
        src_root=Path(args.src_root),
        out_root=Path(args.out_root),
        seed=int(args.seed),
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        names=names,
        augment_rotations_ccw=(aug if aug else None),
        min_val_images=int(args.min_val_images),
        min_test_images=int(args.min_test_images),
    )
    print("done. wrote:", str(Path(args.out_root).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

