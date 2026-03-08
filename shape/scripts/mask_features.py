from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from skimage.measure import label as cc_label
    from skimage.measure import perimeter as sk_perimeter
    from skimage.measure import regionprops
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "缺少依赖：scikit-image。请先运行：python -m pip install -r shape/requirements.txt"
    ) from e


_SLIDE_RE = re.compile(r"Slide\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class FeatureRow:
    path: str
    folder: str
    class_id: int | None
    class_name: str | None
    slide_id: str | None

    height: int
    width: int

    area: float
    perimeter: float
    equiv_diameter: float
    major_axis: float
    minor_axis: float
    aspect_ratio: float
    eccentricity: float
    solidity: float
    extent: float
    circularity: float
    compactness: float  # P / sqrt(A)


def parse_class_from_folder(folder_name: str) -> tuple[int | None, str | None]:
    # e.g. "Masks - Class 1 - Rounded RBCs"
    m = re.search(r"Class\s*(\d+)\s*-\s*(.+)$", folder_name)
    if not m:
        return None, None
    cid = int(m.group(1))
    cname = m.group(2).strip()
    return cid, cname


def parse_slide_id(filename_stem: str) -> str | None:
    m = _SLIDE_RE.search(filename_stem)
    return m.group(1) if m else None


def load_mask_binary(mask_path: Path) -> np.ndarray:
    # Masks are typically white cell on black background.
    im = Image.open(mask_path).convert("L")
    arr = np.array(im, dtype=np.uint8)
    return arr > 0


def extract_features_from_mask(mask: np.ndarray) -> dict[str, float] | None:
    if mask is None or mask.size == 0:
        return None
    if not bool(mask.any()):
        return None

    lab = cc_label(mask.astype(np.uint8), connectivity=2)
    props = regionprops(lab)
    if not props:
        return None
    # largest component
    prop = max(props, key=lambda p: float(p.area))

    area = float(prop.area)
    if area <= 0:
        return None

    perim = float(sk_perimeter(prop.image.astype(bool), neighborhood=8))
    # perimeter() on cropped prop.image underestimates when object touches crop border.
    # fall back to whole-mask perimeter if needed
    if not math.isfinite(perim) or perim <= 0:
        perim = float(sk_perimeter(mask.astype(bool), neighborhood=8))
    perim = float(max(perim, 1.0))

    major = float(getattr(prop, "major_axis_length", 0.0) or 0.0)
    minor = float(getattr(prop, "minor_axis_length", 0.0) or 0.0)
    minor = float(max(minor, 1e-6))
    aspect = float(major / minor) if major > 0 else 1.0

    equiv_d = float(getattr(prop, "equivalent_diameter", 0.0) or 0.0)
    ecc = float(getattr(prop, "eccentricity", 0.0) or 0.0)
    sol = float(getattr(prop, "solidity", 0.0) or 0.0)
    ext = float(getattr(prop, "extent", 0.0) or 0.0)

    circ = float((4.0 * math.pi * area) / (perim * perim))
    comp = float(perim / math.sqrt(area))

    return {
        "area": area,
        "perimeter": perim,
        "equiv_diameter": equiv_d,
        "major_axis": float(major),
        "minor_axis": float(minor),
        "aspect_ratio": aspect,
        "eccentricity": ecc,
        "solidity": sol,
        "extent": ext,
        "circularity": circ,
        "compactness": comp,
    }


def build_row(mask_path: Path) -> FeatureRow | None:
    try:
        if mask_path.name.startswith("._"):
            return None
        folder = mask_path.parent.name
        cid, cname = parse_class_from_folder(folder)
        slide_id = parse_slide_id(mask_path.stem)

        mask = load_mask_binary(mask_path)
        h, w = int(mask.shape[0]), int(mask.shape[1])
        feats = extract_features_from_mask(mask)
        if feats is None:
            return None

        return FeatureRow(
            path=mask_path.as_posix(),
            folder=folder,
            class_id=cid,
            class_name=cname,
            slide_id=slide_id,
            height=h,
            width=w,
            area=float(feats["area"]),
            perimeter=float(feats["perimeter"]),
            equiv_diameter=float(feats["equiv_diameter"]),
            major_axis=float(feats["major_axis"]),
            minor_axis=float(feats["minor_axis"]),
            aspect_ratio=float(feats["aspect_ratio"]),
            eccentricity=float(feats["eccentricity"]),
            solidity=float(feats["solidity"]),
            extent=float(feats["extent"]),
            circularity=float(feats["circularity"]),
            compactness=float(feats["compactness"]),
        )
    except Exception:
        # keep pipeline robust; caller can log counts
        return None


def row_to_dict(r: FeatureRow) -> dict[str, Any]:
    return {
        "path": r.path,
        "folder": r.folder,
        "class_id": r.class_id,
        "class_name": r.class_name,
        "slide_id": r.slide_id,
        "height": r.height,
        "width": r.width,
        "area": r.area,
        "perimeter": r.perimeter,
        "equiv_diameter": r.equiv_diameter,
        "major_axis": r.major_axis,
        "minor_axis": r.minor_axis,
        "aspect_ratio": r.aspect_ratio,
        "eccentricity": r.eccentricity,
        "solidity": r.solidity,
        "extent": r.extent,
        "circularity": r.circularity,
        "compactness": r.compactness,
    }

