from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Sample:
    image_path: str
    label: str


def read_samples(csv_path: str | Path) -> list[Sample]:
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        if "image_path" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(
                f"CSV must have columns image_path,label. Got: {reader.fieldnames}"
            )
        return [Sample(row["image_path"], row["label"]) for row in reader]


class RbcCsvDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        classes: list[str] | None = None,
        transform: Callable | None = None,
    ) -> None:
        self.samples = read_samples(csv_path)
        self.transform = transform

        if classes is None:
            classes = sorted({s.label for s in self.samples})
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        missing = sorted({s.label for s in self.samples} - set(self.classes))
        if missing:
            raise ValueError(f"CSV contains labels not in classes: {missing[:20]}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s.image_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        y = self.class_to_idx[s.label]
        return img, y, s.image_path

