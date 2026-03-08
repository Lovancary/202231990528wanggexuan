import argparse
import csv
import os
import random
from collections import defaultdict


def read_csv(path: str) -> list[tuple[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return [(row["image_path"], row["label"]) for row in r]


def write_csv(path: str, rows: list[tuple[str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "label"])
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-train-csv", required=True, help="Path to base train.csv")
    ap.add_argument("--out-train-csv", required=True, help="Path to write subset train csv")
    ap.add_argument("--per-class", type=int, required=True, help="Samples per class to keep")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = read_csv(args.in_train_csv)
    by_cls: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for p, y in rows:
        by_cls[y].append((p, y))

    rng = random.Random(args.seed)
    out: list[tuple[str, str]] = []
    for y, items in by_cls.items():
        rng.shuffle(items)
        out.extend(items[: args.per_class])

    rng.shuffle(out)
    write_csv(args.out_train_csv, out)
    print(f"wrote: {args.out_train_csv}")
    print(f"total: {len(out)}  per_class: {args.per_class}  classes: {len(by_cls)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

