import argparse
import csv
import os
import random
import re
from collections import Counter, defaultdict


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_dir_by_name(start_dir: str, target_name: str, max_depth: int = 10) -> str | None:
    start_dir = os.path.abspath(start_dir)
    if not os.path.isdir(start_dir):
        return None

    queue: list[tuple[str, int]] = [(start_dir, 0)]
    seen: set[str] = set()
    while queue:
        cur, depth = queue.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    if entry.name == target_name:
                        return entry.path
                    if depth < max_depth:
                        queue.append((entry.path, depth + 1))
        except (PermissionError, FileNotFoundError, OSError):
            continue
    return None


SLIDE_RE = re.compile(r"slide\s*(\d+)", re.IGNORECASE)


def parse_slide_id(filename: str) -> str:
    """
    Extract slide id from a filename.
    Example: "Slide 1 (1,220,356,245,381).png" -> "slide_1"
    """
    m = SLIDE_RE.search(filename)
    if m:
        return f"slide_{m.group(1)}"
    return "slide_unknown"


def list_samples(
    resnet_data_dir: str, scan_cap_per_class: int
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """
    Return samples as (path, label_dir_name, slide_id) and sorted class list.
    """
    class_dirs = sorted(
        d
        for d in os.listdir(resnet_data_dir)
        if os.path.isdir(os.path.join(resnet_data_dir, d))
    )
    samples: list[tuple[str, str, str]] = []
    for cls in class_dirs:
        cdir = os.path.join(resnet_data_dir, cls)
        taken = 0
        with os.scandir(cdir) as it:
            for entry in it:
                if not entry.is_file(follow_symlinks=False):
                    continue
                ext = os.path.splitext(entry.name)[1].lower()
                if ext not in IMG_EXTS:
                    continue
                slide = parse_slide_id(entry.name)
                samples.append((entry.path, cls, slide))
                taken += 1
                if scan_cap_per_class > 0 and taken >= scan_cap_per_class:
                    break
    return samples, class_dirs


def greedy_group_stratified_split(
    slide_to_label_counts: dict[str, Counter],
    classes: list[str],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, str]:
    """
    Assign each slide_id to one of {train,val,test} to approximate desired class ratios.
    Greedy algorithm minimizing squared error to targets.
    """
    rng = random.Random(seed)
    slides = list(slide_to_label_counts.keys())
    rng.shuffle(slides)
    slides.sort(key=lambda s: sum(slide_to_label_counts[s].values()), reverse=True)

    total_per_class = Counter()
    for s in slides:
        total_per_class.update(slide_to_label_counts[s])

    split_names = ("train", "val", "test")
    targets: dict[str, dict[str, float]] = {
        split: {c: total_per_class[c] * r for c, r in zip(classes, [0.0] * len(classes))}
        for split in split_names
    }
    # Build targets with ratios
    for split, r in zip(split_names, ratios):
        targets[split] = {c: total_per_class[c] * r for c in classes}

    counts: dict[str, Counter] = {split: Counter() for split in split_names}
    sizes: dict[str, int] = {split: 0 for split in split_names}

    def cost_if_assign(split: str, slide: str) -> float:
        new_counts = counts[split] + slide_to_label_counts[slide]
        # squared error over classes
        err = 0.0
        for c in classes:
            diff = new_counts[c] - targets[split][c]
            err += diff * diff
        # mild size regularizer to keep overall ratio stable
        new_size = sizes[split] + sum(slide_to_label_counts[slide].values())
        total_size = sum(sizes.values()) + sum(slide_to_label_counts[slide].values())
        desired = total_size * dict(zip(split_names, ratios))[split]
        err += 0.01 * (new_size - desired) * (new_size - desired)
        return err

    assignment: dict[str, str] = {}
    for slide in slides:
        best_split = min(split_names, key=lambda sp: cost_if_assign(sp, slide))
        assignment[slide] = best_split
        counts[best_split].update(slide_to_label_counts[slide])
        sizes[best_split] += sum(slide_to_label_counts[slide].values())

    return assignment


def ensure_train_has_all_classes(
    slide_assignment: dict[str, str],
    slide_to_label_counts: dict[str, Counter],
    classes: list[str],
    prefer_donor_splits: tuple[str, ...] = ("val", "test"),
) -> dict[str, str]:
    """
    Fix-up step: ensure train contains every class at least once.
    If a class is missing in train, move one slide containing that class into train.
    """
    # compute current train counts
    def compute_split_counts() -> dict[str, Counter]:
        out: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
        for slide, sp in slide_assignment.items():
            out[sp].update(slide_to_label_counts[slide])
        return out

    counts = compute_split_counts()
    missing = [c for c in classes if counts["train"].get(c, 0) <= 0]
    if not missing:
        return slide_assignment

    # For each missing class, steal a slide from val/test that has the most of that class.
    for cls in missing:
        best_slide = None
        best_cnt = 0
        for slide, sp in slide_assignment.items():
            if sp == "train":
                continue
            if sp not in prefer_donor_splits:
                continue
            cnt = slide_to_label_counts[slide].get(cls, 0)
            if cnt > best_cnt:
                best_cnt = cnt
                best_slide = slide
        if best_slide is None:
            continue
        slide_assignment[best_slide] = "train"
        counts = compute_split_counts()

    return slide_assignment


def ensure_split_class_coverage(
    slide_assignment: dict[str, str],
    slide_to_label_counts: dict[str, Counter],
    classes: list[str],
    target_split: str,
    protected_splits: tuple[str, ...] = ("train",),
) -> tuple[dict[str, str], list[str]]:
    """
    Try to ensure `target_split` has every class at least once.
    We are allowed to move slides from other splits, but must not make any split in
    `protected_splits` lose class coverage (i.e. each class must remain >0).
    Returns (assignment, still_missing_classes).
    """
    def compute_split_counts() -> dict[str, Counter]:
        sc: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
        for slide, sp in slide_assignment.items():
            sc[sp].update(slide_to_label_counts[slide])
        return sc

    split_counts = compute_split_counts()
    missing = [c for c in classes if split_counts[target_split].get(c, 0) <= 0]
    if not missing:
        return slide_assignment, []

    def can_donate(donor_split: str, slide: str, cls: str) -> bool:
        if donor_split == target_split:
            return False
        if slide_to_label_counts[slide].get(cls, 0) <= 0:
            return False
        if donor_split not in protected_splits:
            return True
        return (split_counts[donor_split].get(cls, 0) - slide_to_label_counts[slide].get(cls, 0)) > 0

    for cls in list(missing):
        best_slide = None
        best_cnt = 0
        for slide, sp in slide_assignment.items():
            if not can_donate(sp, slide, cls):
                continue
            cnt = slide_to_label_counts[slide].get(cls, 0)
            if cnt > best_cnt:
                best_cnt = cnt
                best_slide = slide
        if best_slide is None:
            continue
        slide_assignment[best_slide] = target_split
        split_counts = compute_split_counts()

    still_missing = [c for c in classes if split_counts[target_split].get(c, 0) <= 0]
    return slide_assignment, still_missing


def write_csv(path: str, rows: list[tuple[str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "label"])
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-dir", default="F:/")
    ap.add_argument("--resnet-data-dir", default=None)
    ap.add_argument("--resnet-data-path-file", default=None)
    ap.add_argument("--out-dir", default="./splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--scan-cap-per-class", type=int, default=0)
    ap.add_argument("--ensure-eval-coverage", action="store_true", default=True)
    ap.add_argument("--no-ensure-eval-coverage", action="store_false", dest="ensure_eval_coverage")
    ap.add_argument("--balance-train", action="store_true", default=True)
    ap.add_argument("--no-balance-train", action="store_false", dest="balance_train")
    ap.add_argument("--eval-cap-per-class", type=int, default=0)
    args = ap.parse_args()

    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit("train/val/test ratios must sum to 1.0")

    resnet_data_dir = args.resnet_data_dir
    if args.resnet_data_path_file:
        with open(args.resnet_data_path_file, "r", encoding="utf-8") as f:
            resnet_data_dir = f.read().strip().strip("\"'")

    if resnet_data_dir is None:
        found = find_dir_by_name(args.start_dir, "Resnet_Data", max_depth=6)
        if not found:
            print(f"Could not find Resnet_Data under: {args.start_dir}")
            print("hint: use --resnet-data-path-file to avoid Chinese path issues")
            return 1
        resnet_data_dir = found

    print(f"Resnet_Data: {resnet_data_dir}", flush=True)
    samples, classes = list_samples(resnet_data_dir, scan_cap_per_class=args.scan_cap_per_class)
    if not samples:
        print("No images found.")
        return 1

    slide_to_label_counts: dict[str, Counter] = defaultdict(Counter)
    for _, label, slide in samples:
        slide_to_label_counts[slide][label] += 1

    unique_slides = len(slide_to_label_counts)
    print(f"num_samples: {len(samples)}", flush=True)
    print(f"num_classes: {len(classes)}", flush=True)
    print(f"num_unique_slides: {unique_slides}", flush=True)
    if unique_slides < 10:
        print("warning: very few slides; grouped split may be less stable.")

    slide_assignment = greedy_group_stratified_split(
        slide_to_label_counts=slide_to_label_counts,
        classes=classes,
        ratios=ratios,
        seed=args.seed,
    )
    slide_assignment = ensure_train_has_all_classes(
        slide_assignment=slide_assignment,
        slide_to_label_counts=slide_to_label_counts,
        classes=classes,
    )
    if args.ensure_eval_coverage:
        slide_assignment, miss_val = ensure_split_class_coverage(
            slide_assignment=slide_assignment,
            slide_to_label_counts=slide_to_label_counts,
            classes=classes,
            target_split="val",
            protected_splits=("train",),
        )
        slide_assignment, miss_test = ensure_split_class_coverage(
            slide_assignment=slide_assignment,
            slide_to_label_counts=slide_to_label_counts,
            classes=classes,
            target_split="test",
            protected_splits=("train", "val"),
        )
        if miss_val:
            print(f"warning: val missing classes: {miss_val}", flush=True)
        if miss_test:
            print(f"warning: test missing classes: {miss_test}", flush=True)

    by_split: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    for path, label, slide in samples:
        sp = slide_assignment.get(slide, "train")
        by_split[sp].append((path, label))

    rng = random.Random(args.seed)

    def downsample_balanced(rows: list[tuple[str, str]], cap_per_class: int | None) -> list[tuple[str, str]]:
        if not rows:
            return []
        by_cls: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for p, y in rows:
            by_cls[y].append((p, y))
        for y in by_cls:
            rng.shuffle(by_cls[y])
        if cap_per_class is None:
            cap = min(len(by_cls.get(y, [])) for y in classes)
        else:
            cap = cap_per_class
        if cap <= 0:
            raise RuntimeError(
                "Cannot balance: at least one class has 0 samples in this split. "
                "Try increasing --scan-cap-per-class or disable balancing."
            )
        out: list[tuple[str, str]] = []
        for y in classes:
            out.extend(by_cls[y][:cap])
        rng.shuffle(out)
        return out

    if args.balance_train:
        train_before = len(by_split["train"])
        by_split["train"] = downsample_balanced(by_split["train"], cap_per_class=None)
        print(f"train_downsampled: {train_before} -> {len(by_split['train'])}")

    if args.eval_cap_per_class and args.eval_cap_per_class > 0:
        for sp in ("val", "test"):
            before = len(by_split[sp])
            by_split[sp] = downsample_balanced(by_split[sp], cap_per_class=args.eval_cap_per_class)
            print(f"{sp}_capped: {before} -> {len(by_split[sp])}")

    for sp in ("train", "val", "test"):
        c = Counter(y for _, y in by_split[sp])
        total = sum(c.values())
        print(f"\n[{sp}] total={total}")
        for cls in classes:
            print(f"  {cls}: {c.get(cls, 0)}")

    out_dir = os.path.abspath(args.out_dir)
    write_csv(os.path.join(out_dir, "train.csv"), by_split["train"])
    write_csv(os.path.join(out_dir, "val.csv"), by_split["val"])
    write_csv(os.path.join(out_dir, "test.csv"), by_split["test"])
    print(f"\nWrote CSV splits to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

