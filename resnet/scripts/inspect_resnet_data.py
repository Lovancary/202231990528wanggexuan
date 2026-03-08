import os
import sys
from collections import Counter


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images_and_depth(class_dir: str) -> tuple[int, int]:
    img_count = 0
    max_depth = 0
    for dirpath, _, filenames in os.walk(class_dir):
        rel = os.path.relpath(dirpath, class_dir)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > max_depth:
            max_depth = depth
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMG_EXTS:
                img_count += 1
    return img_count, max_depth


def find_dir_by_name(start_dir: str, target_name: str, max_depth: int = 8) -> str | None:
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


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) >= 2 else os.getcwd()
    root = arg
    if os.path.isdir(root) and os.path.basename(root).lower() != "resnet_data":
        found = find_dir_by_name(root, "Resnet_Data")
        if found:
            root = found

    print(f"root: {root}")
    print(f"exists: {os.path.exists(root)}")
    if not os.path.exists(root):
        print("hint: pass a parent directory like F:\\ and let it auto-find Resnet_Data")
        return 1

    class_dirs = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    print(f"num_class_dirs: {len(class_dirs)}")
    print("class_dirs_first30:")
    for d in class_dirs[:30]:
        print(f" - {d}")

    ext_counts: Counter[str] = Counter()
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMG_EXTS:
                ext_counts[ext] += 1
    print(f"image_ext_distribution: {dict(ext_counts)}")

    rows: list[tuple[str, int, int]] = []
    global_max_depth = 0
    for d in class_dirs:
        cdir = os.path.join(root, d)
        cnt, depth = count_images_and_depth(cdir)
        rows.append((d, cnt, depth))
        global_max_depth = max(global_max_depth, depth)

    print(f"max_subdir_depth_under_class: {global_max_depth}")

    rows_by_cnt = sorted(rows, key=lambda x: x[1], reverse=True)
    print("counts_by_class_top10:")
    for d, cnt, depth in rows_by_cnt[:10]:
        print(f"{cnt}\tdepth={depth}\t{d}")

    print("counts_by_class_bottom10:")
    for d, cnt, depth in sorted(rows, key=lambda x: x[1])[:10]:
        print(f"{cnt}\tdepth={depth}\t{d}")

    total = sum(cnt for _, cnt, _ in rows)
    print(f"total_images: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

