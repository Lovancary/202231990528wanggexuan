from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    src = project_root / "resnet" / "splits_3000"
    legacy_dir = project_root / "resnet" / "outputs" / "legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        print("no_splits_3000_found")
        return 0

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = legacy_dir / f"splits_3000_{ts}"
    shutil.move(str(src), str(dst))
    print("archived_to:", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

