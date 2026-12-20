#!/usr/bin/env python3
"""Report image and instance counts per class in merged_rpw_dual_dataset."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "merged_rpw_dual_dataset"


def count_root(data_root: Path) -> None:
    for split in ("train", "valid", "test"):
        labels_dir = data_root / split / "labels"
        if not labels_dir.is_dir():
            continue
        inst = Counter()
        files: Counter[str] = Counter()
        for lf in labels_dir.glob("*.txt"):
            ids = []
            for line in lf.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                ids.append(int(line.split()[0]))
            for i in ids:
                inst[i] += 1
            files["_".join(str(x) for x in sorted(set(ids)) or ["empty"])] += 1
        n_img = len(list((data_root / split / "images").glob("*")))
        print(f"{split}: images={n_img} instances={dict(inst)} file_class_sets={dict(files)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT_DATA)
    args = p.parse_args()
    count_root(args.root.resolve())


if __name__ == "__main__":
    main()