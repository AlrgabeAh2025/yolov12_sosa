#!/usr/bin/env python3
"""
Merge weevil (class 0) and infestation-damage (class 1) YOLO datasets.

- Weevil sources: same RPW filtering as merge_datasets.py → weevil_insect (id=0)
- Damage root: optional YOLO layout (train/valid/test) → infestation_damage (id=1)
- Output: merged_rpw_dual_dataset/ with nc=2 data.yaml

If --damage-root is missing or has no images, the merge still succeeds with weevil-only
data and empty damage split folders; add damage images later and re-run.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Set, Tuple

import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# Reuse RPW merge helpers from the single-class merger
from merge_datasets import (
    discover_datasets,
    filter_label_lines,
    get_image_path,
    parse_yolo_label,
    polygon_to_bbox,
    read_data_yaml,
    resolve_names,
)

DUAL_CLASS_NAMES = ["weevil_insect", "infestation_damage"]
DEFAULT_SPLITS = ["train", "valid", "test"]
WEEVIL_CLASS_ID = 0
DAMAGE_CLASS_ID = 1


def ensure_dual_scaffold(output_path: Path, splits: List[str]) -> None:
    """Create train/val/test image+label dirs (empty if no data yet)."""
    output_path.mkdir(parents=True, exist_ok=True)
    for split in splits:
        (output_path / split / "images").mkdir(parents=True, exist_ok=True)
        (output_path / split / "labels").mkdir(parents=True, exist_ok=True)


def remap_lines_to_class(lines: List[str], class_id: int, stats: dict) -> List[str]:
    """Remap every YOLO line to class_id; convert polygons to bboxes."""
    out: List[str] = []
    for line in lines:
        if not line.strip():
            continue
        _, coords = parse_yolo_label(line)
        if len(coords) == 4:
            new_line = f"{class_id} {' '.join(map(str, coords))}\n"
            stats["bbox_labels"] += 1
        else:
            x_center, y_center, width, height = polygon_to_bbox(coords)
            new_line = (
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
            )
            stats["polygon_labels"] += 1
        out.append(new_line)
        stats["instances"] += 1
    return out


def merge_weevil_sources(
    dataset_paths: List[Path],
    output_path: Path,
    splits: List[str],
    stats: dict,
) -> List[dict]:
    """Copy RPW-only images/labels as class 0."""
    configs: List[Tuple[Path, dict, List[str]]] = []
    for ds_path in dataset_paths:
        config = read_data_yaml(ds_path)
        names = resolve_names(config)
        configs.append((ds_path, config, names))

    merged_from: List[dict] = []

    for split in splits:
        out_images = output_path / split / "images"
        out_labels = output_path / split / "labels"

        for ds_path, _config, class_names in configs:
            labels_dir = ds_path / split / "labels"
            if not labels_dir.exists():
                continue

            for label_file in labels_dir.glob("*.txt"):
                stats["weevil_label_files"] += 1
                img_path = get_image_path(label_file, ds_path, splits)
                if img_path is None:
                    stats["weevil_images_missing"] += 1
                    continue

                with open(label_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                new_lines = filter_label_lines(lines, class_names, stats)
                if not new_lines:
                    stats["weevil_images_skipped_no_rpw"] += 1
                    continue

                prefix = f"{ds_path.name}_"
                new_base = prefix + label_file.stem
                shutil.copy2(img_path, out_images / f"{new_base}{img_path.suffix}")
                with open(out_labels / f"{new_base}.txt", "w", encoding="utf-8") as f:
                    f.writelines(new_lines)
                stats["weevil_images_copied"] += 1

    for ds_path, _, names in configs:
        from merge_datasets import is_rpw_class

        merged_from.append(
            {
                "role": "weevil_insect",
                "class_id": WEEVIL_CLASS_ID,
                "name": ds_path.name,
                "path": str(ds_path.resolve()),
                "original_classes": names,
                "rpw_classes": [n for n in names if is_rpw_class(n)],
            }
        )

    return merged_from


def merge_damage_root(
    damage_root: Path | None,
    output_path: Path,
    splits: List[str],
    stats: dict,
) -> dict | None:
    """Copy damage dataset; all labels → class 1. Returns merged_from entry or None."""
    if damage_root is None or not damage_root.exists():
        stats["damage_root_missing"] = True
        return None

    stats["damage_root"] = str(damage_root.resolve())
    damage_yaml = damage_root / "data.yaml"
    if damage_yaml.exists():
        cfg = read_data_yaml(damage_root)
        yaml_splits = cfg.get("splits")
        if yaml_splits and isinstance(yaml_splits, list):
            active_splits = yaml_splits
        else:
            active_splits = splits
    else:
        active_splits = splits

    prefix = f"{damage_root.name}_"
    any_copied = False

    for split in active_splits:
        labels_dir = damage_root / split / "labels"
        if not labels_dir.exists():
            continue

        out_images = output_path / split / "images"
        out_labels = output_path / split / "labels"

        for label_file in labels_dir.glob("*.txt"):
            stats["damage_label_files"] += 1
            img_path = get_image_path(label_file, damage_root, active_splits)
            if img_path is None:
                stats["damage_images_missing"] += 1
                continue

            with open(label_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            new_lines = remap_lines_to_class(lines, DAMAGE_CLASS_ID, stats)
            if not new_lines:
                stats["damage_images_skipped_empty"] += 1
                continue

            new_base = prefix + label_file.stem
            shutil.copy2(img_path, out_images / f"{new_base}{img_path.suffix}")
            with open(out_labels / f"{new_base}.txt", "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            stats["damage_images_copied"] += 1
            any_copied = True

    if not any_copied:
        stats["damage_empty"] = True

    return {
        "role": "infestation_damage",
        "class_id": DAMAGE_CLASS_ID,
        "name": damage_root.name,
        "path": str(damage_root.resolve()),
        "note": "All boxes remapped to class 1",
    }


def write_dual_yaml(
    output_path: Path,
    merged_from: List[dict],
    damage_meta: dict | None,
    include_test: bool,
) -> Path:
    config = {
        "path": str(output_path.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "nc": 2,
        "names": DUAL_CLASS_NAMES,
        "merged_from": merged_from,
        "classes": {
            "0": "weevil_insect - visible red palm weevil body",
            "1": "infestation_damage - visible palm damage signs (see docs/DUAL_LABELING.md)",
        },
    }
    if include_test:
        config["test"] = "test/images"
    if damage_meta:
        config["damage_source"] = damage_meta
    else:
        config["damage_source"] = {
            "status": "not_provided",
            "how_to_add": (
                "Place YOLO labels under <damage_root>/{train,valid,test}/labels "
                "and matching images under .../images, then re-run merge_dual_datasets.py "
                "with --damage-root"
            ),
        }

    yaml_path = output_path / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return yaml_path


def merge_dual(
    weevil_paths: List[Path],
    output_path: Path,
    damage_root: Path | None,
    splits: List[str],
) -> None:
    if not weevil_paths:
        print("Error: No weevil datasets to merge.")
        sys.exit(1)

    print("=" * 70)
    print("YOLO Dual Dataset Merger (weevil + infestation damage)")
    print("=" * 70)

    ensure_dual_scaffold(output_path, splits)

    stats = {
        "weevil_label_files": 0,
        "weevil_images_copied": 0,
        "weevil_images_skipped_no_rpw": 0,
        "weevil_images_missing": 0,
        "kept_rpw": 0,
        "skipped_non_rpw": 0,
        "bbox_labels": 0,
        "polygon_labels": 0,
        "kept_by_class": {},
        "skipped_by_class": {},
        "damage_label_files": 0,
        "damage_images_copied": 0,
        "damage_images_missing": 0,
        "damage_images_skipped_empty": 0,
        "instances": 0,
    }

    print("\nMerging weevil sources -> class 0 (weevil_insect)...")
    merged_from = merge_weevil_sources(weevil_paths, output_path, splits, stats)

    print("\nMerging damage source -> class 1 (infestation_damage)...")
    if damage_root and damage_root.exists():
        print(f"  Damage root: {damage_root}")
    else:
        print("  No damage root (or path missing) - output will be weevil-only until you add one.")

    damage_meta = merge_damage_root(damage_root, output_path, splits, stats)

    test_dir = output_path / "test" / "images"
    include_test = test_dir.exists() and any(test_dir.iterdir())

    yaml_path = write_dual_yaml(output_path, merged_from, damage_meta, include_test)

    print(f"\n{'=' * 70}")
    print("Merge Summary")
    print(f"{'=' * 70}")
    print(f"  Weevil datasets: {len(weevil_paths)}")
    print(f"  Weevil images copied: {stats['weevil_images_copied']}")
    print(f"  Damage images copied: {stats['damage_images_copied']}")
    if stats.get("damage_empty") or stats.get("damage_root_missing"):
        print("  Damage: none yet (valid dual yaml + folders created)")
    print(f"  Classes: {DUAL_CLASS_NAMES}")
    print(f"  Output: {output_path}")
    print(f"  data.yaml: {yaml_path}")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge RPW weevil datasets (class 0) and optional damage dataset (class 1).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Weevil auto-discover + default output (damage optional / empty)
  python merge_dual_datasets.py --weevil-auto

  # Explicit weevil sets and damage folder
  python merge_dual_datasets.py --weevil-auto --damage-root data/infestation_damage

  # Same sources as merged_weevil_dataset, dual output
  python merge_dual_datasets.py red-palm-weevil-1 RPW-detection-1 -o merged_rpw_dual_dataset
        """,
    )
    parser.add_argument(
        "weevil_datasets",
        nargs="*",
        help="Weevil dataset dirs (each with data.yaml). Used with or without --weevil-auto.",
    )
    parser.add_argument(
        "--weevil-auto",
        action="store_true",
        help="Auto-discover weevil */data.yaml under --root (excludes output & damage roots)",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Project root for discovery (default: parent of scripts/)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="merged_rpw_dual_dataset",
        help="Output directory (default: merged_rpw_dual_dataset)",
    )
    parser.add_argument(
        "--damage-root",
        type=str,
        default="data/infestation_damage",
        help="YOLO folder for infestation_damage (class 1). May be empty/missing.",
    )
    parser.add_argument(
        "--no-damage",
        action="store_true",
        help="Skip damage merge entirely (do not read --damage-root)",
    )
    parser.add_argument(
        "--splits",
        "-s",
        nargs="+",
        default=DEFAULT_SPLITS,
        help="Splits to process (default: train valid test)",
    )

    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    project_root = Path(args.root).resolve() if args.root else script_dir.parent

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (project_root / output_path).resolve()

    damage_root: Path | None = None
    if not args.no_damage:
        damage_root = Path(args.damage_root)
        if not damage_root.is_absolute():
            damage_root = (project_root / damage_root).resolve()

    exclude: Set[Path] = {
        output_path,
        project_root / "data",
        project_root / "merged_weevil_dataset",
        project_root / "merged_rpw_dual_dataset",
    }
    if damage_root:
        exclude.add(damage_root)

    weevil_paths: List[Path] = []
    if args.weevil_auto:
        weevil_paths = discover_datasets(project_root, exclude=exclude)
    for p in args.weevil_datasets:
        dp = Path(p)
        if not dp.is_absolute():
            dp = project_root / dp
        weevil_paths.append(dp.resolve())
    weevil_paths = sorted(set(weevil_paths))

    if not weevil_paths:
        parser.error("Provide weevil dataset paths or use --weevil-auto")

    for dp in weevil_paths:
        if not (dp / "data.yaml").exists():
            print(f"Error: data.yaml not found in {dp}")
            sys.exit(1)

    merge_dual(
        weevil_paths=weevil_paths,
        output_path=output_path,
        damage_root=damage_root,
        splits=args.splits,
    )


if __name__ == "__main__":
    main()
