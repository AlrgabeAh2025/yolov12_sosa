#!/usr/bin/env python3
"""
سكربت دمج مجموعات بيانات YOLO
Merge YOLO datasets script

يدمج عدة مجموعات بيانات YOLO مع:
- توحيد الفئات إلى فئة واحدة (سوسة النخيل)
- الاحتفاظ بتسميات سوسة النخيل فقط (بما فيها RF في date-palm-insects)
- حذف الصور والتسميات التي لا تحتوي على سوسة النخيل
- دعم تحويل polygon segmentation إلى bounding boxes
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import yaml
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple


# أسماء/اختصارات معروفة لسوسة النخيل الحمراء (بعد التطبيع)
RPW_EXACT_ALIASES: Set[str] = {
    "rf",  # Rhynchophorus ferrugineus في DATE-PALM-INSECTS
    "rpw",
    "redpalmweevil",
    "redpalmweevilpresent",
    "redweevil",
    "rhynchophorusferrugineus",
}

# فئات أخرى حشرات/آفات — تُستبعد صراحةً
NON_RPW_EXACT: Set[str] = {
    "db",
    "oe",
    "object",
    "undefined",
    "noctuidae",
    "tutaabsoluta",
    "whitefly",
    "insect",
}


def normalize_class_name(name: str) -> str:
    """Normalize class name for comparison: lowercase, alphanumeric only."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_rpw_class(class_name: str) -> bool:
    """
    True if the class label refers to red palm weevil (سوسة النخيل).
    RF is treated as RPW (Rhynchophorus ferrugineus).
    """
    n = normalize_class_name(class_name)
    if not n:
        return False
    if n in NON_RPW_EXACT:
        return False
    if n in RPW_EXACT_ALIASES:
        return True
    if "weevil" in n and ("palm" in n or "red" in n or "rpw" in n):
        return True
    if n.startswith("rpw") or n.endswith("rpw"):
        return True
    return False


def class_id_to_name(class_id: int, names: List) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, f"class_{class_id}"))
    if class_id < len(names):
        return str(names[class_id])
    return f"class_{class_id}"


def parse_yolo_label(line: str) -> Tuple[int, List[float]]:
    parts = line.strip().split()
    class_id = int(parts[0])
    coords = [float(x) for x in parts[1:]]
    return class_id, coords


def polygon_to_bbox(coords: List[float]) -> Tuple[float, float, float, float]:
    xs = coords[0::2]
    ys = coords[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2
    width = xmax - xmin
    height = ymax - ymin
    return x_center, y_center, width, height


def read_data_yaml(dataset_path: Path) -> dict:
    yaml_path = dataset_path / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found in {dataset_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_names(config: dict) -> List[str]:
    names = config.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x) if str(x).isdigit() else x)]
    return list(names)


def get_image_path(label_path: Path, dataset_path: Path, splits: List[str]) -> Path | None:
    label_name = label_path.stem
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]

    for split in splits:
        images_dir = dataset_path / split / "images"
        if not images_dir.exists():
            continue
        for ext in image_extensions:
            img_path = images_dir / f"{label_name}{ext}"
            if img_path.exists():
                return img_path
    return None


def filter_label_lines(
    lines: Iterable[str],
    class_names: List[str],
    stats: dict,
) -> List[str]:
    """Keep only RPW annotations; remap to class 0."""
    new_lines: List[str] = []
    for line in lines:
        if not line.strip():
            continue
        class_id, coords = parse_yolo_label(line)
        orig_name = class_id_to_name(class_id, class_names)

        if not is_rpw_class(orig_name):
            stats["skipped_non_rpw"] += 1
            stats["skipped_by_class"][orig_name] = stats["skipped_by_class"].get(orig_name, 0) + 1
            continue

        stats["kept_rpw"] += 1
        stats["kept_by_class"][orig_name] = stats["kept_by_class"].get(orig_name, 0) + 1

        if len(coords) == 4:
            new_line = f"0 {' '.join(map(str, coords))}\n"
            stats["bbox_labels"] += 1
        else:
            x_center, y_center, width, height = polygon_to_bbox(coords)
            new_line = f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
            stats["polygon_labels"] += 1
        new_lines.append(new_line)
    return new_lines


def discover_datasets(root: Path, exclude: Set[Path]) -> List[Path]:
    """Find dataset directories containing data.yaml under root."""
    found: List[Path] = []
    exclude_resolved = {p.resolve() for p in exclude}
    for yaml_file in sorted(root.glob("*/data.yaml")):
        ds_path = yaml_file.parent.resolve()
        if ds_path in exclude_resolved:
            continue
        found.append(ds_path)
    return found


def merge_datasets(
    dataset_paths: List[Path],
    output_path: Path,
    unified_class_name: str = "red_palm_weevil",
    splits: List[str] | None = None,
) -> None:
    if splits is None:
        splits = ["train", "valid", "test"]

    if not dataset_paths:
        print("Error: No datasets to merge.")
        sys.exit(1)

    print("=" * 70)
    print("YOLO Dataset Merger (RPW-only)")
    print("=" * 70)

    configs: List[Tuple[Path, dict, List[str]]] = []
    print("\nReading dataset configurations...")
    for ds_path in dataset_paths:
        try:
            config = read_data_yaml(ds_path)
            names = resolve_names(config)
            configs.append((ds_path, config, names))
            rpw_names = [n for n in names if is_rpw_class(n)]
            print(f"\n  {ds_path.name}")
            print(f"    All classes: {names}")
            print(f"    RPW classes (kept): {rpw_names or '(none matched — check aliases)'}")
            skipped = [n for n in names if not is_rpw_class(n)]
            if skipped:
                print(f"    Non-RPW (removed): {skipped}")
        except FileNotFoundError as e:
            print(f"  Skip {ds_path}: {e}")

    if not configs:
        print("Error: No valid datasets found.")
        sys.exit(1)

    output_path.mkdir(parents=True, exist_ok=True)

    stats = {
        "datasets": len(configs),
        "total_label_files": 0,
        "images_copied": 0,
        "images_skipped_no_rpw": 0,
        "images_missing": 0,
        "kept_rpw": 0,
        "skipped_non_rpw": 0,
        "bbox_labels": 0,
        "polygon_labels": 0,
        "kept_by_class": {},
        "skipped_by_class": {},
    }

    for split in splits:
        print(f"\n{'=' * 70}")
        print(f"Processing split: {split}")
        print(f"{'=' * 70}")

        out_images_dir = output_path / split / "images"
        out_labels_dir = output_path / split / "labels"
        out_images_dir.mkdir(parents=True, exist_ok=True)
        out_labels_dir.mkdir(parents=True, exist_ok=True)

        split_images = 0

        for ds_idx, (dataset_path, config, class_names) in enumerate(configs, 1):
            labels_dir = dataset_path / split / "labels"
            if not labels_dir.exists():
                print(f"  [{ds_idx}] {dataset_path.name}: no '{split}' split")
                continue

            label_files = list(labels_dir.glob("*.txt"))
            print(f"  [{ds_idx}] {dataset_path.name}: {len(label_files)} label files")

            for label_file in label_files:
                stats["total_label_files"] += 1

                img_path = get_image_path(label_file, dataset_path, splits)
                if img_path is None:
                    stats["images_missing"] += 1
                    continue

                try:
                    with open(label_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                except OSError as e:
                    print(f"    Error reading {label_file}: {e}")
                    continue

                new_lines = filter_label_lines(lines, class_names, stats)
                if not new_lines:
                    stats["images_skipped_no_rpw"] += 1
                    continue

                prefix = f"{dataset_path.name}_"
                new_base = prefix + label_file.stem
                new_img_path = out_images_dir / f"{new_base}{img_path.suffix}"
                new_label_path = out_labels_dir / f"{new_base}.txt"

                try:
                    shutil.copy2(img_path, new_img_path)
                    with open(new_label_path, "w", encoding="utf-8") as f:
                        f.writelines(new_lines)
                    split_images += 1
                    stats["images_copied"] += 1
                except OSError as e:
                    print(f"    Error copying {img_path}: {e}")

        print(f"  Split '{split}': {split_images} images with RPW labels")

    merged_from = [
        {
            "name": ds_path.name,
            "path": str(ds_path.resolve()),
            "original_classes": names,
            "rpw_classes": [n for n in names if is_rpw_class(n)],
        }
        for ds_path, _, names in configs
    ]

    unified_config = {
        "path": str(output_path.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "nc": 1,
        "names": [unified_class_name],
        "merged_from": merged_from,
        "filter": "red_palm_weevil_only (RF/rpw/weevil aliases)",
    }
    if (output_path / "test" / "images").exists() and any(
        (output_path / "test" / "images").iterdir()
    ):
        unified_config["test"] = "test/images"

    yaml_path = output_path / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(unified_config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    print(f"\n{'=' * 70}")
    print("Merge Summary")
    print(f"{'=' * 70}")
    print(f"  Datasets merged: {stats['datasets']}")
    print(f"  Images copied (with RPW): {stats['images_copied']}")
    print(f"  Images skipped (no RPW labels): {stats['images_skipped_no_rpw']}")
    print(f"  Missing image files: {stats['images_missing']}")
    print(f"  RPW instances kept: {stats['kept_rpw']}")
    print(f"  Non-RPW instances removed: {stats['skipped_non_rpw']}")

    if stats["kept_by_class"]:
        print("\n  Kept instances by original class:")
        for cls, count in sorted(stats["kept_by_class"].items(), key=lambda x: -x[1]):
            print(f"    - {cls}: {count}")

    if stats["skipped_by_class"]:
        print("\n  Removed instances by original class:")
        for cls, count in sorted(stats["skipped_by_class"].items(), key=lambda x: -x[1]):
            print(f"    - {cls}: {count}")

    print(f"\n  Unified class: '{unified_class_name}' (id=0)")
    print(f"  Output: {output_path}")
    print(f"  data.yaml: {yaml_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Merge multiple YOLO datasets; keep red palm weevil (RPW/RF) only.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # دمج كل المجلدات التي تحتوي data.yaml في جذر المشروع
  python merge_datasets.py --auto

  # دمج مجموعات محددة
  python merge_datasets.py red-palm-weevil-1 RPW-detection-1 DATE-PALM-INSECTS-1

  # مخرجات مخصصة
  python merge_datasets.py --auto -o merged_weevil_dataset
        """,
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Paths to dataset directories (each must contain data.yaml)",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-discover all */data.yaml datasets in --root (default: project root)",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Root directory for --auto discovery (default: parent of scripts/)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="merged_weevil_dataset",
        help="Output directory (default: merged_weevil_dataset)",
    )
    parser.add_argument(
        "--class-name",
        "-c",
        type=str,
        default="red_palm_weevil",
        help="Unified class name (default: red_palm_weevil)",
    )
    parser.add_argument(
        "--splits",
        "-s",
        nargs="+",
        default=["train", "valid", "test"],
        help="Splits to process (default: train valid test)",
    )

    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    project_root = Path(args.root).resolve() if args.root else script_dir.parent
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (project_root / output_path).resolve()

    exclude = {output_path, project_root / "data"}

    if args.auto:
        dataset_paths = discover_datasets(project_root, exclude=exclude)
        if args.datasets:
            for p in args.datasets:
                dataset_paths.append(Path(p).resolve())
            dataset_paths = sorted(set(dataset_paths))
        print(f"Auto-discovered {len(dataset_paths)} datasets under {project_root}")
    elif args.datasets:
        dataset_paths = []
        for p in args.datasets:
            dp = Path(p)
            if not dp.is_absolute():
                dp = project_root / dp
            dp = dp.resolve()
            if not dp.exists():
                print(f"Error: Dataset not found: {dp}")
                sys.exit(1)
            dataset_paths.append(dp)
    else:
        parser.error("Provide dataset paths or use --auto")

    for dp in dataset_paths:
        if not (dp / "data.yaml").exists():
            print(f"Error: data.yaml not found in {dp}")
            sys.exit(1)

    merge_datasets(
        dataset_paths=dataset_paths,
        output_path=output_path,
        unified_class_name=args.class_name,
        splits=args.splits,
    )


if __name__ == "__main__":
    main()
