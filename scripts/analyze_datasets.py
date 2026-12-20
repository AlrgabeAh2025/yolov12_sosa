#!/usr/bin/env python3
"""
تحليل مجموعات بيانات YOLO
Analyze YOLO datasets

يحلل مجموعة بيانات ويظهر:
- عدد الصور والتسميات في كل split
- وجود الصور المقابلة للتسميات
- توزيع الفئات
- تنسيق التسميات (bbox vs polygon)
"""

from __future__ import annotations

import argparse
import yaml
from pathlib import Path
from typing import Dict, List, Tuple


def parse_yolo_label(line: str) -> Tuple[int, List[float], str]:
    """
    Parse a YOLO label line and detect format.
    Returns (class_id, coordinates, format_type)
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return None, None, "invalid"
    
    class_id = int(parts[0])
    coords = [float(x) for x in parts[1:]]
    
    if len(coords) == 4:
        return class_id, coords, "bbox"
    elif len(coords) % 2 == 0:
        return class_id, coords, "polygon"
    else:
        return class_id, coords, "unknown"


def analyze_dataset(dataset_path: Path) -> Dict:
    """Analyze a YOLO dataset and return statistics."""
    
    print("=" * 70)
    print(f"Analyzing: {dataset_path}")
    print("=" * 70)
    
    # Read data.yaml
    yaml_path = dataset_path / "data.yaml"
    if not yaml_path.exists():
        print(f"Error: data.yaml not found in {dataset_path}")
        return None
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"\nConfiguration:")
    print(f"   Classes: {config.get('names', [])}")
    print(f"   Number of classes (nc): {config.get('nc', 'N/A')}")
    
    splits = ["train", "valid", "val", "test"]
    stats = {
        "config": config,
        "splits": {},
        "total_labels": 0,
        "total_images": 0,
        "images_with_labels": 0,
        "images_missing": 0,
        "bbox_count": 0,
        "polygon_count": 0,
        "class_distribution": {},
    }
    
    for split in splits:
        labels_dir = dataset_path / split / "labels"
        images_dir = dataset_path / split / "images"
        
        if not labels_dir.exists() and not images_dir.exists():
            continue  # Skip this split
        
        print(f"\nSplit: {split}")
        print("-" * 50)
        
        split_stats = {
            "labels": 0,
            "images": 0,
            "matched": 0,
            "missing_images": 0,
            "bbox": 0,
            "polygon": 0,
            "classes": {},
        }
        
        # Count images
        if images_dir.exists():
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
            images = [f for f in images_dir.iterdir() if f.suffix.lower() in image_extensions]
            split_stats["images"] = len(images)
            print(f"   Images: {len(images)}")
        
        # Analyze labels
        if labels_dir.exists():
            label_files = list(labels_dir.glob("*.txt"))
            split_stats["labels"] = len(label_files)
            print(f"   Labels: {len(label_files)}")
            
            for label_file in label_files:
                # Check for corresponding image
                image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
                found_image = False
                for ext in image_extensions:
                    img_path = images_dir / f"{label_file.stem}{ext}"
                    if img_path.exists():
                        found_image = True
                        break
                
                if found_image:
                    split_stats["matched"] += 1
                else:
                    split_stats["missing_images"] += 1
                
                # Parse label file
                try:
                    with open(label_file, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                    
                    for line in lines:
                        if not line.strip():
                            continue
                        
                        result = parse_yolo_label(line)
                        if result[0] is None:
                            continue
                        
                        class_id, coords, fmt = result
                        
                        # Track format
                        if fmt == "bbox":
                            split_stats["bbox"] += 1
                            stats["bbox_count"] += 1
                        elif fmt == "polygon":
                            split_stats["polygon"] += 1
                            stats["polygon_count"] += 1
                        
                        # Track class
                        class_name = config.get('names', [])[class_id] if class_id < len(config.get('names', [])) else f"class_{class_id}"
                        split_stats["classes"][class_name] = split_stats["classes"].get(class_name, 0) + 1
                        stats["class_distribution"][class_name] = stats["class_distribution"].get(class_name, 0) + 1
                        
                except Exception as e:
                    print(f"   Warning: Error reading {label_file}: {e}")
        
        # Print split summary
        if split_stats["labels"] > 0 or split_stats["images"] > 0:
            print(f"   Matched (image+label): {split_stats['matched']}")
            if split_stats["missing_images"] > 0:
                print(f"   WARNING - Missing images: {split_stats['missing_images']}")
            
            if split_stats["bbox"] > 0:
                print(f"   BBox format labels: {split_stats['bbox']}")
            if split_stats["polygon"] > 0:
                print(f"   Polygon format labels: {split_stats['polygon']}")
            
            if split_stats["classes"]:
                print(f"   Class distribution:")
                for cls, count in sorted(split_stats["classes"].items(), key=lambda x: x[1], reverse=True):
                    print(f"      - {cls}: {count}")
            
            stats["splits"][split] = split_stats
            stats["total_labels"] += split_stats["labels"]
            stats["total_images"] += split_stats["images"]
            stats["images_with_labels"] += split_stats["matched"]
            stats["images_missing"] += split_stats["missing_images"]
    
    # Overall summary
    print(f"\n{'='*70}")
    print("Overall Summary")
    print(f"{'='*70}")
    print(f"   Total labels across all splits: {stats['total_labels']}")
    print(f"   Total images across all splits: {stats['total_images']}")
    print(f"   Images with labels: {stats['images_with_labels']}")
    
    if stats['images_missing'] > 0:
        print(f"   WARNING - Labels without images: {stats['images_missing']}")
    
    if stats['bbox_count'] > 0:
        print(f"   BBox format: {stats['bbox_count']} labels")
    if stats['polygon_count'] > 0:
        print(f"   Polygon format: {stats['polygon_count']} labels (will be converted)")
    
    print(f"\n   Class distribution (all splits):")
    for cls, count in sorted(stats['class_distribution'].items(), key=lambda x: x[1], reverse=True):
        print(f"      - {cls}: {count}")
    
    return stats


def compare_datasets(ds1_path: Path, ds2_path: Path) -> None:
    """Compare two datasets before merging."""
    
    print("\n" + "=" * 70)
    print("Dataset Comparison for Merging")
    print("=" * 70)
    
    stats1 = analyze_dataset(ds1_path)
    stats2 = analyze_dataset(ds2_path)
    
    if stats1 is None or stats2 is None:
        print("\nERROR: Cannot compare - one or both datasets have errors")
        return
    
    print("\n" + "=" * 70)
    print("Comparison Summary")
    print("=" * 70)
    
    # Check class compatibility
    classes1 = set(stats1['class_distribution'].keys())
    classes2 = set(stats2['class_distribution'].keys())
    
    print(f"\n   Dataset 1 classes: {classes1}")
    print(f"   Dataset 2 classes: {classes2}")
    
    common_classes = classes1 & classes2
    if common_classes:
        print(f"   OK - Common classes: {common_classes}")
    else:
        print(f"   Note: No common class names (will be unified)")
    
    # Check format compatibility
    print(f"\n   Format compatibility:")
    if stats1['polygon_count'] > 0 or stats2['polygon_count'] > 0:
        print(f"      - Polygon labels detected - will be converted to BBox")
    
    # Check for missing images
    total_missing = stats1['images_missing'] + stats2['images_missing']
    if total_missing > 0:
        print(f"\n   WARNING: {total_missing} labels don't have corresponding images!")
        print(f"      Dataset 1 missing: {stats1['images_missing']}")
        print(f"      Dataset 2 missing: {stats2['images_missing']}")
        print(f"\n   Tip: Make sure to add the missing images before merging.")
    else:
        print(f"\n   OK: All labels have corresponding images")
    
    # Merge recommendation
    print(f"\n{'='*70}")
    print("Ready to merge!")
    print(f"{'='*70}")
    print(f"\n   Run the following command:")
    print(f"   python merge_datasets.py {ds1_path.name} {ds2_path.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze and compare YOLO datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single dataset
  python analyze_datasets.py red-palm-weevil-1

  # Compare two datasets before merging
  python analyze_datasets.py red-palm-weevil-1 Red-weevil-classification--1
        """
    )
    
    parser.add_argument(
        "dataset1",
        type=str,
        help="Path to first dataset directory"
    )
    parser.add_argument(
        "dataset2",
        nargs="?",
        type=str,
        help="Path to second dataset directory (optional, for comparison)"
    )
    
    args = parser.parse_args()
    
    ds1_path = Path(args.dataset1)
    
    if not ds1_path.exists():
        print(f"Error: Dataset not found: {ds1_path}")
        return
    
    if args.dataset2:
        ds2_path = Path(args.dataset2)
        if not ds2_path.exists():
            print(f"Error: Dataset not found: {ds2_path}")
            return
        compare_datasets(ds1_path, ds2_path)
    else:
        analyze_dataset(ds1_path)


if __name__ == "__main__":
    main()
