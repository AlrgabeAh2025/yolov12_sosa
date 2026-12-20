#!/usr/bin/env python3
"""
Print per-class validation mAP from a trained run or weights file.

Uses Ultralytics val() — reads class names from the dataset data.yaml.

Examples:
  python report_per_class_map.py --run-dir runs/detect/fair_compare/fair_sosa_dual_n
  python report_per_class_map.py --weights runs/.../best.pt --data merged_rpw_dual_dataset/data.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def resolve_path(p: str, base: Path = ROOT) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def load_names(data_yaml: Path) -> list[str]:
    with data_yaml.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x) if str(x).isdigit() else x)]
    return list(names)


def resolve_from_run_dir(run_dir: Path) -> tuple[Path, Path | None]:
    run_dir = run_dir.resolve()
    weights = run_dir / "weights" / "best.pt"
    if not weights.is_file():
        weights = run_dir / "weights" / "last.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"No best.pt or last.pt under {run_dir / 'weights'}")

    data_yaml: Path | None = None
    args_yaml = run_dir / "args.yaml"
    if args_yaml.is_file():
        with args_yaml.open(encoding="utf-8") as f:
            args_cfg = yaml.safe_load(f) or {}
        data_str = args_cfg.get("data")
        if data_str:
            data_yaml = resolve_path(str(data_str))
    return weights, data_yaml


def print_per_class_metrics(metrics, names: list[str]) -> None:
    box = metrics.box
    maps = getattr(box, "maps", None)
    map50s = getattr(box, "ap50", None)
    if maps is None and hasattr(box, "ap"):
        maps = box.ap

    print("\n" + "=" * 60)
    print("Per-class validation metrics")
    print("=" * 60)
    print(f"  mAP50-95 (all): {box.map:.4f}")
    print(f"  mAP50     (all): {box.map50:.4f}")
    print(f"  Precision (all): {box.mp:.4f}")
    print(f"  Recall    (all): {box.mr:.4f}")
    print("-" * 60)

    n = len(names)
    if maps is not None and len(maps) >= n:
        for i, name in enumerate(names):
            line = f"  [{i}] {name:22s}  mAP50-95={float(maps[i]):.4f}"
            if map50s is not None and len(map50s) > i:
                line += f"  mAP50={float(map50s[i]):.4f}"
            print(line)
    else:
        print("  (Per-class AP not available from this Ultralytics version; see overall above.)")
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-class mAP report via Ultralytics val()")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Training run folder (uses weights/best.pt and args.yaml data path)",
    )
    parser.add_argument("--weights", type=str, default=None, help="Path to .pt weights")
    parser.add_argument(
        "--data",
        type=str,
        default="merged_rpw_dual_dataset/data.yaml",
        help="Dataset data.yaml (required if not inferable from run-dir)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    if not args.run_dir and not args.weights:
        parser.error("Provide --run-dir or --weights")

    data_yaml = resolve_path(args.data)
    weights_path: Path

    if args.run_dir:
        weights_path, inferred_data = resolve_from_run_dir(resolve_path(args.run_dir))
        if inferred_data and inferred_data.is_file():
            data_yaml = inferred_data
    else:
        weights_path = resolve_path(args.weights)

    if not weights_path.is_file():
        print(f"Error: weights not found: {weights_path}")
        sys.exit(1)
    if not data_yaml.is_file():
        print(f"Error: data.yaml not found: {data_yaml}")
        sys.exit(1)

    names = load_names(data_yaml)

    sys.path.insert(0, str(ROOT))
    from yolov12_sosa.nn.register import register_custom_modules

    register_custom_modules()

    from ultralytics import YOLO

    import torch

    device = "0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    print(f"Weights: {weights_path}")
    print(f"Data:    {data_yaml}")
    print(f"Classes: {names}")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        plots=False,
        verbose=False,
    )
    print_per_class_metrics(metrics, names)


if __name__ == "__main__":
    main()
