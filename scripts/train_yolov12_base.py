#!/usr/bin/env python3
"""
Train standard Ultralytics YOLOv12 (base architecture) on merged_weevil_dataset.

Uses the official YOLO12 backbone (Conv, C3k2, A2C2f) and PAN neck — no ECA/BiFPN.
Pretrained COCO weights (yolo12n.pt, etc.) are recommended for transfer learning.

Example:
  cd scripts
  python train_yolov12_base.py

  python train_yolov12_base.py --model yolo12s.pt --epochs 150 --batch 16 --device 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "merged_weevil_dataset" / "data.yaml"
DEFAULT_PROJECT = ROOT / "runs" / "detect"

YOLO12_VARIANTS = ("n", "s", "m", "l", "x")


def resolve_device(cli: str) -> str:
    if cli == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return cli


def resolve_path(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def resolve_model(name: str) -> str:
    """Map shorthand size (n/s/m/l/x) to official Ultralytics checkpoint."""
    size = name.strip().lower()
    if size in YOLO12_VARIANTS:
        return f"yolo12{size}.pt"
    return name


def load_dataset_info(data_yaml: Path) -> dict:
    with data_yaml.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_split_images(data_yaml: Path, split: str) -> int | None:
    cfg = load_dataset_info(data_yaml)
    root = Path(cfg.get("path", data_yaml.parent))
    rel = cfg.get(split)
    if not rel:
        return None
    img_dir = root / rel
    if not img_dir.is_dir():
        return None
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sum(1 for p in img_dir.iterdir() if p.suffix.lower() in exts)


def validate_dataset(data_yaml: Path) -> None:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    cfg = load_dataset_info(data_yaml)
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root missing: {root}")

    for key in ("train", "val"):
        rel = cfg.get(key)
        if not rel:
            raise ValueError(f"data.yaml must define '{key}'")
        if not (root / rel).is_dir():
            raise FileNotFoundError(f"Missing {key} images: {root / rel}")

    nc = int(cfg.get("nc", 0))
    names = cfg.get("names", [])
    if nc < 1 or not names:
        raise ValueError("data.yaml must define nc and names")

    print(f"Dataset: {data_yaml}")
    print(f"  root: {root}")
    print(f"  classes ({nc}): {names}")
    for split in ("train", "val", "test"):
        n = count_split_images(data_yaml, split)
        if n is not None:
            print(f"  {split}: {n} images")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train base YOLOv12 on merged red palm weevil dataset (Ultralytics)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA),
        help="Path to dataset data.yaml (YOLO format)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo12n.pt",
        help="YOLO12 weights or YAML (e.g. yolo12n.pt, yolo12s.pt, yolo12m.yaml, or size n/s/m/l/x)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (-1 = auto)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto | cpu | 0 | 0,1 ...",
    )
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument(
        "--project",
        type=str,
        default=str(DEFAULT_PROJECT),
        help="Ultralytics project directory for runs",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolov12_base_weevil",
        help="Run name under project/",
    )
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience (epochs)")
    parser.add_argument("--resume", action="store_true", help="Resume last run in project/name")
    parser.add_argument(
        "--cache",
        type=str,
        default="false",
        choices=("false", "ram", "disk"),
        help="Cache images: false | ram | disk",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--exist-ok", action="store_true", help="Overwrite existing run folder")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pretrained weights when training from .pt (default: true)",
    )
    args = parser.parse_args()

    data_yaml = resolve_path(args.data, ROOT)
    validate_dataset(data_yaml)

    model_id = resolve_model(args.model)
    device = resolve_device(args.device)
    project = resolve_path(args.project, ROOT)

    from ultralytics import YOLO

    print(f"\nModel: {model_id} (YOLOv12 base, Ultralytics)")
    print(f"Device: {device}")
    print(f"Output: {project / args.name}\n")

    model = YOLO(model_id)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=str(project),
        name=args.name,
        patience=args.patience,
        resume=args.resume,
        cache=args.cache if args.cache != "false" else False,
        seed=args.seed,
        exist_ok=args.exist_ok,
        pretrained=args.pretrained,
        plots=True,
        val=True,
    )

    best = project / args.name / "weights" / "best.pt"
    if best.is_file():
        print(f"\nBest weights: {best}")
    else:
        print(f"\nTraining finished. Check: {project / args.name}")


if __name__ == "__main__":
    main()
