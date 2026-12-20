#!/usr/bin/env python3
"""Train YOLO12-SOSA (ECA backbone + BiFPN-style neck); uses Ultralytics YOLO CLI pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def resolve_device(cli: str) -> str:
    """Map ``auto`` → GPU ``0`` if CUDA is available, else ``cpu``."""
    if cli == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return cli


def main() -> None:
    parser = argparse.ArgumentParser(description="Train yolov12_sosa detector")
    parser.add_argument("--data", type=str, default="../data/processed/data.yaml", help="dataset YAML (YOLO format)")
    parser.add_argument("--model", type=str, default="../models/configs/yolo12_sosa.yaml", help="architecture YAML")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="auto: CUDA 0 if available else cpu; or 'cpu', '0', '0,1', ...",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of dataloader workers (default: 4, reduce to 2 if memory issues)",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parent / model_path

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.nn.register import register_custom_modules

    register_custom_modules()

    from ultralytics import YOLO

    device = resolve_device(args.device)
    model = YOLO(str(model_path.resolve()))
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()