#!/usr/bin/env python3
"""
Fair training: YOLOv12 BASE (official Ultralytics) — matched scale vs SOSA.

Uses cfg/fair_compare.yaml for identical hyperparameters (epochs, batch, seed, …).
Default scale ``n`` ↔ yolo12n.pt vs YOLO12-SOSA with scale n.

Examples:
  cd scripts
  python train_fair_base.py
  python train_fair_base.py --scale n --batch 16 --device 0
  python train_fair_sosa.py --scale s   # run SOSA with same --scale after base
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fair_train_utils import (
    add_fair_args,
    apply_cli_overrides,
    load_fair_config,
    run_base,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair train YOLOv12 base (matched scale/hparams with train_fair_sosa.py)"
    )
    add_fair_args(parser)
    args = parser.parse_args()

    cfg = load_fair_config(Path(args.config) if args.config else None)
    cfg = apply_cli_overrides(cfg, args)
    if args.name:
        cfg["_run_name_override"] = args.name

    best = run_base(cfg)
    if best.is_file():
        print(f"\nBest weights: {best}")
    else:
        print(f"\nDone. See: {best.parent.parent}")


if __name__ == "__main__":
    main()
