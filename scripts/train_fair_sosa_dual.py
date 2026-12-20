#!/usr/bin/env python3
"""
Fair training: YOLOv12-SOSA-Dual (V2 + nc=2) on merged_rpw_dual_dataset.

Same hyperparameters as train_fair_base.py / train_fair_sosa.py (cfg/fair_compare.yaml).

Examples:
  cd scripts
  python train_fair_sosa_dual.py
  python train_fair_sosa_dual.py --scale n --epochs 1 --batch 4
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
    run_sosa_dual,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair train YOLOv12-SOSA-Dual (2-class RPW dataset, matched hparams)"
    )
    add_fair_args(parser)
    args = parser.parse_args()

    cfg = load_fair_config(Path(args.config) if args.config else None)
    cfg = apply_cli_overrides(cfg, args)
    if args.name:
        cfg["_run_name_override"] = args.name

    best = run_sosa_dual(cfg)
    if best.is_file():
        print(f"\nBest weights: {best}")
    else:
        print(f"\nDone. See: {best.parent.parent}")


if __name__ == "__main__":
    main()
