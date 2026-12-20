#!/usr/bin/env python3
"""
Fair training: YOLOv12-SOSA (ECA + BiFPN) — matched scale vs base.

Uses the same cfg/fair_compare.yaml as train_fair_base.py.
Register custom modules before loading architecture YAML.

Examples:
  cd scripts
  python train_fair_sosa.py
  python train_fair_sosa.py --scale n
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
    run_sosa,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair train YOLOv12-SOSA (matched scale/hparams with train_fair_base.py)"
    )
    add_fair_args(parser)
    args = parser.parse_args()

    cfg = load_fair_config(Path(args.config) if args.config else None)
    cfg = apply_cli_overrides(cfg, args)
    if args.name:
        cfg["_run_name_override"] = args.name

    best = run_sosa(cfg)
    if best.is_file():
        print(f"\nBest weights: {best}")
    else:
        print(f"\nDone. See: {best.parent.parent}")


if __name__ == "__main__":
    main()
