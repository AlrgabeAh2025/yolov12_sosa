#!/usr/bin/env python3
"""
Run fair comparison training: YOLOv12 base then YOLOv12-SOSA (same hparams, matched scale).

Order: base first, then SOSA (frees GPU sequentially; same settings throughout).

Examples:
  cd scripts
  python train_fair_both.py
  python train_fair_both.py --scale s --epochs 100 --batch 16
  python train_fair_both.py --only sosa --resume
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fair_train_utils import (
    add_fair_args,
    apply_cli_overrides,
    apply_dual_dataset,
    base_model_for_scale,
    format_run_name,
    load_fair_config,
    run_base,
    run_base_dual,
    run_sosa,
    run_sosa_dual,
    sosa_dual_yaml_for_scale,
    sosa_yaml_for_scale,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair train both YOLOv12 base and SOSA with identical settings"
    )
    add_fair_args(parser)
    parser.add_argument(
        "--only",
        choices=("base", "sosa", "both"),
        default="both",
        help="Train only base, only SOSA, or both in sequence (default: both)",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="Use merged_rpw_dual_dataset and SOSA-Dual (fair_base_dual / fair_sosa_dual runs)",
    )
    args = parser.parse_args()

    cfg = load_fair_config(Path(args.config) if args.config else None)
    cfg = apply_cli_overrides(cfg, args)
    if args.dual:
        cfg = apply_dual_dataset(cfg)
    scale = cfg["scale"].lower()

    print("\n" + "#" * 64)
    print("FAIR COMPARISON PLAN" + (" (DUAL-CLASS)" if args.dual else ""))
    print("#" * 64)
    print(f"  scale (matched) : {scale}")
    print(f"  base model      : {base_model_for_scale(scale)}")
    if args.dual:
        print(f"  sosa yaml       : {sosa_dual_yaml_for_scale(scale)}")
    else:
        print(f"  sosa yaml       : {sosa_yaml_for_scale(scale)}")
    print(f"  dataset         : {cfg.get('data')}")
    print(f"  base run        : {format_run_name(cfg.get('run_name_base', 'fair_base_{scale}'), scale)}")
    print(f"  sosa run        : {format_run_name(cfg.get('run_name_sosa', 'fair_sosa_{scale}'), scale)}")
    print(f"  config file     : {Path(args.config).resolve() if args.config else 'cfg/fair_compare.yaml'}")
    print("#" * 64)

    results: dict[str, Path] = {}

    if args.only in ("both", "base"):
        results["base"] = run_base_dual(cfg) if args.dual else run_base(cfg)

    if args.only in ("both", "sosa"):
        results["sosa"] = run_sosa_dual(cfg) if args.dual else run_sosa(cfg)

    print("\n" + "#" * 64)
    print("FAIR COMPARISON FINISHED")
    print("#" * 64)
    for label, best in results.items():
        status = "OK" if best.is_file() else "check run folder"
        print(f"  {label:5} → {best} [{status}]")
    print("\nCompare metrics in:")
    for label in results:
        name = (
            format_run_name(cfg["run_name_base"], scale)
            if label == "base"
            else format_run_name(cfg["run_name_sosa"], scale)
        )
        print(f"  runs/detect/fair_compare/{name}/results.csv")
    print("#" * 64 + "\n")


if __name__ == "__main__":
    main()
