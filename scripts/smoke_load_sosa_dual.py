#!/usr/bin/env python3
"""Smoke-test: register custom modules and build YOLO12-SOSA-Dual from YAML."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from yolov12_sosa.nn.register import register_custom_modules  # noqa: E402


def main() -> None:
    register_custom_modules()
    from ultralytics import YOLO

    yaml_path = ROOT / "models" / "configs" / "yolo12_sosa_dual.yaml"
    model = YOLO(str(yaml_path))
    nc = model.model.yaml.get("nc")
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"OK: loaded {yaml_path.name}  nc={nc}  params={n_params:,}")


if __name__ == "__main__":
    main()
