"""Shared utilities for fair YOLOv12 base vs SOSA training."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
FAIR_CFG = ROOT / "cfg" / "fair_compare.yaml"
SOSA_CFG_TEMPLATE = ROOT / "models" / "configs" / "yolo12_sosa.yaml"
SOSA_DUAL_CFG_TEMPLATE = ROOT / "models" / "configs" / "yolo12_sosa_dual.yaml"
SOSA_CFG_OUT_DIR = ROOT / "models" / "configs"
DEFAULT_DATA = ROOT / "merged_weevil_dataset" / "data.yaml"
DEFAULT_DUAL_DATA = ROOT / "merged_rpw_dual_dataset" / "data.yaml"
SCALES = ("n", "s", "m", "l", "x")
# Safe batch for SOSA on 12GB GPU @640 (mosaic on); base uses the same for fair compare
VRAM_12GB_SAFE_BATCH = 8


def resolve_device(cli: str) -> str:
    if cli == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return cli


def resolve_path(path_str: str, base: Path = ROOT) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def load_fair_config(cfg_path: Path | None = None) -> dict:
    path = resolve_path(str(cfg_path or FAIR_CFG))
    if not path.is_file():
        raise FileNotFoundError(f"Fair compare config not found: {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_run_name(template: str, scale: str) -> str:
    return template.replace("{scale}", scale.lower())


def base_model_for_scale(scale: str) -> str:
    s = scale.strip().lower()
    if s not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")
    return f"yolo12{s}.pt"


def sosa_yaml_for_scale(scale: str) -> Path:
    """Build SOSA YAML with requested scale (matches Ultralytics yolo12{n,s,...} depth/width)."""
    s = scale.strip().lower()
    if s not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")

    with SOSA_CFG_TEMPLATE.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["scale"] = s
    SOSA_CFG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = SOSA_CFG_OUT_DIR / f"yolo12_sosa_{s}_fair.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out.resolve()


def sosa_dual_yaml_for_scale(scale: str) -> Path:
    """Build SOSA-Dual YAML (nc=2, V2 backbone) for the requested scale."""
    s = scale.strip().lower()
    if s not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")

    with SOSA_DUAL_CFG_TEMPLATE.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["scale"] = s
    SOSA_CFG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = SOSA_CFG_OUT_DIR / f"yolo12_sosa_dual_{s}_fair.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out.resolve()


def apply_dual_dataset(cfg: dict) -> dict:
    """Point fair config at merged_rpw_dual_dataset and dual run name templates."""
    out = deepcopy(cfg)
    dual_data = out.get("dual_data") or "merged_rpw_dual_dataset/data.yaml"
    out["data"] = dual_data
    if out.get("run_name_base_dual"):
        out["run_name_base"] = out["run_name_base_dual"]
    if out.get("run_name_sosa_dual"):
        out["run_name_sosa"] = out["run_name_sosa_dual"]
    return out


def validate_dataset(data_yaml: Path) -> dict:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    with data_yaml.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root missing: {root}")

    for key in ("train", "val"):
        rel = cfg.get(key)
        if not rel:
            raise ValueError(f"data.yaml must define '{key}'")
        if not (root / rel).is_dir():
            raise FileNotFoundError(f"Missing {key} images: {root / rel}")

    return cfg


def build_train_kwargs(cfg: dict, scale: str, run_name: str) -> dict[str, Any]:
    t = deepcopy(cfg["train"])
    project = resolve_path(cfg["project"])

    cache = t.pop("cache", False)
    if isinstance(cache, str) and cache.lower() == "false":
        cache_val = False
    else:
        cache_val = cache

    return {
        "data": str(resolve_path(cfg["data"])),
        "epochs": int(t["epochs"]),
        "imgsz": int(t["imgsz"]),
        "batch": int(t["batch"]),
        "device": resolve_device(str(t.get("device", "auto"))),
        "workers": int(t["workers"]),
        "patience": int(t["patience"]),
        "seed": int(t["seed"]),
        "cache": cache_val,
        "pretrained": bool(t.get("pretrained", True)),
        "plots": bool(t.get("plots", True)),
        "val": bool(t.get("val", True)),
        "exist_ok": bool(t.get("exist_ok", False)),
        "resume": bool(t.get("resume", False)),
        "amp": bool(t.get("amp", True)),
        "close_mosaic": int(t.get("close_mosaic", 10)),
        "project": str(project),
        "name": run_name,
    }


def print_fair_banner(
    variant: str,
    model_id: str,
    scale: str,
    train_kwargs: dict[str, Any],
    data_cfg: dict,
) -> None:
    print("\n" + "=" * 64)
    print(f"FAIR TRAIN — {variant}")
    print("=" * 64)
    print(f"  model scale     : {scale} (matched base ↔ SOSA)")
    print(f"  model           : {model_id}")
    print(f"  dataset         : {train_kwargs['data']}")
    print(f"  classes         : {data_cfg.get('names')} (nc={data_cfg.get('nc')})")
    print(f"  epochs / imgsz  : {train_kwargs['epochs']} / {train_kwargs['imgsz']}")
    print(f"  batch / workers : {train_kwargs['batch']} / {train_kwargs['workers']}")
    print(f"  device          : {train_kwargs['device']}")
    print(f"  patience / seed : {train_kwargs['patience']} / {train_kwargs['seed']}")
    print(f"  pretrained      : {train_kwargs['pretrained']}")
    print(f"  output          : {train_kwargs['project']}/{train_kwargs['name']}")
    batch = int(train_kwargs["batch"])
    workers = int(train_kwargs["workers"])
    if batch > VRAM_12GB_SAFE_BATCH:
        print(
            f"  note            : batch={batch} may OOM on 12GB GPU with SOSA; "
            f"try --batch {VRAM_12GB_SAFE_BATCH} or --batch 4"
        )
    if workers > 0:
        print(
            f"  note            : workers={workers} can exhaust RAM on Windows (mosaic); "
            "use --workers 0 if MemoryError in DataLoader"
        )
    print("=" * 64 + "\n")


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if getattr(args, "config", None):
        out = load_fair_config(Path(args.config))
    else:
        out = deepcopy(cfg)

    if getattr(args, "scale", None):
        out["scale"] = args.scale.lower()
    if getattr(args, "data", None):
        # Dual trainers call apply_dual_dataset() which prefers dual_data over data.
        out["data"] = args.data
        out["dual_data"] = args.data

    t = out.setdefault("train", {})
    for key in ("epochs", "imgsz", "batch", "workers", "patience", "seed", "device"):
        val = getattr(args, key, None)
        if val is not None:
            t[key] = val
    if getattr(args, "project", None):
        out["project"] = args.project
    if getattr(args, "resume", False):
        t["resume"] = True
    if getattr(args, "exist_ok", False):
        t["exist_ok"] = True
    cache = getattr(args, "cache", None)
    if cache is not None:
        t["cache"] = cache
    return out


def add_fair_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=str,
        default=str(FAIR_CFG),
        help="Path to fair_compare.yaml (shared hyperparameters)",
    )
    parser.add_argument(
        "--scale",
        type=str,
        choices=SCALES,
        default=None,
        help="Model size n/s/m/l/x — must match between base and SOSA (default: from config)",
    )
    parser.add_argument("--data", type=str, default=None, help="Override dataset data.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Override project dir (default: runs/detect/fair_compare)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument(
        "--cache",
        type=str,
        choices=("false", "ram", "disk"),
        default=None,
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override run name (default: fair_base_{scale} or fair_sosa_{scale})",
    )


def resolve_checkpoint(run_dir: Path) -> Path | None:
    last = run_dir / "weights" / "last.pt"
    return last if last.is_file() else None


def load_yolo_model(model_id: str, train_kwargs: dict[str, Any]) -> tuple[Any, str]:
    """Load fresh weights or resume from last.pt in the run folder."""
    from ultralytics import YOLO

    run_dir = Path(train_kwargs["project"]) / train_kwargs["name"]
    if train_kwargs.get("resume"):
        ckpt = resolve_checkpoint(run_dir)
        if ckpt:
            print(f"Resuming from checkpoint: {ckpt}")
            return YOLO(str(ckpt)), str(ckpt)
        print(f"WARNING: --resume set but no last.pt in {run_dir / 'weights'}; starting fresh.")

    return YOLO(model_id), model_id


def run_base(cfg: dict) -> Path:
    scale = cfg["scale"].lower()
    data_yaml = resolve_path(cfg["data"])
    data_info = validate_dataset(data_yaml)

    model_id = base_model_for_scale(scale)
    run_name = format_run_name(cfg.get("run_name_base", "fair_base_{scale}"), scale)
    if cfg.get("_run_name_override"):
        run_name = cfg["_run_name_override"]

    train_kwargs = build_train_kwargs(cfg, scale, run_name)
    print_fair_banner("YOLOv12 BASE", model_id, scale, train_kwargs, data_info)

    model, _ = load_yolo_model(model_id, train_kwargs)
    model.train(**train_kwargs)

    return Path(train_kwargs["project"]) / run_name / "weights" / "best.pt"


def run_sosa(cfg: dict) -> Path:
    import sys

    sys.path.insert(0, str(ROOT))
    from yolov12_sosa.nn.register import register_custom_modules

    register_custom_modules()

    scale = cfg["scale"].lower()
    data_yaml = resolve_path(cfg["data"])
    data_info = validate_dataset(data_yaml)

    sosa_yaml = sosa_yaml_for_scale(scale)
    run_name = format_run_name(cfg.get("run_name_sosa", "fair_sosa_{scale}"), scale)
    if cfg.get("_run_name_override"):
        run_name = cfg["_run_name_override"]

    train_kwargs = build_train_kwargs(cfg, scale, run_name)
    print_fair_banner("YOLOv12-SOSA", str(sosa_yaml), scale, train_kwargs, data_info)

    model, _ = load_yolo_model(str(sosa_yaml), train_kwargs)
    model.train(**train_kwargs)

    return Path(train_kwargs["project"]) / run_name / "weights" / "best.pt"


def run_sosa_dual(cfg: dict) -> Path:
    import sys

    sys.path.insert(0, str(ROOT))
    from yolov12_sosa.nn.register import register_custom_modules

    register_custom_modules()

    dual_cfg = apply_dual_dataset(cfg)
    scale = dual_cfg["scale"].lower()
    data_yaml = resolve_path(dual_cfg["data"])
    data_info = validate_dataset(data_yaml)

    sosa_yaml = sosa_dual_yaml_for_scale(scale)
    run_name = format_run_name(
        dual_cfg.get("run_name_sosa", "fair_sosa_dual_{scale}"), scale
    )
    if dual_cfg.get("_run_name_override"):
        run_name = dual_cfg["_run_name_override"]

    train_kwargs = build_train_kwargs(dual_cfg, scale, run_name)
    print_fair_banner("YOLOv12-SOSA-Dual", str(sosa_yaml), scale, train_kwargs, data_info)

    model, _ = load_yolo_model(str(sosa_yaml), train_kwargs)
    model.train(**train_kwargs)

    return Path(train_kwargs["project"]) / run_name / "weights" / "best.pt"


def run_base_dual(cfg: dict) -> Path:
    dual_cfg = apply_dual_dataset(cfg)
    return run_base(dual_cfg)
