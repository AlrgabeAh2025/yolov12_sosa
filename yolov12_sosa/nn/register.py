"""Register SOSA custom modules into Ultralytics nn.tasks (parse_model + module names)."""

from __future__ import annotations

from pathlib import Path


def _parse_model_ext_path() -> Path:
    """Locate parse_model_ext.py (package utils/ or legacy src/utils/)."""
    here = Path(__file__).resolve().parent
    for candidate in (
        here.parent / "utils" / "parse_model_ext.py",
        here.parent.parent / "src" / "utils" / "parse_model_ext.py",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("parse_model_ext.py not found next to yolov12_sosa package or under src/utils/")


def register_custom_modules() -> None:
    """Bind custom modules and replace ``ultralytics.nn.tasks.parse_model``.

    Modules: ECA, CBAM, SPDConv, BiFPNWFF2, DASI, RMF
    Compatible with Ultralytics 8.4.x.
    Call this before ``YOLO(...)`` when loading SOSA YAMLs (e.g. yolo12_sosa_dual.yaml).
    """
    import ultralytics.nn.tasks as tasks_mod

    from yolov12_sosa.nn.bifpn import BiFPNWFF2
    from yolov12_sosa.nn.cbam import CBAM
    from yolov12_sosa.nn.dasi import DASI
    from yolov12_sosa.nn.eca import ECA
    from yolov12_sosa.nn.rmf import RMF
    from yolov12_sosa.nn.spd_conv import SPDConv

    if getattr(tasks_mod, "_yolov12_sosa_registered", False):
        return

    tasks_mod.ECA = ECA
    tasks_mod.CBAM = CBAM
    tasks_mod.SPDConv = SPDConv
    tasks_mod.BiFPNWFF2 = BiFPNWFF2
    tasks_mod.DASI = DASI
    tasks_mod.RMF = RMF

    ext = _parse_model_ext_path()
    code = compile(ext.read_text(encoding="utf-8"), str(ext), "exec")
    exec(code, tasks_mod.__dict__, tasks_mod.__dict__)
    tasks_mod._yolov12_sosa_registered = True
