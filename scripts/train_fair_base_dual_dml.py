#!/usr/bin/env python3
"""Fair YOLOv12n baseline training on the dual-class RPW dataset using DirectML.

The AMD RX 570 cannot use CUDA PyTorch. This launcher keeps the fair hyperparameters
and runs on the DirectML device. AMP stays off because DirectML training is FP32.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fair_train_utils import (  # noqa: E402
    add_fair_args,
    apply_cli_overrides,
    apply_dual_dataset,
    base_model_for_scale,
    format_run_name,
    load_fair_config,
    load_yolo_model,
    print_fair_banner,
    resolve_path,
    validate_dataset,
)


def enable_directml():
    import torch
    import torch_directml

    # Patch before Ultralytics imports. Validator decorators bind torch.inference_mode at import,
    # and DirectML BatchNorm crashes on real inference tensors.
    orig_inference_mode = torch.inference_mode

    def inference_mode(mode=True):
        return torch.no_grad() if mode else orig_inference_mode(False)

    torch.inference_mode = inference_mode

    import ultralytics.engine.trainer as trainer_mod
    import ultralytics.utils.checks as checks_mod
    import ultralytics.utils.torch_utils as tu

    dml = torch_directml.device()
    gpu_name = torch_directml.device_name(0).strip("\x00")

    class _DmlBackend:
        @staticmethod
        def memory_reserved(*_args, **_kwargs):
            return 0

        @staticmethod
        def empty_cache(*_args, **_kwargs):
            return None

        @staticmethod
        def get_device_properties(_device):
            class _Props:
                total_memory = 4 * 1024**3

            return _Props()

    def select_device(device="", newline=False, verbose=True):
        if verbose:
            tu.LOGGER.info(
                f"Ultralytics DirectML 🚀 torch-{torch.__version__} "
                f"DirectML ({gpu_name})"
            )
        return dml

    def parse_device(device=""):
        return "dml"

    orig_autocast = tu.autocast

    def autocast(enabled, device="cuda"):
        # DirectML has no CUDA autocast path; training stays FP32.
        return orig_autocast(False, device="cpu")

    tu.select_device = select_device
    tu.parse_device = parse_device
    tu.autocast = autocast
    trainer_mod.select_device = select_device
    trainer_mod.parse_device = parse_device
    trainer_mod.autocast = autocast
    checks_mod.check_amp = lambda _model: False

    orig_backend = tu.get_torch_device_backend

    def get_torch_device_backend(device):
        device_type = getattr(device, "type", str(device).split(":")[0])
        if device_type == "privateuseone":
            return _DmlBackend
        return orig_backend(device)

    tu.get_torch_device_backend = get_torch_device_backend
    trainer_mod.get_torch_device_backend = get_torch_device_backend

    # DirectML does not implement unique(..., return_counts=True), which YOLO loss uses.
    orig_unique = torch.Tensor.unique

    def unique(self, sorted=True, return_inverse=False, return_counts=False, dim=None):
        if self.device.type == "privateuseone" and return_counts:
            result = orig_unique(
                self.detach().cpu(),
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=True,
                dim=dim,
            )
            if return_inverse:
                uniq, inverse, counts = result
                return uniq.to(self.device), inverse.to(self.device), counts.to(self.device)
            uniq, counts = result
            return uniq.to(self.device), counts.to(self.device)
        return orig_unique(
            self,
            sorted=sorted,
            return_inverse=return_inverse,
            return_counts=return_counts,
            dim=dim,
        )

    torch.Tensor.unique = unique

    def _cpu_scatter(method_name):
        orig = getattr(torch.Tensor, method_name)

        def wrapped(self, dim, index, src, *args, **kwargs):
            if self.device.type == "privateuseone":
                cpu = self.detach().cpu()
                src_cpu = src.detach().cpu() if torch.is_tensor(src) else src
                getattr(cpu, method_name)(dim, index.detach().cpu(), src_cpu, *args, **kwargs)
                self.copy_(cpu.to(device=self.device, dtype=self.dtype))
                return self
            return orig(self, dim, index, src, *args, **kwargs)

        return wrapped

    torch.Tensor.scatter_add_ = _cpu_scatter("scatter_add_")
    torch.Tensor.scatter_ = _cpu_scatter("scatter_")

    import ultralytics.utils.tal as tal_mod

    orig_tal_forward = tal_mod.TaskAlignedAssigner.forward

    def tal_forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
        if pd_scores.device.type != "privateuseone":
            return orig_tal_forward(
                self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra
            )
        device = pd_scores.device

        def to_cpu(value):
            return value.detach().cpu() if torch.is_tensor(value) else value

        result = orig_tal_forward(
            self,
            to_cpu(pd_scores),
            to_cpu(pd_bboxes),
            to_cpu(anc_points),
            to_cpu(gt_labels),
            to_cpu(gt_bboxes),
            to_cpu(mask_gt),
            **{key: to_cpu(value) for key, value in extra.items()},
        )
        return tuple(tensor.to(device) for tensor in result)

    tal_mod.TaskAlignedAssigner.forward = tal_forward

    # DirectML returns zeros for float * bool, which wipes IoU matches and reports mAP 0.
    import ultralytics.engine.validator as validator_mod

    orig_match = validator_mod.BaseValidator.match_predictions

    def match_predictions(self, pred_classes, true_classes, iou, use_scipy=False):
        tensors = (pred_classes, true_classes, iou)
        if any(torch.is_tensor(value) and value.device.type == "privateuseone" for value in tensors):
            return orig_match(
                self,
                pred_classes.cpu(),
                true_classes.cpu(),
                iou.cpu(),
                use_scipy=use_scipy,
            )
        return orig_match(self, pred_classes, true_classes, iou, use_scipy=use_scipy)

    validator_mod.BaseValidator.match_predictions = match_predictions

    import ultralytics.utils.nms as nms_mod

    orig_nms = nms_mod.non_max_suppression

    def non_max_suppression(prediction, *args, **kwargs):
        device = None
        if torch.is_tensor(prediction) and prediction.device.type == "privateuseone":
            device = prediction.device
            prediction = prediction.cpu()
        elif (
            isinstance(prediction, (list, tuple))
            and prediction
            and torch.is_tensor(prediction[0])
            and prediction[0].device.type == "privateuseone"
        ):
            device = prediction[0].device
            prediction = type(prediction)(p.cpu() if torch.is_tensor(p) else p for p in prediction)
        result = orig_nms(prediction, *args, **kwargs)
        if device is None:
            return result

        def to_device(value):
            if torch.is_tensor(value):
                return value.to(device)
            if isinstance(value, list):
                return [to_device(item) for item in value]
            if isinstance(value, tuple):
                return tuple(to_device(item) for item in value)
            return value

        return to_device(result)

    nms_mod.non_max_suppression = non_max_suppression

    # MuSGD orthogonalization casts to bfloat16, which DirectML rejects.
    import ultralytics.optim.muon as muon_mod

    def zeropower_via_newtonschulz5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        assert G.ndim in {2, 3}
        x = G.reshape(-1, G.size(-2), G.size(-1)).float()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
        transposed = G.size(-2) > G.size(-1)
        if transposed:
            x = x.transpose(-2, -1)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(5):
            gram = x @ x.transpose(-2, -1)
            gram_poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, gram_poly, x, beta=a)
        if transposed:
            x = x.transpose(-2, -1)
        return x.reshape(G.shape)

    muon_mod.zeropower_via_newtonschulz5 = zeropower_via_newtonschulz5
    return dml, gpu_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair train YOLOv12 base on dual-class data with DirectML")
    add_fair_args(parser)
    parser.add_argument("--fraction", type=float, default=None, help="Optional dataset fraction for a smoke run")
    args = parser.parse_args()

    dml, gpu_name = enable_directml()

    from ultralytics import YOLO

    cfg = load_fair_config(Path(args.config) if args.config else None)
    cfg = apply_cli_overrides(cfg, args)
    if args.name:
        cfg["_run_name_override"] = args.name
    cfg = apply_dual_dataset(cfg)

    scale = cfg["scale"].lower()
    data_yaml = resolve_path(cfg["data"])
    data_info = validate_dataset(data_yaml)
    model_id = str(resolve_path(f"scripts/{base_model_for_scale(scale)}"))
    if not Path(model_id).is_file():
        model_id = base_model_for_scale(scale)

    run_name = format_run_name(cfg.get("run_name_base", "fair_base_dual_{scale}"), scale)
    if cfg.get("_run_name_override"):
        run_name = cfg["_run_name_override"]

    t = cfg["train"]
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": int(t["epochs"]),
        "imgsz": int(t["imgsz"]),
        "batch": int(t["batch"]),
        "device": "dml",
        "workers": int(t["workers"]),
        "patience": int(t["patience"]),
        "seed": int(t["seed"]),
        "cache": False,
        "pretrained": bool(t.get("pretrained", True)),
        "plots": bool(t.get("plots", True)),
        "val": bool(t.get("val", True)),
        "exist_ok": bool(t.get("exist_ok", False)),
        "resume": bool(args.resume or t.get("resume", False)),
        "amp": False,
        "close_mosaic": int(t.get("close_mosaic", 10)),
        "project": str(resolve_path(cfg["project"])),
        "name": run_name,
    }
    if args.fraction is not None:
        train_kwargs["fraction"] = float(args.fraction)

    print_fair_banner("YOLOv12 BASE Dual / DirectML", model_id, scale, train_kwargs, data_info)
    print(f"  DirectML device : {dml} ({gpu_name})")
    print("  amp             : False (DirectML FP32)")

    model, model_id = load_yolo_model(model_id, train_kwargs)
    model.train(**train_kwargs)

    best = Path(train_kwargs["project"]) / run_name / "weights" / "best.pt"
    if best.is_file():
        print(f"\nBest weights: {best}")
    else:
        print(f"\nDone. See: {best.parent.parent}")


if __name__ == "__main__":
    main()
