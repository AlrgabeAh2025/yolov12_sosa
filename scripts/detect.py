#!/usr/bin/env python3
"""
Detection script for YOLOv12-SOSA model.
Supports both regular inference and SAHI (Slicing Aided Hyper Inference) 
for detecting small objects in large images (like palm trees).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

# Default dual-class names (merged_rpw_dual_dataset)
DUAL_CLASS_NAMES = ("weevil_insect", "infestation_damage")


def resolve_device(cli: str) -> str:
    """Map ``auto`` → GPU ``0`` if CUDA is available, else ``cpu``."""
    if cli == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return cli


def parse_class_conf_map(
    conf: float,
    conf_weevil: float | None,
    conf_damage: float | None,
    class_conf: str | None,
) -> dict[int, float]:
    """Build per-class confidence thresholds (class_id -> min conf)."""
    thresholds: dict[int, float] = {0: conf_weevil if conf_weevil is not None else conf}
    if conf_damage is not None:
        thresholds[1] = conf_damage
    elif 1 not in thresholds:
        thresholds[1] = conf

    if class_conf:
        for part in class_conf.split(","):
            part = part.strip()
            if not part or ":" not in part:
                continue
            key, val = part.split(":", 1)
            thresholds[int(key.strip())] = float(val.strip())
    return thresholds


def filter_results_by_class_conf(results, thresholds: dict[int, float]):
    """Drop boxes below per-class confidence (in-place on result tensors)."""
    for result in results:
        if result.boxes is None or len(result.boxes) == 0:
            continue
        cls = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        keep = []
        for i, (c, s) in enumerate(zip(cls, confs)):
            min_conf = thresholds.get(int(c), thresholds.get(0, 0.0))
            if s >= min_conf:
                keep.append(i)
        if len(keep) < len(cls):
            import torch as _torch

            idx = _torch.tensor(keep, device=result.boxes.data.device)
            result.boxes = result.boxes[idx]
    return results


def summarize_detections(results, class_names: tuple[str, ...] = DUAL_CLASS_NAMES) -> None:
    """Print detection counts per class."""
    counts: dict[str, int] = {n: 0 for n in class_names}
    counts["other"] = 0
    for result in results:
        if result.boxes is None:
            continue
        for c in result.boxes.cls.cpu().numpy().astype(int):
            name = class_names[c] if c < len(class_names) else f"class_{c}"
            if name in counts:
                counts[name] += 1
            else:
                counts["other"] += 1
    print("\nPer-class detection counts:")
    for name in class_names:
        print(f"  {name}: {counts[name]}")
    if counts["other"]:
        print(f"  other: {counts['other']}")


def run_standard_detection(
    model_path: str,
    source: str,
    device: str,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    save: bool = True,
    show: bool = False,
    output_dir: str = "outputs/detections",
    class_conf: dict[int, float] | None = None,
) -> list[dict]:
    """
    Run standard YOLO detection without slicing.
    
    Args:
        model_path: Path to trained model weights (.pt file)
        source: Path to image or directory of images
        device: Device to run on ('cpu', '0', '0,1', etc.)
        imgsz: Input image size
        conf: Confidence threshold
        iou: IoU threshold for NMS
        save: Whether to save results
        show: Whether to display results
        output_dir: Directory to save results
        
    Returns:
        List of detection results
    """
    from ultralytics import YOLO
    
    # Add parent directory to path for imports
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from yolov12_sosa.nn.register import register_custom_modules

    register_custom_modules()
    
    # Load model
    model = YOLO(model_path)
    
    # Run prediction
    predict_conf = min(class_conf.values()) if class_conf else conf
    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=predict_conf,
        iou=iou,
        device=device,
        save=save,
        show=show,
        project=output_dir,
        exist_ok=True,
    )
    if class_conf:
        filter_results_by_class_conf(results, class_conf)
    return results


def run_sahi_detection(
    model_path: str,
    source: str,
    device: str,
    imgsz: int = 640,
    conf: float = 0.25,
    slice_height: int = 640,
    slice_width: int = 640,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    output_dir: str = "outputs/sahi_detections",
) -> Any:
    """
    Run SAHI (Slicing Aided Hyper Inference) detection.
    This is optimal for detecting small objects (like weevils) in large images (like palm trees).
    
    Args:
        model_path: Path to trained model weights (.pt file)
        source: Path to image file
        device: Device to run on ('cuda', 'cpu', '0', etc.)
        imgsz: Model input size (for standard inference, not SAHI slicing)
        conf: Confidence threshold
        slice_height: Height of each slice for SAHI
        slice_width: Width of each slice for SAHI
        overlap_height_ratio: Overlap ratio between vertical slices (0-1)
        overlap_width_ratio: Overlap ratio between horizontal slices (0-1)
        output_dir: Directory to save results
        
    Returns:
        SAHI prediction result object
    """
    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        from sahi.utils.cv import visualize_object_predictions
    except ImportError:
        print("Error: SAHI is not installed. Please install it with: pip install sahi>=0.11.0")
        sys.exit(1)

    # Register custom modules (ECA, BiFPN) before SAHI loads the model,
    # so torch.load can resolve yolov12_sosa.nn.* classes during unpickling.
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from yolov12_sosa.nn.register import register_custom_modules

    register_custom_modules()

    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Map device to SAHI format
    sahi_device = "cuda" if device in ["0", "cuda", "gpu"] else "cpu"
    
    print(f"Loading model from: {model_path}")
    print(f"Using device: {sahi_device}")
    
    # Load detection model with SAHI
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=model_path,
        device=sahi_device,
        confidence_threshold=conf,
    )
    
    print(f"\nRunning SAHI detection on: {source}")
    print(f"Slice size: {slice_width}x{slice_height}, Overlap: {overlap_width_ratio:.1%} x {overlap_height_ratio:.1%}")
    
    # Run sliced prediction
    result = get_sliced_prediction(
        image=source,
        detection_model=detection_model,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_height_ratio,
        overlap_width_ratio=overlap_width_ratio,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=1,
    )
    
    # Prepare output filenames
    source_path = Path(source)
    base_name = source_path.stem
    
    # Get source image for visualization
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"Could not load image from: {source}")
    
    # Visualize results using SAHI
    vis_path = output_path / f"{base_name}_sahi_result.jpg"
    try:
        prediction_visual = visualize_object_predictions(
            image=image,
            object_prediction_list=result.object_prediction_list,
            hide_labels=False,
            hide_conf=False,
        )
        # Save visualization - prediction_visual should already be the image array
        if isinstance(prediction_visual, np.ndarray):
            cv2.imwrite(str(vis_path), cv2.cvtColor(prediction_visual, cv2.COLOR_RGB2BGR))
            print(f"Saved visualization to: {vis_path}")
        else:
            # Use original image with simple bounding boxes drawn
            image_copy = image.copy()
            for pred in result.object_prediction_list:
                bbox = pred.bbox.to_voc_bbox()  # [xmin, ymin, xmax, ymax]
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                score = pred.score.value
                cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image_copy, f"{score:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(vis_path), image_copy)
            print(f"Saved fallback visualization to: {vis_path}")
    except Exception as e:
        print(f"Warning: Could not visualize with SAHI function: {e}")
        # Fallback: draw boxes manually
        image_copy = image.copy()
        for pred in result.object_prediction_list:
            bbox = pred.bbox.to_voc_bbox()
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            score = pred.score.value
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image_copy, f"weevil {score:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(vis_path), image_copy)
        print(f"Saved manual visualization to: {vis_path}")
    
    # Export SAHI results in various formats
    result.export_visuals(export_dir=str(output_path), file_name=f"{base_name}_sahi_default")
    
    # Export COCO format JSON using correct method name
    coco_path = output_path / f"{base_name}_sahi_coco.json"
    try:
        # Try the correct method name
        coco_annotations = result.to_coco_annotations()
        import json
        with open(coco_path, 'w') as f:
            json.dump(coco_annotations, f, indent=2)
        print(f"Saved COCO annotations to: {coco_path}")
    except Exception as e:
        print(f"Warning: Could not export COCO annotations: {e}")
    
    # Print detection summary
    print(f"\n{'='*50}")
    print(f"Detection Summary:")
    print(f"{'='*50}")
    print(f"Total objects detected: {len(result.object_prediction_list)}")
    print(f"Class-wise counts:")
    
    class_counts: dict[str, int] = {}
    for pred in result.object_prediction_list:
        category = pred.category.name if hasattr(pred.category, 'name') else str(pred.category.id)
        class_counts[category] = class_counts.get(category, 0) + 1
        print(f"  - {pred.bbox.to_voc_bbox()}, Score: {pred.score.value:.3f}, Class: {category}")
    
    print(f"\n{'='*50}")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count}")
    
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect objects using YOLOv12-SOSA with optional SAHI slicing"
    )
    
    # Input/Output arguments
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to image or directory of images"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="../models/weights/best.pt",
        help="Path to trained model weights (.pt file)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../outputs/detections",
        help="Output directory for results"
    )
    
    # Model arguments
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size (default: 640)"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Default confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--conf-weevil",
        type=float,
        default=None,
        help="Min confidence for class 0 (weevil_insect); default: --conf",
    )
    parser.add_argument(
        "--conf-damage",
        type=float,
        default=None,
        help="Min confidence for class 1 (infestation_damage); default: --conf",
    )
    parser.add_argument(
        "--class-conf",
        type=str,
        default=None,
        help='Per-class thresholds, e.g. "0:0.35,1:0.20"',
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS (default: 0.45)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: 'auto', 'cpu', '0', '0,1', ... (default: auto)"
    )
    
    # SAHI arguments
    parser.add_argument(
        "--sahi",
        action="store_true",
        help="Use SAHI (Slicing Aided Hyper Inference) for large images"
    )
    parser.add_argument(
        "--slice-height",
        type=int,
        default=640,
        help="SAHI: Height of each slice (default: 640)"
    )
    parser.add_argument(
        "--slice-width",
        type=int,
        default=640,
        help="SAHI: Width of each slice (default: 640)"
    )
    parser.add_argument(
        "--overlap-height",
        type=float,
        default=0.2,
        help="SAHI: Vertical overlap ratio (default: 0.2)"
    )
    parser.add_argument(
        "--overlap-width",
        type=float,
        default=0.2,
        help="SAHI: Horizontal overlap ratio (default: 0.2)"
    )
    
    # Display arguments
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="Save detection results (default: True)"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Show results in window (default: False)"
    )
    
    args = parser.parse_args()
    
    # Resolve device
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    
    # Check if weights file exists
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Error: Weights file not found: {weights_path}")
        print("Please train the model first or provide a valid path to the weights file.")
        sys.exit(1)
    
    # Check if source exists
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"Error: Source not found: {source_path}")
        sys.exit(1)
    
    class_conf = parse_class_conf_map(
        args.conf,
        args.conf_weevil,
        args.conf_damage,
        args.class_conf,
    )
    if class_conf != {0: args.conf, 1: args.conf}:
        print(f"Per-class confidence thresholds: {class_conf}")

    # Run detection
    if args.sahi:
        print("="*50)
        print("Running SAHI (Slicing Aided Hyper Inference)")
        print("="*50)
        print(f"Weights: {weights_path}")
        print(f"Source: {source_path}")
        
        # For SAHI, source should be a single image
        if source_path.is_dir():
            print("\nNote: SAHI mode processes images one by one. Processing all images in directory...")
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            image_files = [f for f in source_path.iterdir() 
                          if f.suffix.lower() in image_extensions]
            
            for img_file in sorted(image_files):
                print(f"\nProcessing: {img_file.name}")
                run_sahi_detection(
                    model_path=str(weights_path),
                    source=str(img_file),
                    device=device,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    slice_height=args.slice_height,
                    slice_width=args.slice_width,
                    overlap_height_ratio=args.overlap_height,
                    overlap_width_ratio=args.overlap_width,
                    output_dir=args.output,
                )
        else:
            run_sahi_detection(
                model_path=str(weights_path),
                source=str(source_path),
                device=device,
                imgsz=args.imgsz,
                conf=args.conf,
                slice_height=args.slice_height,
                slice_width=args.slice_width,
                overlap_height_ratio=args.overlap_height,
                overlap_width_ratio=args.overlap_width,
                output_dir=args.output,
            )
    else:
        print("="*50)
        print("Running Standard YOLO Detection")
        print("="*50)
        print(f"Weights: {weights_path}")
        print(f"Source: {source_path}")
        
        results = run_standard_detection(
            model_path=str(weights_path),
            source=str(source_path),
            device=device,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            save=args.save,
            show=args.show,
            output_dir=args.output,
            class_conf=class_conf,
        )
        summarize_detections(results)

        print(f"\nDetection completed!")
        print(f"Results saved to: {args.output}")
    
    print("\n" + "="*50)
    print("Detection completed successfully!")
    print("="*50)


if __name__ == "__main__":
    main()
