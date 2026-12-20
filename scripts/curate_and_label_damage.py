#!/usr/bin/env python3
"""
Curate Figshare date-palm RGB damage images into data/infestation_damage
train/valid/test and write bootstrap YOLO labels for class 0
(infestation_damage locally; remapped to 1 by merge_dual_datasets.py).

Labeling strategy (bootstrap, aligned with docs/DUAL_LABELING.md intent):
- Prefer OpenCV trunk / brown-fiber regions as tight-ish boxes.
- Fall back to a centered vertical trunk band when heuristics fail.
- Exclude Non_infected; optionally drop clear thermal-UI overlays.
- Split by tree id to reduce leakage; oversample train for Dual balance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RGB = (
    ROOT
    / "data"
    / "infestation_damage"
    / "_raw"
    / "figshare_25974295"
    / "extracted"
    / "Date Palm Tree Data Set"
    / "Date Palm Tree Data Set"
    / "Processed Data"
    / "Processed Data"
    / "RGB"
)
DEFAULT_OUT = ROOT / "data" / "infestation_damage"
DAMAGE_CLASSES = ("Infected", "Badly_damaged", "Dead")
SPLITS = ("train", "valid", "test")


def tree_id_from_path(path: Path) -> str:
    # .../Infected/TR032/TR032-1-A.png -> TR032
    if path.parent.name.startswith("TR"):
        return path.parent.name
    stem = path.stem
    return stem.split("-")[0]


def is_thermal_ui(img: np.ndarray) -> bool:
    """Detect Seek-style colorbar overlays in the bottom strip."""
    h = img.shape[0]
    strip = img[int(h * 0.90) :, :]
    b, g, r = cv2.split(strip)
    purpleish = float(((b.astype(np.int16) - r.astype(np.int16)) > 25).mean())
    return purpleish > 0.25


def propose_damage_boxes(img: np.ndarray, severity: str) -> list[tuple[float, float, float, float]]:
    """
    Return YOLO-normalized (xc, yc, w, h) boxes for infestation_damage.
    Heuristic: vertical trunk band + brown/fiber blobs inside it.
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Trunk-ish browns / tans / dark fiber (broad range for field photos)
    lower1 = np.array([5, 25, 25], dtype=np.uint8)
    upper1 = np.array([35, 255, 220], dtype=np.uint8)
    lower2 = np.array([0, 0, 0], dtype=np.uint8)
    upper2 = np.array([180, 80, 80], dtype=np.uint8)  # dark cavities
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    # Restrict search to central vertical band (typical single-tree framing)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    y0, y1 = int(h * 0.08), int(h * 0.95)
    band = np.zeros_like(mask)
    band[y0:y1, x0:x1] = mask[y0:y1, x0:x1]

    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[float, float, float, float]] = []
    min_area = (h * w) * (0.012 if severity != "Infected" else 0.008)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Prefer tall trunk-like regions
        if bh < h * 0.12 and bw > bh * 1.8:
            continue
        xc = (x + bw / 2) / w
        yc = (y + bh / 2) / h
        nw = min(bw / w, 0.85)
        nh = min(bh / h, 0.92)
        if nw < 0.05 or nh < 0.08:
            continue
        boxes.append((xc, yc, nw, nh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    boxes = boxes[:3]

    if not boxes:
        # Fallback trunk band — larger for Dead/Badly where whole trunk is damage
        if severity == "Dead":
            boxes = [(0.50, 0.55, 0.42, 0.78)]
        elif severity == "Badly_damaged":
            boxes = [(0.50, 0.52, 0.38, 0.72)]
        else:
            boxes = [(0.50, 0.48, 0.34, 0.62)]

    return boxes


def write_yolo_label(path: Path, boxes: list[tuple[float, float, float, float]]) -> None:
    lines = [f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n" for xc, yc, bw, bh in boxes]
    path.write_text("".join(lines), encoding="utf-8")


def assign_split(tree_id: str, seed: int) -> str:
    """Deterministic 80/10/10 by tree id."""
    h = hashlib.md5(f"{seed}:{tree_id}".encode()).hexdigest()
    r = int(h[:8], 16) / 0xFFFFFFFF
    if r < 0.80:
        return "train"
    if r < 0.90:
        return "valid"
    return "test"


def clear_split_dirs(out_root: Path) -> None:
    for split in SPLITS:
        for sub in ("images", "labels"):
            d = out_root / split / sub
            d.mkdir(parents=True, exist_ok=True)
            for p in d.iterdir():
                if p.name == ".gitkeep":
                    continue
                if p.is_file():
                    p.unlink()


def collect_images(rgb_root: Path, drop_thermal: bool) -> list[tuple[Path, str, str]]:
    """List of (path, severity, tree_id)."""
    items: list[tuple[Path, str, str]] = []
    skipped_thermal = 0
    for severity in DAMAGE_CLASSES:
        root = rgb_root / severity
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.png")):
            tree = tree_id_from_path(path)
            if drop_thermal:
                img = cv2.imread(str(path))
                if img is None:
                    continue
                if is_thermal_ui(img):
                    skipped_thermal += 1
                    continue
            items.append((path, severity, tree))
    print(f"Collected {len(items)} images (skipped_thermal={skipped_thermal})")
    return items


def curate(
    rgb_root: Path,
    out_root: Path,
    seed: int,
    drop_thermal: bool,
    train_oversample: int,
    preview_dir: Path | None,
) -> dict:
    clear_split_dirs(out_root)
    items = collect_images(rgb_root, drop_thermal)

    by_tree: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for path, severity, tree in items:
        by_tree[tree].append((path, severity))

    split_of_tree = {t: assign_split(t, seed) for t in by_tree}
    counts = {s: 0 for s in SPLITS}
    label_counts = {s: 0 for s in SPLITS}
    manifest_rows: list[dict] = []

    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    for tree, files in sorted(by_tree.items()):
        split = split_of_tree[tree]
        for path, severity in files:
            img = cv2.imread(str(path))
            if img is None:
                continue
            boxes = propose_damage_boxes(img, severity)
            stem = f"figshare_{severity}_{path.stem}"
            copies = train_oversample if split == "train" else 1
            for i in range(copies):
                suffix = "" if i == 0 else f"_aug{i}"
                # light geometric variants for oversample copies >0
                out_img = img
                out_boxes = boxes
                if i > 0:
                    if rng.random() < 0.5:
                        out_img = cv2.flip(img, 1)
                        out_boxes = [(1.0 - xc, yc, bw, bh) for xc, yc, bw, bh in boxes]
                    # tiny brightness jitter
                    hsv = cv2.cvtColor(out_img, cv2.COLOR_BGR2HSV).astype(np.int16)
                    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + rng.randint(-18, 18), 0, 255)
                    out_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                img_name = f"{stem}{suffix}.jpg"
                lbl_name = f"{stem}{suffix}.txt"
                img_out = out_root / split / "images" / img_name
                lbl_out = out_root / split / "labels" / lbl_name
                cv2.imwrite(str(img_out), out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                write_yolo_label(lbl_out, out_boxes)
                counts[split] += 1
                label_counts[split] += len(out_boxes)
                manifest_rows.append(
                    {
                        "split": split,
                        "tree": tree,
                        "severity": severity,
                        "source": str(path),
                        "image": img_name,
                        "n_boxes": len(out_boxes),
                        "copy": i,
                    }
                )

            if preview_dir and rng.random() < 0.08:
                vis = img.copy()
                h, w = vis.shape[:2]
                for xc, yc, bw, bh in boxes:
                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 128, 0), 2)
                    cv2.putText(
                        vis,
                        "infestation_damage",
                        (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 128, 0),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imwrite(str(preview_dir / f"{stem}.jpg"), vis)

    manifest = out_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "tree", "severity", "source", "image", "n_boxes", "copy"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Update data.yaml
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                "# Infestation-damage YOLO root (class 0 here → class 1 after dual merge).",
                f"path: {out_root.as_posix()}",
                "train: train/images",
                "val: valid/images",
                "test: test/images",
                "nc: 1",
                "names:",
                "  - infestation_damage",
                "source: figshare_25974295",
                "labeling: bootstrap_opencv_trunk (refine manually later)",
                "",
            ]
        ),
        encoding="utf-8",
    )

    stats = {
        "images_per_split": counts,
        "boxes_per_split": label_counts,
        "trees": len(by_tree),
        "manifest": str(manifest),
    }
    print("Images per split:", counts)
    print("Boxes per split:", label_counts)
    print(f"Trees: {len(by_tree)}")
    print(f"Manifest: {manifest}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate + bootstrap-label damage images")
    parser.add_argument("--rgb-root", type=Path, default=DEFAULT_RGB)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keep-thermal",
        action="store_true",
        help="Keep images with thermal UI overlays (default: drop them)",
    )
    parser.add_argument(
        "--train-oversample",
        type=int,
        default=4,
        help="Copies per train image for Dual class balance (default: 4)",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=ROOT / "runs" / "detect" / "damage_label_preview",
    )
    args = parser.parse_args()

    curate(
        rgb_root=args.rgb_root.resolve(),
        out_root=args.out_root.resolve(),
        seed=args.seed,
        drop_thermal=not args.keep_thermal,
        train_oversample=max(1, args.train_oversample),
        preview_dir=args.preview_dir.resolve() if args.preview_dir else None,
    )


if __name__ == "__main__":
    main()
