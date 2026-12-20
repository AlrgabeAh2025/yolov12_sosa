#!/usr/bin/env python3
"""Draw YOLO12-SOSA-Dual architecture figure for scientific papers (English labels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent / "yolo12_sosa_dual_architecture.png"
OUT_PDF = Path(__file__).resolve().parent / "yolo12_sosa_dual_architecture.pdf"


def box(ax, x, y, w, h, text, fc="#E8F1FB", ec="#1F4E79", fontsize=7.5, fw="bold"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.2, facecolor=fc, edgecolor=ec,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fw, color="#12263A",
            linespacing=1.25, wrap=True)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", style="-|>", lw=1.3):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                        shrinkA=2, shrinkB=2),
    )


def dashed_arrow(ax, x1, y1, x2, y2, color="#64748B"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                        linestyle=(0, (4, 3)), shrinkA=1, shrinkB=1),
    )


def section(ax, x, y, w, h, title, fc="#F8FAFC", ec="#94A3B8"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        linewidth=1.4, facecolor=fc, edgecolor=ec, linestyle="-",
    )
    ax.add_patch(p)
    ax.text(x + 0.08, y + h - 0.18, title, ha="left", va="top",
            fontsize=10, fontweight="bold", color="#0F172A")


def main() -> None:
    fig, ax = plt.subplots(figsize=(14.5, 9.2), dpi=300)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        7.25, 8.95,
        "YOLO12-SOSA-Dual Architecture for Red Palm Weevil Detection",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A",
    )
    ax.text(
        7.25, 8.58,
        "Dual-class detection: weevil_insect (class 0)  |  infestation_damage (class 1)",
        ha="center", va="center", fontsize=9, color="#334155",
    )

    # ── Input ──
    box(ax, 0.35, 7.55, 1.7, 0.7, "Input Image\n640×640×3", fc="#FEF3C7", ec="#B45309", fontsize=8)

    # ── Backbone section ──
    section(ax, 2.2, 4.55, 3.55, 3.85, "Backbone (YOLO12 + SPDConv + CBAM)", fc="#F1F5F9", ec="#64748B")

    bw, bh = 2.9, 0.52
    bx = 2.5
    backbone_blocks = [
        (7.55, "Conv  s=2\n320×320", "#DBEAFE", "#1D4ED8"),
        (6.9, "Conv  s=2 + C3k2\nP2 / stride-4  (160×160)", "#BBF7D0", "#15803D"),
        (6.25, "SPDConv → C3k2 → CBAM\nP3 / stride-8  (80×80)", "#BFDBFE", "#1D4ED8"),
        (5.6, "SPDConv → A2C2f → CBAM\nP4 / stride-16  (40×40)", "#BFDBFE", "#1D4ED8"),
        (4.95, "SPDConv → A2C2f → CBAM\nP5 / stride-32  (20×20)", "#BFDBFE", "#1D4ED8"),
    ]
    for y, txt, fc, ec in backbone_blocks:
        box(ax, bx, y, bw, bh, txt, fc=fc, ec=ec, fontsize=7)

    # vertical arrows in backbone
    for y1, y2 in [(7.55, 7.42), (6.9, 6.77), (6.25, 6.12), (5.6, 5.47)]:
        arrow(ax, bx + bw / 2, y1, bx + bw / 2, y2 + bh)

    arrow(ax, 2.05, 7.9, 2.45, 7.9)

    # Lateral skip labels
    ax.text(5.55, 7.15, "P2", fontsize=8, fontweight="bold", color="#15803D", ha="left")
    ax.text(5.55, 6.5, "P3", fontsize=8, fontweight="bold", color="#1D4ED8", ha="left")
    ax.text(5.55, 5.85, "P4", fontsize=8, fontweight="bold", color="#1D4ED8", ha="left")
    ax.text(5.55, 5.2, "P5", fontsize=8, fontweight="bold", color="#1D4ED8", ha="left")

    # ── Neck section ──
    section(ax, 6.0, 4.55, 4.7, 3.85, "Neck: BiFPN-style FPN (↓) + PAN (↑)", fc="#FFF7ED", ec="#C2410C")

    # FPN top-down
    ax.text(6.25, 8.05, "Top-down (FPN)", fontsize=8, fontweight="bold", color="#9A3412")
    fpn = [
        (7.55, "Upsample + BiFPNWFF2\n(+ P4) → A2C2f", "#FFEDD5", "#C2410C"),
        (6.9, "Upsample + BiFPNWFF2\n(+ P3) → A2C2f → CBAM", "#FFEDD5", "#C2410C"),
        (6.25, "Upsample + BiFPNWFF2\n(+ P2) → C3k2 → CBAM\n→ N2 / Detect-P2", "#FDE68A", "#B45309"),
    ]
    nx = 6.3
    nw = 2.0
    for y, txt, fc, ec in fpn:
        box(ax, nx, y, nw, 0.55 if "Detect" not in txt else 0.62, txt, fc=fc, ec=ec, fontsize=6.5)

    for y1, y2 in [(7.55, 7.45), (6.9, 6.8)]:
        arrow(ax, nx + nw / 2, y1, nx + nw / 2, y2 + 0.55)

    # from P5 into neck
    dashed_arrow(ax, 5.4, 5.2, 6.25, 7.8)
    dashed_arrow(ax, 5.4, 5.85, 6.25, 7.75)
    dashed_arrow(ax, 5.4, 6.5, 6.25, 7.1)
    dashed_arrow(ax, 5.4, 7.15, 6.25, 6.45)

    # PAN bottom-up
    ax.text(8.55, 8.05, "Bottom-up (PAN)", fontsize=8, fontweight="bold", color="#9A3412")
    pan = [
        (6.9, "SPDConv + BiFPNWFF2\n→ A2C2f → CBAM\n→ N3 / Detect-P3", "#FDE68A", "#B45309"),
        (6.05, "SPDConv + BiFPNWFF2\n→ A2C2f → CBAM\n→ N4 / Detect-P4", "#FDE68A", "#B45309"),
        (5.2, "SPDConv + BiFPNWFF2\n→ C3k2 → CBAM\n→ N5 / Detect-P5", "#FDE68A", "#B45309"),
    ]
    px = 8.5
    pw = 2.0
    for y, txt, fc, ec in pan:
        box(ax, px, y, pw, 0.68, txt, fc=fc, ec=ec, fontsize=6.5)

    arrow(ax, nx + nw, 6.5, px, 7.2)
    arrow(ax, px + pw / 2, 6.9, px + pw / 2, 6.73)
    arrow(ax, px + pw / 2, 6.05, px + pw / 2, 5.88)

    # ── Detect head ──
    section(ax, 11.0, 4.55, 3.2, 3.85, "Detection Head", fc="#ECFDF5", ec="#059669")

    box(ax, 11.25, 7.35, 2.7, 0.7,
        "Detect  (Decoupled)\n4 scales: P2 / P3 / P4 / P5",
        fc="#A7F3D0", ec="#047857", fontsize=7.5)
    box(ax, 11.25, 6.4, 2.7, 0.7,
        "Class 0: weevil_insect\n(visible adult / larva)",
        fc="#DCFCE7", ec="#15803D", fontsize=7.5)
    box(ax, 11.25, 5.45, 2.7, 0.7,
        "Class 1: infestation_damage\n(frass, wilt, tunnels, crown)",
        fc="#FEF3C7", ec="#B45309", fontsize=7.5)
    box(ax, 11.25, 4.75, 2.7, 0.5,
        "NMS → Bounding Boxes",
        fc="#E2E8F0", ec="#475569", fontsize=7.5)

    # arrows from neck outputs to detect
    dashed_arrow(ax, 8.3, 6.5, 11.2, 7.6)
    dashed_arrow(ax, 10.5, 7.2, 11.2, 7.55)
    dashed_arrow(ax, 10.5, 6.35, 11.2, 7.5)
    dashed_arrow(ax, 10.5, 5.5, 11.2, 7.45)

    arrow(ax, 12.6, 7.35, 12.6, 7.1)
    arrow(ax, 12.6, 6.4, 12.6, 6.15)
    arrow(ax, 12.6, 5.45, 12.6, 5.25)

    # ── Module legend / contributions ──
    section(ax, 0.35, 0.35, 13.8, 3.9, "Key Modules & Design Contributions", fc="#FAFAFA", ec="#94A3B8")

    # three module cards
    box(ax, 0.55, 1.55, 4.2, 2.2,
        "CBAM\nChannel + Spatial Attention\n\n"
        "• Suppresses cluttered palm foliage\n"
        "• Emphasizes insect texture & damage cues\n"
        "• Applied after P3/P4/P5 and neck outs",
        fc="#DBEAFE", ec="#1D4ED8", fontsize=7.2, fw="normal")

    box(ax, 5.05, 1.55, 4.3, 2.2,
        "SPD-Conv\nSpace-to-Depth Downsampling\n\n"
        "• Avoids information loss of stride-2 Conv\n"
        "• Preserves fine spatial detail\n"
        "• Critical for tiny weevils & thin damage",
        fc="#DCFCE7", ec="#15803D", fontsize=7.2, fw="normal")

    box(ax, 9.65, 1.55, 4.2, 2.2,
        "BiFPNWFF2\nWeighted Bi-directional Fusion\n\n"
        "• Learnable fusion of two feature maps\n"
        "• FPN (top-down) + PAN (bottom-up)\n"
        "• Aligns small & large object scales",
        fc="#FFEDD5", ec="#C2410C", fontsize=7.2, fw="normal")

    ax.text(
        7.25, 0.85,
        "Output decision: insect only → confirmed presence  |  damage only → suspected infestation  |  both → high confidence",
        ha="center", va="center", fontsize=8, color="#334155", style="italic",
    )
    ax.text(
        7.25, 0.5,
        "Config: models/configs/yolo12_sosa_dual.yaml   |   Base: Ultralytics YOLO12 (Conv, C3k2, A2C2f) + custom SOSA modules",
        ha="center", va="center", fontsize=7, color="#64748B",
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
