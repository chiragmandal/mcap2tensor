#!/usr/bin/env python3
"""Generate ``architecture.png`` for mcap2tensor.

Run from the repo root:
    python docs/make_architecture_diagram.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
BG = "#F6F8FB"
INK = "#1A2332"
SUBINK = "#5B6B7E"

# Calm professional palette.
C_INPUT = "#0B2A4A"
C_STAGE = "#1F4E79"
C_SENSOR_CAM = "#2E7D8F"
C_SENSOR_LIDAR = "#3A8DBE"
C_SENSOR_IMU = "#7BA7C9"
C_SYNC = "#1F4E79"
C_OUTPUT = "#2A9D8F"
C_BORDER = "#0B2A4A"
C_ARROW = "#37474F"
C_ARROW_LIGHT = "#90A4AE"
WHITE = "#FFFFFF"


def _box(ax, x, y, w, h, *, title, subtitle=None, color=C_STAGE,
         title_size=12, subtitle_size=9, edge=C_BORDER):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        linewidth=1.4, edgecolor=edge, facecolor=color,
    )
    ax.add_patch(rect)
    if subtitle:
        ax.text(x + w / 2, y + h / 2 + 0.18, title,
                ha="center", va="center", color=WHITE,
                fontsize=title_size, fontweight="bold", family="DejaVu Sans")
        ax.text(x + w / 2, y + h / 2 - 0.22, subtitle,
                ha="center", va="center", color=WHITE,
                fontsize=subtitle_size, alpha=0.92, family="DejaVu Sans")
    else:
        ax.text(x + w / 2, y + h / 2, title,
                ha="center", va="center", color=WHITE,
                fontsize=title_size, fontweight="bold", family="DejaVu Sans")


def _arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.6, mscale=18):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=mscale,
        linewidth=lw, color=color, shrinkA=2, shrinkB=2,
        zorder=2,
    )
    ax.add_patch(a)


def main(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 9), dpi=160)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(BG)

    # ---------------- title block ---------------------------------
    ax.text(7.5, 8.45, "mcap2tensor",
            ha="center", fontsize=26, fontweight="bold",
            color=INK, family="DejaVu Sans")
    ax.text(7.5, 8.02,
            "Multi-sensor MCAP recording  ->  training-ready tensor shards",
            ha="center", fontsize=12.5, color=SUBINK, family="DejaVu Sans")

    # ---------------- Stage 1: Input MCAP -------------------------
    _box(ax, 0.4, 4.7, 2.4, 1.1,
         title="MCAP file", subtitle="input.mcap",
         color=C_INPUT, title_size=13, subtitle_size=10)

    # Small chip below the input showing source: ROS 2 / JSON
    ax.text(1.6, 4.4, "ROS 2  /  JSON  /  Protobuf",
            ha="center", fontsize=8.5, color=SUBINK,
            style="italic", family="DejaVu Sans")

    # ---------------- Stage 2: Reader -----------------------------
    _box(ax, 3.4, 4.7, 2.5, 1.1,
         title="Reader", subtitle="mcap.iter_decoded_messages",
         color=C_STAGE, title_size=12, subtitle_size=8.5)

    # ---------------- Stage 3: Decoders fan-out -------------------
    # Three sensor lanes.
    _box(ax, 6.5, 6.55, 2.0, 0.85,
         title="Camera", subtitle="sensor_msgs/Image",
         color=C_SENSOR_CAM, title_size=11, subtitle_size=8.5)
    _box(ax, 6.5, 5.10, 2.0, 0.85,
         title="LiDAR", subtitle="PointCloud2",
         color=C_SENSOR_LIDAR, title_size=11, subtitle_size=8.5)
    _box(ax, 6.5, 3.65, 2.0, 0.85,
         title="IMU", subtitle="acc + gyro + quat",
         color=C_SENSOR_IMU, title_size=11, subtitle_size=8.5)

    # Sub-label for the column.
    ax.text(7.5, 7.65, "Decoders",
            ha="center", fontsize=10, color=SUBINK,
            style="italic", family="DejaVu Sans")

    # ---------------- Stage 4: Synchronizer -----------------------
    _box(ax, 9.1, 4.7, 2.5, 1.1,
         title="Synchronizer", subtitle="nearest neighbor on cam timeline",
         color=C_SYNC, title_size=12, subtitle_size=8.3)

    # Caption: configurable max_gap.
    ax.text(10.35, 4.45, "configurable  --max-gap-ms",
            ha="center", fontsize=8.5, color=SUBINK,
            style="italic", family="DejaVu Sans")

    # ---------------- Stage 5: Writer + Outputs -------------------
    _box(ax, 12.1, 4.7, 2.5, 1.1,
         title="Writer", subtitle="streamed shards",
         color=C_STAGE, title_size=12, subtitle_size=9)

    # Two output options below the writer.
    _box(ax, 11.0, 2.4, 1.7, 0.95,
         title="Parquet", subtitle="PyArrow",
         color=C_OUTPUT, title_size=11, subtitle_size=8.5)
    _box(ax, 13.0, 2.4, 1.7, 0.95,
         title="WebDataset", subtitle="tar shards",
         color=C_OUTPUT, title_size=10.5, subtitle_size=8.5)

    # ---------------- Arrows --------------------------------------
    # input -> reader
    _arrow(ax, 2.8, 5.25, 3.4, 5.25)

    # reader -> decoders fan-out (three arrows)
    _arrow(ax, 5.9, 5.45, 6.5, 6.95, color=C_ARROW_LIGHT)
    _arrow(ax, 5.9, 5.25, 6.5, 5.50)
    _arrow(ax, 5.9, 5.05, 6.5, 4.05, color=C_ARROW_LIGHT)

    # decoders -> synchronizer (fan-in)
    _arrow(ax, 8.5, 6.95, 9.1, 5.45, color=C_ARROW_LIGHT)
    _arrow(ax, 8.5, 5.50, 9.1, 5.25)  # lidar -> sync (the anchor's nearest input)
    _arrow(ax, 8.5, 4.05, 9.1, 5.05, color=C_ARROW_LIGHT)

    # Special: camera lane is also the timeline anchor, draw a thicker arrow.
    _arrow(ax, 8.5, 6.95, 9.1, 5.40, color="#2E7D8F", lw=2.2)

    # synchronizer -> writer
    _arrow(ax, 11.6, 5.25, 12.1, 5.25)

    # writer -> outputs
    _arrow(ax, 13.0, 4.7, 11.85, 3.4)
    _arrow(ax, 13.6, 4.7, 13.85, 3.4)

    # ---------------- Bottom: CLI invocation ---------------------
    cli_text = ("$ mcap2tensor input.mcap --topics /camera,/lidar,/imu "
                "--output ./shards/")
    ax.text(7.5, 1.55, cli_text,
            ha="center", fontsize=10.5,
            family="DejaVu Sans Mono",
            color=INK,
            bbox=dict(facecolor="#ECEFF1", edgecolor="#B0BEC5",
                      boxstyle="round,pad=0.55"))

    # ---------------- Footer: legend -----------------------------
    legend_handles = [
        mpatches.Patch(color=C_INPUT, label="Input"),
        mpatches.Patch(color=C_STAGE, label="Pipeline stage"),
        mpatches.Patch(color=C_SENSOR_LIDAR, label="Sensor decoder"),
        mpatches.Patch(color=C_OUTPUT, label="Output format"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    for txt in leg.get_texts():
        txt.set_color(INK)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    main(repo_root / "architecture.png")
    print(f"wrote {repo_root / 'architecture.png'}")
