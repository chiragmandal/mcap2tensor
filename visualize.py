"""
Visualize the output of the mcap2tensor pipeline.

Steps:
  1. Generate a synthetic MCAP (camera + LiDAR + IMU).
  2. Run the pipeline to produce a Parquet shard.
  3. Read the shard and plot all three modalities for every sample.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

# ── paths ──────────────────────────────────────────────────────────────────────
REPO = Path(__file__).parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

OUT_DIR = REPO / "viz_output"
MCAP_PATH = OUT_DIR / "demo.mcap"
SHARD_DIR = OUT_DIR / "shards"
PLOT_DIR = OUT_DIR / "plots"

# ── 1. generate synthetic MCAP ─────────────────────────────────────────────────
print("Generating synthetic MCAP …")
from synthetic import make_synthetic_mcap

OUT_DIR.mkdir(parents=True, exist_ok=True)
make_synthetic_mcap(
    MCAP_PATH,
    n_camera=10,
    n_lidar=20,
    n_imu=100,
)
print(f"  Written: {MCAP_PATH}  ({MCAP_PATH.stat().st_size:,} bytes)")

# ── 2. run pipeline → Parquet ──────────────────────────────────────────────────
print("Running pipeline …")
from mcap2tensor import PipelineConfig, run_pipeline

summary = run_pipeline(PipelineConfig(
    input_path=MCAP_PATH,
    output_dir=SHARD_DIR,
    output_format="parquet",
    shard_size=1000,
))

import json
print("  Summary:", json.dumps(summary, indent=2))

# ── 3. read shard ──────────────────────────────────────────────────────────────
shard = Path(summary["shards"][0])
table = pq.read_table(shard)
rows = table.to_pydict()
n = len(rows["timestamp_ns"])
print(f"\nLoaded {n} samples from {shard.name}")

# ── 4. visualize ───────────────────────────────────────────────────────────────
PLOT_DIR.mkdir(parents=True, exist_ok=True)

for idx in range(n):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ts = rows["timestamp_ns"][idx]
    fig.suptitle(f"Sample {idx}  |  t = {ts / 1e9:.3f} s", fontsize=11)

    # ── camera ────────────────────────────────────────────────────────────────
    ax = axes[0]
    h = rows["camera_height"][idx]
    w = rows["camera_width"][idx]
    c = rows["camera_channels"][idx]
    raw = rows["camera_data"][idx]
    img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, c)
    ax.imshow(img if c == 3 else img[:, :, 0], cmap=None if c == 3 else "gray")
    ax.set_title(f"Camera  {h}×{w}  {rows['camera_encoding'][idx]}")
    ax.axis("off")

    # ── lidar (top-down XY scatter) ───────────────────────────────────────────
    ax = axes[1]
    n_pts = rows["lidar_n_points"][idx]
    n_fields = rows["lidar_n_fields"][idx]
    lidar_raw = rows["lidar_points"][idx]
    if n_pts and lidar_raw:
        pts = np.frombuffer(lidar_raw, dtype=np.float32).reshape(n_pts, n_fields)
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=20, cmap="viridis")
        fig.colorbar(sc, ax=ax, label="Z (m)")
        ax.set_title(f"LiDAR  {n_pts} pts  Δt={rows['lidar_offset_ns'][idx]/1e6:+.1f} ms")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal")
    else:
        ax.text(0.5, 0.5, "No LiDAR match", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("LiDAR")

    # ── IMU bar chart ─────────────────────────────────────────────────────────
    ax = axes[2]
    av_raw = rows["imu_angular_velocity"][idx]
    la_raw = rows["imu_linear_acceleration"][idx]
    if av_raw and la_raw:
        av = np.frombuffer(av_raw, dtype=np.float32)
        la = np.frombuffer(la_raw, dtype=np.float32)
        labels = ["ω_x", "ω_y", "ω_z", "a_x", "a_y", "a_z"]
        values = list(av) + list(la)
        colors = ["steelblue"] * 3 + ["tomato"] * 3
        ax.bar(labels, values, color=colors)
        ax.set_title(f"IMU  Δt={rows['imu_offset_ns'][idx]/1e6:+.1f} ms")
        ax.set_ylabel("rad/s  /  m/s²")
    else:
        ax.text(0.5, 0.5, "No IMU match", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("IMU")

    plt.tight_layout()
    out = PLOT_DIR / f"sample_{idx:04d}.png"
    plt.savefig(out, dpi=100)
    plt.close(fig)
    print(f"  Saved {out.name}")

# ── 5. summary timeline ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ts_s = np.array(rows["timestamp_ns"]) / 1e9
lidar_ms = np.array(rows["lidar_offset_ns"]) / 1e6
imu_ms = np.array(rows["imu_offset_ns"]) / 1e6

axes[0].plot(ts_s, lidar_ms, "o-", color="steelblue", label="LiDAR Δt")
axes[0].axhline(0, color="gray", linewidth=0.5)
axes[0].set_ylabel("Offset (ms)")
axes[0].legend()
axes[0].set_title("Time-sync offsets across all samples")

axes[1].plot(ts_s, imu_ms, "s-", color="tomato", label="IMU Δt")
axes[1].axhline(0, color="gray", linewidth=0.5)
axes[1].set_ylabel("Offset (ms)")
axes[1].set_xlabel("Camera timestamp (s)")
axes[1].legend()

plt.tight_layout()
timeline_path = PLOT_DIR / "timeline.png"
plt.savefig(timeline_path, dpi=100)
plt.close()
print(f"\nTimeline saved → {timeline_path}")
print(f"\nAll plots are in: {PLOT_DIR}/")
