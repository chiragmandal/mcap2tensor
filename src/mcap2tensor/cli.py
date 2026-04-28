"""Command-line entry point for mcap2tensor.

Usage
-----
    mcap2tensor input.mcap --topics /camera,/lidar --output ./shards/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .pipeline import PipelineConfig, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mcap2tensor",
        description=(
            "Convert an MCAP recording (camera + LiDAR + IMU) into "
            "training-ready tensor shards (Parquet or WebDataset)."
        ),
    )
    p.add_argument(
        "input",
        type=Path,
        help="Path to the input .mcap file.",
    )
    p.add_argument(
        "--topics",
        type=str,
        default=None,
        help=(
            "Comma-separated whitelist of topics to read "
            "(e.g. /camera,/lidar,/imu). If omitted, topics are "
            "auto-classified from schema and topic names."
        ),
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output directory for shards. Created if missing.",
    )
    p.add_argument(
        "--format",
        choices=("parquet", "webdataset"),
        default="parquet",
        help="Output format (default: parquet).",
    )
    p.add_argument(
        "--camera-topic",
        type=str, default=None,
        help="Override the camera topic name (skips auto-classification).",
    )
    p.add_argument(
        "--lidar-topic",
        type=str, default=None,
        help="Override the LiDAR topic name.",
    )
    p.add_argument(
        "--imu-topic",
        type=str, default=None,
        help="Override the IMU topic name.",
    )
    p.add_argument(
        "--max-gap-ms",
        type=float, default=50.0,
        help=(
            "Maximum allowed |delta_t| between camera and matched "
            "LiDAR/IMU sample, in milliseconds. Default: 50."
        ),
    )
    p.add_argument(
        "--shard-size",
        type=int, default=1000,
        help="Maximum samples per output shard. Default: 1000.",
    )
    p.add_argument(
        "--drop-incomplete",
        action="store_true",
        help="Drop camera frames missing required modalities.",
    )
    p.add_argument(
        "--require",
        type=str, default="",
        help=(
            "Comma-separated modalities required when --drop-incomplete is set. "
            "Allowed: lidar, imu."
        ),
    )
    p.add_argument(
        "-v", "--verbose",
        action="count", default=0,
        help="Increase log verbosity (-v INFO, -vv DEBUG).",
    )
    return p


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    topics = (
        [t.strip() for t in args.topics.split(",") if t.strip()]
        if args.topics else None
    )
    require = (
        [t.strip() for t in args.require.split(",") if t.strip()]
        if args.require else []
    )

    cfg = PipelineConfig(
        input_path=args.input,
        output_dir=args.output,
        output_format=args.format,
        camera_topic=args.camera_topic,
        lidar_topic=args.lidar_topic,
        imu_topic=args.imu_topic,
        topics=topics,
        max_gap_ns=int(args.max_gap_ms * 1_000_000),
        shard_size=args.shard_size,
        drop_incomplete=args.drop_incomplete,
        require=require,
    )

    try:
        summary = run_pipeline(cfg)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
