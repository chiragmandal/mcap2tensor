"""End-to-end orchestration: MCAP file in, training-shards out."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .decoders import (
    CameraFrame,
    ImuSample,
    LidarSweep,
    camera_from_ros2,
    classify_topic,
    decode_camera_json,
    decode_imu_json,
    decode_lidar_json,
    imu_from_ros2,
    lidar_from_ros2,
)
from .synchronizer import nearest_neighbor_sync
from .writers import write_parquet, write_webdataset

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the MCAP-to-tensor pipeline."""

    input_path: Path
    output_dir: Path
    output_format: str = "parquet"  # "parquet" or "webdataset"

    # Optional explicit topic overrides. If None, topics are auto-classified.
    camera_topic: Optional[str] = None
    lidar_topic: Optional[str] = None
    imu_topic: Optional[str] = None

    # Optional whitelist of topics. If set, only these topics are read from the
    # MCAP. Topics not in the list are ignored even if classified successfully.
    topics: Optional[list[str]] = None

    max_gap_ns: int = 50_000_000   # 50 ms
    shard_size: int = 1000
    drop_incomplete: bool = False
    require: list[str] = field(default_factory=list)  # any of "lidar", "imu"


def run_pipeline(cfg: PipelineConfig) -> dict:
    """Execute the pipeline. Returns a summary dict."""
    from mcap.reader import make_reader

    cfg.input_path = Path(cfg.input_path)
    cfg.output_dir = Path(cfg.output_dir)
    if not cfg.input_path.exists():
        raise FileNotFoundError(f"MCAP file not found: {cfg.input_path}")

    # Resolve which topic is which.
    cam_t, lidar_t, imu_t = _resolve_topics(cfg)
    logger.info(
        "resolved topics: camera=%s, lidar=%s, imu=%s",
        cam_t, lidar_t, imu_t,
    )
    if cam_t is None:
        raise ValueError(
            "Could not identify a camera topic. Pass --camera-topic explicitly."
        )

    selected = [t for t in (cam_t, lidar_t, imu_t) if t is not None]

    # Try to load the ROS 2 decoder factory if the package is available.
    decoder_factories = []
    try:
        from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory
        decoder_factories.append(Ros2DecoderFactory())
    except ImportError:
        logger.debug("mcap_ros2 not installed; ROS 2 messages will not be decoded")

    cameras: list[CameraFrame] = []
    lidars: list[LidarSweep] = []
    imus: list[ImuSample] = []

    with open(cfg.input_path, "rb") as f:
        reader = make_reader(f, decoder_factories=decoder_factories)
        for schema, channel, message in reader.iter_messages(topics=selected):
            decoded = None
            for factory in decoder_factories:
                dec_fn = factory.decoder_for(channel.message_encoding, schema)
                if dec_fn is not None:
                    decoded = dec_fn(message.data)
                    break
            ts = message.log_time
            enc = channel.message_encoding
            topic = channel.topic

            if topic == cam_t:
                cameras.append(_to_camera(decoded, message.data, enc, ts))
            elif topic == lidar_t:
                lidars.append(_to_lidar(decoded, message.data, enc, ts))
            elif topic == imu_t:
                imus.append(_to_imu(decoded, message.data, enc, ts))
            else:
                # Should not happen given topics filter, but guard anyway.
                continue

    logger.info(
        "decoded: %d camera, %d lidar, %d imu", len(cameras), len(lidars), len(imus),
    )
    if not cameras:
        raise ValueError(
            "No camera messages decoded. Cannot anchor synchronization."
        )

    samples = nearest_neighbor_sync(
        cameras=cameras,
        lidars=lidars,
        imus=imus,
        max_gap_ns=cfg.max_gap_ns,
        drop_incomplete=cfg.drop_incomplete,
        require=cfg.require,
    )
    logger.info("synchronized: %d samples", len(samples))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.output_format == "parquet":
        paths = write_parquet(samples, cfg.output_dir, shard_size=cfg.shard_size)
    elif cfg.output_format == "webdataset":
        paths = write_webdataset(samples, cfg.output_dir, shard_size=cfg.shard_size)
    else:
        raise ValueError(
            f"Unknown output_format: {cfg.output_format!r}. "
            "Use 'parquet' or 'webdataset'."
        )

    return {
        "input": str(cfg.input_path),
        "output_dir": str(cfg.output_dir),
        "format": cfg.output_format,
        "n_camera": len(cameras),
        "n_lidar": len(lidars),
        "n_imu": len(imus),
        "n_samples": len(samples),
        "shards": [str(p) for p in paths],
        "camera_topic": cam_t,
        "lidar_topic": lidar_t,
        "imu_topic": imu_t,
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _resolve_topics(cfg: PipelineConfig) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Pick camera, lidar, imu topics from the MCAP, honouring overrides."""
    from mcap.reader import make_reader

    if cfg.camera_topic and cfg.lidar_topic is not None and cfg.imu_topic is not None:
        return cfg.camera_topic, cfg.lidar_topic, cfg.imu_topic

    with open(cfg.input_path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()

    cam = cfg.camera_topic
    lidar = cfg.lidar_topic
    imu = cfg.imu_topic

    if summary is None:
        return cam, lidar, imu

    whitelist = set(cfg.topics) if cfg.topics else None
    for ch_id, channel in summary.channels.items():
        if whitelist is not None and channel.topic not in whitelist:
            continue
        schema = summary.schemas.get(channel.schema_id)
        schema_name = schema.name if schema else ""
        kind = classify_topic(channel.topic, schema_name)
        if kind == "camera" and cam is None:
            cam = channel.topic
        elif kind == "lidar" and lidar is None:
            lidar = channel.topic
        elif kind == "imu" and imu is None:
            imu = channel.topic

    return cam, lidar, imu


def _to_camera(decoded, raw: bytes, encoding: str, ts: int) -> CameraFrame:
    if decoded is not None:
        return camera_from_ros2(decoded, ts)
    if encoding == "json":
        return decode_camera_json(raw, ts)
    raise ValueError(f"Cannot decode camera message with encoding={encoding!r}")


def _to_lidar(decoded, raw: bytes, encoding: str, ts: int) -> LidarSweep:
    if decoded is not None:
        return lidar_from_ros2(decoded, ts)
    if encoding == "json":
        return decode_lidar_json(raw, ts)
    raise ValueError(f"Cannot decode lidar message with encoding={encoding!r}")


def _to_imu(decoded, raw: bytes, encoding: str, ts: int) -> ImuSample:
    if decoded is not None:
        return imu_from_ros2(decoded, ts)
    if encoding == "json":
        return decode_imu_json(raw, ts)
    raise ValueError(f"Cannot decode imu message with encoding={encoding!r}")
