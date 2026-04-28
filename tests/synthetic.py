"""Build a tiny synthetic MCAP file for tests, using JSON message encoding.

This avoids any ROS dependency in the tests while still exercising the full
read/decode/sync/write pipeline. The official ``mcap`` Python library is the
only dependency required to write the fixture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional


def _camera_payload(i: int, h: int = 4, w: int = 4) -> dict:
    # Simple gradient image so we can sanity-check round-trips.
    n_pixels = h * w * 3
    data = [(i + p) % 255 for p in range(n_pixels)]
    return {
        "height": h,
        "width": w,
        "encoding": "rgb8",
        "data": data,
    }


def _lidar_payload(i: int, n: int = 8) -> dict:
    # Concentric ring of points; intensity grows with i.
    pts: list[float] = []
    for k in range(n):
        x = float(k)
        y = float(-k)
        z = float(0.1 * k)
        intensity = float(i + k)
        pts.extend([x, y, z, intensity])
    return {"fields": 4, "points": pts}


def _imu_payload(i: int) -> dict:
    return {
        "angular_velocity": [0.01 * i, 0.02 * i, 0.03 * i],
        "linear_acceleration": [0.0, 0.0, 9.81],
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }


def make_synthetic_mcap(
    path: Path,
    *,
    n_camera: int = 10,
    n_lidar: int = 20,
    n_imu: int = 100,
    camera_period_ns: int = 100_000_000,   # 10 Hz
    lidar_period_ns: int = 50_000_000,     # 20 Hz
    imu_period_ns: int = 10_000_000,       # 100 Hz
    camera_topic: str = "/camera",
    lidar_topic: str = "/lidar",
    imu_topic: str = "/imu",
    start_offsets_ns: Optional[dict[str, int]] = None,
) -> Path:
    """Write a synthetic MCAP file and return its path."""
    from mcap.writer import Writer  # local import keeps this optional

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    offsets = {"camera": 0, "lidar": 0, "imu": 0}
    if start_offsets_ns:
        offsets.update(start_offsets_ns)

    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start()

        cam_schema = writer.register_schema(
            name="sensor_msgs/Image",
            encoding="jsonschema",
            data=json.dumps({
                "type": "object",
                "properties": {
                    "height": {"type": "integer"},
                    "width": {"type": "integer"},
                    "encoding": {"type": "string"},
                    "data": {"type": "array", "items": {"type": "integer"}},
                },
            }).encode(),
        )
        lidar_schema = writer.register_schema(
            name="sensor_msgs/PointCloud2",
            encoding="jsonschema",
            data=json.dumps({"type": "object"}).encode(),
        )
        imu_schema = writer.register_schema(
            name="sensor_msgs/Imu",
            encoding="jsonschema",
            data=json.dumps({"type": "object"}).encode(),
        )

        cam_ch = writer.register_channel(
            schema_id=cam_schema, topic=camera_topic, message_encoding="json",
        )
        lidar_ch = writer.register_channel(
            schema_id=lidar_schema, topic=lidar_topic, message_encoding="json",
        )
        imu_ch = writer.register_channel(
            schema_id=imu_schema, topic=imu_topic, message_encoding="json",
        )

        events: list[tuple[int, int, bytes]] = []
        for i in range(n_camera):
            t = offsets["camera"] + i * camera_period_ns
            events.append((t, cam_ch, json.dumps(_camera_payload(i)).encode()))
        for i in range(n_lidar):
            t = offsets["lidar"] + i * lidar_period_ns
            events.append((t, lidar_ch, json.dumps(_lidar_payload(i)).encode()))
        for i in range(n_imu):
            t = offsets["imu"] + i * imu_period_ns
            events.append((t, imu_ch, json.dumps(_imu_payload(i)).encode()))

        # MCAP requires log_time monotonic per channel only, but ordering by
        # global time produces a more realistic recording.
        events.sort(key=lambda e: e[0])
        for log_time, ch_id, data in events:
            writer.add_message(
                channel_id=ch_id,
                log_time=log_time,
                publish_time=log_time,
                data=data,
            )
        writer.finish()

    return path
