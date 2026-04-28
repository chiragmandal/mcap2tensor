"""Decode raw MCAP messages into typed sensor records.

Two encoding paths are supported:

1. ``json``: messages encoded as UTF-8 JSON. Used by the synthetic test fixtures
   and any pipeline that produces JSON-encoded MCAPs.
2. ``ros2msg`` / ``ros2idl``: ROS 2 messages decoded via
   ``mcap_ros2.decoder.DecoderFactory`` upstream. The pipeline passes the
   already-decoded ROS 2 message object into ``*_from_ros2`` helpers.

The intermediate types (``CameraFrame``, ``LidarSweep``, ``ImuSample``) are
plain dataclasses with NumPy arrays so that downstream writers and tests do not
need to know about the source encoding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Typed records
# ---------------------------------------------------------------------------

@dataclass
class CameraFrame:
    """A single camera frame anchored at ``timestamp_ns``."""

    timestamp_ns: int
    height: int
    width: int
    channels: int
    encoding: str
    data: np.ndarray  # uint8, shape (H, W, C) or (H, W)


@dataclass
class LidarSweep:
    """A single LiDAR sweep at ``timestamp_ns`` with ``(N, F)`` float32 points."""

    timestamp_ns: int
    points: np.ndarray  # float32, shape (N, F); typical F = 4 [x, y, z, intensity]


@dataclass
class ImuSample:
    """A single IMU sample at ``timestamp_ns`` (SI units, ROS conventions)."""

    timestamp_ns: int
    angular_velocity: np.ndarray         # (3,) float32, rad / s
    linear_acceleration: np.ndarray      # (3,) float32, m / s^2
    orientation: Optional[np.ndarray] = None  # (4,) float32, w, x, y, z


# ---------------------------------------------------------------------------
# Topic classification
# ---------------------------------------------------------------------------

# Substrings that hint at the sensor kind for a given topic name or schema.
_CAMERA_TOPIC_HINTS = ("/cam", "/image", "_image", "/rgb", "/picture")
_LIDAR_TOPIC_HINTS = ("/lidar", "/point", "/pointcloud", "/scan", "/velodyne", "/ouster")
_IMU_TOPIC_HINTS = ("/imu", "/ins", "/inertial")

_CAMERA_SCHEMA_HINTS = ("image", "compressedimage")
_LIDAR_SCHEMA_HINTS = ("pointcloud", "laserscan")
_IMU_SCHEMA_HINTS = ("imu",)


def classify_topic(topic: str, schema_name: str = "") -> Optional[str]:
    """Return ``"camera"``, ``"lidar"``, ``"imu"`` or ``None`` for a topic.

    Heuristic: schema name takes precedence (e.g. ``sensor_msgs/msg/Image``),
    falling back to substring hints in the topic path.
    """
    s = schema_name.lower()
    t = topic.lower()
    if any(h in s for h in _CAMERA_SCHEMA_HINTS) or any(h in t for h in _CAMERA_TOPIC_HINTS):
        return "camera"
    if any(h in s for h in _LIDAR_SCHEMA_HINTS) or any(h in t for h in _LIDAR_TOPIC_HINTS):
        return "lidar"
    if any(h in s for h in _IMU_SCHEMA_HINTS) or any(h in t for h in _IMU_TOPIC_HINTS):
        return "imu"
    return None


# ---------------------------------------------------------------------------
# JSON path
# ---------------------------------------------------------------------------

def decode_camera_json(raw: bytes, ts: int) -> CameraFrame:
    msg = json.loads(raw.decode("utf-8"))
    h, w = int(msg["height"]), int(msg["width"])
    flat = np.asarray(msg["data"], dtype=np.uint8)
    if flat.size % (h * w) != 0:
        raise ValueError(
            f"camera data length {flat.size} not divisible by H*W = {h * w}"
        )
    ch = flat.size // (h * w)
    arr = flat.reshape(h, w, ch) if ch > 1 else flat.reshape(h, w)
    return CameraFrame(
        timestamp_ns=ts,
        height=h,
        width=w,
        channels=ch,
        encoding=msg.get("encoding", "rgb8"),
        data=arr,
    )


def decode_lidar_json(raw: bytes, ts: int) -> LidarSweep:
    msg = json.loads(raw.decode("utf-8"))
    pts = np.asarray(msg["points"], dtype=np.float32)
    if pts.ndim == 1:
        f = int(msg.get("fields", 4))
        if pts.size % f != 0:
            raise ValueError(f"lidar points length {pts.size} not divisible by {f}")
        pts = pts.reshape(-1, f)
    return LidarSweep(timestamp_ns=ts, points=pts)


def decode_imu_json(raw: bytes, ts: int) -> ImuSample:
    msg = json.loads(raw.decode("utf-8"))
    return ImuSample(
        timestamp_ns=ts,
        angular_velocity=np.asarray(msg["angular_velocity"], dtype=np.float32),
        linear_acceleration=np.asarray(msg["linear_acceleration"], dtype=np.float32),
        orientation=(
            np.asarray(msg["orientation"], dtype=np.float32)
            if "orientation" in msg
            else None
        ),
    )


# ---------------------------------------------------------------------------
# ROS 2 path (decoded message object -> typed record)
# ---------------------------------------------------------------------------

# ROS image encodings -> channel count. Extend as needed.
_ROS_IMAGE_CHANNELS = {
    "mono8": 1, "mono16": 1,
    "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4,
    "8UC1": 1, "8UC3": 3, "8UC4": 4,
    "16UC1": 1,
}


def _ros_stamp_to_ns(stamp: Any, fallback_ns: int) -> int:
    """Convert a ROS ``builtin_interfaces/Time`` to int nanoseconds."""
    try:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    except AttributeError:
        return fallback_ns


def camera_from_ros2(decoded: Any, ts_ns: int) -> CameraFrame:
    """Convert a decoded ROS 2 ``sensor_msgs/msg/Image`` to a ``CameraFrame``."""
    h = int(decoded.height)
    w = int(decoded.width)
    enc = str(decoded.encoding)
    raw = bytes(decoded.data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    ch = _ROS_IMAGE_CHANNELS.get(enc)
    if ch is None:
        # Best-effort: derive channels from total length.
        if h * w == 0:
            raise ValueError("camera message has zero height or width")
        ch = max(1, arr.size // (h * w))
    arr = arr.reshape(h, w, ch) if ch > 1 else arr.reshape(h, w)
    stamp_ns = _ros_stamp_to_ns(getattr(decoded, "header", None) and decoded.header.stamp, ts_ns)
    return CameraFrame(
        timestamp_ns=stamp_ns,
        height=h,
        width=w,
        channels=ch,
        encoding=enc,
        data=arr.copy(),  # detach from the buffer we don't own
    )


def lidar_from_ros2(decoded: Any, ts_ns: int) -> LidarSweep:
    """Convert a decoded ROS 2 ``sensor_msgs/msg/PointCloud2`` to a ``LidarSweep``.

    Only the most common float32 layout (x, y, z [, intensity]) is supported
    natively. Other point fields are dropped to keep the tensor shape uniform.
    Use a custom converter for richer layouts.
    """
    h = int(decoded.height)
    w = int(decoded.width)
    point_step = int(decoded.point_step)
    raw = bytes(decoded.data)

    # Pull out the offsets of the named float32 fields we care about.
    wanted = ("x", "y", "z", "intensity")
    offsets: dict[str, int] = {}
    for f in decoded.fields:
        name = str(f.name)
        if name in wanted and int(f.datatype) == 7:  # FLOAT32 = 7
            offsets[name] = int(f.offset)

    n_points = (h * w) if (h * w) > 0 else (len(raw) // max(point_step, 1))
    if n_points == 0:
        return LidarSweep(timestamp_ns=ts_ns, points=np.zeros((0, 4), dtype=np.float32))

    cols = []
    for name in wanted:
        if name not in offsets:
            cols.append(np.zeros(n_points, dtype=np.float32))
            continue
        off = offsets[name]
        # Strided view into the buffer, one float32 per point.
        view = np.frombuffer(raw, dtype=np.uint8).reshape(n_points, point_step)
        col = np.frombuffer(view[:, off : off + 4].tobytes(), dtype=np.float32)
        cols.append(col)
    pts = np.stack(cols, axis=1).astype(np.float32, copy=False)

    stamp_ns = _ros_stamp_to_ns(getattr(decoded, "header", None) and decoded.header.stamp, ts_ns)
    return LidarSweep(timestamp_ns=stamp_ns, points=pts)


def imu_from_ros2(decoded: Any, ts_ns: int) -> ImuSample:
    """Convert a decoded ROS 2 ``sensor_msgs/msg/Imu`` to an ``ImuSample``."""
    av = decoded.angular_velocity
    la = decoded.linear_acceleration
    o = getattr(decoded, "orientation", None)
    angular = np.array([av.x, av.y, av.z], dtype=np.float32)
    linear = np.array([la.x, la.y, la.z], dtype=np.float32)
    orient: Optional[np.ndarray] = None
    if o is not None:
        orient = np.array([o.w, o.x, o.y, o.z], dtype=np.float32)
    stamp_ns = _ros_stamp_to_ns(getattr(decoded, "header", None) and decoded.header.stamp, ts_ns)
    return ImuSample(
        timestamp_ns=stamp_ns,
        angular_velocity=angular,
        linear_acceleration=linear,
        orientation=orient,
    )
