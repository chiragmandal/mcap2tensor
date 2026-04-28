"""Output writers: Parquet shards (PyArrow) and WebDataset tar shards.

Both writers are streamed and shardable. Parquet stores binary blobs in
columns; WebDataset stores per-sample files in tar archives following the
``key.ext`` convention so any ``webdataset`` reader can ingest the result.
"""

from __future__ import annotations

import io
import json
import logging
import tarfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .synchronizer import SynchronizedSample

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------

def write_parquet(
    samples: Iterable[SynchronizedSample],
    output_dir: Path,
    *,
    shard_size: int = 1000,
    compression: str = "zstd",
) -> list[Path]:
    """Write samples to one or more Parquet files in ``output_dir``.

    Each row contains:
      - ``timestamp_ns``         (int64)
      - ``camera_height``        (int32)
      - ``camera_width``         (int32)
      - ``camera_channels``      (int32)
      - ``camera_encoding``      (string)
      - ``camera_data``          (binary, raw uint8 image bytes)
      - ``lidar_n_points``       (int32, 0 if missing)
      - ``lidar_n_fields``       (int32, 0 if missing)
      - ``lidar_points``         (binary, raw float32 little-endian or empty)
      - ``imu_angular_velocity`` (binary, 12 bytes float32 [x, y, z] or empty)
      - ``imu_linear_acceleration`` (binary, 12 bytes float32 or empty)
      - ``imu_orientation``      (binary, 16 bytes float32 [w, x, y, z] or empty)
      - ``lidar_offset_ns``      (int64, ``LLONG_MIN`` if missing)
      - ``imu_offset_ns``        (int64, ``LLONG_MIN`` if missing)
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - import guard
        raise RuntimeError(
            "pyarrow is required for the parquet writer. "
            "Install with: pip install pyarrow"
        ) from e

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema([
        ("timestamp_ns", pa.int64()),
        ("camera_height", pa.int32()),
        ("camera_width", pa.int32()),
        ("camera_channels", pa.int32()),
        ("camera_encoding", pa.string()),
        ("camera_data", pa.binary()),
        ("lidar_n_points", pa.int32()),
        ("lidar_n_fields", pa.int32()),
        ("lidar_points", pa.binary()),
        ("imu_angular_velocity", pa.binary()),
        ("imu_linear_acceleration", pa.binary()),
        ("imu_orientation", pa.binary()),
        ("lidar_offset_ns", pa.int64()),
        ("imu_offset_ns", pa.int64()),
    ])

    MISSING_OFFSET = np.iinfo(np.int64).min
    written_paths: list[Path] = []
    buffer: dict[str, list] = _empty_parquet_buffer()
    shard_idx = 0

    def flush() -> None:
        nonlocal shard_idx, buffer
        if not buffer["timestamp_ns"]:
            return
        path = output_dir / f"shard-{shard_idx:06d}.parquet"
        table = pa.Table.from_pydict(buffer, schema=schema)
        pq.write_table(table, path, compression=compression)
        written_paths.append(path)
        logger.info(
            "wrote parquet shard %s with %d samples",
            path.name, len(buffer["timestamp_ns"]),
        )
        shard_idx += 1
        buffer = _empty_parquet_buffer()

    for s in samples:
        cam = s.camera
        buffer["timestamp_ns"].append(int(s.timestamp_ns))
        buffer["camera_height"].append(int(cam.height))
        buffer["camera_width"].append(int(cam.width))
        buffer["camera_channels"].append(int(cam.channels))
        buffer["camera_encoding"].append(cam.encoding)
        buffer["camera_data"].append(np.ascontiguousarray(cam.data, dtype=np.uint8).tobytes())

        if s.lidar is not None:
            pts = np.ascontiguousarray(s.lidar.points, dtype=np.float32)
            n, f = pts.shape if pts.ndim == 2 else (pts.shape[0], 1)
            buffer["lidar_n_points"].append(int(n))
            buffer["lidar_n_fields"].append(int(f))
            buffer["lidar_points"].append(pts.tobytes())
        else:
            buffer["lidar_n_points"].append(0)
            buffer["lidar_n_fields"].append(0)
            buffer["lidar_points"].append(b"")

        if s.imu is not None:
            buffer["imu_angular_velocity"].append(
                np.ascontiguousarray(s.imu.angular_velocity, dtype=np.float32).tobytes()
            )
            buffer["imu_linear_acceleration"].append(
                np.ascontiguousarray(s.imu.linear_acceleration, dtype=np.float32).tobytes()
            )
            if s.imu.orientation is not None:
                buffer["imu_orientation"].append(
                    np.ascontiguousarray(s.imu.orientation, dtype=np.float32).tobytes()
                )
            else:
                buffer["imu_orientation"].append(b"")
        else:
            buffer["imu_angular_velocity"].append(b"")
            buffer["imu_linear_acceleration"].append(b"")
            buffer["imu_orientation"].append(b"")

        buffer["lidar_offset_ns"].append(
            int(s.lidar_offset_ns) if s.lidar_offset_ns is not None else MISSING_OFFSET
        )
        buffer["imu_offset_ns"].append(
            int(s.imu_offset_ns) if s.imu_offset_ns is not None else MISSING_OFFSET
        )

        if len(buffer["timestamp_ns"]) >= shard_size:
            flush()

    flush()
    return written_paths


def _empty_parquet_buffer() -> dict[str, list]:
    return {
        "timestamp_ns": [],
        "camera_height": [],
        "camera_width": [],
        "camera_channels": [],
        "camera_encoding": [],
        "camera_data": [],
        "lidar_n_points": [],
        "lidar_n_fields": [],
        "lidar_points": [],
        "imu_angular_velocity": [],
        "imu_linear_acceleration": [],
        "imu_orientation": [],
        "lidar_offset_ns": [],
        "imu_offset_ns": [],
    }


# ---------------------------------------------------------------------------
# WebDataset
# ---------------------------------------------------------------------------

def write_webdataset(
    samples: Iterable[SynchronizedSample],
    output_dir: Path,
    *,
    shard_size: int = 1000,
    key_prefix: str = "sample",
) -> list[Path]:
    """Write samples to WebDataset-compatible tar shards.

    Each sample becomes a group of files in a tar archive, sharing a common
    base key. Files written per sample:
      - ``<key>.timestamp.txt``     (utf-8 nanoseconds)
      - ``<key>.camera.npy``        (uint8 ``H x W x C`` or ``H x W``)
      - ``<key>.camera.meta.json``  (encoding, height, width, channels)
      - ``<key>.lidar.npy``         (float32 ``N x F``) [if present]
      - ``<key>.imu.npz``           (angular_velocity, linear_acceleration, orientation) [if present]
      - ``<key>.sync.json``         (timing diagnostics)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    shard_idx = 0
    sample_idx = 0
    tf: Optional[tarfile.TarFile] = None
    current_path: Optional[Path] = None

    def open_shard() -> None:
        nonlocal tf, current_path, shard_idx
        current_path = output_dir / f"shard-{shard_idx:06d}.tar"
        tf = tarfile.open(current_path, "w")

    def close_shard() -> None:
        nonlocal tf, current_path, shard_idx
        if tf is not None:
            tf.close()
            assert current_path is not None
            written_paths.append(current_path)
            logger.info("wrote webdataset shard %s", current_path.name)
            tf = None
            shard_idx += 1

    open_shard()
    in_shard = 0

    for s in samples:
        key = f"{key_prefix}{sample_idx:08d}"
        sample_idx += 1
        assert tf is not None

        # timestamp
        _add_bytes(tf, f"{key}.timestamp.txt", str(s.timestamp_ns).encode())

        # camera
        cam_arr = np.ascontiguousarray(s.camera.data)
        _add_npy(tf, f"{key}.camera.npy", cam_arr)
        _add_bytes(
            tf,
            f"{key}.camera.meta.json",
            json.dumps({
                "height": int(s.camera.height),
                "width": int(s.camera.width),
                "channels": int(s.camera.channels),
                "encoding": s.camera.encoding,
            }).encode(),
        )

        # lidar
        if s.lidar is not None:
            _add_npy(tf, f"{key}.lidar.npy", np.ascontiguousarray(s.lidar.points, dtype=np.float32))

        # imu
        if s.imu is not None:
            buf = io.BytesIO()
            payload = {
                "angular_velocity": np.asarray(s.imu.angular_velocity, dtype=np.float32),
                "linear_acceleration": np.asarray(s.imu.linear_acceleration, dtype=np.float32),
            }
            if s.imu.orientation is not None:
                payload["orientation"] = np.asarray(s.imu.orientation, dtype=np.float32)
            np.savez(buf, **payload)
            _add_bytes(tf, f"{key}.imu.npz", buf.getvalue())

        # diagnostics
        _add_bytes(
            tf,
            f"{key}.sync.json",
            json.dumps({
                "timestamp_ns": int(s.timestamp_ns),
                "lidar_offset_ns": (None if s.lidar_offset_ns is None else int(s.lidar_offset_ns)),
                "imu_offset_ns": (None if s.imu_offset_ns is None else int(s.imu_offset_ns)),
                "has_lidar": s.lidar is not None,
                "has_imu": s.imu is not None,
            }).encode(),
        )

        in_shard += 1
        if in_shard >= shard_size:
            close_shard()
            open_shard()
            in_shard = 0

    if in_shard > 0:
        close_shard()
    elif tf is not None:
        # Empty trailing shard, drop it.
        tf.close()
        if current_path is not None and current_path.exists():
            current_path.unlink()

    return written_paths


def _add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def _add_npy(tf: tarfile.TarFile, name: str, arr: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    _add_bytes(tf, name, buf.getvalue())
