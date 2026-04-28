"""Tests for the Parquet and WebDataset writers."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from mcap2tensor.decoders import CameraFrame, ImuSample, LidarSweep
from mcap2tensor.synchronizer import SynchronizedSample
from mcap2tensor.writers import write_parquet, write_webdataset


def _make_samples(n: int = 3) -> list[SynchronizedSample]:
    out = []
    for i in range(n):
        cam = CameraFrame(
            timestamp_ns=i * 100_000_000,
            height=2, width=2, channels=3, encoding="rgb8",
            data=np.full((2, 2, 3), i, dtype=np.uint8),
        )
        lidar = LidarSweep(
            timestamp_ns=cam.timestamp_ns + 1_000_000,
            points=np.arange(8 * 4, dtype=np.float32).reshape(8, 4) + i,
        )
        imu = ImuSample(
            timestamp_ns=cam.timestamp_ns + 2_000_000,
            angular_velocity=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            linear_acceleration=np.array([0.0, 0.0, 9.81], dtype=np.float32),
            orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        out.append(SynchronizedSample(
            timestamp_ns=cam.timestamp_ns,
            camera=cam,
            lidar=lidar,
            imu=imu,
            lidar_offset_ns=1_000_000,
            imu_offset_ns=2_000_000,
        ))
    return out


def test_parquet_round_trip(tmp_path: Path):
    pq = pytest.importorskip("pyarrow.parquet")
    samples = _make_samples(5)

    paths = write_parquet(samples, tmp_path, shard_size=3)
    assert len(paths) == 2  # 3 + 2

    table = pq.read_table(paths[0])
    assert table.num_rows == 3
    assert set(table.column_names) >= {
        "timestamp_ns", "camera_height", "camera_width", "camera_data",
        "lidar_n_points", "lidar_points", "imu_angular_velocity",
        "lidar_offset_ns", "imu_offset_ns",
    }

    # Reconstruct first camera image and verify content.
    row = table.slice(0, 1).to_pydict()
    h = row["camera_height"][0]
    w = row["camera_width"][0]
    c = row["camera_channels"][0]
    img = np.frombuffer(row["camera_data"][0], dtype=np.uint8).reshape(h, w, c)
    np.testing.assert_array_equal(img, samples[0].camera.data)

    # Reconstruct first lidar points.
    n = row["lidar_n_points"][0]
    f = row["lidar_n_fields"][0]
    pts = np.frombuffer(row["lidar_points"][0], dtype=np.float32).reshape(n, f)
    np.testing.assert_array_equal(pts, samples[0].lidar.points)


def test_parquet_handles_missing_modalities(tmp_path: Path):
    pytest.importorskip("pyarrow")
    cam = CameraFrame(
        timestamp_ns=0, height=1, width=1, channels=1, encoding="mono8",
        data=np.zeros((1, 1), dtype=np.uint8),
    )
    samples = [SynchronizedSample(timestamp_ns=0, camera=cam)]
    paths = write_parquet(samples, tmp_path)
    assert len(paths) == 1

    import pyarrow.parquet as pq
    row = pq.read_table(paths[0]).slice(0, 1).to_pydict()
    assert row["lidar_n_points"][0] == 0
    assert row["lidar_points"][0] == b""
    assert row["imu_angular_velocity"][0] == b""


def test_webdataset_layout(tmp_path: Path):
    samples = _make_samples(4)
    paths = write_webdataset(samples, tmp_path, shard_size=2)
    assert len(paths) == 2

    with tarfile.open(paths[0], "r") as tf:
        names = tf.getnames()
        # Two samples per shard, each contributing several files.
        keys = {n.split(".")[0] for n in names}
        assert len(keys) == 2

        # Check expected per-sample files exist for the first key.
        first_key = sorted(keys)[0]
        assert any(n == f"{first_key}.timestamp.txt" for n in names)
        assert any(n == f"{first_key}.camera.npy" for n in names)
        assert any(n == f"{first_key}.lidar.npy" for n in names)
        assert any(n == f"{first_key}.imu.npz" for n in names)
        assert any(n == f"{first_key}.sync.json" for n in names)

        # Round-trip check on camera npy.
        member = tf.getmember(f"{first_key}.camera.npy")
        f = tf.extractfile(member)
        assert f is not None
        arr = np.load(io.BytesIO(f.read()))
        np.testing.assert_array_equal(arr, samples[0].camera.data)

        # Round-trip check on sync.json.
        sj = tf.extractfile(tf.getmember(f"{first_key}.sync.json"))
        assert sj is not None
        meta = json.loads(sj.read().decode())
        assert meta["timestamp_ns"] == samples[0].timestamp_ns
        assert meta["has_lidar"] is True
        assert meta["has_imu"] is True
