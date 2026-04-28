"""Tests for the nearest-neighbour synchronizer.

These tests build records by hand so they do not depend on MCAP at all.
They are the primary safety net for the matching logic.
"""

from __future__ import annotations

import numpy as np

from mcap2tensor.decoders import CameraFrame, ImuSample, LidarSweep
from mcap2tensor.synchronizer import nearest_neighbor_sync


def _cam(ts: int) -> CameraFrame:
    return CameraFrame(
        timestamp_ns=ts, height=2, width=2, channels=1,
        encoding="mono8",
        data=np.full((2, 2), ts % 255, dtype=np.uint8),
    )


def _lidar(ts: int, n: int = 4) -> LidarSweep:
    pts = np.arange(n * 4, dtype=np.float32).reshape(n, 4)
    return LidarSweep(timestamp_ns=ts, points=pts)


def _imu(ts: int) -> ImuSample:
    return ImuSample(
        timestamp_ns=ts,
        angular_velocity=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        linear_acceleration=np.array([0.0, 0.0, 9.81], dtype=np.float32),
    )


def test_picks_nearest_below_max_gap():
    cams = [_cam(1_000_000_000)]
    lidars = [_lidar(990_000_000), _lidar(1_020_000_000)]
    imus = [_imu(1_005_000_000)]

    out = nearest_neighbor_sync(cams, lidars, imus, max_gap_ns=50_000_000)

    assert len(out) == 1
    s = out[0]
    # 990_000_000 is 10 ms before camera, 1_020_000_000 is 20 ms after; 10 ms wins.
    assert s.lidar is lidars[0]
    assert s.lidar_offset_ns == -10_000_000
    assert s.imu is imus[0]
    assert s.imu_offset_ns == 5_000_000


def test_drops_match_outside_gap():
    cams = [_cam(0)]
    lidars = [_lidar(200_000_000)]   # 200 ms away
    imus: list[ImuSample] = []

    out = nearest_neighbor_sync(cams, lidars, imus, max_gap_ns=50_000_000)

    assert len(out) == 1
    assert out[0].lidar is None
    assert out[0].lidar_offset_ns is None


def test_drop_incomplete_with_required_modality():
    cams = [_cam(0), _cam(100_000_000)]
    lidars = [_lidar(100_000_000)]   # only matches the second camera frame
    imus: list[ImuSample] = []

    out = nearest_neighbor_sync(
        cams, lidars, imus,
        max_gap_ns=10_000_000,
        drop_incomplete=True,
        require=["lidar"],
    )

    assert len(out) == 1
    assert out[0].camera is cams[1]


def test_unsorted_inputs_are_handled():
    cams = [_cam(2_000_000_000), _cam(1_000_000_000)]
    lidars = [_lidar(2_010_000_000), _lidar(990_000_000)]

    out = nearest_neighbor_sync(cams, lidars, [], max_gap_ns=50_000_000)

    # Output is in camera-sorted order regardless of input order.
    assert [s.timestamp_ns for s in out] == [1_000_000_000, 2_000_000_000]
    assert out[0].lidar.timestamp_ns == 990_000_000
    assert out[1].lidar.timestamp_ns == 2_010_000_000


def test_empty_camera_returns_empty():
    assert nearest_neighbor_sync([], [], []) == []


def test_no_lidar_or_imu_still_emits_camera_samples():
    cams = [_cam(0), _cam(1_000_000)]
    out = nearest_neighbor_sync(cams, [], [])
    assert len(out) == 2
    assert all(s.lidar is None and s.imu is None for s in out)
