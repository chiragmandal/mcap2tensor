"""Tests for the JSON-encoded message decoders and topic classifier."""

from __future__ import annotations

import json

import numpy as np

from mcap2tensor.decoders import (
    classify_topic,
    decode_camera_json,
    decode_imu_json,
    decode_lidar_json,
)


def test_classify_topic_by_name():
    assert classify_topic("/front_camera/image_raw") == "camera"
    assert classify_topic("/lidar_top/points") == "lidar"
    assert classify_topic("/imu/data") == "imu"
    assert classify_topic("/random_topic") is None


def test_classify_topic_by_schema():
    assert classify_topic("/anything", "sensor_msgs/msg/Image") == "camera"
    assert classify_topic("/anything", "sensor_msgs/msg/PointCloud2") == "lidar"
    assert classify_topic("/anything", "sensor_msgs/msg/Imu") == "imu"


def test_decode_camera_json_round_trip():
    payload = {
        "height": 2, "width": 3, "encoding": "rgb8",
        "data": list(range(2 * 3 * 3)),
    }
    cf = decode_camera_json(json.dumps(payload).encode(), ts=42)
    assert cf.timestamp_ns == 42
    assert cf.height == 2
    assert cf.width == 3
    assert cf.channels == 3
    assert cf.data.shape == (2, 3, 3)
    assert cf.data.dtype == np.uint8
    np.testing.assert_array_equal(cf.data.flatten(), np.arange(18, dtype=np.uint8))


def test_decode_camera_json_grayscale():
    payload = {"height": 2, "width": 2, "encoding": "mono8", "data": [0, 1, 2, 3]}
    cf = decode_camera_json(json.dumps(payload).encode(), ts=0)
    assert cf.channels == 1
    assert cf.data.shape == (2, 2)


def test_decode_lidar_json_with_explicit_fields():
    payload = {"fields": 4, "points": [1, 2, 3, 4, 5, 6, 7, 8]}
    ls = decode_lidar_json(json.dumps(payload).encode(), ts=7)
    assert ls.timestamp_ns == 7
    assert ls.points.shape == (2, 4)
    assert ls.points.dtype == np.float32


def test_decode_imu_json_with_orientation():
    payload = {
        "angular_velocity": [0.1, 0.2, 0.3],
        "linear_acceleration": [0.0, 0.0, 9.81],
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }
    s = decode_imu_json(json.dumps(payload).encode(), ts=11)
    assert s.timestamp_ns == 11
    np.testing.assert_allclose(s.angular_velocity, [0.1, 0.2, 0.3], rtol=1e-6)
    np.testing.assert_allclose(s.linear_acceleration, [0, 0, 9.81], rtol=1e-6)
    assert s.orientation is not None
    np.testing.assert_allclose(s.orientation, [1, 0, 0, 0], rtol=1e-6)


def test_decode_imu_json_without_orientation():
    payload = {
        "angular_velocity": [0.0, 0.0, 0.0],
        "linear_acceleration": [0.0, 0.0, 9.81],
    }
    s = decode_imu_json(json.dumps(payload).encode(), ts=0)
    assert s.orientation is None
