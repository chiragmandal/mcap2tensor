"""Shared pytest fixtures for mcap2tensor tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from .synthetic import make_synthetic_mcap


@pytest.fixture
def tiny_mcap(tmp_path: Path) -> Path:
    """Generate a small synthetic MCAP and return its path."""
    return make_synthetic_mcap(
        tmp_path / "tiny.mcap",
        n_camera=5,
        n_lidar=10,
        n_imu=50,
    )


@pytest.fixture
def offset_mcap(tmp_path: Path) -> Path:
    """MCAP where some sensor streams start late, exercising the max_gap logic."""
    return make_synthetic_mcap(
        tmp_path / "offset.mcap",
        n_camera=5,
        n_lidar=10,
        n_imu=50,
        # IMU starts well after the first camera frame so the first frame
        # should fall outside the default 50 ms gap and have imu == None.
        start_offsets_ns={"imu": 600_000_000},
    )
