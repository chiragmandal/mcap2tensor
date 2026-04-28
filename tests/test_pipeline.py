"""End-to-end pipeline tests using the synthetic MCAP fixture."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from mcap2tensor.cli import main as cli_main
from mcap2tensor.pipeline import PipelineConfig, run_pipeline


def test_pipeline_parquet_end_to_end(tiny_mcap: Path, tmp_path: Path):
    pytest.importorskip("pyarrow")
    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        input_path=tiny_mcap,
        output_dir=out_dir,
        output_format="parquet",
        shard_size=100,
    )
    summary = run_pipeline(cfg)

    assert summary["camera_topic"] == "/camera"
    assert summary["lidar_topic"] == "/lidar"
    assert summary["imu_topic"] == "/imu"
    assert summary["n_camera"] == 5
    assert summary["n_samples"] == 5

    files = sorted(out_dir.glob("*.parquet"))
    assert len(files) == 1

    import pyarrow.parquet as pq
    table = pq.read_table(files[0])
    assert table.num_rows == 5


def test_pipeline_webdataset_end_to_end(tiny_mcap: Path, tmp_path: Path):
    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        input_path=tiny_mcap,
        output_dir=out_dir,
        output_format="webdataset",
        shard_size=2,
    )
    summary = run_pipeline(cfg)
    assert summary["n_samples"] == 5

    shards = sorted(out_dir.glob("*.tar"))
    # 5 samples with shard_size=2 -> 3 shards (2 + 2 + 1).
    assert len(shards) == 3
    total_samples = 0
    for shard in shards:
        with tarfile.open(shard, "r") as tf:
            keys = {n.split(".")[0] for n in tf.getnames()}
            total_samples += len(keys)
    assert total_samples == 5


def test_pipeline_respects_max_gap(offset_mcap: Path, tmp_path: Path):
    """First camera frames should have no IMU match because IMU starts late."""
    pytest.importorskip("pyarrow")
    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        input_path=offset_mcap,
        output_dir=out_dir,
        output_format="parquet",
        max_gap_ns=50_000_000,  # 50 ms
    )
    summary = run_pipeline(cfg)
    assert summary["n_samples"] == 5

    import pyarrow.parquet as pq
    rows = pq.read_table(out_dir / "shard-000000.parquet").to_pydict()
    # Camera frames at 0, 100, 200, 300, 400 ms; IMU starts at 600 ms.
    # All five are > 50 ms away from the first IMU sample, so all imu fields empty.
    assert all(v == b"" for v in rows["imu_angular_velocity"])


def test_pipeline_drop_incomplete(offset_mcap: Path, tmp_path: Path):
    pytest.importorskip("pyarrow")
    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        input_path=offset_mcap,
        output_dir=out_dir,
        output_format="parquet",
        max_gap_ns=50_000_000,
        drop_incomplete=True,
        require=["imu"],
    )
    summary = run_pipeline(cfg)
    # All five camera frames lack a near IMU match -> all dropped.
    assert summary["n_samples"] == 0


def test_cli_smoke(tiny_mcap: Path, tmp_path: Path, capsys):
    pytest.importorskip("pyarrow")
    out_dir = tmp_path / "shards"
    rc = cli_main([
        str(tiny_mcap),
        "--topics", "/camera,/lidar,/imu",
        "--output", str(out_dir),
        "--format", "parquet",
        "--max-gap-ms", "60",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["n_samples"] == 5
    assert (out_dir / "shard-000000.parquet").exists()


def test_cli_missing_input_returns_error(tmp_path: Path, capsys):
    rc = cli_main([
        str(tmp_path / "does_not_exist.mcap"),
        "--output", str(tmp_path / "out"),
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "MCAP file not found" in err
