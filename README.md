# mcap2tensor

[![CI](https://github.com/your-org/mcap2tensor/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/mcap2tensor/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Convert a multi-sensor [MCAP](https://mcap.dev) recording (camera + LiDAR + IMU) into training-ready tensor shards in **Parquet** or **WebDataset** format. Built for the bread-and-butter MLOps task in autonomous driving stacks: take what the car logged on the road and turn it into something a `DataLoader` can iterate over.

100% open source, runs locally, no cloud dependencies.

## Architecture

![architecture](architecture.png)

The pipeline is a straight line with three meaningful stages:

1. **Read & decode.** The official `mcap` Python library streams messages from the file. Channels are auto-classified into camera / LiDAR / IMU based on schema name (`sensor_msgs/msg/Image`, `PointCloud2`, `Imu`) or topic name hints (`/cam`, `/lidar`, `/imu`). ROS 2 messages are decoded via `mcap-ros2-support`; JSON-encoded MCAPs work out of the box and are used by the synthetic test fixtures.
2. **Synchronize.** The camera stream is the timeline anchor. For every camera frame we use `np.searchsorted` to find the LiDAR sweep and IMU sample whose timestamps are nearest to it. Matches outside `--max-gap-ms` are dropped (the corresponding field becomes null). Optional `--drop-incomplete --require lidar,imu` skips frames missing required modalities.
3. **Write shards.** Either a Parquet file with binary columns (great for tabular ML and easy DuckDB / pandas queries) or a stream of WebDataset tar shards (great for large vision/multimodal training jobs with `wds.WebDataset`).

## Sample output

Each synchronized sample contains a camera frame, a LiDAR sweep, and an IMU reading — aligned in time and written into a single Parquet row (or WebDataset tar entry).

![sample output](docs/sample_output.png)

*Left: RGB camera frame. Centre: top-down LiDAR point cloud coloured by Z height, with the time-sync offset from the camera anchor. Right: IMU angular velocity (blue, rad/s) and linear acceleration (red, m/s²).*

## Features

- Reads any MCAP using the official `mcap` library. No ROS install required.
- ROS 2 sensor messages decoded automatically when `mcap-ros2-support` is installed.
- Camera-anchored nearest-neighbor time alignment, O(log n) per query.
- Configurable `max_gap_ms` so you fail loudly on dropouts instead of silently producing garbage samples.
- Two output formats: Parquet (PyArrow) and WebDataset (plain `tarfile`, no extra runtime dep).
- Streaming writer with shard size limit. Won't blow up memory on a 60 GB recording.
- CLI, Python API, and Docker image. Pick whichever you need.
- Unit tests with a tiny synthetic MCAP fixture, runnable in seconds in CI.

## Install

```bash
pip install -e ".[ros2,dev]"
```

The `ros2` extra pulls in `mcap-ros2-support` for ROS 2 message decoding. Skip it if you only ever process JSON or protobuf MCAPs.

Python 3.10+ is required.

## Quick start

### CLI

```bash
mcap2tensor input.mcap \
    --topics /camera,/lidar,/imu \
    --output ./shards/ \
    --format parquet \
    --max-gap-ms 50 \
    --shard-size 1000
```

The CLI prints a JSON summary on success:

```json
{
  "input": "input.mcap",
  "output_dir": "shards",
  "format": "parquet",
  "n_camera": 1834,
  "n_lidar": 3672,
  "n_imu": 18340,
  "n_samples": 1834,
  "shards": ["shards/shard-000000.parquet", "shards/shard-000001.parquet"],
  "camera_topic": "/camera",
  "lidar_topic": "/lidar",
  "imu_topic": "/imu"
}
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `input` (positional) | required | Path to the `.mcap` file. |
| `--output`, `-o` | required | Output directory for shards. |
| `--topics` | auto | Comma-separated whitelist of topics to read. |
| `--format` | `parquet` | `parquet` or `webdataset`. |
| `--camera-topic` | auto | Override auto-classification. |
| `--lidar-topic` | auto | Override auto-classification. |
| `--imu-topic` | auto | Override auto-classification. |
| `--max-gap-ms` | `50.0` | Max delta-t between camera and a matched LiDAR/IMU sample. |
| `--shard-size` | `1000` | Max samples per shard. |
| `--drop-incomplete` | off | Drop camera frames that are missing required modalities. |
| `--require` | empty | Comma-separated subset of `lidar,imu` required when dropping. |
| `-v`, `-vv` | warning | Increase log verbosity to INFO or DEBUG. |

### Python API

```python
from pathlib import Path
from mcap2tensor import PipelineConfig, run_pipeline

summary = run_pipeline(PipelineConfig(
    input_path=Path("input.mcap"),
    output_dir=Path("shards"),
    output_format="webdataset",
    max_gap_ns=50_000_000,
    shard_size=512,
))
print(summary)
```

### Reading the output

**Parquet**, with PyArrow or pandas:

```python
import pyarrow.parquet as pq
import numpy as np

table = pq.read_table("shards/shard-000000.parquet")
row = table.slice(0, 1).to_pydict()
img = np.frombuffer(row["camera_data"][0], dtype=np.uint8).reshape(
    row["camera_height"][0], row["camera_width"][0], row["camera_channels"][0]
)
points = np.frombuffer(row["lidar_points"][0], dtype=np.float32).reshape(
    row["lidar_n_points"][0], row["lidar_n_fields"][0]
)
```

**WebDataset**, with `webdataset`:

```python
import webdataset as wds
import numpy as np
import json

def decode(sample):
    return {
        "camera": np.load(sample["camera.npy"]),
        "lidar": np.load(sample["lidar.npy"]),
        "imu": dict(np.load(sample["imu.npz"])),
        "meta": json.loads(sample["sync.json"]),
    }

ds = (wds.WebDataset("shards/shard-{000000..000099}.tar")
      .decode()
      .map(decode))

for sample in ds:
    train_step(sample["camera"], sample["lidar"], sample["imu"])
```

## Output schema

### Parquet

| Column | Type | Notes |
|---|---|---|
| `timestamp_ns` | int64 | Camera frame timestamp (the anchor). |
| `camera_height` / `camera_width` / `camera_channels` | int32 | Image dimensions. |
| `camera_encoding` | string | e.g. `rgb8`, `bgr8`, `mono8`. |
| `camera_data` | binary | Raw uint8 image bytes. |
| `lidar_n_points` / `lidar_n_fields` | int32 | `0` if no match within `max_gap_ms`. |
| `lidar_points` | binary | Raw float32 little-endian, length `n_points * n_fields * 4`. |
| `imu_angular_velocity` / `imu_linear_acceleration` | binary | 12 bytes float32 each, empty if no match. |
| `imu_orientation` | binary | 16 bytes float32 `[w, x, y, z]`, empty if not provided. |
| `lidar_offset_ns` / `imu_offset_ns` | int64 | Signed delta from camera, `LLONG_MIN` if no match. |

### WebDataset

Each sample expands into a group of files sharing a common base key:

```
sample00000001.timestamp.txt      utf-8 nanoseconds
sample00000001.camera.npy         uint8 array, shape (H, W, C) or (H, W)
sample00000001.camera.meta.json   {height, width, channels, encoding}
sample00000001.lidar.npy          float32 array, shape (N, F)         (optional)
sample00000001.imu.npz            {angular_velocity, linear_acceleration, orientation?}  (optional)
sample00000001.sync.json          timing diagnostics
```

## Synchronization details

The synchronizer builds two sorted timestamp arrays (one for LiDAR, one for IMU) and runs `np.searchsorted` per camera frame, comparing the two neighbours and picking whichever is closer. Total cost is `O((|L| + |I|) log + |C| log)`, which means a 1-hour recording at 30 Hz camera, 20 Hz LiDAR, 200 Hz IMU runs in seconds on a laptop.

If LiDAR or IMU is missing entirely the corresponding fields are simply `None`. Use `--drop-incomplete --require lidar,imu` to enforce that every output sample has all three modalities.

## Development

### Run the tests

```bash
pip install -e ".[dev,ros2]"
pytest -v
```

The tests use a small synthetic MCAP generated on the fly with the official `mcap` writer (JSON encoding, no ROS dependency). The full suite runs in under five seconds.

### Lint

```bash
ruff check src tests
```

### Build the architecture diagram

```bash
python docs/make_architecture_diagram.py
```

This regenerates `architecture.png`. The script is checked in so the diagram is reproducible from source.

## Docker

```bash
docker build -t mcap2tensor:latest .

docker run --rm \
    -v "$PWD":/data \
    mcap2tensor:latest \
    /data/input.mcap \
    --topics /camera,/lidar,/imu \
    --output /data/shards/
```

The image is multi-stage (builder + slim runtime), runs as a non-root user, and is around 200 MB compressed.

## CI

GitHub Actions runs on every push and PR (`.github/workflows/ci.yml`):

1. **Lint** with ruff.
2. **Tests** on Python 3.10, 3.11, and 3.12 with coverage upload.
3. **Docker build** with a smoke test of the resulting image.

The full matrix is intentionally fast (under three minutes) so it does not get in the way.

## Project layout

```
mcap2tensor/
├── architecture.png
├── docs/
│   └── make_architecture_diagram.py
├── src/mcap2tensor/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py            # argparse entry point
│   ├── decoders.py       # JSON + ROS 2 -> typed records
│   ├── pipeline.py       # orchestrator
│   ├── synchronizer.py   # nearest-neighbor matching
│   └── writers.py        # Parquet + WebDataset
├── tests/
│   ├── conftest.py
│   ├── synthetic.py      # tiny on-the-fly MCAP fixture
│   ├── test_decoders.py
│   ├── test_synchronizer.py
│   ├── test_writers.py
│   └── test_pipeline.py
├── examples/quickstart.sh
├── Dockerfile
├── .dockerignore
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── README.md
```

## Why these design choices

**Camera as the anchor.** Almost all perception models are camera-centric. Anchoring on the camera timeline means every output sample has a real image (no interpolation, no fabricated frames) and downstream training does not have to deal with variable-rate sensors.

**Nearest neighbor, not interpolation.** Interpolating LiDAR sweeps or IMU samples introduces ghost data that does not exist in the recording. Nearest neighbor with an explicit `max_gap_ms` is honest: either you got a real measurement close in time, or you got nothing.

**Parquet OR WebDataset.** Parquet is unbeatable for analytics, dashboards, and tabular ML; WebDataset is unbeatable for streaming large vision/multimodal datasets across many GPUs. We support both and let you choose per dataset.

**No hard ROS dependency.** `mcap-ros2-support` is an optional extra. The project itself is a pure Python tool that runs anywhere `pip` runs.

## License

MIT, see [LICENSE](LICENSE).
