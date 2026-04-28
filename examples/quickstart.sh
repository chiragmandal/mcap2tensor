#!/usr/bin/env bash
# Quick-start example for mcap2tensor.
#
# 1. Install in a fresh venv.
# 2. Generate a tiny synthetic MCAP.
# 3. Convert it to Parquet shards.
# 4. Print a one-line summary of the output.

set -euo pipefail

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ros2]"

python - <<'PY'
from pathlib import Path
from tests.synthetic import make_synthetic_mcap

out = Path("example.mcap")
make_synthetic_mcap(out, n_camera=20, n_lidar=40, n_imu=200)
print(f"wrote {out} ({out.stat().st_size} bytes)")
PY

mcap2tensor example.mcap \
  --topics /camera,/lidar,/imu \
  --output ./shards/ \
  --format parquet \
  --max-gap-ms 50 \
  -v

python - <<'PY'
import pyarrow.parquet as pq, glob
for path in sorted(glob.glob("shards/*.parquet")):
    t = pq.read_table(path)
    print(f"{path}: {t.num_rows} rows, columns={t.column_names[:6]}...")
PY
