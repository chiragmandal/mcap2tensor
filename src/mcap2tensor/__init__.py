"""mcap2tensor: Turn MCAP recordings into training-ready tensor shards.

Public API
----------
- ``run_pipeline`` / ``PipelineConfig``: end-to-end conversion entry point.
- ``CameraFrame`` / ``LidarSweep`` / ``ImuSample``: decoded sensor records.
- ``SynchronizedSample``: one camera-anchored multi-sensor sample.
- ``nearest_neighbor_sync``: time alignment primitive.
"""

from .decoders import CameraFrame, ImuSample, LidarSweep, classify_topic
from .pipeline import PipelineConfig, run_pipeline
from .synchronizer import SynchronizedSample, nearest_neighbor_sync

__version__ = "0.1.0"

__all__ = [
    "CameraFrame",
    "ImuSample",
    "LidarSweep",
    "PipelineConfig",
    "SynchronizedSample",
    "classify_topic",
    "nearest_neighbor_sync",
    "run_pipeline",
    "__version__",
]
