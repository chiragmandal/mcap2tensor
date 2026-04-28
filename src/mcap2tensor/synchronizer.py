"""Camera-anchored nearest-neighbour time synchronisation.

For each camera frame we pick the LiDAR sweep and IMU sample whose timestamp
is closest to the camera timestamp. Matches outside ``max_gap_ns`` are
dropped (the corresponding field becomes ``None``). Camera frames with no
match in any required modality can be dropped via ``drop_incomplete``.

Implementation notes
--------------------
Inputs are expected to be sorted by timestamp on the way in; we sort
defensively. Lookup uses ``numpy.searchsorted`` which is O(log N) per query,
so total cost is O((|L| + |I|) log + |C| log) which scales fine for
multi-hour recordings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .decoders import CameraFrame, ImuSample, LidarSweep


@dataclass
class SynchronizedSample:
    """One camera-anchored multi-sensor sample."""

    timestamp_ns: int                 # camera frame timestamp (the anchor)
    camera: CameraFrame
    lidar: Optional[LidarSweep] = None
    imu: Optional[ImuSample] = None

    # Diagnostics: signed offset of matched record from the camera timestamp.
    lidar_offset_ns: Optional[int] = None
    imu_offset_ns: Optional[int] = None


def _nearest_index(query_ns: int, sorted_ts: np.ndarray) -> Optional[tuple[int, int]]:
    """Return ``(index, signed_offset_ns)`` of the nearest item, or ``None``."""
    if sorted_ts.size == 0:
        return None
    pos = int(np.searchsorted(sorted_ts, query_ns))
    candidates = []
    if pos > 0:
        candidates.append(pos - 1)
    if pos < sorted_ts.size:
        candidates.append(pos)
    best_idx = min(candidates, key=lambda i: abs(int(sorted_ts[i]) - query_ns))
    return best_idx, int(sorted_ts[best_idx]) - query_ns


def nearest_neighbor_sync(
    cameras: Sequence[CameraFrame],
    lidars: Sequence[LidarSweep] = (),
    imus: Sequence[ImuSample] = (),
    *,
    max_gap_ns: int = 50_000_000,
    drop_incomplete: bool = False,
    require: Sequence[str] = (),
) -> list[SynchronizedSample]:
    """Anchor on cameras and pick the nearest LiDAR and IMU per camera.

    Parameters
    ----------
    cameras, lidars, imus
        Sensor records. Cameras are required and act as the timeline anchor.
    max_gap_ns
        Maximum |delta_t| in nanoseconds for a match to be accepted.
    drop_incomplete
        If True, drop any sample where any of the requested modalities in
        ``require`` could not be matched within ``max_gap_ns``.
    require
        Subset of ``("lidar", "imu")``. Combined with ``drop_incomplete``.

    Returns
    -------
    list[SynchronizedSample]
        One element per kept camera frame, time-ordered.
    """
    if not cameras:
        return []

    cameras = sorted(cameras, key=lambda c: c.timestamp_ns)
    lidars = sorted(lidars, key=lambda l: l.timestamp_ns)
    imus = sorted(imus, key=lambda i: i.timestamp_ns)

    lidar_ts = np.fromiter((l.timestamp_ns for l in lidars), dtype=np.int64, count=len(lidars))
    imu_ts = np.fromiter((i.timestamp_ns for i in imus), dtype=np.int64, count=len(imus))

    samples: list[SynchronizedSample] = []
    for cam in cameras:
        sample = SynchronizedSample(
            timestamp_ns=cam.timestamp_ns,
            camera=cam,
        )

        if lidars:
            res = _nearest_index(cam.timestamp_ns, lidar_ts)
            if res is not None:
                idx, offset = res
                if abs(offset) <= max_gap_ns:
                    sample.lidar = lidars[idx]
                    sample.lidar_offset_ns = offset

        if imus:
            res = _nearest_index(cam.timestamp_ns, imu_ts)
            if res is not None:
                idx, offset = res
                if abs(offset) <= max_gap_ns:
                    sample.imu = imus[idx]
                    sample.imu_offset_ns = offset

        if drop_incomplete:
            need = set(require)
            if "lidar" in need and sample.lidar is None:
                continue
            if "imu" in need and sample.imu is None:
                continue

        samples.append(sample)

    return samples
