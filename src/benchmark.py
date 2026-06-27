"""Performance benchmark for the pose-estimation stage.

Measures per-frame inference latency for the configured YOLO model on a given
device and aggregates it into throughput statistics (FPS, mean/median/p95). The
first ``warmup`` frames are excluded so one-off CUDA/kernel initialisation does
not skew the numbers.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.video_utils import frames, open_video


class PoseEstimator(Protocol):
    device: str

    def estimate(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ...


@dataclass(frozen=True)
class BenchmarkResult:
    model: str
    device: str
    video: str
    resolution: str
    frames_measured: int
    warmup_frames: int
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    mean_fps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (pct in [0, 100]); avoids a numpy dep here."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def benchmark_pose(
    pose: PoseEstimator,
    video_path: Path,
    model_name: str,
    warmup: int = 5,
    max_frames: int | None = None,
) -> BenchmarkResult:
    """Time ``pose.estimate`` over a clip and return aggregate throughput stats."""
    cap, info = open_video(video_path)
    latencies_ms: list[float] = []
    try:
        for idx, frame in frames(cap):
            if max_frames is not None and idx >= warmup + max_frames:
                break
            start = time.perf_counter()
            pose.estimate(frame)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if idx >= warmup:  # discard warmup frames
                latencies_ms.append(elapsed_ms)
    finally:
        cap.release()

    if not latencies_ms:
        raise RuntimeError(
            f"No frames measured for {video_path} (clip shorter than warmup={warmup})."
        )

    mean_ms = statistics.fmean(latencies_ms)
    return BenchmarkResult(
        model=model_name,
        device=pose.device,
        video=video_path.name,
        resolution=f"{info.width}x{info.height}",
        frames_measured=len(latencies_ms),
        warmup_frames=warmup,
        mean_latency_ms=round(mean_ms, 3),
        median_latency_ms=round(statistics.median(latencies_ms), 3),
        p95_latency_ms=round(_percentile(latencies_ms, 95), 3),
        min_latency_ms=round(min(latencies_ms), 3),
        max_latency_ms=round(max(latencies_ms), 3),
        mean_fps=round(1000.0 / mean_ms, 2),
    )
