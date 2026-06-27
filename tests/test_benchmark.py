import cv2
import numpy as np

from src.benchmark import _percentile, benchmark_pose


def test_percentile_basic():
    data = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert _percentile(data, 0) == 10.0
    assert _percentile(data, 100) == 50.0
    assert _percentile(data, 50) == 30.0
    # interpolated p95 between 40 and 50
    assert 40.0 < _percentile(data, 95) < 50.0


def test_percentile_single_value():
    assert _percentile([7.0], 95) == 7.0


class FakePose:
    device = "cpu"

    def estimate(self, frame):
        return np.full((17, 2), np.nan), np.zeros(17)


def _write_video(path, n_frames, w=64, h=48):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(n_frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()


def test_benchmark_pose_reports_stats(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video, n_frames=20)

    result = benchmark_pose(FakePose(), video, model_name="yolov8s-pose.pt", warmup=3)

    assert result.device == "cpu"
    assert result.model == "yolov8s-pose.pt"
    assert result.resolution == "64x48"
    assert result.frames_measured == 17  # 20 - 3 warmup
    assert result.warmup_frames == 3
    assert result.mean_fps > 0
    assert result.mean_latency_ms >= 0
    assert result.min_latency_ms <= result.mean_latency_ms <= result.max_latency_ms


def test_benchmark_pose_raises_when_clip_too_short(tmp_path):
    video = tmp_path / "tiny.mp4"
    _write_video(video, n_frames=2)

    try:
        benchmark_pose(FakePose(), video, model_name="m", warmup=5)
        assert False, "expected RuntimeError for clip shorter than warmup"
    except RuntimeError:
        pass
