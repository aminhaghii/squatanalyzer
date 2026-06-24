import json

import cv2
import numpy as np

from src.pipeline import AnalyzerConfig, SquatAnalyzer


def _kp(knee_angle: float, hip_y: float, torso_dx: float = 0.0) -> np.ndarray:
    keypoints = np.full((17, 2), np.nan, dtype=float)
    keypoints[5] = [95.0, 80.0]
    keypoints[6] = [105.0, 80.0]
    keypoints[11] = [100.0 + torso_dx, hip_y]
    keypoints[12] = [108.0 + torso_dx, hip_y]
    keypoints[13] = [100.0, 180.0]
    hip_vec = keypoints[11] - keypoints[13]
    hip_vec = hip_vec / np.linalg.norm(hip_vec)
    rotation = np.array(
        [
            [np.cos(np.deg2rad(knee_angle)), -np.sin(np.deg2rad(knee_angle))],
            [np.sin(np.deg2rad(knee_angle)), np.cos(np.deg2rad(knee_angle))],
        ]
    )
    ankle_vec = rotation @ hip_vec
    keypoints[15] = keypoints[13] + 80.0 * ankle_vec
    return keypoints


class FakePoseEngine:
    def __init__(self, angles):
        self._angles = list(angles)
        self._i = 0

    def estimate(self, frame):
        angle = self._angles[min(self._i, len(self._angles) - 1)]
        self._i += 1
        hip_y = 220.0 if angle < 90.0 else 150.0
        torso_dx = 180.0 if angle < 90.0 else 0.0
        return _kp(angle, hip_y, torso_dx), np.ones(17)


def test_analyzer_processes_synthetic_rep(tmp_path):
    video = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    angles = [170, 160, 145, 120, 100, 85, 88, 105, 130, 160, 170, 170]
    for _ in angles:
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    cfg = AnalyzerConfig.from_dict(
        {
            "pose": {"min_keypoint_confidence": 0.5, "keypoint_ttl_frames": 2},
            "smoothing": {"min_cutoff": 1000.0, "beta": 0.0, "d_cutoff": 1.0},
            "rep_counting": {
                "down_enter_angle": 110.0,
                "up_enter_angle": 150.0,
                "hysteresis_deg": 5.0,
                "min_rep_seconds": 0.5,
            },
            "depth": {"deep_max_angle": 90.0, "partial_max_angle": 110.0},
            "form": {"torso_lean_safety_deg": 45.0},
            "perspective": {"side_view_ratio": 0.35, "front_view_ratio": 0.6},
        }
    )

    summary = SquatAnalyzer(cfg, FakePoseEngine(angles)).analyze_video(video, tmp_path / "out")

    assert summary.total_reps == 1
    assert summary.reps[0].depth_class == "deep"
    assert summary.reps[0].high_stress_form is True
    assert summary.json_path.exists()
    assert summary.csv_path.exists()
    assert summary.video_path.exists()
    assert json.loads(summary.json_path.read_text())["total_reps"] == 1
