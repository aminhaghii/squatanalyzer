from pathlib import Path

from main import build_output_dir, load_config
from src.pipeline import AnalyzerConfig


def test_load_config_returns_analyzer_config(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
pose:
  model: yolov8n-pose.pt
  min_keypoint_confidence: 0.5
  keypoint_ttl_frames: 8
smoothing:
  min_cutoff: 1.0
  beta: 0.02
  d_cutoff: 1.0
rep_counting:
  down_enter_angle: 110.0
  up_enter_angle: 150.0
  hysteresis_deg: 5.0
  min_rep_seconds: 1.0
depth:
  deep_max_angle: 90.0
  partial_max_angle: 110.0
form:
  torso_lean_safety_deg: 45.0
perspective:
  side_view_ratio: 0.35
  front_view_ratio: 0.6
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)

    assert isinstance(cfg, AnalyzerConfig)
    assert cfg.pose["model"] == "yolov8n-pose.pt"


def test_build_output_dir_uses_video_stem(tmp_path: Path):
    out = build_output_dir(tmp_path, Path("data/example_clip.mp4"))

    assert out == tmp_path / "example_clip"
