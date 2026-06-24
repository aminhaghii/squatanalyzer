"""End-to-end squat analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.biomechanics import KeypointSmoother, angle_at, torso_lean
from src.fsm import RepConfig, RepCounter
from src.perspective import (
    L_HIP,
    L_SHOULDER,
    R_HIP,
    R_SHOULDER,
    KeypointMemory,
    PerspectiveConfig,
    classify_view,
    knee_angle_is_reliable,
    select_leg,
)
from src.reporting import RepMetrics, classify_rep, draw_overlay, write_csv, write_json
from src.video_utils import frames, make_writer, open_video


class PoseEstimator(Protocol):
    def estimate(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ...


@dataclass(frozen=True)
class AnalyzerConfig:
    pose: dict[str, Any]
    smoothing: dict[str, float]
    rep_counting: dict[str, float]
    depth: dict[str, float]
    form: dict[str, float]
    perspective: dict[str, float]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AnalyzerConfig":
        return cls(
            pose=dict(raw["pose"]),
            smoothing=dict(raw["smoothing"]),
            rep_counting=dict(raw["rep_counting"]),
            depth=dict(raw["depth"]),
            form=dict(raw["form"]),
            perspective=dict(raw["perspective"]),
        )


@dataclass(frozen=True)
class AnalysisSummary:
    total_reps: int
    reps: list[RepMetrics]
    json_path: Path
    csv_path: Path
    video_path: Path


class SquatAnalyzer:
    def __init__(self, cfg: AnalyzerConfig, pose_engine: PoseEstimator) -> None:
        self._cfg = cfg
        self._pose = pose_engine

    def analyze_video(self, video_path: Path, output_dir: Path) -> AnalysisSummary:
        output_dir.mkdir(parents=True, exist_ok=True)
        cap, info = open_video(video_path)
        writer = make_writer(output_dir / f"{video_path.stem}_annotated.mp4", info)

        memory = KeypointMemory(
            num_keypoints=17,
            min_confidence=float(self._cfg.pose["min_keypoint_confidence"]),
            ttl_frames=int(self._cfg.pose["keypoint_ttl_frames"]),
        )
        smoother = KeypointSmoother(num_keypoints=17, **self._cfg.smoothing)
        counter = RepCounter(RepConfig(**self._cfg.rep_counting))
        perspective_cfg = PerspectiveConfig(**self._cfg.perspective)

        reps: list[RepMetrics] = []
        last_reliable = True

        try:
            for frame_idx, frame in frames(cap):
                t = frame_idx / info.fps
                raw_keypoints, confidences = self._pose.estimate(frame)
                resolved = memory.resolve(raw_keypoints, confidences)
                smoothed = smoother.smooth(t, resolved)

                view, _ = classify_view(smoothed, perspective_cfg)
                reliable = knee_angle_is_reliable(view)
                if view != "unknown":
                    last_reliable = reliable

                leg_name, leg = select_leg(confidences)
                hip_i, knee_i, ankle_i = leg
                knee_angle = angle_at(smoothed[hip_i], smoothed[knee_i], smoothed[ankle_i])
                lean = torso_lean(_mid(smoothed[L_SHOULDER], smoothed[R_SHOULDER]), _mid(smoothed[L_HIP], smoothed[R_HIP]))

                result = counter.update(
                    t=t,
                    knee_angle=knee_angle,
                    hip_y=float(smoothed[hip_i, 1]),
                    knee_y=float(smoothed[knee_i, 1]),
                    torso_lean=lean,
                )
                if result is not None:
                    reps.append(
                        classify_rep(
                            result,
                            depth_cfg=self._cfg.depth,
                            torso_lean_safety_deg=float(self._cfg.form["torso_lean_safety_deg"]),
                            perspective_reliable=last_reliable,
                        )
                    )

                warning = _warning(lean, float(self._cfg.form["torso_lean_safety_deg"]))
                annotated = draw_overlay(
                    frame,
                    keypoints=smoothed,
                    knee_angle=knee_angle,
                    torso_lean=lean,
                    rep_count=counter.rep_count,
                    view=f"{view}/{leg_name}",
                    warning=warning,
                )
                writer.write(annotated)
        finally:
            cap.release()
            writer.release()

        json_path = output_dir / f"{video_path.stem}_summary.json"
        csv_path = output_dir / f"{video_path.stem}_reps.csv"
        write_json(json_path, reps)
        write_csv(csv_path, reps)
        return AnalysisSummary(len(reps), reps, json_path, csv_path, output_dir / f"{video_path.stem}_annotated.mp4")


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def _warning(torso_lean_deg: float, threshold: float) -> str | None:
    if np.isfinite(torso_lean_deg) and torso_lean_deg > threshold:
        return "HIGH STRESS FORM"
    return None
