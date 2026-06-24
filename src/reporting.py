"""Output writers and video annotation helpers."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.biomechanics import DepthConfig, classify_depth
from src.fsm import RepResult

SKELETON = (
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


@dataclass(frozen=True)
class RepMetrics:
    rep_id: int
    min_knee_angle: float
    depth_class: str
    torso_lean_at_bottom: float
    high_stress_form: bool
    low_confidence_angle: bool
    t_start: float
    t_bottom: float
    t_end: float


def classify_rep(
    rep: RepResult,
    depth_cfg: dict[str, float],
    torso_lean_safety_deg: float,
    perspective_reliable: bool,
) -> RepMetrics:
    cfg = DepthConfig(**depth_cfg)
    return RepMetrics(
        rep_id=rep.rep_id,
        min_knee_angle=rep.min_knee_angle,
        depth_class=classify_depth(rep.min_knee_angle, rep.hip_y_at_bottom, rep.knee_y_at_bottom, cfg),
        torso_lean_at_bottom=rep.torso_lean_at_bottom,
        high_stress_form=_gt(rep.torso_lean_at_bottom, torso_lean_safety_deg),
        low_confidence_angle=not perspective_reliable,
        t_start=rep.t_start,
        t_bottom=rep.t_bottom,
        t_end=rep.t_end,
    )


def write_json(path: Path, reps: list[RepMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"total_reps": len(reps), "reps": [_json_safe(asdict(rep)) for rep in reps]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, reps: list[RepMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RepMetrics.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rep in reps:
            writer.writerow(_csv_safe(asdict(rep)))


def draw_overlay(
    frame: np.ndarray,
    *,
    keypoints: np.ndarray,
    knee_angle: float,
    torso_lean: float,
    rep_count: int,
    view: str,
    warning: str | None = None,
) -> np.ndarray:
    out = frame.copy()
    _draw_skeleton(out, keypoints)
    lines = [
        f"Reps: {rep_count}",
        f"Knee: {_fmt(knee_angle)} deg",
        f"Torso: {_fmt(torso_lean)} deg",
        f"View: {view}",
    ]
    y = 28
    for line in lines:
        cv2.putText(out, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 1, cv2.LINE_AA)
        y += 26
    if warning:
        cv2.rectangle(out, (8, y - 6), (300, y + 26), (0, 0, 180), -1)
        cv2.putText(out, warning, (14, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _draw_skeleton(frame: np.ndarray, keypoints: np.ndarray) -> None:
    for a, b in SKELETON:
        if _valid_point(keypoints[a]) and _valid_point(keypoints[b]):
            pa = tuple(np.round(keypoints[a]).astype(int))
            pb = tuple(np.round(keypoints[b]).astype(int))
            cv2.line(frame, pa, pb, (60, 220, 60), 2, cv2.LINE_AA)
    for point in keypoints:
        if _valid_point(point):
            cv2.circle(frame, tuple(np.round(point).astype(int)), 4, (0, 180, 255), -1, cv2.LINE_AA)


def _valid_point(point: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(point)))


def _fmt(value: float) -> str:
    return "NA" if not math.isfinite(value) else f"{value:.1f}"


def _gt(value: float, threshold: float) -> bool:
    return math.isfinite(value) and value > threshold


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _csv_safe(row: dict[str, Any]) -> dict[str, Any]:
    return {key: ("" if isinstance(value, float) and not math.isfinite(value) else value) for key, value in row.items()}
