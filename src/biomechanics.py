"""Angle math, jitter smoothing, and depth classification.

This module is intentionally free of any pose-estimation or video dependency so
the biomechanical logic can be unit-tested in isolation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Point = np.ndarray  # shape (2,), dtype float; may contain NaN when invalid


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """One-Euro filter for a single scalar signal sampled at irregular times.

    Chosen over a moving average because it denoises without the fixed lag that
    would shift the per-rep minimum knee angle. NaN inputs (occluded keypoints)
    pass through untouched and do not corrupt the internal state.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev: float | None = None

    def __call__(self, t: float, x: float) -> float:
        if math.isnan(x):
            return math.nan
        if self._x_prev is None:
            self._t_prev, self._x_prev = t, x
            return x
        dt = t - self._t_prev
        if dt <= 0.0:
            dt = 1e-6
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev, self._dx_prev, self._t_prev = x_hat, dx_hat, t
        return x_hat


class KeypointSmoother:
    """Applies an independent One-Euro filter to each keypoint's x and y."""

    def __init__(self, num_keypoints: int, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self._filters = [
            (OneEuroFilter(min_cutoff, beta, d_cutoff), OneEuroFilter(min_cutoff, beta, d_cutoff))
            for _ in range(num_keypoints)
        ]

    def smooth(self, t: float, keypoints: np.ndarray) -> np.ndarray:
        """Smooth a (num_keypoints, 2) array; NaN rows stay NaN."""
        out = np.empty_like(keypoints, dtype=float)
        for i, (fx, fy) in enumerate(self._filters):
            out[i, 0] = fx(t, float(keypoints[i, 0]))
            out[i, 1] = fy(t, float(keypoints[i, 1]))
        return out


def angle_at(a: Point, b: Point, c: Point) -> float:
    """Interior angle at vertex ``b`` formed by points a-b-c, in degrees.

    Returns NaN if any point is invalid or the vectors are degenerate.
    """
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if not np.isfinite(denom) or denom == 0.0:
        return math.nan
    cos = float(np.dot(ba, bc)) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def torso_lean(mid_shoulder: Point, mid_hip: Point) -> float:
    """Angle of the torso (shoulder->hip) from the vertical axis, in degrees."""
    v = mid_hip - mid_shoulder
    if not np.all(np.isfinite(v)) or np.linalg.norm(v) == 0.0:
        return math.nan
    # atan2(horizontal, vertical) -> 0 deg when perfectly upright.
    return math.degrees(math.atan2(abs(float(v[0])), abs(float(v[1]))))


@dataclass(frozen=True)
class DepthConfig:
    deep_max_angle: float
    partial_max_angle: float
    hip_knee_tolerance_px: float = 0.0


def classify_depth(min_knee_angle: float, hip_y: float, knee_y: float, cfg: DepthConfig) -> str:
    """Classify squat depth from BOTH knee angle and hip-vs-knee geometry.

    A rep is "deep" only when the knee bends past ``deep_max_angle`` AND the hip
    actually drops to or below knee level (hip_y >= knee_y, image Y grows
    downward). The geometry gate prevents a forward lean from faking depth.
    """
    if not all(np.isfinite([min_knee_angle, hip_y, knee_y])):
        return "unknown"
    if min_knee_angle < cfg.deep_max_angle and hip_y + cfg.hip_knee_tolerance_px >= knee_y:
        return "deep"
    if min_knee_angle < cfg.partial_max_angle:
        return "partial"
    return "shallow"
