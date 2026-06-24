"""Camera-perspective reasoning and occlusion memory.

A single 2D camera cannot recover a true 3D joint angle: a projected angle only
matches the real one when the joint's motion plane is roughly parallel to the
image plane. This module decides, per frame, whether the view supports a
reliable knee angle, picks the better-visible leg, and bridges short occlusions
with a bounded keypoint memory (TTL) so the downstream filter/FSM never receive
stale flatlined data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# COCO-17 keypoint indices used by YOLOv8-pose.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

LEFT_LEG = (L_HIP, L_KNEE, L_ANKLE)
RIGHT_LEG = (R_HIP, R_KNEE, R_ANKLE)


@dataclass(frozen=True)
class PerspectiveConfig:
    side_view_ratio: float
    front_view_ratio: float


class KeypointMemory:
    """Reuses the last valid coordinate for a keypoint, up to ``ttl_frames``.

    Past the TTL the keypoint is emitted as NaN so an angle that depends on it is
    dropped rather than computed from stale data.
    """

    def __init__(self, num_keypoints: int, min_confidence: float, ttl_frames: int) -> None:
        self._min_conf = min_confidence
        self._ttl = ttl_frames
        self._last = [None] * num_keypoints  # type: list[np.ndarray | None]
        self._age = [0] * num_keypoints

    def resolve(self, keypoints: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        """Return a (N, 2) array with low-confidence points filled or NaN'd."""
        out = np.full_like(keypoints, np.nan, dtype=float)
        for i in range(len(keypoints)):
            valid = confidences[i] >= self._min_conf and np.all(np.isfinite(keypoints[i]))
            if valid:
                self._last[i] = keypoints[i].astype(float)
                self._age[i] = 0
                out[i] = keypoints[i]
            elif self._last[i] is not None and self._age[i] < self._ttl:
                self._age[i] += 1
                out[i] = self._last[i]
            # else: leave NaN (no history or TTL expired)
        return out


def _midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def classify_view(keypoints: np.ndarray, cfg: PerspectiveConfig) -> tuple[str, float]:
    """Classify camera view from shoulder spread relative to torso length.

    A side view foreshortens shoulder width (small ratio); a front view widens it.
    Returns (view, ratio) where view is side/three_quarter/front/unknown.
    """
    l_sh, r_sh = keypoints[L_SHOULDER], keypoints[R_SHOULDER]
    mid_sh = _midpoint(l_sh, r_sh)
    mid_hip = _midpoint(keypoints[L_HIP], keypoints[R_HIP])
    if not (np.all(np.isfinite(l_sh)) and np.all(np.isfinite(r_sh)) and np.all(np.isfinite(mid_hip))):
        return "unknown", math.nan
    torso_len = float(np.linalg.norm(mid_sh - mid_hip))
    if torso_len == 0.0:
        return "unknown", math.nan
    ratio = abs(float(l_sh[0] - r_sh[0])) / torso_len
    if ratio < cfg.side_view_ratio:
        return "side", ratio
    if ratio > cfg.front_view_ratio:
        return "front", ratio
    return "three_quarter", ratio


def select_leg(confidences: np.ndarray) -> tuple[str, tuple[int, int, int]]:
    """Pick the leg whose hip/knee/ankle have the higher mean confidence."""
    left = float(np.nanmean([confidences[i] for i in LEFT_LEG]))
    right = float(np.nanmean([confidences[i] for i in RIGHT_LEG]))
    if right > left:
        return "right", RIGHT_LEG
    return "left", LEFT_LEG


def knee_angle_is_reliable(view: str) -> bool:
    """A 2D knee angle is trustworthy only when the leg plane faces the camera."""
    return view in ("side", "three_quarter")
