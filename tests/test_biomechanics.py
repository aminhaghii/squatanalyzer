import math

import numpy as np

from src.biomechanics import (
    DepthConfig,
    KeypointSmoother,
    OneEuroFilter,
    angle_at,
    classify_depth,
    torso_lean,
)

P = lambda x, y: np.array([x, y], dtype=float)


def test_angle_at_right_and_straight():
    assert math.isclose(angle_at(P(0, 1), P(0, 0), P(1, 0)), 90.0, abs_tol=1e-6)
    assert math.isclose(angle_at(P(-1, 0), P(0, 0), P(1, 0)), 180.0, abs_tol=1e-6)


def test_angle_at_invalid_returns_nan():
    assert math.isnan(angle_at(P(np.nan, 0), P(0, 0), P(1, 0)))
    assert math.isnan(angle_at(P(0, 0), P(0, 0), P(1, 0)))  # degenerate


def test_torso_lean_vertical_and_45():
    assert math.isclose(torso_lean(P(0, 0), P(0, 5)), 0.0, abs_tol=1e-6)
    assert math.isclose(torso_lean(P(0, 0), P(5, 5)), 45.0, abs_tol=1e-6)


def test_classify_depth_geometry_gate():
    cfg = DepthConfig(deep_max_angle=90.0, partial_max_angle=110.0, hip_knee_tolerance_px=0.0)
    # knee bent AND hip below knee -> deep
    assert classify_depth(85.0, hip_y=200, knee_y=180, cfg=cfg) == "deep"
    # knee bent but hip ABOVE knee (forward-lean fake) -> not deep
    assert classify_depth(85.0, hip_y=160, knee_y=180, cfg=cfg) == "partial"
    assert classify_depth(105.0, hip_y=200, knee_y=180, cfg=cfg) == "partial"
    assert classify_depth(140.0, hip_y=200, knee_y=180, cfg=cfg) == "shallow"
    assert classify_depth(math.nan, 1, 2, cfg) == "unknown"


def test_classify_depth_allows_small_pose_noise_near_parallel():
    cfg = DepthConfig(deep_max_angle=90.0, partial_max_angle=110.0, hip_knee_tolerance_px=6.0)

    assert classify_depth(85.0, hip_y=176.0, knee_y=180.0, cfg=cfg) == "deep"
    assert classify_depth(85.0, hip_y=160.0, knee_y=180.0, cfg=cfg) == "partial"


def test_one_euro_passes_first_and_nan():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    assert f(0.0, 10.0) == 10.0           # first sample passes through
    assert math.isnan(f(0.1, math.nan))   # NaN passes through, no state change


def test_one_euro_reduces_noise():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=0.5, beta=0.0, d_cutoff=1.0)
    clean, noisy_out = [], []
    for i in range(200):
        t = i / 30.0
        signal = 100.0  # constant truth
        noisy = signal + rng.normal(0, 5)
        out = f(t, noisy)
        clean.append(noisy)
        noisy_out.append(out)
    # filtered variance should be much lower than raw noise variance
    assert np.var(noisy_out[10:]) < 0.5 * np.var(clean[10:])


def test_keypoint_smoother_preserves_nan_rows():
    s = KeypointSmoother(num_keypoints=2, min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    kp = np.array([[1.0, 2.0], [np.nan, np.nan]])
    out = s.smooth(0.0, kp)
    assert np.allclose(out[0], [1.0, 2.0])
    assert np.all(np.isnan(out[1]))
