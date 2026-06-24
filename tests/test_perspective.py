import numpy as np

from src.perspective import (
    PerspectiveConfig,
    KeypointMemory,
    classify_view,
    knee_angle_is_reliable,
    select_leg,
    L_SHOULDER,
    R_SHOULDER,
    L_HIP,
    R_HIP,
)

CFG = PerspectiveConfig(side_view_ratio=0.35, front_view_ratio=0.6)


def _skeleton(shoulder_spread: float, torso_len: float = 100.0) -> np.ndarray:
    kp = np.full((17, 2), np.nan)
    kp[L_SHOULDER] = [shoulder_spread / 2, 0]
    kp[R_SHOULDER] = [-shoulder_spread / 2, 0]
    kp[L_HIP] = [0, torso_len]
    kp[R_HIP] = [0, torso_len]
    return kp


def test_classify_view_side_front_threequarter():
    assert classify_view(_skeleton(20), CFG)[0] == "side"        # ratio 0.2
    assert classify_view(_skeleton(80), CFG)[0] == "front"       # ratio 0.8
    assert classify_view(_skeleton(50), CFG)[0] == "three_quarter"  # ratio 0.5


def test_classify_view_unknown_when_missing():
    assert classify_view(np.full((17, 2), np.nan), CFG)[0] == "unknown"


def test_knee_reliability_by_view():
    assert knee_angle_is_reliable("side")
    assert knee_angle_is_reliable("three_quarter")
    assert not knee_angle_is_reliable("front")
    assert not knee_angle_is_reliable("unknown")


def test_select_leg_prefers_higher_confidence():
    conf = np.zeros(17)
    conf[[11, 13, 15]] = 0.9  # left leg strong
    conf[[12, 14, 16]] = 0.3  # right leg weak
    assert select_leg(conf)[0] == "left"
    conf[[12, 14, 16]] = 0.95
    assert select_leg(conf)[0] == "right"


def test_memory_reuses_then_expires():
    mem = KeypointMemory(num_keypoints=2, min_confidence=0.5, ttl_frames=3)
    kp = np.array([[10.0, 20.0], [30.0, 40.0]])
    good = np.array([0.9, 0.9])
    out = mem.resolve(kp, good)
    assert np.allclose(out, kp)

    bad = np.array([0.1, 0.1])
    # frames 1..3 within TTL -> reuse last valid
    for _ in range(3):
        out = mem.resolve(kp, bad)
        assert np.allclose(out[0], [10.0, 20.0])
    # 4th consecutive miss exceeds TTL -> NaN
    out = mem.resolve(kp, bad)
    assert np.all(np.isnan(out[0]))


def test_memory_resets_age_on_valid():
    mem = KeypointMemory(num_keypoints=1, min_confidence=0.5, ttl_frames=2)
    kp = np.array([[1.0, 1.0]])
    mem.resolve(kp, np.array([0.9]))
    mem.resolve(kp, np.array([0.1]))  # age 1
    mem.resolve(kp, np.array([0.9]))  # valid -> age reset
    out = mem.resolve(kp, np.array([0.1]))  # age 1 again, still within TTL
    assert np.allclose(out[0], [1.0, 1.0])
