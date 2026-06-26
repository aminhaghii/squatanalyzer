import math

import numpy as np

from src.fsm import RepConfig, RepCounter

CFG = RepConfig(down_enter_angle=110.0, up_enter_angle=150.0, hysteresis_deg=5.0, min_rep_seconds=1.0)

FPS = 30.0


def _rep_angles(n_frames: int, top: float = 170.0, bottom: float = 70.0):
    """Triangle wave: top -> bottom -> top over n_frames."""
    half = n_frames // 2
    down = np.linspace(top, bottom, half)
    up = np.linspace(bottom, top, n_frames - half)
    return np.concatenate([down, up])


def _feed(counter: RepCounter, angles, t0=0.0, hip_y=200.0, knee_y=180.0, lean=10.0, reliable=True):
    reps = []
    for i, a in enumerate(angles):
        r = counter.update(t0 + i / FPS, float(a), hip_y, knee_y, lean, reliable)
        if r is not None:
            reps.append(r)
    return reps


def test_counts_clean_reps():
    counter = RepCounter(CFG)
    angles = np.concatenate([_rep_angles(90) for _ in range(3)])  # 3 reps, ~3s each
    reps = _feed(counter, angles)
    assert counter.rep_count == 3
    assert len(reps) == 3
    assert all(r.min_knee_angle < 80 for r in reps)
    assert [r.rep_id for r in reps] == [1, 2, 3]


def test_time_debounce_rejects_fast_rep():
    counter = RepCounter(CFG)
    angles = _rep_angles(20)  # full cycle in 20 frames = 0.66s < 1.0s
    reps = _feed(counter, angles)
    assert counter.rep_count == 0
    assert reps == []


def test_hysteresis_ignores_micro_fluctuation_at_bottom():
    counter = RepCounter(CFG)
    down = np.linspace(170, 70, 45)
    # jitter around the bottom that crosses the down threshold repeatedly
    jitter = 70 + 3 * np.sin(np.linspace(0, 6 * math.pi, 30))
    up = np.linspace(70, 170, 45)
    reps = _feed(counter, np.concatenate([down, jitter, up]))
    assert counter.rep_count == 1  # one rep, not many


def test_nan_frames_do_not_break_state():
    counter = RepCounter(CFG)
    angles = _rep_angles(90)
    angles[40:45] = np.nan  # occlusion burst mid-rep
    reps = _feed(counter, angles)
    assert counter.rep_count == 1


def test_reliability_captured_at_bottom_not_last_frame():
    # Reliable on descent/ascent but UNRELIABLE at the deepest frame -> result False.
    counter = RepCounter(CFG)
    angles = _rep_angles(90)
    bottom_idx = int(np.argmin(angles))
    reps = []
    for i, a in enumerate(angles):
        reliable = i != bottom_idx
        r = counter.update(i / FPS, float(a), 200.0, 180.0, 10.0, reliable)
        if r is not None:
            reps.append(r)
    assert len(reps) == 1
    assert reps[0].perspective_reliable_at_bottom is False
