import csv
import json
import math

import numpy as np

from src.fsm import RepResult
from src.reporting import RepMetrics, classify_rep, draw_overlay, write_csv, write_json


def _rep(**overrides):
    values = dict(
        rep_id=1,
        min_knee_angle=85.0,
        torso_lean_at_bottom=50.0,
        hip_y_at_bottom=220.0,
        knee_y_at_bottom=180.0,
        perspective_reliable_at_bottom=True,
        t_start=0.2,
        t_bottom=0.8,
        t_end=1.5,
    )
    values.update(overrides)
    return RepResult(**values)


def test_classify_rep_combines_depth_perspective_and_form_flags():
    metric = classify_rep(
        _rep(perspective_reliable_at_bottom=False),
        depth_cfg={"deep_max_angle": 90.0, "partial_max_angle": 110.0},
        torso_lean_safety_deg=45.0,
    )

    assert metric.depth_class == "deep"
    assert metric.high_stress_form is True
    assert metric.low_confidence_angle is True


def test_classify_rep_uses_depth_geometry_tolerance():
    metric = classify_rep(
        _rep(hip_y_at_bottom=176.0, knee_y_at_bottom=180.0),
        depth_cfg={"deep_max_angle": 90.0, "partial_max_angle": 110.0, "hip_knee_tolerance_px": 6.0},
        torso_lean_safety_deg=45.0,
    )

    assert metric.depth_class == "deep"


def test_write_json_converts_nan_to_null(tmp_path):
    out = tmp_path / "summary.json"
    metrics = [
        RepMetrics(
            rep_id=1,
            min_knee_angle=math.nan,
            depth_class="unknown",
            torso_lean_at_bottom=math.nan,
            high_stress_form=False,
            low_confidence_angle=True,
            t_start=0.0,
            t_bottom=0.5,
            t_end=1.0,
        )
    ]

    write_json(out, metrics)

    data = json.loads(out.read_text())
    assert data["total_reps"] == 1
    assert data["reps"][0]["min_knee_angle"] is None
    assert data["reps"][0]["torso_lean_at_bottom"] is None


def test_write_csv_has_expected_columns(tmp_path):
    out = tmp_path / "reps.csv"
    metrics = [
        RepMetrics(
            rep_id=2,
            min_knee_angle=92.25,
            depth_class="partial",
            torso_lean_at_bottom=30.5,
            high_stress_form=False,
            low_confidence_angle=False,
            t_start=1.0,
            t_bottom=1.8,
            t_end=2.6,
        )
    ]

    write_csv(out, metrics)

    rows = list(csv.DictReader(out.open(newline="")))
    assert rows[0]["rep_id"] == "2"
    assert rows[0]["depth_class"] == "partial"
    assert rows[0]["high_stress_form"] == "False"


def test_write_csv_serializes_nan_as_empty_cell(tmp_path):
    out = tmp_path / "reps.csv"
    metrics = [
        RepMetrics(
            rep_id=1,
            min_knee_angle=math.nan,
            depth_class="unknown",
            torso_lean_at_bottom=math.nan,
            high_stress_form=False,
            low_confidence_angle=True,
            t_start=0.0,
            t_bottom=0.0,
            t_end=0.0,
        )
    ]

    write_csv(out, metrics)

    row = next(csv.DictReader(out.open(newline="")))
    assert row["min_knee_angle"] == ""
    assert row["torso_lean_at_bottom"] == ""


def test_draw_overlay_preserves_frame_shape():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    keypoints = np.full((17, 2), np.nan)

    annotated = draw_overlay(
        frame,
        keypoints=keypoints,
        knee_angle=85.0,
        torso_lean=50.0,
        rep_count=3,
        view="side",
        warning="HIGH STRESS FORM",
    )

    assert annotated.shape == frame.shape
    assert np.any(annotated != frame)
