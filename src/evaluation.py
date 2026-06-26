"""Small benchmark helpers for comparing predicted rep counts to labels."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationRow:
    clip: str
    expected: int
    predicted: int
    error: int


@dataclass(frozen=True)
class EvaluationReport:
    num_clips: int
    mean_absolute_error: float
    exact_match_rate: float
    rows: list[EvaluationRow]


def evaluate_rep_counts(ground_truth_csv: Path, predictions_dir: Path) -> EvaluationReport:
    rows: list[EvaluationRow] = []
    with ground_truth_csv.open(newline="", encoding="utf-8") as f:
        for item in csv.DictReader(f):
            clip = item["clip"]
            expected = int(item["total_reps"])
            # main.py writes outputs under a per-clip subdirectory.
            predicted = _read_predicted_count(predictions_dir / clip / f"{clip}_summary.json")
            rows.append(EvaluationRow(clip, expected, predicted, predicted - expected))

    if not rows:
        return EvaluationReport(0, 0.0, 0.0, [])
    mae = sum(abs(row.error) for row in rows) / len(rows)
    exact = sum(row.error == 0 for row in rows) / len(rows)
    return EvaluationReport(len(rows), mae, exact, rows)


def write_evaluation_csv(path: Path, report: EvaluationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip", "expected", "predicted", "error"])
        writer.writeheader()
        for row in report.rows:
            writer.writerow(row.__dict__)


def _read_predicted_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return int(json.load(f)["total_reps"])
