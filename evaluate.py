from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation import evaluate_rep_counts, write_evaluation_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate predicted rep counts against a ground-truth CSV.")
    parser.add_argument("--ground-truth", type=Path, required=True, help="CSV with columns: clip,total_reps")
    parser.add_argument("--predictions-dir", type=Path, default=Path("outputs"), help="Directory containing *_summary.json files")
    parser.add_argument("--out", type=Path, default=Path("outputs/evaluation.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate_rep_counts(args.ground_truth, args.predictions_dir)
    write_evaluation_csv(args.out, report)
    print(f"clips={report.num_clips}")
    print(f"rep_count_mae={report.mean_absolute_error:.3f}")
    print(f"exact_match_rate={report.exact_match_rate:.3f}")
    print(f"wrote={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
