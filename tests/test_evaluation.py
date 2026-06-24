import json

from src.evaluation import evaluate_rep_counts


def test_evaluate_rep_counts_reports_mae_and_exact_match(tmp_path):
    truth = tmp_path / "ground_truth.csv"
    truth.write_text("clip,total_reps\nclip_a,3\nclip_b,5\n", encoding="utf-8")
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    (pred_dir / "clip_a_summary.json").write_text(json.dumps({"total_reps": 3, "reps": []}), encoding="utf-8")
    (pred_dir / "clip_b_summary.json").write_text(json.dumps({"total_reps": 4, "reps": []}), encoding="utf-8")

    report = evaluate_rep_counts(truth, pred_dir)

    assert report.num_clips == 2
    assert report.mean_absolute_error == 0.5
    assert report.exact_match_rate == 0.5
    assert report.rows[1].error == -1
