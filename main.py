from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from src.pipeline import AnalyzerConfig, SquatAnalyzer
from src.pose_engine import PoseEngine
from src.video_utils import get_clip


def load_config(path: Path) -> AnalyzerConfig:
    with path.open("r", encoding="utf-8") as f:
        return AnalyzerConfig.from_dict(yaml.safe_load(f))


def build_output_dir(root: Path, video_path: Path) -> Path:
    return root / video_path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-camera squat rep and form analyzer.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Local video path.")
    source.add_argument("--url", help="YouTube URL. Uses data/ cache before downloading.")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start time in seconds for --url.")
    parser.add_argument("--end", type=float, default=0.0, help="Clip end time in seconds for --url.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default=None, help="Override inference device, e.g. cuda or cpu.")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    cfg = load_config(args.config)

    if args.video:
        video_path = args.video
    else:
        if args.end <= args.start:
            raise SystemExit("--end must be greater than --start when using --url")
        video_path = get_clip(args.url, args.start, args.end, args.data_dir)

    pose = PoseEngine(str(cfg.pose["model"]), float(cfg.pose["min_keypoint_confidence"]), args.device)
    output_dir = build_output_dir(args.output_dir, video_path)
    summary = SquatAnalyzer(cfg, pose).analyze_video(video_path, output_dir)

    logging.info("Total reps: %d", summary.total_reps)
    logging.info("Annotated video: %s", summary.video_path)
    logging.info("JSON summary: %s", summary.json_path)
    logging.info("CSV reps: %s", summary.csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
