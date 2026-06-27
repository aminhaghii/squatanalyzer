"""CLI: benchmark pose-estimation throughput (FPS/latency) on one or more devices.

Writes a machine-readable JSON capturing host hardware, the model, and per-device
latency/FPS stats. Output goes to a tracked path (benchmarks/) so it ships with
the repository as a reproducible performance artifact.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path

import torch
import yaml

from src.benchmark import benchmark_pose
from src.pose_engine import PoseEngine


def _host_info() -> dict:
    info = {
        "cpu": platform.processor() or platform.uname().processor,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark pose-estimation FPS/latency.")
    parser.add_argument("--video", type=Path, required=True, help="Local clip to benchmark on.")
    parser.add_argument(
        "--devices",
        default="cpu",
        help="Comma-separated devices to benchmark, e.g. 'cpu' or 'cpu,cuda'. "
        "Unavailable devices (no CUDA) are skipped.",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Frames excluded from timing.")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap measured frames.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/pose_benchmark.json"))
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    pose_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["pose"]
    model = str(pose_cfg["model"])
    min_conf = float(pose_cfg["min_keypoint_confidence"])

    results = []
    for device in [d.strip() for d in args.devices.split(",") if d.strip()]:
        if device.startswith("cuda") and not torch.cuda.is_available():
            logging.warning("Skipping %s: CUDA not available.", device)
            continue
        logging.info("Benchmarking %s on %s ...", model, device)
        pose = PoseEngine(model, min_conf, device)
        result = benchmark_pose(pose, args.video, model, args.warmup, args.max_frames)
        logging.info("  %s -> %.1f FPS (%.1f ms/frame)", device, result.mean_fps, result.mean_latency_ms)
        results.append(result.to_dict())

    if not results:
        raise SystemExit("No devices benchmarked. Check --devices and CUDA availability.")

    payload = {"host": _host_info(), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logging.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
