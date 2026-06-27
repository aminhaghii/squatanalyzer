"""Render the pose-benchmark JSON into a publication-quality chart.

Reads benchmarks/pose_benchmark.json and writes docs/assets/benchmark.png with
two panels: throughput (FPS, higher is better) and per-frame latency with p95
error bars (lower is better). Kept separate from the benchmark runner so the
plot can be regenerated without re-timing the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CPU_COLOR = "#4C72B0"
GPU_COLOR = "#55A868"
REALTIME_FPS = 30.0


def _color(device: str) -> str:
    return GPU_COLOR if device.startswith("cuda") else CPU_COLOR


def _label(device: str) -> str:
    return "GPU (CUDA)" if device.startswith("cuda") else "CPU"


def render(data: dict, out_path: Path) -> None:
    results = data["results"]
    host = data.get("host", {})
    labels = [_label(r["device"]) for r in results]
    colors = [_color(r["device"]) for r in results]
    fps = [r["mean_fps"] for r in results]
    mean_ms = [r["mean_latency_ms"] for r in results]
    p95_ms = [r["p95_latency_ms"] for r in results]
    yerr = [p - m for m, p in zip(mean_ms, p95_ms)]

    fig, (ax_fps, ax_lat) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle(
        f"YOLOv8s-Pose Inference Benchmark  |  {host.get('gpu', 'CPU only')}",
        fontsize=13,
        fontweight="bold",
    )

    # Throughput (FPS) -----------------------------------------------------
    bars = ax_fps.bar(labels, fps, color=colors, width=0.55, zorder=3)
    ax_fps.axhline(REALTIME_FPS, ls="--", lw=1.2, color="#C44E52", zorder=2)
    ax_fps.text(
        len(labels) - 0.5, REALTIME_FPS + max(fps) * 0.02, "30 FPS real-time",
        ha="right", va="bottom", fontsize=9, color="#C44E52",
    )
    ax_fps.set_title("Throughput — higher is better", fontsize=11)
    ax_fps.set_ylabel("Frames per second")
    ax_fps.set_ylim(0, max(fps) * 1.18)
    ax_fps.grid(axis="y", ls=":", alpha=0.5, zorder=0)
    for bar, v in zip(bars, fps):
        ax_fps.text(bar.get_x() + bar.get_width() / 2, v + max(fps) * 0.02,
                    f"{v:.0f} FPS", ha="center", va="bottom", fontweight="bold")

    # Latency (ms) ---------------------------------------------------------
    bars = ax_lat.bar(labels, mean_ms, yerr=yerr, color=colors, width=0.55,
                      zorder=3, capsize=6, error_kw={"elinewidth": 1.3, "ecolor": "#333"})
    ax_lat.set_title("Per-frame latency (mean, p95 whisker) — lower is better", fontsize=11)
    ax_lat.set_ylabel("Milliseconds per frame")
    ax_lat.set_ylim(0, max(p95_ms) * 1.2)
    ax_lat.grid(axis="y", ls=":", alpha=0.5, zorder=0)
    for bar, v in zip(bars, mean_ms):
        ax_lat.text(bar.get_x() + bar.get_width() / 2, v * 0.5,
                    f"{v:.1f} ms", ha="center", va="center",
                    color="white", fontweight="bold")

    speedup = max(fps) / min(fps) if min(fps) > 0 else 0
    fig.text(
        0.5, 0.005,
        f"Measured on {host.get('cpu', 'CPU')[:48]} · torch {host.get('torch', '?')} · "
        f"GPU is {speedup:.1f}x faster than CPU",
        ha="center", fontsize=8.5, color="#555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot the pose benchmark JSON.")
    parser.add_argument("--json", type=Path, default=Path("benchmarks/pose_benchmark.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/assets/benchmark.png"))
    args = parser.parse_args()
    data = json.loads(args.json.read_text(encoding="utf-8"))
    render(data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
