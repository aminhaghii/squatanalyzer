# Single-Camera Squat Rep & Form Analyzer

Command-line tool for analyzing squat videos from a single RGB camera. It counts reps, reports per-rep depth and torso-lean metrics, writes machine-readable summaries, and produces an annotated video with skeleton and live angle readouts.

![Annotated squat analysis demo](docs/assets/demo.gif)

*Live skeleton overlay with per-frame knee angle, torso lean, detected camera view, and rep count. The clip above is a deliberately hard case — a loaded barbell occludes the torso, so the tool reports `Torso: NA` / `View: unknown` instead of emitting a wrong angle.*

## Setup

Developed and tested on **Python 3.14**, but it runs on **Python 3.11–3.14**.
The only hard constraint is that PyTorch and Ultralytics must provide wheels for
your interpreter; if a pinned version fails to install, see
[Troubleshooting](#troubleshooting).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

This installs a CPU build of PyTorch by default, which works everywhere. For
faster inference on an NVIDIA GPU, install a CUDA build first (pick the index
matching your driver — `cu126` shown here):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The code is device-aware: it uses CUDA automatically when available and falls
back to CPU otherwise, so no code change is needed either way.

Downloading/trimming YouTube clips needs two extra tools (not required when
you pass a local `--video`):

```bash
winget install Gyan.FFmpeg            # ffmpeg: trims/merges the clip
winget install OpenJS.NodeJS          # or Deno: solves YouTube's JS challenge
```

The JS runtime matters: YouTube now gates extraction behind a JavaScript
challenge. Without a runtime to solve it, `yt-dlp` intermittently fails with
*"Sign in to confirm you're not a bot."* The downloader is configured to use
Node.js or Deno plus the remote solver script to pass this automatically.

## Run

Analyze a local video:

```bash
python main.py --video data/squat_clip.mp4
```

Analyze a YouTube segment:

```bash
python main.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --start 12 --end 42
```

The YouTube path is cache-first. The tool checks `data/` for the target clip and skips network access when the clip already exists. This avoids evaluator runs failing because YouTube returns a transient 403 or the network is unavailable.

Outputs are written under `outputs/<clip_name>/`:

- `<clip>_annotated.mp4`
- `<clip>_summary.json`
- `<clip>_reps.csv`

## Approach

Pose estimation uses YOLOv8-pose through Ultralytics. It was chosen over MediaPipe because it handles partial occlusion better in real gym footage and can use CUDA when available. The wrapper is lazy-imported so math and state-machine tests do not require heavy ML dependencies.

The pipeline is:

```text
video -> YOLO keypoints -> TTL occlusion memory -> One-Euro smoothing
      -> perspective/view checks -> knee and torso angles -> FSM rep counter
      -> CSV/JSON/video reporting
```

Rep counting is a finite state machine with separate down/up thresholds, hysteresis, and minimum rep duration. NaN angles caused by long occlusion are ignored instead of freezing the state.

Depth classification combines knee angle and hip/knee image geometry:

- `deep`: min knee angle `< 90 deg` and `hip_y >= knee_y`
- `partial`: min knee angle `< 110 deg`
- `shallow`: otherwise
- `unknown`: insufficient valid data

This avoids classifying a heavy forward lean as deep solely because the knee angle appears small in 2D.

Torso lean is measured relative to the vertical image axis. Reps above `form.torso_lean_safety_deg` are flagged as `high_stress_form` in CSV/JSON and visually warned in the annotated video.

## Robustness

Short keypoint dropouts are bridged by `keypoint_ttl_frames` in `config.yaml`. After the TTL expires, the keypoint is emitted as NaN. This prevents stale coordinates from flatlining into the One-Euro filter and FSM.

Perspective handling is explicit. The analyzer estimates view from shoulder spread divided by torso length, marks front-view knee angles as lower confidence, and records that as `low_confidence_angle` in the rep output. This is a 2D method, so it cannot recover true 3D joint angles from an arbitrary camera angle.

## Benchmarking

Create a ground-truth CSV:

```csv
clip,total_reps
squat_clip,5
another_clip,8
```

Then run:

```bash
python evaluate.py --ground-truth ground_truth.csv --predictions-dir outputs --out outputs/evaluation.csv
```

The report prints rep-count MAE and exact-match rate and writes per-clip errors.

### Measured results

| Clip | View | Reps (actual / predicted) | Notes |
|------|------|---------------------------|-------|
| Goblet squat, side profile (`MhqU3LU_7sE`, 0–25s) | side | 3 / 3 | min knee angle 39–46° → all `deep`; torso lean 14–16°; MAE 0.0, exact-match 1.0 |
| Heavy barbell squat, 590×5 (`WmIIK4xo2ls`, 0–30s) | side | 5 / 0 | hard case: bar/plates/rack occlude the ankle and hip, so the knee angle is mostly dropped (NaN). Honest failure mode of a single 2D camera under heavy occlusion. |

Takeaway: on a clean, unobstructed side view the counter and depth classifier
are accurate. Heavy-occlusion footage degrades pose quality enough that angles
are dropped rather than guessed — the conservative choice, but it costs recall.

## Performance

`benchmark.py` times pose inference per frame and writes a JSON artifact to
`benchmarks/`. It can benchmark several devices in one run:

```bash
python benchmark.py --video data/MhqU3LU_7sE_0-25.mp4 --devices cpu,cuda
python benchmarks/plot_benchmark.py   # render the chart below from that JSON
```

![Pose inference benchmark: CPU vs GPU](docs/assets/benchmark.png)

Measured with `yolov8s-pose` on an Intel i7-13620H / RTX 4050 Laptop
(406×720 clip, 100 frames, 10 warm-up) — raw numbers in
`benchmarks/pose_benchmark.json`:

| Device | Mean latency | p95 latency | Throughput |
|--------|-------------|-------------|------------|
| CPU | 65.8 ms/frame | 74.9 ms | ~15 FPS |
| CUDA (RTX 4050) | 8.2 ms/frame | ~12 ms | ~122 FPS |

The GPU is ~8× faster and runs well above real time (30 FPS); the CPU path is
slower than real time but fine for offline analysis. This measures the pose
stage only (the dominant cost); smoothing, the FSM, and reporting are negligible.

## Tests

```bash
python -m pytest -q
```

Install test/plot tooling first with `pip install -r requirements-dev.txt`.

Current tests cover angle math, One-Euro smoothing behavior, TTL occlusion memory, perspective classification, FSM rep counting, cache-first video acquisition, reporting serialization, the end-to-end pipeline with a synthetic video, rep-count evaluation, and pose-throughput benchmarking statistics.

## Limitations

This is a 2D analyzer. Camera height, lens distortion, body rotation, and front-view squats can bias measured angles. The code flags low-confidence perspective cases but does not perform 3D pose lifting or camera calibration.

The default thresholds are intentionally conservative and configurable. On a larger labeled dataset, I would tune the FSM thresholds, depth gates, and perspective ratio cutoffs per camera setup.

## Future Work

- Add a small labeled validation set with expected rep counts and manual per-rep depth labels.
- Support batch URL manifests directly from CSV/JSON.
- Add optional 3D pose lifting or camera calibration for stronger biomechanical interpretation.
- Add side-by-side debug plots of raw vs smoothed angles for threshold tuning.

## Troubleshooting

- **`pip install` fails on torch / numpy:** your Python is likely newer or
  older than the pinned wheels target. Either use Python 3.11–3.13, or install
  the latest compatible torch manually (`pip install torch torchvision`) and
  then `pip install -r requirements.txt` for the rest.
- **`ffmpeg not found`:** only needed for YouTube downloads. Install it
  (`winget install Gyan.FFmpeg`) or pass an already-downloaded clip with
  `--video`.
- **`Sign in to confirm you're not a bot`:** YouTube's JS challenge needs a
  runtime. Install Node.js (`winget install OpenJS.NodeJS`) or Deno; the
  downloader uses it automatically.
- **No GPU / want to force CPU:** pass `--device cpu`. The tool also works with
  no NVIDIA GPU at all (CPU is the default torch build).

