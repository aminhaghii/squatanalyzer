"""Video acquisition (cached) and frame I/O.

Clips are addressed by (video id, start, end) and cached under ``data/``. The
analyzer always checks the cache first and only reaches out to YouTube on a
miss, so re-runs and reviewer runs never depend on a live download succeeding.
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

log = logging.getLogger("squat.video")


def parse_video_id(url: str) -> str:
    """Extract a stable id from a YouTube URL, or a filesystem-safe fallback."""
    parsed = urlparse(url)
    if parsed.hostname and "youtu.be" in parsed.hostname:
        return parsed.path.lstrip("/")
    if parsed.hostname and "youtube" in parsed.hostname:
        v = parse_qs(parsed.query).get("v")
        if v:
            return v[0]
    return re.sub(r"[^A-Za-z0-9_-]", "_", url)[:40]


def clip_cache_path(cache_dir: Path, url: str, start: float, end: float) -> Path:
    return cache_dir / f"{parse_video_id(url)}_{int(start)}-{int(end)}.mp4"


def get_clip(url: str, start: float, end: float, cache_dir: Path, max_height: int = 720) -> Path:
    """Return a local clip path, downloading the [start, end] section only on a miss.

    A plain local file path is accepted and returned as-is.
    """
    local = Path(url)
    if local.exists() and local.is_file():
        log.info("Using local video file: %s", local)
        return local

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = clip_cache_path(cache_dir, url, start, end)
    if path.exists():
        log.info("Cache HIT -> skipping download: %s", path.name)
        return path

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found on PATH. It is required to trim/merge downloaded "
            "clips. Install it (e.g. `winget install Gyan.FFmpeg`) and retry."
        )

    log.info("Cache MISS -> downloading section %.1f-%.1fs of %s", start, end, url)
    _download_section(url, start, end, path, max_height)
    if not path.exists():
        raise RuntimeError(f"Download reported success but {path} is missing.")
    log.info("Saved clip to cache: %s", path.name)
    return path


def _download_section(url: str, start: float, end: float, out_path: Path, max_height: int) -> None:
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError, download_range_func

    opts = {
        # Prefer H.264 (avc1): OpenCV reads it reliably, whereas the default
        # AV1/VP9 streams may fail to decode through cv2's bundled ffmpeg.
        "format": (
            f"bv*[vcodec^=avc1][height<={max_height}]+ba[ext=m4a]/"
            f"b[vcodec^=avc1][height<={max_height}]/"
            f"bv*[height<={max_height}]+ba/b[height<={max_height}]"
        ),
        "outtmpl": str(out_path.with_suffix("")) + ".%(ext)s",
        "download_ranges": download_range_func(None, [(start, end)]),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
        # YouTube now gates extraction behind a JS challenge; without a runtime
        # to solve it, downloads intermittently fail with "Sign in to confirm
        # you're not a bot". Use a local JS runtime (node/deno) plus the remote
        # solver script to pass the challenge. Degrades gracefully if absent.
        "js_runtimes": {"node": {"path": None}, "deno": {"path": None}},
        "remote_components": ["ejs:github"],
        "retries": 10,
        "fragment_retries": 10,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            produced = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    except DownloadError as exc:
        raise RuntimeError(
            f"yt-dlp failed for {url}: {exc}. If this is a bot/sign-in check, "
            "install a JS runtime (e.g. Node.js or Deno) so the YouTube "
            "challenge can be solved, then retry."
        ) from exc
    if produced != out_path and produced.exists():
        produced.replace(out_path)


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int


def open_video(path: Path) -> tuple[cv2.VideoCapture, VideoInfo]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    info = VideoInfo(
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    return cap, info


def frames(cap: cv2.VideoCapture):
    """Yield (frame_index, BGR frame) until the stream ends."""
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1


def make_writer(path: Path, info: VideoInfo) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, info.fps, (info.width, info.height))
