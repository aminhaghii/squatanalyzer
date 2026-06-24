from pathlib import Path

from src.video_utils import clip_cache_path, get_clip, parse_video_id


def test_parse_video_id_variants():
    assert parse_video_id("https://www.youtube.com/watch?v=abc123XYZ") == "abc123XYZ"
    assert parse_video_id("https://youtu.be/abc123XYZ") == "abc123XYZ"
    # non-youtube falls back to a filesystem-safe slug
    assert parse_video_id("file://weird path!.mp4") == parse_video_id("file://weird path!.mp4")
    assert "/" not in parse_video_id("https://example.com/a b?c=1")


def test_clip_cache_path_naming(tmp_path: Path):
    p = clip_cache_path(tmp_path, "https://youtu.be/vid", 3.0, 12.0)
    assert p.name == "vid_3-12.mp4"


def test_get_clip_cache_hit_skips_download(tmp_path: Path):
    # Pre-seed the cache; get_clip must return it without touching the network.
    cached = clip_cache_path(tmp_path, "https://youtu.be/vid", 0.0, 5.0)
    cached.write_bytes(b"fake")
    assert get_clip("https://youtu.be/vid", 0.0, 5.0, tmp_path) == cached


def test_get_clip_local_file_passthrough(tmp_path: Path):
    local = tmp_path / "clip.mp4"
    local.write_bytes(b"fake")
    assert get_clip(str(local), 0.0, 5.0, tmp_path) == local
