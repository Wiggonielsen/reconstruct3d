"""Capture/ingest: decode video with ffmpeg, extract downscaled candidate frames.

Uses ffmpeg (robust HEVC/H.264 decode, handles rotation metadata) rather than
OpenCV's decoder. No EXIF/metadata is required; when present, ffprobe info is
recorded for provenance only.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger("ingest")


def _require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(
                f"{tool} not found on PATH. Install it with: brew install ffmpeg")


def probe(video: Path) -> dict:
    """Return ffprobe metadata (gracefully minimal if probing fails)."""
    _require_ffmpeg()
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(video)],
            capture_output=True, text=True, check=True).stdout
        data = json.loads(out)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        log.warning("ffprobe failed on %s; continuing without metadata", video)
        return {}
    vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        raise RuntimeError(f"No video stream found in {video}")
    v = vstreams[0]
    fr = v.get("avg_frame_rate", "0/1")
    try:
        num, den = fr.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except ValueError:
        fps = 0.0
    return {
        "codec": v.get("codec_name"),
        "width": v.get("width"),
        "height": v.get("height"),
        "fps": round(fps, 3),
        "duration_s": float(data.get("format", {}).get("duration", 0) or 0),
    }


def video_fingerprint(video: Path) -> str:
    """Cheap content fingerprint (size + head/tail bytes), used for stage tokens."""
    h = hashlib.sha1()
    size = video.stat().st_size
    h.update(str(size).encode())
    with open(video, "rb") as f:
        h.update(f.read(1 << 20))
        if size > (1 << 21):
            f.seek(-(1 << 20), 2)
            h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def extract_frames(video: Path, out_dir: Path, *, extract_fps: float,
                   max_resolution: int, jpeg_quality: int = 95,
                   prefix: str = "frame") -> list[Path]:
    """Extract candidate frames at `extract_fps`, long edge capped to
    `max_resolution`. Returns sorted list of written frame paths."""
    _require_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.jpg"):
        old.unlink()

    # Downscale so the long edge is <= max_resolution, never upscale.
    # ffmpeg applies display rotation metadata automatically.
    vf = (
        f"fps={extract_fps},"
        f"scale=w='if(gt(iw,ih),min(iw,{max_resolution}),-2)':"
        f"h='if(gt(ih,iw),min(ih,{max_resolution}),-2)'"
    )
    # jpeg qscale: 2 is highest useful quality; map 95->2, 80->5 roughly
    qscale = max(2, int(round((100 - jpeg_quality) / 5)) + 1)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video),
        "-vf", vf, "-vsync", "vfr",
        "-qscale:v", str(qscale),
        str(out_dir / f"{prefix}_%05d.jpg"),
    ]
    log.info("Extracting frames: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    frames = sorted(out_dir.glob(f"{prefix}_*.jpg"))
    if not frames:
        raise RuntimeError(f"ffmpeg extracted no frames from {video}")
    log.info("Extracted %d candidate frames to %s", len(frames), out_dir)
    return frames
