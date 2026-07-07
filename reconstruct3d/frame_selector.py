"""FrameSelector: blur rejection + redundancy dedup under a keyframe budget.

Strategy (single pass over candidates, cheap on M1):
  1. Sharpness = variance of Laplacian on a downscaled grayscale copy.
     Reject frames below an absolute floor or below a fraction of the clip's
     median sharpness (handles clips that are globally soft).
  2. Redundancy = mean absolute difference vs the last *kept* frame on a tiny
     thumbnail; frames that barely differ are dropped so consecutive keyframes
     keep a useful stereo baseline.
  3. If still over budget, keep an even temporal subsample, always preferring
     the sharpest frame within each bucket.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("frames")

_ANALYSIS_WIDTH = 480
_DIFF_WIDTH = 96


@dataclass
class FrameInfo:
    path: Path
    sharpness: float


def _load_gray(path: Path, width: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read frame {path}")
    h, w = img.shape
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return img


def select_keyframes(candidates: list[Path], *, target_keyframes: int,
                     min_keyframes: int, blur_relative_threshold: float,
                     blur_absolute_min: float, min_frame_difference: float,
                     ) -> list[Path]:
    if not candidates:
        return []

    # Pass 1: sharpness for every candidate.
    infos: list[FrameInfo] = []
    for p in candidates:
        g = _load_gray(p, _ANALYSIS_WIDTH)
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        infos.append(FrameInfo(p, sharp))
    median_sharp = float(np.median([f.sharpness for f in infos]))
    blur_cut = max(blur_absolute_min, median_sharp * blur_relative_threshold)

    sharp_frames = [f for f in infos if f.sharpness >= blur_cut]
    rejected_blur = len(infos) - len(sharp_frames)
    # Never blur-reject our way below the minimum usable set.
    if len(sharp_frames) < min_keyframes:
        sharp_frames = sorted(infos, key=lambda f: -f.sharpness)[:max(min_keyframes, 1)]
        sharp_frames.sort(key=lambda f: f.path.name)

    # Pass 2: drop near-duplicates vs last kept frame.
    kept: list[FrameInfo] = []
    last_thumb: np.ndarray | None = None
    for f in sharp_frames:
        thumb = _load_gray(f.path, _DIFF_WIDTH).astype(np.int16)
        if last_thumb is not None:
            diff = float(np.abs(thumb - last_thumb).mean())
            if diff < min_frame_difference:
                continue
        kept.append(f)
        last_thumb = thumb
    rejected_dup = len(sharp_frames) - len(kept)
    if len(kept) < min_keyframes:  # dedup was too aggressive (near-static video)
        kept = sharp_frames[:]

    # Pass 3: enforce budget with even temporal buckets, sharpest per bucket.
    if len(kept) > target_keyframes:
        buckets = np.array_split(np.arange(len(kept)), target_keyframes)
        kept = [max((kept[i] for i in b), key=lambda f: f.sharpness)
                for b in buckets if len(b)]

    log.info("Keyframes: %d selected of %d candidates "
             "(%d blurred, %d redundant, budget %d, median sharpness %.1f)",
             len(kept), len(candidates), rejected_blur, rejected_dup,
             target_keyframes, median_sharp)
    return [f.path for f in kept]
