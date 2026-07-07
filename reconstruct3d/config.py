"""Pipeline configuration with M1-safe defaults.

All memory-sensitive knobs live here. A project stores its own config.yaml
(copied from defaults + user overrides) so builds are reproducible and
`update` reuses the same settings.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "ingest": {
        # Long-edge cap applied when extracting frames. 1280 keeps COLMAP and
        # OpenSplat comfortable in 8-16 GB unified memory.
        "max_resolution": 1280,
        # Candidate extraction rate (fps). Keyframe selection prunes further.
        "extract_fps": 4.0,
        "jpeg_quality": 95,
    },
    "frame_selector": {
        # Upper bound on keyframes fed to SfM/training.
        "target_keyframes": 180,
        "min_keyframes": 12,
        # Frames whose variance-of-Laplacian falls below this fraction of the
        # clip's median sharpness are considered blurred.
        "blur_relative_threshold": 0.35,
        # Absolute floor: below this a frame is always considered blurred.
        "blur_absolute_min": 15.0,
        # Minimum mean absolute grayscale difference (0-255) vs the previously
        # kept frame for a frame to count as "new content".
        "min_frame_difference": 4.0,
    },
    "pose": {
        "backend": "colmap",  # PoseEstimator implementation
        "colmap": {
            "camera_model": "OPENCV",
            # sequential matching overlap (video frames are ordered)
            "sequential_overlap": 16,
            # also match every Nth pair exhaustively-ish for loop closure
            "loop_stride": 10,
            "num_threads": -1,
        },
    },
    "trainer": {
        "backend": "brush",  # SplatTrainer implementation (brush|opensplat)
        # After training, drop gaussians outside the camera-path bounding box
        # expanded by this factor (x bbox diagonal). Distant background is
        # triangulated from tiny parallax (depth error ~ Z^2) and is mostly
        # noise. 0 disables; `reconstruct3d clean --crop-factor` re-crops
        # later without retraining (0.25 = aggressive, 0.5 = conservative).
        "crop_factor": 0.5,
        "brush": {
            # Brush (Rust/wgpu). Modern densification, robust on Metal.
            "iterations": 12000,
            "max_resolution": 1280,
            "max_gaussians": 800000,
            "sh_degree": 2,
        },
        "opensplat": {
            # "mps" = Metal GPU (fast); "cpu" = slower, immune to the
            # sporadic MPS NaN issue (OpenSplat #198). Diverged gaussians
            # are cleaned up after training either way.
            "device": "mps",
            "iterations": 4000,
            # OpenSplat renders at input resolution / downscale_factor.
            "downscale_factor": 2,
            # Hard cap on Gaussian count (memory guard).
            "max_gaussians": 500000,
            "sh_degree": 2,
        },
    },
    "mesh": {
        "method": "poisson",
        "poisson_depth": 8,
        # Drop low-opacity gaussians before meshing.
        "min_opacity": 0.3,
        # Remove mesh vertices supported by few points (density quantile).
        "density_quantile": 0.05,
    },
    "viewer": {
        "port": 8090,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, data: dict[str, Any]):
        self.data = data

    @classmethod
    def load(cls, path: Path | None = None, overrides: dict | None = None) -> "Config":
        data = copy.deepcopy(DEFAULTS)
        if path is not None and Path(path).exists():
            with open(path) as f:
                user = yaml.safe_load(f) or {}
            data = _deep_merge(data, user)
        if overrides:
            data = _deep_merge(data, overrides)
        return cls(data)

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.data, f, sort_keys=False)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Config lookup by dotted path, e.g. cfg.get('trainer.opensplat.iterations')."""
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node
