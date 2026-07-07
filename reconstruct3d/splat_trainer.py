"""SplatTrainer interface + OpenSplat default implementation.

Contract: a trainer consumes a COLMAP-format project (images dir + sparse
model) and produces an optimized 3DGS .ply. OpenSplat and msplat both consume
exactly this layout, so they are interchangeable behind this interface.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path

log = logging.getLogger("trainer")

# Repo-local OpenSplat build (see scripts/build_opensplat.sh)
VENDOR_OPENSPLAT = Path(__file__).resolve().parent.parent / "vendor" / "OpenSplat" / "build" / "opensplat"


def _keep_awake(cmd: list[str]) -> list[str]:
    """Prefix with caffeinate so macOS doesn't idle-sleep mid-training.
    (Closing the lid still suspends the process; it resumes on wake.)"""
    caf = shutil.which("caffeinate")
    return [caf, "-i", *cmd] if caf else cmd


def _camera_centers(colmap_project: Path):
    """Camera centers from the project's sparse model (for periphery crop)."""
    import numpy as np
    import pycolmap
    rec = pycolmap.Reconstruction(colmap_project / "sparse" / "0")
    return np.array([im.projection_center() for im in rec.images.values()])


class SplatTrainer(ABC):
    @abstractmethod
    def train(self, colmap_project: Path, images_dir: Path, output_ply: Path,
              log_file: Path | None = None) -> Path:
        """COLMAP project (dir containing sparse/0) + images -> trained .ply."""


def make_splat_trainer(cfg) -> SplatTrainer:
    backend = cfg.get("trainer.backend", "opensplat")
    if backend == "opensplat":
        return OpenSplatTrainer(cfg)
    if backend == "brush":
        return BrushTrainer(cfg)
    raise ValueError(f"Unknown trainer backend: {backend!r}")


def find_opensplat() -> Path:
    for cand in (os.environ.get("OPENSPLAT_BIN"), VENDOR_OPENSPLAT,
                 shutil.which("opensplat")):
        if cand and Path(cand).exists():
            return Path(cand)
    raise RuntimeError(
        "opensplat binary not found. Build it with scripts/build_opensplat.sh "
        "or set OPENSPLAT_BIN.")


class OpenSplatTrainer(SplatTrainer):
    """OpenSplat (C++/libtorch, Metal MPS on Apple Silicon).

    Expects a project dir laid out as
        <project>/sparse/0/{cameras,images,points3D}.bin
    with an images directory given separately.
    """

    def __init__(self, cfg):
        c = cfg.get("trainer.opensplat", {})
        self.iterations = int(c.get("iterations", 4000))
        self.downscale = float(c.get("downscale_factor", 2))
        self.max_gaussians = int(c.get("max_gaussians", 500_000))
        self.sh_degree = int(c.get("sh_degree", 2))
        # "mps" (fast) or "cpu" (slower but immune to the MPS NaN issue,
        # OpenSplat #198)
        self.device = str(c.get("device", "mps")).lower()
        self.crop_factor = float(cfg.get("trainer.crop_factor", 4.0))

    def train(self, colmap_project: Path, images_dir: Path, output_ply: Path,
              log_file: Path | None = None) -> Path:
        binary = find_opensplat()
        output_ply.parent.mkdir(parents=True, exist_ok=True)

        # OpenSplat expects <project>/sparse/0/*.bin and <project>/images/…;
        # assemble that layout with symlinks in a scratch workspace.
        ws = output_ply.parent / f"_ws_{output_ply.stem}"
        shutil.rmtree(ws, ignore_errors=True)
        (ws / "sparse").mkdir(parents=True)
        os.symlink((colmap_project / "sparse" / "0").resolve(),
                   ws / "sparse" / "0", target_is_directory=True)
        os.symlink(Path(images_dir).resolve(), ws / "images",
                   target_is_directory=True)

        # --keep-crs: keep the COLMAP coordinate frame so measurements, scale
        # calibration and iterative-update merging stay consistent.
        # --save-every: periodic checkpoints let us rescue a healthy model if
        # the MPS backend corrupts the final steps (upstream #198).
        save_every = max(500, self.iterations // 4)
        cmd = [
            str(binary), str(ws),
            "-o", str(output_ply),
            "-n", str(self.iterations),
            "-d", str(self.downscale),
            "--sh-degree", str(self.sh_degree),
            "--keep-crs",
            "-s", str(save_every),
        ]
        if self.device == "cpu":
            cmd.append("--cpu")
        cmd = _keep_awake(cmd)
        log.info("Training splat: %s", " ".join(cmd))
        t0 = time.time()
        lf = open(log_file, "w") if log_file else None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            last_report = 0.0
            for line in proc.stdout:
                if lf:
                    lf.write(line)
                    lf.flush()
                # Surface progress to console every few seconds.
                if "Step" in line and time.time() - last_report > 5:
                    log.info("  %s", line.strip())
                    last_report = time.time()
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"OpenSplat failed (exit {proc.returncode})"
                    + (f", see {log_file}" if log_file else ""))
        finally:
            if lf:
                lf.close()
        if not output_ply.exists():
            raise RuntimeError("OpenSplat reported success but wrote no output")
        shutil.rmtree(ws, ignore_errors=True)

        # Post-process: pick the healthiest model among the final output and
        # the periodic checkpoints (a late MPS corruption event can NaN most
        # of the final model — OpenSplat #198), drop diverged gaussians, and
        # enforce the memory cap (keep most-opaque; OpenSplat has no
        # max-splats flag).
        from .gaussians import GaussianCloud
        checkpoints = sorted(
            output_ply.parent.glob(f"{output_ply.stem}_*{output_ply.suffix}"),
            key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        best, best_path = GaussianCloud.load_ply(output_ply), output_ply
        n_final = len(best)
        for ckpt in reversed(checkpoints):  # prefer later checkpoints on ties
            c = GaussianCloud.load_ply(ckpt)  # load drops non-finite
            if len(c) > len(best):
                best, best_path = c, ckpt
        if best_path != output_ply:
            log.warning(
                "Final model was corrupted (%d healthy gaussians); using "
                "checkpoint %s (%d healthy) instead.",
                n_final, best_path.name, len(best))
        for ckpt in checkpoints:
            ckpt.unlink(missing_ok=True)
        cleaned = best.clean_outliers()
        if self.crop_factor > 0:
            cleaned = cleaned.crop_to_cameras(_camera_centers(colmap_project),
                                              self.crop_factor)
        cleaned = cleaned.prune_to(self.max_gaussians)
        cleaned.save_ply(output_ply)
        log.info("Splat trained in %.0fs -> %s", time.time() - t0, output_ply)
        return output_ply


VENDOR_BRUSH = Path(__file__).resolve().parent.parent / "vendor" / "brush" / \
    "brush-app-aarch64-apple-darwin" / "brush_app"


def find_brush() -> Path:
    for cand in (os.environ.get("BRUSH_BIN"), VENDOR_BRUSH, shutil.which("brush_app")):
        if cand and Path(cand).exists():
            return Path(cand)
    raise RuntimeError(
        "brush_app binary not found. Download it with scripts/get_brush.sh "
        "or set BRUSH_BIN.")


class BrushTrainer(SplatTrainer):
    """Brush (Rust/wgpu, Metal via wgpu) — https://github.com/ArthurBrussee/brush

    Modern densification and a rasterizer without the OpenSplat MPS
    corruption issue. Consumes the same COLMAP project layout; exports .ply.
    """

    def __init__(self, cfg):
        c = cfg.get("trainer.brush", {})
        self.iterations = int(c.get("iterations", 12000))
        self.max_resolution = int(c.get("max_resolution", 1280))
        self.max_gaussians = int(c.get("max_gaussians", 800_000))
        self.sh_degree = int(c.get("sh_degree", 2))
        self.extra_args = list(c.get("extra_args", []))
        self.crop_factor = float(cfg.get("trainer.crop_factor", 4.0))

    def train(self, colmap_project: Path, images_dir: Path, output_ply: Path,
              log_file: Path | None = None) -> Path:
        binary = find_brush()
        output_ply.parent.mkdir(parents=True, exist_ok=True)

        # Same COLMAP workspace layout as OpenSplat: sparse/0 + images.
        ws = output_ply.parent / f"_ws_{output_ply.stem}"
        shutil.rmtree(ws, ignore_errors=True)
        (ws / "sparse").mkdir(parents=True)
        os.symlink((colmap_project / "sparse" / "0").resolve(),
                   ws / "sparse" / "0", target_is_directory=True)
        os.symlink(Path(images_dir).resolve(), ws / "images",
                   target_is_directory=True)

        export_name = f"{output_ply.stem}_{{iter}}.ply"
        cmd = [
            str(binary), str(ws),
            "--total-steps", str(self.iterations),
            "--max-splats", str(self.max_gaussians),
            "--max-resolution", str(self.max_resolution),
            "--sh-degree", str(self.sh_degree),
            "--export-every", str(max(1000, self.iterations // 4)),
            "--export-path", str(output_ply.parent),
            "--export-name", export_name,
            *self.extra_args,
        ]
        cmd = _keep_awake(cmd)
        log.info("Training splat (brush): %s", " ".join(cmd))
        t0 = time.time()
        lf = open(log_file, "w") if log_file else None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            last_report = 0.0
            for line in proc.stdout:
                if lf:
                    lf.write(line)
                    lf.flush()
                low = line.lower()
                if ("step" in low or "export" in low) and time.time() - last_report > 5:
                    log.info("  %s", line.strip())
                    last_report = time.time()
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"brush failed (exit {proc.returncode})"
                    + (f", see {log_file}" if log_file else ""))
        finally:
            if lf:
                lf.close()

        exports = sorted(
            output_ply.parent.glob(f"{output_ply.stem}_*.ply"),
            key=lambda p: int(p.stem.rsplit("_", 1)[1])
            if p.stem.rsplit("_", 1)[1].isdigit() else -1)
        if not exports:
            raise RuntimeError("brush finished but exported no .ply")
        shutil.rmtree(ws, ignore_errors=True)

        from .gaussians import GaussianCloud
        best = GaussianCloud.load_ply(exports[-1])
        for p in exports:
            if p != output_ply:
                p.unlink(missing_ok=True)
        cleaned = best.clean_outliers()
        if self.crop_factor > 0:
            cleaned = cleaned.crop_to_cameras(_camera_centers(colmap_project),
                                              self.crop_factor)
        cleaned = cleaned.prune_to(self.max_gaussians)
        cleaned.save_ply(output_ply)
        log.info("Splat trained in %.0fs -> %s (%d gaussians)",
                 time.time() - t0, output_ply, len(cleaned))
        return output_ply
