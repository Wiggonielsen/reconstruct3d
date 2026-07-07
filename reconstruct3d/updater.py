"""Updater: additive iterative update with a second (third, …) video.

Flow:
  1. extract + select keyframes from the new video (frames/<cap_id>/),
  2. register its poses into the EXISTING COLMAP model (same coordinate
     frame, so scale calibration keeps applying),
  3. train a splat for the new capture only (existing images are excluded;
     3D points visible only to old images are excluded so the new splat
     covers newly-observed regions),
  4. merge: keep every existing gaussian, add new-capture gaussians that are
     NOT redundant with existing coverage ("keep existing unless the new
     capture clearly improves coverage"), record per-capture gaussian ranges
     as provenance.

v1 is additive only — change detection (moved furniture, repainted walls)
is explicitly future work.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pycolmap

from . import ingest
from .config import Config
from .gaussians import GaussianCloud
from .pipeline import run_capture, _stage
from .pose_estimator import make_pose_estimator
from .scene_store import SceneStore
from .splat_trainer import make_splat_trainer

log = logging.getLogger("updater")


def _new_capture_project(store: SceneStore, capture_id: str, out_dir: Path) -> int:
    """Write a COLMAP model containing only the new capture's registered
    images (+ 3D points they observe) for delta training."""
    rec = pycolmap.Reconstruction(store.sparse_dir)
    prefix = f"{capture_id}/"
    old_frames = {im.frame_id for im in rec.images.values()
                  if not im.name.startswith(prefix)}
    for frame_id in old_frames:
        rec.deregister_frame(frame_id)
    n_new = rec.num_reg_images()
    if n_new == 0:
        raise RuntimeError(f"No registered images for capture {capture_id}")
    # Drop points no longer observed by any registered image.
    dead = [pid for pid, p in rec.points3D.items() if p.track.length() == 0]
    for pid in dead:
        rec.delete_point3D(pid)
    sparse0 = out_dir / "sparse" / "0"
    if sparse0.exists():
        shutil.rmtree(sparse0)
    sparse0.mkdir(parents=True)
    rec.write(sparse0)
    log.info("Delta project: %d new images, %d points (dropped %d old-only)",
             n_new, rec.num_points3D(), len(dead))
    return n_new


def _merge_cap(cfg) -> int:
    """Gaussian budget for the merged scene, taken from the ACTIVE trainer
    backend (using the opensplat cap while training with brush would zero out
    the update budget once the existing scene exceeds it)."""
    backend = cfg.get("trainer.backend", "brush")
    return int(cfg.get(f"trainer.{backend}.max_gaussians", 500_000))


def _merge_splats(existing: GaussianCloud, delta: GaussianCloud,
                  max_gaussians: int) -> tuple[GaussianCloud, int]:
    """Keep all existing gaussians; add delta gaussians that are not
    redundant with existing coverage. Returns (merged, n_added)."""
    if len(existing) == 0:
        return delta, len(delta)

    # Coverage radius: tied to scene extent (robust bbox), floored by local
    # density. A new gaussian within this radius of existing coverage is
    # redundant ("keep existing unless the new capture improves coverage").
    ex = existing.xyz.astype(np.float32)
    lo, hi = np.percentile(ex, 2, axis=0), np.percentile(ex, 98, axis=0)
    diag = float(np.linalg.norm(hi - lo))
    sample = ex[np.random.default_rng(0).choice(
        len(ex), size=min(4000, len(ex)), replace=False)]
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(ex)
        d_nn, _ = tree.query(sample, k=2)
        radius = max(3.0 * float(np.median(d_nn[:, 1])), diag / 256.0)
        d_new, _ = tree.query(delta.xyz.astype(np.float32), k=1)
        keep = d_new > radius
    except ImportError:
        # Fallback without scipy: voxel-occupancy test at the same scale.
        voxel = max(diag / 256.0, 1e-6)
        occ = set(map(tuple, np.floor(ex / voxel).astype(np.int64)))
        cells = np.floor(delta.xyz / voxel).astype(np.int64)
        keep = np.array([tuple(c) not in occ for c in cells])

    added = delta.filter(keep)
    merged = existing.concat(added)
    if len(merged) > max_gaussians:
        # Never prune existing coverage in favor of overlap: trim the added
        # set first (lowest opacity first).
        budget = max(0, max_gaussians - len(existing))
        added = added.prune_to(budget)
        merged = existing.concat(added)
    log.info("Merge: %d existing + %d/%d new (redundant dropped) = %d total",
             len(existing), len(added), len(delta), len(merged))
    return merged, len(added)


def run_update(project: Path, video: Path, force: bool = False) -> SceneStore:
    store = SceneStore.open(Path(project))
    cfg = store.load_config()
    manifest = store.read_manifest()
    if not manifest["captures"]:
        raise RuntimeError("Project has no initial capture; run `build` first.")
    if not store.splat_ply.exists():
        raise RuntimeError("Project has no trained splat; finish `build` first.")

    video = Path(video).resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    # Re-running after a mid-update failure must resume the same capture id,
    # not mint a new one (which would re-extract everything and leave the
    # half-registered capture's frames orphaned in frames/).
    fp = ingest.video_fingerprint(video)
    prev = next((c for c in manifest["captures"]
                 if c.get("video_fingerprint") == fp), None)
    merged_ids = {r["capture_id"]
                  for r in manifest["provenance"]["gaussian_ranges"]}
    if prev and prev["id"] in merged_ids and not force:
        raise RuntimeError(
            f"{video.name} is already part of this scene (capture "
            f"{prev['id']}). Re-adding it would duplicate content; "
            "use --force to redo its stages anyway.")
    if prev:
        capture_id = prev["id"]
        log.info("Update: resuming %s for %s", capture_id, video)
    else:
        capture_id = store.next_capture_id()
        log.info("Update: adding %s as %s", video, capture_id)
    run_capture(store, cfg, video, capture_id, force)

    # Stage: register new frames into existing model (same coordinate frame).
    frame_names = sorted(p.name for p in store.capture_frames_dir(capture_id).glob("*.jpg"))
    reg_token = f"register:{capture_id}:{len(frame_names)}"
    estimator = make_pose_estimator(cfg)

    def do_register():
        rec = estimator.register_capture(store, capture_id)
        return {"n_registered_total": rec.num_reg_images()}

    _stage(store, f"register:{capture_id}", reg_token, do_register, force)

    # Stage: train delta splat on new images only.
    delta_dir = store.root / "work" / f"delta_{capture_id}"
    delta_ply = store.capture_splat(capture_id)
    trainer = make_splat_trainer(cfg)
    train_token = f"train_delta:{capture_id}:{cfg['trainer']}"

    def do_train_delta():
        _new_capture_project(store, capture_id, delta_dir)
        delta_ply.parent.mkdir(parents=True, exist_ok=True)
        trainer.train(delta_dir, store.frames_dir, delta_ply,
                      log_file=store.logs_dir / f"opensplat_{capture_id}.log")

    _stage(store, f"train_delta:{capture_id}", train_token, do_train_delta, force)

    # Stage: merge into the scene splat with provenance.
    def do_merge():
        existing = GaussianCloud.load_ply(store.splat_ply)
        delta = GaussianCloud.load_ply(delta_ply)
        merged, n_added = _merge_splats(existing, delta, _merge_cap(cfg))

        # extend provenance ranges: existing ranges unchanged, new range appended
        ranges = store.read_manifest()["provenance"]["gaussian_ranges"]
        ranges = [r for r in ranges if r["capture_id"] != capture_id]
        if ranges and sum(r["count"] for r in ranges) != len(existing):
            log.warning("Provenance ranges no longer match scene.ply "
                        "(%d recorded vs %d gaussians); clearing stale ranges",
                        sum(r["count"] for r in ranges), len(existing))
            ranges = []
        ranges.append({"capture_id": capture_id,
                       "start": len(existing), "count": n_added})
        backup = store.splat_ply.with_suffix(".ply.bak")
        shutil.copy2(store.splat_ply, backup)
        merged.save_ply(store.splat_ply)
        merged.save_splat(store.splat_viewer)
        store.set_gaussian_ranges(ranges)
        return {"added": n_added, "total": len(merged)}

    _stage(store, f"merge:{capture_id}", train_token, do_merge, force)

    log.info("Update complete: %s", store.splat_ply)
    return store
