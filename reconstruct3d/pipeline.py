"""Build pipeline: video -> frames -> keyframes -> poses -> splat.

Each stage is checkpointed in stages.json with a token derived from its
inputs, so re-running `build` after a late failure skips completed stages
(e.g. a training crash does not force re-running COLMAP).
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

from . import ingest
from .config import Config
from .frame_selector import select_keyframes
from .gaussians import GaussianCloud
from .pose_estimator import make_pose_estimator
from .scene_store import SceneStore
from .splat_trainer import make_splat_trainer

log = logging.getLogger("pipeline")


def _stage(store: SceneStore, name: str, token: str, fn, force: bool = False):
    """Run `fn` unless stage `name` already completed with `token`."""
    if not force and store.stage_done(name, token):
        log.info("[%s] up-to-date, skipping", name)
        return None
    log.info("[%s] running…", name)
    t0 = time.time()
    result = fn()
    dt = time.time() - t0
    store.mark_stage(name, token, "done", seconds=dt)
    log.info("[%s] done in %.1fs", name, dt)
    return result


def run_capture(store: SceneStore, cfg: Config, video: Path, capture_id: str,
                force: bool = False) -> None:
    """Stages 1+2 for one capture: extract candidates, select keyframes into
    frames/<capture_id>/ and record the capture in the manifest."""
    video = Path(video).resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    fp = ingest.video_fingerprint(video)
    icfg, fcfg = cfg["ingest"], cfg["frame_selector"]
    token = f"{fp}:{icfg}:{fcfg}"

    frames_dir = store.capture_frames_dir(capture_id)
    candidates_dir = store.root / "work" / f"candidates_{capture_id}"

    def do_extract():
        meta = ingest.probe(video)
        log.info("Video: %s", meta or "no metadata (continuing)")
        ingest.extract_frames(
            video, candidates_dir,
            extract_fps=float(icfg["extract_fps"]),
            max_resolution=int(icfg["max_resolution"]),
            jpeg_quality=int(icfg["jpeg_quality"]),
            prefix=capture_id)
        return meta

    meta = _stage(store, f"extract:{capture_id}", token, do_extract, force)

    def do_select():
        candidates = sorted(candidates_dir.glob(f"{capture_id}_*.jpg"))
        keep = select_keyframes(
            candidates,
            target_keyframes=int(fcfg["target_keyframes"]),
            min_keyframes=int(fcfg["min_keyframes"]),
            blur_relative_threshold=float(fcfg["blur_relative_threshold"]),
            blur_absolute_min=float(fcfg["blur_absolute_min"]),
            min_frame_difference=float(fcfg["min_frame_difference"]))
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True)
        for p in keep:
            shutil.copy2(p, frames_dir / p.name)
        return len(keep)

    n_kept = _stage(store, f"select:{capture_id}", token, do_select, force)

    manifest = store.read_manifest()
    existing = {c["id"] for c in manifest["captures"]}
    if capture_id not in existing:
        store.add_capture({
            "id": capture_id,
            "source_video": str(video),
            "video_fingerprint": fp,
            "video_meta": meta if isinstance(meta, dict) else {},
            "n_keyframes": n_kept or len(list(frames_dir.glob("*.jpg"))),
            "added": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })


def run_build(project: Path, video: Path, cfg_overrides: dict | None = None,
              config_file: Path | None = None, force: bool = False) -> SceneStore:
    project = Path(project)
    if (project / "manifest.json").exists():
        store = SceneStore.open(project)
        cfg = Config.load(store.config_path, overrides=cfg_overrides)
        cfg.save(store.config_path)
    else:
        cfg = Config.load(config_file, overrides=cfg_overrides)
        store = SceneStore.create(project, cfg)

    manifest = store.read_manifest()
    if manifest["captures"]:
        same_video = (manifest["captures"][0].get("video_fingerprint")
                      == ingest.video_fingerprint(Path(video).resolve()))
        if not same_video and not force:
            raise RuntimeError(
                "Project already has a different capture. Use `update` to add "
                "a video, or --force to rebuild from scratch.")
        if len(manifest["captures"]) > 1 and not force:
            raise RuntimeError(
                "Project has multiple captures; `build` would clobber them. "
                "Use --force to rebuild from scratch.")

    capture_id = "cap_001"
    run_capture(store, cfg, video, capture_id, force)

    # Stage 3: poses + sparse points
    frame_names = sorted(p.name for p in store.capture_frames_dir(capture_id).glob("*.jpg"))
    pose_token = f"pose:{cfg['pose']}:{len(frame_names)}:{frame_names[:2]}{frame_names[-2:]}"
    estimator = make_pose_estimator(cfg)

    def do_pose():
        # Fresh build: clear any stale database
        if store.database_path.exists():
            store.database_path.unlink()
        rec = estimator.estimate(store)
        return {"n_registered": rec.num_reg_images(),
                "n_points": rec.num_points3D()}

    _stage(store, "pose", pose_token, do_pose, force)

    # Stage 4: splat training
    trainer = make_splat_trainer(cfg)
    train_token = f"train:{cfg['trainer']}:{pose_token}"

    def do_train():
        trainer.train(store.colmap_dir, store.frames_dir, store.splat_ply,
                      log_file=store.logs_dir / "opensplat.log")
        cloud = GaussianCloud.load_ply(store.splat_ply)
        cloud.save_splat(store.splat_viewer)
        # provenance: initial capture owns every gaussian
        store.set_gaussian_ranges([
            {"capture_id": capture_id, "start": 0, "count": len(cloud)}])
        per_cap = store.capture_splat(capture_id)
        per_cap.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(store.splat_ply, per_cap)
        return {"gaussians": len(cloud)}

    _stage(store, "train", train_token, do_train, force)

    log.info("Build complete: %s", store.splat_ply)
    return store
