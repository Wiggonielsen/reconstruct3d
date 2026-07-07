"""PoseEstimator interface + COLMAP (pycolmap) default implementation.

Contract:
    estimate(store)            -> build/extend the COLMAP model from all frames
                                  under store.frames_dir; writes store.sparse_dir.
    register_capture(store, capture_id)
                               -> add one new capture's frames to the existing
                                  model, keeping the existing coordinate frame.

Both write a standard COLMAP binary model (cameras.bin/images.bin/points3D.bin)
so any COLMAP-consuming trainer works downstream. A feed-forward backend
(e.g. VGGT-class on MPS) can be added later by implementing this interface and
emitting the same COLMAP model format.
"""
from __future__ import annotations

import json
import logging
import shutil
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pycolmap

from .scene_store import SceneStore

log = logging.getLogger("pose")


class PoseEstimator(ABC):
    @abstractmethod
    def estimate(self, store: SceneStore) -> "pycolmap.Reconstruction":
        """Frames -> camera poses + sparse points (fresh build)."""

    @abstractmethod
    def register_capture(self, store: SceneStore, capture_id: str
                         ) -> "pycolmap.Reconstruction":
        """Register a new capture's frames into the existing model, preserving
        the existing coordinate frame (and thus any scale calibration)."""


def make_pose_estimator(cfg) -> PoseEstimator:
    backend = cfg.get("pose.backend", "colmap")
    if backend == "colmap":
        return ColmapPoseEstimator(cfg)
    raise ValueError(f"Unknown pose backend: {backend!r}")


class ColmapPoseEstimator(PoseEstimator):
    """pycolmap-based SfM. CPU SIFT (no CUDA on Apple Silicon), sequential
    matching sized for ordered video frames, plus strided loop-closure pairs."""

    def __init__(self, cfg):
        c = cfg.get("pose.colmap", {})
        self.camera_model = c.get("camera_model", "OPENCV")
        self.sequential_overlap = int(c.get("sequential_overlap", 12))
        self.loop_stride = int(c.get("loop_stride", 20))
        self.num_threads = int(c.get("num_threads", -1))

    # ------------------------------------------------------------------ utils
    def _extract_and_match(self, store: SceneStore, image_names: list[str],
                           match_against_existing: bool) -> None:
        db = store.database_path
        store.colmap_dir.mkdir(parents=True, exist_ok=True)

        extraction = pycolmap.FeatureExtractionOptions()
        extraction.num_threads = self.num_threads
        # PER_FOLDER: one shared camera per capture directory — same video =>
        # same intrinsics, different videos may differ.
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = self.camera_model
        pycolmap.extract_features(
            db, store.frames_dir,
            image_names=image_names,
            camera_mode=pycolmap.CameraMode.PER_FOLDER,
            reader_options=reader,
            extraction_options=extraction,
        )

        # Sequential matching exploits video ordering; vocab-tree loop
        # detection is skipped (needs a downloaded vocab file) — instead we
        # add strided pairs across the whole set below.
        seq = pycolmap.SequentialPairingOptions()
        seq.overlap = self.sequential_overlap
        seq.quadratic_overlap = True
        pycolmap.match_sequential(db, pairing_options=seq)

        # Strided/cross-capture pairs for loop closure and update registration.
        pairs = self._extra_pairs(store.database_path, match_against_existing)
        if pairs:
            pairs_file = store.colmap_dir / "extra_pairs.txt"
            pairs_file.write_text("\n".join(f"{a} {b}" for a, b in pairs))
            imp = pycolmap.ImportedPairingOptions()
            imp.match_list_path = str(pairs_file)
            pycolmap.match_image_pairs(db, pairing_options=imp)

    def _extra_pairs(self, db_path: Path, cross_capture: bool) -> list[tuple[str, str]]:
        db = pycolmap.Database.open(db_path)
        try:
            images = sorted(db.read_all_images(), key=lambda im: im.name)
        finally:
            db.close()
        names = [im.name for im in images]
        pairs: set[tuple[str, str]] = set()
        stride = max(1, self.loop_stride)
        anchors = names[::stride]
        for i, a in enumerate(anchors):
            for b in anchors[i + 1:]:
                pairs.add((a, b))
        if cross_capture:
            # Match every new-capture image against anchors of other captures
            # so registration into the existing frame has enough links.
            by_cap: dict[str, list[str]] = {}
            for n in names:
                by_cap.setdefault(n.split("/")[0], []).append(n)
            caps = sorted(by_cap)
            if len(caps) > 1:
                new_cap = caps[-1]
                old_anchor = [n for c in caps[:-1]
                              for n in by_cap[c][::max(1, stride // 4)]]
                for n in by_cap[new_cap][::2]:
                    for o in old_anchor:
                        pairs.add((n, o))
        return sorted(pairs)

    def _mapper_options(self) -> "pycolmap.IncrementalPipelineOptions":
        opts = pycolmap.IncrementalPipelineOptions()
        opts.num_threads = self.num_threads
        # Handheld video: allow somewhat weaker initial pairs than defaults,
        # and register frames with fewer inliers (fast motion / motion blur
        # otherwise fragments the model into disconnected islands).
        opts.mapper.init_min_tri_angle = 4.0
        opts.mapper.abs_pose_min_num_inliers = 15
        return opts

    # -------------------------------------------------------------- interface
    def estimate(self, store: SceneStore) -> "pycolmap.Reconstruction":
        image_names = [str(p.relative_to(store.frames_dir))
                       for p in sorted(store.frames_dir.rglob("*.jpg"))]
        if not image_names:
            raise RuntimeError("No frames to reconstruct")
        self._extract_and_match(store, image_names, match_against_existing=False)

        out_dir = store.colmap_dir / "sparse"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        recs = pycolmap.incremental_mapping(
            store.database_path, store.frames_dir, out_dir,
            options=self._mapper_options())
        if not recs:
            raise RuntimeError(
                "COLMAP failed to reconstruct any model. The video may lack "
                "texture/parallax; try filming with more sideways motion or "
                "raising frame_selector.target_keyframes.")
        # Keep the largest model as model 0; report and drop any others.
        best_key = max(recs, key=lambda k: recs[k].num_reg_images())
        best = recs[best_key]
        for k, r in sorted(recs.items()):
            if k != best_key:
                log.warning("Discarding disconnected model %s with %d images "
                            "(no visual link to the main model)",
                            k, r.num_reg_images())
        if int(best_key) != 0:
            tmp = out_dir / "best"
            tmp.mkdir(exist_ok=True)
            best.write(tmp)
            shutil.rmtree(out_dir / "0")
            tmp.rename(out_dir / "0")
        for extra in out_dir.iterdir():
            if extra.is_dir() and extra.name != "0":
                shutil.rmtree(extra)
        n_total = len(image_names)
        log.info("COLMAP registered %d/%d images, %d sparse points",
                 best.num_reg_images(), n_total, best.num_points3D())
        if best.num_reg_images() < max(3, n_total // 3):
            log.warning("Only %d/%d images registered — reconstruction may be "
                        "partial.", best.num_reg_images(), n_total)
        self.export_cameras_json(store)
        return best

    def register_capture(self, store: SceneStore, capture_id: str
                         ) -> "pycolmap.Reconstruction":
        new_names = [str(p.relative_to(store.frames_dir))
                     for p in sorted(store.capture_frames_dir(capture_id).glob("*.jpg"))]
        if not new_names:
            raise RuntimeError(f"No frames for capture {capture_id}")
        self._extract_and_match(store, new_names, match_against_existing=True)

        existing = pycolmap.Reconstruction(store.sparse_dir)
        n_before = existing.num_reg_images()

        out_dir = store.colmap_dir / "sparse_updated"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        # Continue mapping from the existing model: registers new images into
        # the existing coordinate frame instead of rebuilding from scratch.
        recs = pycolmap.incremental_mapping(
            store.database_path, store.frames_dir, out_dir,
            options=self._mapper_options(),
            input_path=store.sparse_dir)
        if not recs:
            raise RuntimeError("Failed to register new capture into existing model")
        merged = recs[max(recs, key=lambda k: recs[k].num_reg_images())]
        n_new = merged.num_reg_images() - n_before
        if n_new <= 0:
            raise RuntimeError(
                "No new images could be registered into the existing scene. "
                "The new video likely has no visual overlap with the existing "
                "capture — update requires filming some already-covered area "
                "as a bridge.")
        log.info("Registered %d new images (of %d) into existing model",
                 n_new, len(new_names))
        # Replace the canonical model.
        if store.sparse_dir.exists():
            shutil.rmtree(store.sparse_dir)
        store.sparse_dir.mkdir(parents=True)
        merged.write(store.sparse_dir)
        shutil.rmtree(out_dir)
        self.export_cameras_json(store)
        return merged

    # ----------------------------------------------------------------- export
    def export_cameras_json(self, store: SceneStore) -> None:
        """Human/tool-readable poses+intrinsics next to the binary model."""
        rec = pycolmap.Reconstruction(store.sparse_dir)
        cams = {}
        for cam_id, cam in rec.cameras.items():
            cams[cam_id] = {
                "model": str(cam.model.name) if hasattr(cam.model, "name") else str(cam.model),
                "width": cam.width, "height": cam.height,
                "params": list(map(float, cam.params)),
            }
        images = []
        for im in rec.images.values():
            pose = im.cam_from_world()
            c = im.projection_center()
            images.append({
                "name": im.name,
                "camera_id": im.camera_id,
                "cam_from_world": {
                    "quat_wxyz": [float(pose.rotation.quat[3]),
                                  *map(float, pose.rotation.quat[:3])],
                    "translation": list(map(float, pose.translation)),
                },
                "center": [float(c[0]), float(c[1]), float(c[2])],
            })
        with open(store.colmap_dir / "cameras.json", "w") as f:
            json.dump({"cameras": cams, "images": images}, f, indent=1)
