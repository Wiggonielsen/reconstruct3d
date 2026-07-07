"""SceneStore: persistent project directory layout, manifest, and stage checkpoints.

Project layout:
    project/
      config.yaml            pipeline config used for this project
      manifest.json          captures, provenance, scale calibration
      stages.json            per-stage status + timings (resumability)
      frames/<capture_id>/   selected keyframes (one subdir per capture)
      colmap/database.db     COLMAP feature/match database (shared across captures)
      colmap/sparse/0/       current registered model (cameras/images/points3D.bin)
      colmap/cameras.json    poses+intrinsics exported as JSON for tooling
      splat/scene.ply        trained splat (canonical)
      splat/scene.splat      viewer-format splat
      splat/captures/<id>.ply  per-capture splat contribution (provenance)
      mesh/                  extracted approximate mesh
      logs/                  per-stage logs
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import Config

MANIFEST_VERSION = 1


def remap_gaussian_ranges(ranges: list[dict], keep) -> list[dict] | None:
    """Remap provenance ranges after filtering scene.ply with the boolean
    keep-mask `keep` (row order is preserved by filtering). Returns None if
    the ranges do not exactly tile the pre-filter array (stale provenance —
    the caller should discard them rather than keep wrong data)."""
    ordered = sorted(ranges, key=lambda r: r["start"])
    pos_in = 0
    for r in ordered:
        if r["start"] != pos_in:
            return None
        pos_in += r["count"]
    if pos_in != len(keep):
        return None
    out, pos_out = [], 0
    for r in ordered:
        kept = int(keep[r["start"]:r["start"] + r["count"]].sum())
        out.append({"capture_id": r["capture_id"],
                    "start": pos_out, "count": kept})
        pos_out += kept
    return out


class SceneStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    # --- paths -----------------------------------------------------------
    @property
    def config_path(self) -> Path: return self.root / "config.yaml"
    @property
    def manifest_path(self) -> Path: return self.root / "manifest.json"
    @property
    def stages_path(self) -> Path: return self.root / "stages.json"
    @property
    def frames_dir(self) -> Path: return self.root / "frames"
    @property
    def colmap_dir(self) -> Path: return self.root / "colmap"
    @property
    def database_path(self) -> Path: return self.colmap_dir / "database.db"
    @property
    def sparse_dir(self) -> Path: return self.colmap_dir / "sparse" / "0"
    @property
    def splat_dir(self) -> Path: return self.root / "splat"
    @property
    def splat_ply(self) -> Path: return self.splat_dir / "scene.ply"
    @property
    def splat_viewer(self) -> Path: return self.splat_dir / "scene.splat"
    @property
    def mesh_dir(self) -> Path: return self.root / "mesh"
    @property
    def logs_dir(self) -> Path: return self.root / "logs"

    def capture_frames_dir(self, capture_id: str) -> Path:
        return self.frames_dir / capture_id

    def capture_splat(self, capture_id: str) -> Path:
        return self.splat_dir / "captures" / f"{capture_id}.ply"

    # --- lifecycle ---------------------------------------------------------
    @classmethod
    def create(cls, root: Path, config: Config) -> "SceneStore":
        store = cls(root)
        for d in (store.root, store.frames_dir, store.colmap_dir,
                  store.splat_dir, store.mesh_dir, store.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not store.manifest_path.exists():
            store.write_manifest({
                "version": MANIFEST_VERSION,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "captures": [],
                "scale": {
                    "factor": None,
                    "calibrated": False,
                    "note": "RGB-only reconstruction has no absolute scale. "
                            "Distances are in scene units until calibrated.",
                },
                "provenance": {"gaussian_ranges": []},
            })
        config.save(store.config_path)
        return store

    @classmethod
    def open(cls, root: Path) -> "SceneStore":
        store = cls(root)
        if not store.manifest_path.exists():
            raise FileNotFoundError(
                f"{root} is not a reconstruct3d project (no manifest.json)")
        return store

    def load_config(self) -> Config:
        return Config.load(self.config_path)

    # --- manifest ----------------------------------------------------------
    def read_manifest(self) -> dict:
        with open(self.manifest_path) as f:
            return json.load(f)

    def write_manifest(self, manifest: dict) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=2)
        tmp.replace(self.manifest_path)

    def next_capture_id(self) -> str:
        n = len(self.read_manifest()["captures"]) + 1
        return f"cap_{n:03d}"

    def add_capture(self, capture: dict) -> None:
        m = self.read_manifest()
        m["captures"].append(capture)
        self.write_manifest(m)

    def set_scale(self, factor: float, reference: dict | None = None) -> None:
        m = self.read_manifest()
        m["scale"]["factor"] = factor
        m["scale"]["calibrated"] = factor is not None
        if reference:
            m["scale"]["reference"] = reference
        self.write_manifest(m)

    def set_gaussian_ranges(self, ranges: list[dict]) -> None:
        """ranges: [{capture_id, start, count}] — which gaussians in scene.ply
        came from which capture (per-region provenance)."""
        m = self.read_manifest()
        m["provenance"]["gaussian_ranges"] = ranges
        self.write_manifest(m)

    # --- stage checkpoints ---------------------------------------------------
    def _read_stages(self) -> dict:
        if self.stages_path.exists():
            with open(self.stages_path) as f:
                return json.load(f)
        return {}

    def stage_done(self, stage: str, token: str) -> bool:
        """A stage is done if it completed with the same input token
        (token encodes inputs so config/input changes invalidate it)."""
        s = self._read_stages().get(stage)
        return bool(s and s.get("status") == "done" and s.get("token") == token)

    def mark_stage(self, stage: str, token: str, status: str,
                   seconds: float | None = None, info: dict | None = None) -> None:
        stages = self._read_stages()
        stages[stage] = {
            "status": status,
            "token": token,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seconds": round(seconds, 1) if seconds is not None else None,
            "info": info or {},
        }
        tmp = self.stages_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(stages, f, indent=2)
        tmp.replace(self.stages_path)
