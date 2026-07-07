"""Fast unit tests for the pure-Python pieces (no COLMAP/OpenSplat runs).

Run:  .venv/bin/python -m pytest tests/ -q   (or: python -m tests.test_units)
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reconstruct3d.config import Config, DEFAULTS          # noqa: E402
from reconstruct3d.gaussians import GaussianCloud           # noqa: E402
from reconstruct3d.scene_store import SceneStore            # noqa: E402


def _fake_cloud(n=100, seed=0) -> GaussianCloud:
    rng = np.random.default_rng(seed)
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(n, dtype=[(f, "<f4") for f in fields])
    for f in fields:
        data[f] = rng.normal(size=n).astype(np.float32)
    return GaussianCloud(data, fields)


def test_ply_roundtrip():
    c = _fake_cloud()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.ply"
        c.save_ply(p)
        c2 = GaussianCloud.load_ply(p)
        assert c2.field_names == c.field_names
        assert np.allclose(c2.xyz, c.xyz)


def test_ply_drops_nonfinite():
    c = _fake_cloud()
    c.data["x"][:10] = np.nan
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.ply"
        c.save_ply(p)
        assert len(GaussianCloud.load_ply(p)) == len(c) - 10


def test_splat_bytes_layout():
    c = _fake_cloud(50)
    b = c.to_splat_bytes()
    assert len(b) == 50 * 32


def test_prune_and_concat():
    a, b = _fake_cloud(80, 1), _fake_cloud(40, 2)
    m = a.concat(b)
    assert len(m) == 120
    assert len(m.prune_to(30)) == 30


def test_config_merge_and_get():
    cfg = Config.load(None, overrides={"trainer": {"opensplat": {"iterations": 123}}})
    assert cfg.get("trainer.opensplat.iterations") == 123
    # untouched defaults survive
    assert cfg.get("ingest.max_resolution") == DEFAULTS["ingest"]["max_resolution"]
    assert cfg.get("nope.nope", 42) == 42


def test_scene_store_manifest_and_stages():
    with tempfile.TemporaryDirectory() as td:
        store = SceneStore.create(Path(td) / "p", Config.load(None))
        assert store.read_manifest()["scale"]["calibrated"] is False
        store.set_scale(0.5)
        assert store.read_manifest()["scale"]["factor"] == 0.5
        assert not store.stage_done("pose", "tok1")
        store.mark_stage("pose", "tok1", "done", seconds=1.0)
        assert store.stage_done("pose", "tok1")
        assert not store.stage_done("pose", "tok2")  # token change invalidates


def test_frame_selector_budget():
    import cv2
    from reconstruct3d.frame_selector import select_keyframes
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(0)
        paths = []
        for i in range(30):
            img = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)
            p = Path(td) / f"f_{i:03d}.jpg"
            cv2.imwrite(str(p), img)
            paths.append(p)
        # blurred duplicates that should be rejected
        blur = cv2.GaussianBlur(cv2.imread(str(paths[0])), (31, 31), 12)
        for i in range(5):
            p = Path(td) / f"g_{i:03d}.jpg"
            cv2.imwrite(str(p), blur)
            paths.append(p)
        kept = select_keyframes(sorted(paths), target_keyframes=10,
                                min_keyframes=3, blur_relative_threshold=0.35,
                                blur_absolute_min=15.0, min_frame_difference=4.0)
        assert 3 <= len(kept) <= 10


def _cloud_at(points: np.ndarray) -> GaussianCloud:
    c = _fake_cloud(len(points))
    c.data["x"], c.data["y"], c.data["z"] = (
        points[:, 0], points[:, 1], points[:, 2])
    return c


def test_merge_cap_follows_active_backend():
    from reconstruct3d.updater import _merge_cap
    cfg = Config.load(None)  # default backend: brush
    assert _merge_cap(cfg) == DEFAULTS["trainer"]["brush"]["max_gaussians"]
    cfg = Config.load(None, overrides={"trainer": {"backend": "opensplat"}})
    assert _merge_cap(cfg) == DEFAULTS["trainer"]["opensplat"]["max_gaussians"]


def test_merge_splats_redundancy_and_budget():
    from reconstruct3d.updater import _merge_splats
    rng = np.random.default_rng(3)
    existing_pts = rng.uniform(0, 1, (200, 3)).astype(np.float32)
    far_pts = existing_pts[:100] + 10.0
    existing = _cloud_at(existing_pts)

    # Delta on top of existing coverage is redundant -> nothing added.
    merged, n_added = _merge_splats(existing, _cloud_at(existing_pts.copy()), 10**6)
    assert n_added == 0 and len(merged) == len(existing)

    # Far-away delta is new coverage -> all added.
    merged, n_added = _merge_splats(existing, _cloud_at(far_pts), 10**6)
    assert n_added == 100 and len(merged) == 300

    # The cap trims the ADDED set, never existing coverage.
    merged, n_added = _merge_splats(existing, _cloud_at(far_pts), 230)
    assert len(merged) == 230 and n_added == 30
    assert np.allclose(merged.xyz[:200], existing.xyz)


def test_remap_gaussian_ranges():
    from reconstruct3d.scene_store import remap_gaussian_ranges
    ranges = [{"capture_id": "cap_001", "start": 0, "count": 6},
              {"capture_id": "cap_002", "start": 6, "count": 4}]
    keep = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1], dtype=bool)
    out = remap_gaussian_ranges(ranges, keep)
    assert out == [{"capture_id": "cap_001", "start": 0, "count": 4},
                   {"capture_id": "cap_002", "start": 4, "count": 3}]
    # Stale ranges (do not tile the array) are rejected, not misremapped.
    assert remap_gaussian_ranges(ranges, keep[:8]) is None
    assert remap_gaussian_ranges(
        [{"capture_id": "cap_001", "start": 2, "count": 8}], keep) is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} tests passed")
