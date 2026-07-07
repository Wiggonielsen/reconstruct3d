"""Outputs: splat export (.ply/.splat) and approximate mesh (.gltf/.obj).

Mesh path: splat centers (opacity-filtered) -> normal estimation -> Poisson
surface reconstruction -> density-based trimming -> vertex-colored mesh.
The mesh is explicitly APPROXIMATE: gaussian centers are not a true surface
sampling, so expect blobby geometry — good enough for rough measurement and
external DCC import, not CAD.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .gaussians import GaussianCloud
from .scene_store import SceneStore

log = logging.getLogger("export")

SH_C0 = 0.28209479177387814


def export_splat_formats(store: SceneStore, out_dir: Path, fmt: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cloud = GaussianCloud.load_ply(store.splat_ply)
    if fmt == "ply":
        out = out_dir / "scene.ply"
        cloud.save_ply(out)
    elif fmt == "splat":
        out = out_dir / "scene.splat"
        cloud.save_splat(out)
    else:
        raise ValueError(fmt)
    return out


def extract_mesh(store: SceneStore, out_path: Path, *, method: str = "poisson",
                 poisson_depth: int = 8, min_opacity: float = 0.3,
                 density_quantile: float = 0.05) -> Path:
    """Approximate surface mesh from the trained splat."""
    import open3d as o3d  # deferred: heavy import

    cloud = GaussianCloud.load_ply(store.splat_ply)
    mask = cloud.opacity >= min_opacity
    pts = cloud.xyz[mask].astype(np.float64)
    d = cloud.data[mask]
    rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
    rgb = np.clip(0.5 + SH_C0 * rgb, 0.0, 1.0)
    log.info("Meshing from %d/%d gaussian centers (opacity>=%.2f)",
             mask.sum(), len(cloud), min_opacity)
    if mask.sum() < 100:
        raise RuntimeError("Too few opaque gaussians to mesh")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    # Remove floaters before meshing.
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.5)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=24))
    pcd.orient_normals_consistent_tangent_plane(24)

    if method != "poisson":
        raise ValueError(f"Unknown mesh method {method!r}")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth)
    densities = np.asarray(densities)
    keep = densities >= np.quantile(densities, density_quantile)
    mesh.remove_vertices_by_mask(~keep)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    log.info("Mesh: %d vertices, %d triangles (approximate surface)",
             len(mesh.vertices), len(mesh.triangles))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix in (".obj", ".gltf", ".glb"):
        ok = o3d.io.write_triangle_mesh(str(out_path), mesh,
                                        write_vertex_colors=True)
        if not ok:
            raise RuntimeError(f"Failed to write mesh {out_path}")
    else:
        raise ValueError(f"Unsupported mesh format {suffix}")
    # Companion note marking output as approximate.
    note = out_path.with_suffix(out_path.suffix + ".APPROXIMATE.txt")
    note.write_text(
        "This mesh was derived from 3D Gaussian Splat centers via Poisson\n"
        "reconstruction. It is an APPROXIMATE surface for visualization and\n"
        "rough measurement, not a metrically exact model. Scale is in scene\n"
        "units unless the project was calibrated (see manifest.json).\n")
    return out_path


def run_clean(project: Path, crop_factor: float | None = None,
              restore: bool = False) -> None:
    """Crop peripheral noise: keep gaussians near the camera path (see
    GaussianCloud.crop_to_cameras). Non-destructive: the previous scene is
    kept as scene.ply.preclean and restorable with --restore."""
    import numpy as np
    import pycolmap

    import json

    from .scene_store import remap_gaussian_ranges

    store = SceneStore.open(Path(project))
    backup = store.splat_ply.with_suffix(".ply.preclean")
    ranges_backup = store.splat_ply.with_suffix(".ply.preclean.ranges.json")
    if restore:
        if not backup.exists():
            raise RuntimeError("No pre-clean backup to restore.")
        backup.replace(store.splat_ply)
        GaussianCloud.load_ply(store.splat_ply).save_splat(store.splat_viewer)
        if ranges_backup.exists():
            store.set_gaussian_ranges(json.loads(ranges_backup.read_text()))
            ranges_backup.unlink()
        log.info("Restored scene from %s", backup.name)
        return
    if not store.splat_ply.exists():
        raise RuntimeError("No trained splat in project; run `build` first.")
    cfg = store.load_config()
    factor = crop_factor if crop_factor is not None else float(
        cfg.get("trainer.crop_factor", 4.0))

    rec = pycolmap.Reconstruction(store.sparse_dir)
    cams = np.array([im.projection_center() for im in rec.images.values()])
    if not backup.exists():
        import shutil as _sh
        _sh.copy2(store.splat_ply, backup)
        ranges_backup.write_text(json.dumps(
            store.read_manifest()["provenance"]["gaussian_ranges"]))
    cloud = GaussianCloud.load_ply(store.splat_ply)
    keep = cloud.outlier_mask() & cloud.camera_crop_mask(cams, factor)
    cropped = cloud.filter(keep)
    cropped.save_ply(store.splat_ply)
    cropped.save_splat(store.splat_viewer)
    # Keep provenance ranges pointing at the right rows of the cropped ply.
    ranges = store.read_manifest()["provenance"]["gaussian_ranges"]
    if ranges:
        new_ranges = remap_gaussian_ranges(ranges, keep)
        if new_ranges is None:
            log.warning("Provenance ranges did not match scene.ply; "
                        "clearing stale ranges")
            new_ranges = []
        store.set_gaussian_ranges(new_ranges)
    log.info("Clean: %d -> %d gaussians (crop factor %.1f). "
             "Undo with: reconstruct3d clean %s --restore",
             len(cloud), len(cropped), factor, project)


def run_export(project: Path, fmt: str, out: Path | None = None) -> Path:
    store = SceneStore.open(Path(project))
    if not store.splat_ply.exists():
        raise RuntimeError("No trained splat in project; run `build` first.")
    cfg = store.load_config()
    fmt = fmt.lower()
    if fmt in ("ply", "splat"):
        out_dir = Path(out) if out else (store.root / "export")
        return export_splat_formats(store, out_dir, fmt)
    if fmt in ("gltf", "glb", "obj"):
        out_path = Path(out) if out else (store.mesh_dir / f"scene.{fmt}")
        m = cfg["mesh"]
        return extract_mesh(
            store, out_path, method=m.get("method", "poisson"),
            poisson_depth=int(m.get("poisson_depth", 8)),
            min_opacity=float(m.get("min_opacity", 0.3)),
            density_quantile=float(m.get("density_quantile", 0.05)))
    raise ValueError(f"Unknown export format {fmt!r} (ply|splat|gltf|obj)")
