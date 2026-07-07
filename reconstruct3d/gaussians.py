"""3D Gaussian Splat PLY I/O and conversions (numpy only, no plyfile dep).

Handles the standard 3DGS PLY layout produced by OpenSplat/Inria trainers:
x,y,z, nx,ny,nz, f_dc_0..2, f_rest_*, opacity, scale_0..2, rot_0..3
(binary_little_endian, float32). Also converts to the antimatter15 ``.splat``
byte format used by the bundled web viewer.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("gaussians")


class GaussianCloud:
    def __init__(self, data: np.ndarray, field_names: list[str]):
        self.data = data          # structured array, one record per gaussian
        self.field_names = field_names

    def __len__(self) -> int:
        return len(self.data)

    @property
    def xyz(self) -> np.ndarray:
        return np.stack([self.data["x"], self.data["y"], self.data["z"]], axis=1)

    @property
    def opacity(self) -> np.ndarray:  # sigmoid-activated
        x = np.clip(self.data["opacity"].astype(np.float64), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-x))

    # ---------------------------------------------------------------- PLY I/O
    @classmethod
    def load_ply(cls, path: Path) -> "GaussianCloud":
        with open(path, "rb") as f:
            header_lines = []
            while True:
                line = f.readline().decode("ascii", errors="replace").strip()
                header_lines.append(line)
                if line == "end_header":
                    break
                if len(header_lines) > 200:
                    raise ValueError(f"{path}: PLY header too long/not a PLY")
            n_vertex = 0
            fields: list[str] = []
            fmt = None
            for line in header_lines:
                if line.startswith("format"):
                    fmt = line.split()[1]
                elif line.startswith("element vertex"):
                    n_vertex = int(line.split()[-1])
                elif line.startswith("element ") and n_vertex:
                    raise ValueError(f"{path}: unexpected extra PLY element")
                elif line.startswith("property float") or line.startswith("property float32"):
                    fields.append(line.split()[-1])
                elif line.startswith("property") :
                    raise ValueError(f"{path}: non-float property {line!r}")
            if fmt != "binary_little_endian":
                raise ValueError(f"{path}: expected binary_little_endian, got {fmt}")
            dtype = np.dtype([(name, "<f4") for name in fields])
            data = np.fromfile(f, dtype=dtype, count=n_vertex)
        if len(data) != n_vertex:
            raise ValueError(f"{path}: truncated PLY ({len(data)}/{n_vertex})")
        # Drop gaussians with non-finite values (training artifacts).
        finite = np.ones(len(data), dtype=bool)
        for name in fields:
            finite &= np.isfinite(data[name])
        if not finite.all():
            log.info("Dropped %d non-finite gaussians from %s",
                     int((~finite).sum()), path.name if hasattr(path, "name") else path)
            data = data[finite]
        return cls(data, fields)

    def save_ply(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = ["ply", "format binary_little_endian 1.0",
                  f"element vertex {len(self.data)}"]
        header += [f"property float {n}" for n in self.field_names]
        header += ["end_header"]
        with open(path, "wb") as f:
            f.write(("\n".join(header) + "\n").encode("ascii"))
            self.data.tofile(f)

    # ------------------------------------------------------------- operations
    def filter(self, mask: np.ndarray) -> "GaussianCloud":
        return GaussianCloud(self.data[mask], self.field_names)

    def concat(self, other: "GaussianCloud") -> "GaussianCloud":
        if self.field_names != other.field_names:
            # Align on shared fields (SH band counts can differ between runs).
            shared = [n for n in self.field_names if n in other.field_names]
            a = np.zeros(len(self.data), dtype=[(n, "<f4") for n in shared])
            b = np.zeros(len(other.data), dtype=[(n, "<f4") for n in shared])
            for n in shared:
                a[n] = self.data[n]
                b[n] = other.data[n]
            return GaussianCloud(np.concatenate([a, b]), shared)
        return GaussianCloud(np.concatenate([self.data, other.data]),
                             self.field_names)

    def outlier_mask(self, mad_k: float = 12.0) -> np.ndarray:
        """Keep-mask for gaussians that diverged during training (OpenSplat's
        MPS backend intermittently corrupts a fraction of gaussians — upstream
        issue #198): positions far outside the robust (median/MAD) scene
        bounds, or absurd scales. Robust to ~50% contamination."""
        pos = self.xyz
        med = np.median(pos, axis=0)
        mad = np.median(np.abs(pos - med), axis=0) + 1e-9
        in_bounds = (np.abs(pos - med) <= mad_k * 1.4826 * mad).all(axis=1)
        diag = float(np.linalg.norm(mad * 1.4826 * 2 * mad_k))
        scales = np.exp(np.stack([self.data["scale_0"], self.data["scale_1"],
                                  self.data["scale_2"]], axis=1))
        sane_scale = (scales < diag).all(axis=1)
        return in_bounds & sane_scale

    def clean_outliers(self, mad_k: float = 12.0) -> "GaussianCloud":
        keep = self.outlier_mask(mad_k)
        if not keep.all():
            log.info("Outlier cleanup: dropped %d/%d gaussians (diverged)",
                     int((~keep).sum()), len(self))
        return self.filter(keep)

    def camera_crop_mask(self, camera_centers: np.ndarray, factor: float = 4.0
                         ) -> np.ndarray:
        """Keep-mask for gaussians near the camera path. Distant background
        points are triangulated from tiny parallax angles (depth error grows
        ~ Z^2), so the periphery fills with high-uncertainty blobs; the
        standard practical fix is cropping to the camera-path extent times a
        factor.

        The kept volume is the camera bounding box expanded by `factor` times
        its diagonal in every direction. Gaussians larger than a fraction of
        that volume are dropped too (bloated scale = the same uncertainty)."""
        cams = np.asarray(camera_centers, dtype=np.float64)
        lo, hi = cams.min(axis=0), cams.max(axis=0)
        diag = float(np.linalg.norm(hi - lo)) or 1.0
        margin = factor * diag
        pos = self.xyz
        inside = ((pos >= lo - margin) & (pos <= hi + margin)).all(axis=1)
        scales = np.exp(np.clip(np.stack(
            [self.data["scale_0"], self.data["scale_1"], self.data["scale_2"]],
            axis=1), -30.0, 30.0))
        sane = scales.max(axis=1) < 0.1 * (diag + 2 * margin)
        return inside & sane

    def crop_to_cameras(self, camera_centers: np.ndarray, factor: float = 4.0
                        ) -> "GaussianCloud":
        keep = self.camera_crop_mask(camera_centers, factor)
        if not keep.all():
            log.info("Camera-extent crop (factor %.1f): dropped %d/%d "
                     "peripheral gaussians", factor, int((~keep).sum()), len(self))
        return self.filter(keep)

    def prune_to(self, max_count: int) -> "GaussianCloud":
        """Keep the `max_count` most opaque gaussians (memory cap guard)."""
        if len(self) <= max_count:
            return self
        idx = np.argsort(-self.data["opacity"])[:max_count]
        idx.sort()
        log.info("Pruned gaussians %d -> %d (opacity order)", len(self), max_count)
        return GaussianCloud(self.data[idx], self.field_names)

    # ---------------------------------------------------- .splat (antimatter15)
    def to_splat_bytes(self) -> bytes:
        """32 bytes per gaussian: pos f32x3, scale f32x3, rgba u8x4, quat u8x4
        (sorted by descending size*opacity as the viewer format expects)."""
        d = self.data
        n = len(d)
        SH_C0 = 0.28209479177387814
        rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
        rgb = np.clip(0.5 + SH_C0 * rgb, 0.0, 1.0)
        opa = self.opacity
        scales = np.exp(np.clip(np.stack(
            [d["scale_0"], d["scale_1"], d["scale_2"]], axis=1), -30.0, 30.0))
        quat = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]],
                        axis=1).astype(np.float64)
        quat /= (np.linalg.norm(quat, axis=1, keepdims=True) + 1e-9)

        order = np.argsort(-(scales.prod(axis=1) * opa))
        buf = np.zeros(n, dtype=np.dtype([
            ("pos", "<f4", 3), ("scale", "<f4", 3),
            ("rgba", "u1", 4), ("rot", "u1", 4)]))
        buf["pos"] = self.xyz[order]
        buf["scale"] = scales[order]
        buf["rgba"][:, :3] = (rgb[order] * 255).astype(np.uint8)
        buf["rgba"][:, 3] = (opa[order] * 255).astype(np.uint8)
        buf["rot"] = np.clip(quat[order] * 128 + 128, 0, 255).astype(np.uint8)
        return buf.tobytes()

    def save_splat(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_splat_bytes())
        log.info("Wrote %s (%d gaussians)", path, len(self))
