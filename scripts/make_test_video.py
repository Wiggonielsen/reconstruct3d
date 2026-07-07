#!/usr/bin/env python
"""Render a synthetic textured-room video for pipeline testing.

Pure numpy/cv2: each surface is a textured quad, rendered per-frame with
cv2.warpPerspective and painter's-algorithm ordering. Produces genuinely 3D
multi-view-consistent footage that COLMAP can reconstruct.

Usage:
  python scripts/make_test_video.py out.mp4 [--path main|side] [--seconds 12]
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
FX = FY = 0.85 * W
K = np.array([[FX, 0, W / 2], [0, FY, H / 2], [0, 0, 1]], dtype=np.float64)
RNG = np.random.default_rng(7)


def make_texture(w, h, base_color, seed):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), base_color, np.uint8)
    # multi-scale blotches for dense, distinctive features
    for scale in (8, 16, 32):
        noise = rng.integers(0, 255, (h // scale + 1, w // scale + 1, 3), dtype=np.uint8)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        img = cv2.addWeighted(img, 0.75, noise, 0.25, 0)
    for _ in range(60):
        p = rng.integers([0, 0], [w, h])
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(img, tuple(p), int(rng.integers(4, 30)), color, -1)
        else:
            q = p + rng.integers(8, 60, 2)
            cv2.rectangle(img, tuple(p), tuple(q), color, -1)
    for _ in range(12):
        p = rng.integers([10, 20], [w - 100, h - 10])
        cv2.putText(img, f"{rng.integers(0, 9999):04d}", tuple(p),
                    cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.6, 1.6),
                    tuple(int(c) for c in rng.integers(0, 255, 3)), 2)
    return img


class Quad:
    """3D rectangle: origin corner + two edge vectors, with a texture."""
    def __init__(self, origin, eu, ev, tex):
        self.p = [np.asarray(origin, float),
                  np.asarray(origin, float) + np.asarray(eu, float),
                  np.asarray(origin, float) + np.asarray(eu, float) + np.asarray(ev, float),
                  np.asarray(origin, float) + np.asarray(ev, float)]
        self.tex = tex

    def center(self):
        return sum(self.p) / 4.0


def build_room():
    quads = []
    # Room: x in [0,4], y (up) in [0,2.5], z in [0,4]. Camera looks toward -z wall.
    quads.append(Quad([0, 0, 0], [4, 0, 0], [0, 0, 4],
                      make_texture(1024, 1024, (60, 70, 90), 1)))       # floor
    quads.append(Quad([0, 2.5, 0], [4, 0, 0], [0, 0, 4],
                      make_texture(1024, 1024, (200, 200, 205), 2)))    # ceiling
    quads.append(Quad([0, 0, 0], [4, 0, 0], [0, 2.5, 0],
                      make_texture(1024, 640, (140, 120, 100), 3)))     # back wall z=0
    quads.append(Quad([0, 0, 0], [0, 0, 4], [0, 2.5, 0],
                      make_texture(1024, 640, (100, 140, 110), 4)))     # left wall x=0
    quads.append(Quad([4, 0, 4], [0, 0, -4], [0, 2.5, 0],
                      make_texture(1024, 640, (110, 100, 150), 5)))     # right wall x=4
    # decorations: paintings + a box
    quads.append(Quad([0.8, 1.0, 0.01], [1.0, 0, 0], [0, 0.7, 0],
                      make_texture(400, 300, (30, 30, 160), 6)))
    quads.append(Quad([2.4, 0.9, 0.01], [0.9, 0, 0], [0, 1.2, 0],
                      make_texture(360, 480, (160, 40, 40), 7)))
    quads.append(Quad([0.01, 1.1, 1.0], [0, 0, 1.2], [0, 0.8, 0],
                      make_texture(480, 320, (40, 150, 150), 8)))
    quads.append(Quad([3.99, 1.0, 3.0], [0, 0, -1.1], [0, 0.9, 0],
                      make_texture(440, 360, (150, 150, 40), 9)))
    # box on floor
    b0, bs = np.array([1.6, 0, 1.2]), np.array([0.8, 0.6, 0.8])
    btex = make_texture(320, 240, (90, 60, 40), 10)
    quads.append(Quad(b0 + [0, bs[1], 0], [bs[0], 0, 0], [0, 0, bs[2]], btex))         # top
    quads.append(Quad(b0, [bs[0], 0, 0], [0, bs[1], 0], btex))                          # front (z min side)
    quads.append(Quad(b0 + [0, 0, bs[2]], [bs[0], 0, 0], [0, bs[1], 0], btex))          # back
    quads.append(Quad(b0, [0, 0, bs[2]], [0, bs[1], 0], btex))                          # left
    quads.append(Quad(b0 + [bs[0], 0, 0], [0, 0, bs[2]], [0, bs[1], 0], btex))          # right
    return quads


def look_at(eye, target, up=(0, 1, 0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float)); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    # camera axes: x right, y down, z forward (OpenCV convention)
    R = np.stack([r, -u, f])
    t = -R @ eye
    return R, t


def render(quads, R, t):
    canvas = np.zeros((H, W, 3), np.uint8)
    order = sorted(quads, key=lambda q: -np.linalg.norm(R @ q.center() + t))
    for q in order:
        campts = [R @ p + t for p in q.p]
        if all(c[2] < 0.05 for c in campts):
            continue
        if any(c[2] < 0.05 for c in campts):
            continue  # skip near-plane-crossing quads (cheap clip)
        scr = []
        for c in campts:
            uvw = K @ c
            scr.append([uvw[0] / uvw[2], uvw[1] / uvw[2]])
        scr = np.array(scr, np.float32)
        if (scr[:, 0] < -W).all() or (scr[:, 0] > 2 * W).all() \
           or (scr[:, 1] < -H).all() or (scr[:, 1] > 2 * H).all():
            continue
        th, tw = q.tex.shape[:2]
        src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
        Hm = cv2.getPerspectiveTransform(src, scr)
        warped = cv2.warpPerspective(q.tex, Hm, (W, H))
        mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), Hm, (W, H))
        canvas[mask > 127] = warped[mask > 127]
    return canvas


def camera_path(name, n):
    """Yield (eye, target) pairs. 'main' sweeps the back/left of the room;
    'side' covers the right wall area (for update tests) with overlap."""
    for i in range(n):
        s = i / max(1, n - 1)
        if name == "main":
            ang = np.deg2rad(-35 + 95 * s)
            eye = np.array([2.0 + 1.2 * np.sin(ang * 1.2), 1.4, 3.4 - 0.9 * s])
            target = np.array([2.0 - 1.5 * np.sin(ang), 1.2, 0.4])
        elif name == "side":
            eye = np.array([1.6 + 0.9 * s, 1.4, 3.2 - 1.6 * s])
            target = np.array([2.2 + 1.8 * s, 1.1 + 0.1 * np.sin(6 * s), 0.8 + 2.6 * s])
        else:
            raise ValueError(name)
        yield eye, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--path", default="main", choices=["main", "side"])
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    quads = build_room()
    n = int(args.seconds * args.fps)
    with tempfile.TemporaryDirectory() as td:
        for i, (eye, target) in enumerate(camera_path(args.path, n)):
            R, t = look_at(eye, target)
            frame = render(quads, R, t)
            cv2.imwrite(f"{td}/f_{i:05d}.png", frame)
            if i % 60 == 0:
                print(f"rendered {i}/{n}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(args.fps), "-i", f"{td}/f_%05d.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(args.out)], check=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
