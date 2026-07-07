"""CLI orchestrator.

  reconstruct3d build <video> --project <dir> [--config file.yaml] [--set k=v] [--force]
  reconstruct3d view <project> [--port N] [--no-browser]
  reconstruct3d export <project> --format ply|splat|gltf|glb|obj [--out path]
  reconstruct3d update <project> <new_video> [--force]
  reconstruct3d clean <project> [--crop-factor X] [--restore]
  reconstruct3d scale <project> --factor <m_per_unit>   (CLI fallback for calibration)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# pycolmap / cv2 / open3d each bundle libomp; allow duplicates (macOS).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _setup_logging(verbose: bool):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(name)-9s %(levelname).1s  %(message)s",
        datefmt="%H:%M:%S")


def _parse_overrides(pairs: list[str]) -> dict:
    """--set trainer.opensplat.iterations=2000 -> nested dict."""
    out: dict = {}
    for pair in pairs or []:
        key, _, val = pair.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        try:
            import yaml
            node[parts[-1]] = yaml.safe_load(val)
        except Exception:
            node[parts[-1]] = val
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reconstruct3d",
                                 description="Local video -> explorable 3D scene (Apple Silicon)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build a scene from one video")
    b.add_argument("video", type=Path)
    b.add_argument("--project", type=Path, required=True)
    b.add_argument("--config", type=Path, default=None)
    b.add_argument("--set", dest="overrides", action="append", metavar="K=V")
    b.add_argument("--force", action="store_true", help="re-run all stages")

    v = sub.add_parser("view", help="serve the offline viewer")
    v.add_argument("project", type=Path)
    v.add_argument("--port", type=int, default=None)
    v.add_argument("--no-browser", action="store_true")

    e = sub.add_parser("export", help="export splat or approximate mesh")
    e.add_argument("project", type=Path)
    e.add_argument("--format", required=True,
                   choices=["ply", "splat", "gltf", "glb", "obj"])
    e.add_argument("--out", type=Path, default=None)

    u = sub.add_parser("update", help="extend the scene with a new video")
    u.add_argument("project", type=Path)
    u.add_argument("new_video", type=Path)
    u.add_argument("--force", action="store_true")

    c = sub.add_parser("clean", help="crop peripheral/background noise from the scene")
    c.add_argument("project", type=Path)
    c.add_argument("--crop-factor", type=float, default=None,
                   help="keep gaussians within camera bbox + factor x diagonal "
                        "(default: trainer.crop_factor from project config); "
                        "smaller = tighter crop")
    c.add_argument("--restore", action="store_true",
                   help="undo: restore the scene from before the last clean")

    m = sub.add_parser("scale", help="set metric scale factor manually")
    m.add_argument("project", type=Path)
    m.add_argument("--factor", type=float, required=True,
                   help="meters per scene unit")

    args = ap.parse_args(argv)
    _setup_logging(args.verbose)

    try:
        if args.cmd == "build":
            from .pipeline import run_build
            store = run_build(args.project, args.video,
                              cfg_overrides=_parse_overrides(args.overrides),
                              config_file=args.config, force=args.force)
            print(f"\nDone. View it with:\n  reconstruct3d view {store.root}")
        elif args.cmd == "view":
            from .viewer_server import run_viewer
            run_viewer(args.project, port=args.port,
                       open_browser=not args.no_browser)
        elif args.cmd == "export":
            from .exporter import run_export
            out = run_export(args.project, args.format, args.out)
            print(f"Exported: {out}")
        elif args.cmd == "update":
            from .updater import run_update
            run_update(args.project, args.new_video, force=args.force)
            print("Update complete.")
        elif args.cmd == "clean":
            from .exporter import run_clean
            run_clean(args.project, crop_factor=args.crop_factor,
                      restore=args.restore)
        elif args.cmd == "scale":
            from .scene_store import SceneStore
            if not args.factor > 0:
                raise ValueError("--factor must be positive (meters per scene unit)")
            SceneStore.open(args.project).set_scale(args.factor)
            print(f"Scale set: 1 scene unit = {args.factor} m")
    except Exception as e:  # surface clean errors, not tracebacks, unless -v
        if args.verbose:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
