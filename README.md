# reconstruct3d

Turn an ordinary RGB video of a physical space into an explorable, exportable,
measurable **3D Gaussian Splatting** scene — running **entirely locally on an
Apple Silicon Mac**. No cloud, no ARKit/LiDAR, no capture-time poses; just
decodable video frames.

```
video ──► frames ──► keyframes ──► COLMAP poses ──► 3DGS training ──► viewer
          (ffmpeg)   (blur/dedup)    (pycolmap)     (Brush, wgpu/Metal;   export
                                                     OpenSplat alt.)     measure
                                                                          update
```

## Requirements

- Apple Silicon Mac (developed/tested on an M1, 16 GB; 8 GB works with lower
  config caps), macOS 15+.
- Homebrew, Xcode Command Line Tools.
- Python 3.11 (the `.venv` here uses 3.11; open3d/pycolmap need ≤3.12).

## Setup

```bash
# 1. System deps
brew install ffmpeg cmake opencv

# 2. Python deps (into the project venv)
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 3. Fetch the Brush trainer (prebuilt, default backend)
./scripts/get_brush.sh

# 4. Optional: build the OpenSplat trainer (alternative backend)
./scripts/build_opensplat.sh
```

`build_opensplat.sh` clones [OpenSplat](https://github.com/pierotofy/OpenSplat)
(pinned to commit `9fb62fd`, which includes a Metal-sync fix that v1.1.4
lacks) into `vendor/`, and builds with `-DGPU_RUNTIME=MPS` using libtorch
from the venv's pip `torch` and Homebrew OpenCV. See "Assumptions &
deviations" for why torch is pinned to 2.3.1.

> **No full Xcode? Fine.** The Metal shader compiler (`xcrun metal`) only
> ships with full Xcode. The build skips ahead-of-time kernel compilation
> when it's missing — OpenSplat then compiles its Metal kernels at runtime
> from `vendor/OpenSplat/rasterizer/gsplat-metal/gsplat_metal.metal`
> (keep the `vendor/` checkout in place).

Everything below runs offline; network is only needed for the setup steps.

## Usage

```bash
alias r3d=".venv/bin/python -m reconstruct3d"

# Build a scene from one clip (1–2 min handheld video is the sweet spot)
r3d build my_room.mp4 --project projects/room

# Explore it (serves the offline WebGL viewer at http://127.0.0.1:8090)
r3d view projects/room

# Export
r3d export projects/room --format ply     # 3DGS splat, standard PLY
r3d export projects/room --format splat   # antimatter15 .splat (viewer format)
r3d export projects/room --format gltf    # approximate mesh (also: obj, glb)

# Extend the scene later with a second video of an adjacent area
r3d update projects/room hallway.mp4

# Crop peripheral/background noise (no retraining; --restore undoes)
r3d clean projects/room --crop-factor 0.25

# Non-UI scale calibration (the viewer has a UI flow, see below)
r3d scale projects/room --factor 0.023    # meters per scene unit
```

### Command reference

| command | what it does | notable flags |
|---|---|---|
| `build <video> --project <dir>` | full pipeline video → splat | `--config file.yaml` (config overrides), `--set key=value` (repeatable ad-hoc override), `--force` (re-run all stages) |
| `view <project>` | serve the offline viewer | `--port N` (default 8090), `--no-browser` |
| `export <project> --format F` | export assets | `F` ∈ `ply`, `splat` (→ `export/`), `gltf`, `glb`, `obj` (approx. mesh → `mesh/`); `--out path` |
| `update <project> <video>` | additive extension with a new clip | `--force` |
| `clean <project>` | crop peripheral noise, no retraining | `--crop-factor X` (smaller = tighter; default from config), `--restore` (undo) |
| `scale <project> --factor X` | set meters-per-scene-unit directly | (the viewer's Calibrate… flow is the usual path) |

Global flag: `-v/--verbose` prints debug logging and full tracebacks.

`build` is **resumable**: each stage (extract → select → pose → train) is
checkpointed in `stages.json` with a token derived from its inputs, so a
crash during training does not re-run COLMAP, and changing a stage's config
re-runs only the affected stages. Re-run the same command to continue.
`--force` rebuilds everything. Long-running trainers run under
`caffeinate -i` so the Mac won't idle-sleep mid-build (closing the lid
pauses the run; it resumes on wake).

### Config

Defaults live in `reconstruct3d/config.py` and are copied into each project
as `config.yaml`. Override at build time with a YAML file (`--config`) or
ad hoc (`--set trainer.opensplat.iterations=2000`). Memory-relevant knobs:

| key | default | meaning |
|---|---|---|
| `ingest.max_resolution` | 1280 | long-edge cap for extracted frames |
| `ingest.extract_fps` | 4.0 | candidate frame extraction rate (fps) |
| `ingest.jpeg_quality` | 95 | extracted frame JPEG quality |
| `frame_selector.target_keyframes` | 180 | keyframe budget |
| `frame_selector.min_keyframes` | 12 | never select fewer than this |
| `frame_selector.blur_relative_threshold` | 0.35 | reject frames below this × median sharpness |
| `frame_selector.blur_absolute_min` | 15.0 | absolute variance-of-Laplacian floor |
| `frame_selector.min_frame_difference` | 4.0 | dedup: min mean gray diff vs last kept frame |
| `pose.backend` | colmap | `PoseEstimator` implementation |
| `pose.colmap.camera_model` | OPENCV | COLMAP camera model |
| `pose.colmap.sequential_overlap` | 16 | video-order matching window |
| `pose.colmap.loop_stride` | 10 | every Nth frame becomes a loop-closure anchor |
| `trainer.backend` | brush | `brush` or `opensplat` (see below) |
| `trainer.crop_factor` | 0.5 | post-training periphery crop (× camera-bbox diagonal; 0 disables) |
| `trainer.brush.iterations` | 12000 | Brush training steps |
| `trainer.brush.max_resolution` | 1280 | Brush training resolution cap |
| `trainer.brush.max_gaussians` | 800000 | Brush splat-count cap |
| `trainer.brush.sh_degree` | 2 | spherical-harmonics degree |
| `trainer.opensplat.iterations` | 4000 | OpenSplat training steps |
| `trainer.opensplat.downscale_factor` | 2 | OpenSplat render downscale |
| `trainer.opensplat.max_gaussians` | 500000 | OpenSplat splat-count cap (post-hoc) |
| `trainer.opensplat.device` | mps | `mps` or `cpu` (cpu is slow but immune to the MPS NaN bug) |
| `mesh.poisson_depth` | 8 | mesh detail (raise → more RAM) |
| `mesh.min_opacity` | 0.3 | ignore fainter gaussians when meshing |
| `mesh.density_quantile` | 0.05 | trim weakly-supported mesh vertices |
| `viewer.port` | 8090 | viewer server port |

**Trainer backends.** Two `SplatTrainer` implementations ship, swappable with
`--set trainer.backend=brush` (no other change needed; both consume the same
COLMAP project and emit the same `.ply` in the same coordinate frame):

- **[Brush](https://github.com/ArthurBrussee/brush)** (Rust/wgpu) — the
  **default**: modern densification, trains at full resolution, and produced
  zero corrupted gaussians where OpenSplat lost 80 % of the model on the same
  data. Fetch the pinned prebuilt binary with `./scripts/get_brush.sh`.
  Slower per run (~12k steps) but dramatically better output.
- **OpenSplat** (C++/libtorch/MPS) — faster smoke-test option
  (`--set trainer.backend=opensplat`); its Metal backend sporadically
  corrupts gaussians (see Known quirks), which we mitigate but can't fully
  fix.

M1/8 GB advice: drop `max_resolution` to 960, `target_keyframes` to 120,
`max_gaussians` to 250000.

### Viewer, measurement, calibration

`r3d view <project>` serves a self-contained WebGL splat viewer (based on the
MIT-licensed [antimatter15/splat](https://github.com/antimatter15/splat),
vendored in `viewer/`). Drag to orbit, right-drag to pan, scroll to zoom,
WASD to fly. The **🎥 Camera path** button toggles an overlay of the
estimated camera trajectory (one color per capture, red dot = first frame)
— useful for judging how much of your video actually registered and whether
the estimated motion looks like the path you walked. `?campath=1` in the URL
enables it on load.

**URL parameters** (combinable): `?cam=N` starts the view at registered
camera N (in video order), `?campath=1` shows the camera path on load,
`?url=file.splat` loads a different splat served from the viewer directory.
You can also **drag & drop** a `.splat` or 3DGS `.ply` file onto the window
to view it.

**Measurement.** Click **📏 Measure**, then click two points in the scene.
Because the reconstruction is RGB-only, the scene has **no absolute scale** —
the banner stays orange ("uncalibrated — distances are relative scene units")
until you calibrate: measure a segment whose real length you know (a door,
a table edge), press **Calibrate…**, enter the length in meters. The scale
factor is stored in `manifest.json` and applies to all subsequent
measurements (banner turns green). Measurements are approximate by nature.

**Viewer server API** (used by the UI; available for scripting):

| endpoint | method | purpose |
|---|---|---|
| `/scene.splat` | GET | current scene in viewer format |
| `/api/manifest` | GET | project manifest (captures, provenance, scale) |
| `/api/cameras` | GET | registered poses + intrinsics (JSON) |
| `/api/scale` | POST | `{"scene_length": s, "real_length": r}` or `{"factor": f}` → persists calibration |

### Iterative update (v1: additive)

`r3d update <project> <new_video>`:

1. extracts/selects keyframes from the new clip,
2. registers them **into the existing COLMAP model** (shared feature matching
   + continued incremental mapping — same coordinate frame, so an existing
   scale calibration keeps applying). The new clip must overlap some
   already-filmed area to register;
3. trains a splat for the new capture only,
4. merges: all existing Gaussians are kept; new Gaussians are added only
   where they are not redundant with existing coverage.

Per-capture provenance (source video, keyframes, which Gaussian index ranges
in `splat/scene.ply` came from which capture) is recorded in `manifest.json`.
**Change detection/reconciliation of already-captured regions (moved
furniture etc.) is out of scope for v1** — overlapping regions keep existing
content.

## Project layout (SceneStore)

```
projects/room/
  config.yaml           config used for this project
  manifest.json         captures, provenance, scale calibration
  stages.json           stage checkpoints + timings
  frames/cap_001/       selected keyframes per capture
  colmap/database.db    COLMAP features/matches
  colmap/sparse/0/      cameras.bin images.bin points3D.bin (current model)
  colmap/cameras.json   poses+intrinsics as JSON
  splat/scene.ply       trained splat (canonical, COLMAP coordinate frame)
  splat/scene.splat     viewer format
  splat/captures/       per-capture splat contributions (provenance)
  mesh/                 exported approximate mesh (+ .APPROXIMATE.txt note)
  logs/                 per-stage logs (opensplat.log / brush.log, …)
  splat/scene.ply.preclean   backup written by `clean` (for --restore)
```

## Architecture

- `ingest.py` — ffmpeg decode → downscaled candidate JPEGs. No EXIF needed;
  gracefully continues when probing fails.
- `frame_selector.py` — variance-of-Laplacian blur rejection + frame-difference
  dedup + budget subsampling.
- `pose_estimator.py` — **`PoseEstimator` interface**; default
  `ColmapPoseEstimator` (pycolmap: SIFT → sequential + strided loop-closure
  matching → incremental mapping; `update` continues mapping from the existing
  model via `input_path`). Swap in a feed-forward backend (VGGT/π³-class on
  MPS) by implementing the interface and emitting the same COLMAP binary model.
- `splat_trainer.py` — **`SplatTrainer` interface**; `BrushTrainer`
  (default) and `OpenSplatTrainer`. Both consume a COLMAP project dir and
  emit `.ply` in the same coordinate frame; any COLMAP-ingesting trainer
  (e.g. msplat) can be added the same way and selected via `trainer.backend`.
- `scene_store.py` — project dir, manifest, stage checkpoints.
- `gaussians.py` — 3DGS PLY I/O, `.splat` conversion, merge/prune,
  outlier cleanup, camera-extent crop.
- `exporter.py` — splat export, Poisson mesh (open3d) → gltf/glb/obj,
  `clean` (periphery crop) implementation.
- `updater.py` — additive update flow described above.
- `pipeline.py` — build orchestration + stage checkpointing.
- `cli.py` / `config.py` — command-line interface and config defaults.
- `viewer_server.py` + `viewer/` — offline viewer + measurement/scale API.

Dev utilities in `scripts/`: `make_test_video.py` (synthetic textured-room
clips for testing without a camera), `shot.py` (headless-Chrome screenshot
via CDP with a real-time wait — plain `--screenshot` races the async splat
load), `get_brush.sh` / `build_opensplat.sh` (trainer provisioning).

Backends are selected by config (`pose.backend`, `trainer.backend`) — calling
code never changes.

## Assumptions & deviations from the brief

- **pycolmap instead of the COLMAP binary**: pip wheel, fully local, same
  engine; avoids a 23-dependency Homebrew install. Hidden behind the
  `PoseEstimator` interface.
- **CPU SIFT**: COLMAP GPU features need CUDA/OpenGL; on Apple Silicon
  pycolmap runs SIFT on CPU. ~180 keyframes ≈ a few minutes of matching.
- **Loop closure without a vocab tree**: COLMAP's vocab-tree loop detection
  needs a downloaded file; instead we match strided image pairs across the
  whole sequence (`pose.colmap.loop_stride`), which works well for a single
  continuous capture.
- **Version pins that matter**: OpenSplat is pinned past v1.1.4 to pick up
  upstream's Metal-sync fix (`26993ed`), and **torch is pinned to 2.3.1** —
  with newer libtorch (tested 2.12) OpenSplat's MPS rasterizer silently
  produces ~80–95 % NaN gaussians on M1. The build script also patches
  OpenSplat's CMake to skip AOT Metal compilation when full Xcode is absent,
  and patches `model.cpp` to **cull non-finite gaussians at every refinement
  step** — the MPS backend sporadically corrupts gaussians (upstream #198),
  and without the in-training cull the corpses consume densification
  capacity (on one real 2-min clip, 78 % of the final model was NaN).
  As a second line of defense the trainer saves periodic checkpoints and
  automatically falls back to the healthiest one if the final steps were
  corrupted; diverged stragglers are removed post-training either way.
- **Coordinate frame**: everything stays in the COLMAP frame, which is what
  makes calibration and update-merging consistent. Brush preserves it
  natively; OpenSplat needs `--keep-crs` (passed automatically).
- **Gaussian cap is enforced post-training** (keep most-opaque) because
  OpenSplat 1.1.4 has no max-splats flag; the training-time memory guards are
  resolution/downscale/iterations.
- **Update trains a delta splat then merges** rather than continuing
  optimization of the existing splat (OpenSplat cannot resume from a .ply).
  This satisfies "extend without full rebuild": existing Gaussians are
  untouched and only the new capture is trained. True joint continuation and
  change detection are future work.
- **Mesh is approximate** — Poisson over splat centers. Labeled as such in
  the export; meant for rough measurement/DCC import, not CAD.
- **torch is never imported** by the pipeline; it exists only to provide
  libtorch for OpenSplat (importing torch+pycolmap together crashes with a
  duplicate-libomp abort).

## Known quirks

- **Duplicate libomp**: pycolmap, opencv and open3d each bundle libomp; the
  CLI sets `KMP_DUPLICATE_LIB_OK=TRUE` defensively. Don't import torch in the
  pipeline process.
- If `update` says it cannot register the new video, the clip probably shares
  no view with the existing scene — refilm with a bridging pan through
  already-covered space.
- Reflective/textureless scenes are hard for SfM; the clip needs *some*
  texture and sideways camera motion (parallax). Pure rotation from a fixed
  point does not reconstruct.
- **Peripheral/background noise**: content far from the camera path is
  triangulated from tiny parallax angles (depth error grows with distance
  squared), so the periphery fills with high-uncertainty blobs. Builds crop
  automatically to the camera-path bounding box + `trainer.crop_factor` ×
  its diagonal (default 0.5). Re-crop anytime without retraining:
  `reconstruct3d clean <project> --crop-factor 0.25` (tighter) — undo with
  `--restore`. The trade-off: cropping removes real background too, leaving
  black void when looking outward.
- **Dynamic content (wind-blown foliage, people, water) violates the
  static-scene assumption** of both SfM and 3DGS and shows up as blur/mush.
  The literature addresses this with robust/transient-aware losses
  (RobustNeRF, SpotLessSplats, WildGaussians) — CUDA research code, not yet
  available for Metal, so it is noted as future work. Practical mitigations
  today: film on calm days, keep 2–3 m distance from vegetation, use the
  `brush` trainer, and mask out people/pets before training.

## Testing

Unit tests (fast, no COLMAP/training):

```bash
.venv/bin/python -m tests.test_units
```

### End-to-end without a camera

```bash
.venv/bin/python scripts/make_test_video.py testdata/room_main.mp4 --path main
.venv/bin/python scripts/make_test_video.py testdata/room_side.mp4 --path side
.venv/bin/python -m reconstruct3d build testdata/room_main.mp4 --project projects/room
.venv/bin/python -m reconstruct3d update projects/room testdata/room_side.mp4
.venv/bin/python -m reconstruct3d view projects/room
```

## For contributors

`HANDOFF.md` documents the project state for whoever works on the code next:
non-obvious decisions (trainer choice, version pins, coordinate-frame
invariants), the vendored-patch surface, and a verification recipe.

## Licenses

- `viewer/main.js` is adapted from antimatter15/splat (MIT,
  `viewer/LICENSE.antimatter15`).
- Brush (prebuilt binary under `vendor/brush/`, Apache-2.0) is invoked as an
  external binary.
- OpenSplat (vendored under `vendor/OpenSplat/`, AGPL-3.0) is invoked as an
  external binary.
