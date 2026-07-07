# Handoff — reconstruct3d

_Last updated: 2026-07-07. State: working end-to-end; all acceptance criteria
from the original brief verified on this machine (M1 MacBook Pro, 16 GB,
macOS 15.7, Command Line Tools only — no full Xcode)._

## What this is

Local video → explorable/measurable 3D Gaussian Splatting scene, RGB-only,
fully on-device. `README.md` is the user manual and is current; this note is
for whoever works on the code next (human or agent).

## Current state

| area | status |
|---|---|
| `build` / `view` / `export` / `update` / `clean` / `scale` | working, tested |
| Viewer (measure, calibrate, camera-path overlay) | working; verified headless via `scripts/shot.py` |
| Unit tests | `​.venv/bin/python -m tests.test_units` — 7 passing |
| E2E test | synthetic room (`scripts/make_test_video.py`) + real 2-min garden clip (`IMG_4384.MOV`) |

Reference projects on disk (gitignored): `projects/room` (synthetic,
2 captures incl. an `update`), `projects/garden` (OpenSplat result, kept for
comparison), `projects/garden2` (current best: Brush, cropped at 0.25).

## The three decisions you must not silently revert

1. **Brush is the default trainer** (`vendor/brush/`, prebuilt v0.3.0 via
   `scripts/get_brush.sh`). On the real garden clip, OpenSplat/MPS lost ~80 %
   of its gaussians to a known Metal corruption bug
   ([OpenSplat #198](https://github.com/pierotofy/OpenSplat/issues/198)) and
   produced mush at every setting tried; Brush produced 0 corrupted gaussians
   and dramatically better geometry on identical input. Both live behind the
   `SplatTrainer` interface and emit PLYs in the same (COLMAP) coordinate
   frame — measurement/update work with either.
2. **torch is pinned to 2.3.1** (`requirements.txt`). It is used *only* as
   libtorch for the OpenSplat build. With torch 2.12, OpenSplat MPS NaNs
   80–95 % of the model. Never import torch inside the pipeline process —
   pycolmap + torch = duplicate-libomp abort. (The build script symlinks
   torch's bundled libomp to brew's; re-run it after any torch reinstall.)
3. **Everything stays in the COLMAP coordinate frame.** Scale calibration
   (manifest), update-merging, provenance ranges, and the viewer's camera
   overlay all assume it. Brush preserves it natively; OpenSplat gets
   `--keep-crs`. If you add a trainer, verify frame preservation the way
   BrushTrainer was verified (compare splat bbox vs sparse-point bbox).

## Vendored/patch surface

- `vendor/OpenSplat` @ upstream `9fb62fd` + two local patches, both applied
  idempotently by `scripts/build_opensplat.sh`: (a) CMake guard to skip AOT
  Metal compilation when full Xcode is absent (kernels then compile at
  runtime from the vendored source — don't delete `vendor/OpenSplat` after
  building); (b) `model.cpp` culls non-finite gaussians at every refinement.
- `vendor/brush` — unmodified prebuilt binary, Apache-2.0.
- `viewer/main.js` — antimatter15/splat (MIT) with marked patches: offline
  URL, initial pose from `/api/cameras`, `?cam=`/`?campath=` params, frame
  hook + buffer exposure for `measure.js`. `viewer/measure.js` and
  `index.html` are ours entirely.

## Known limitations (documented in README, deliberate v1 scope)

- Wind-blown vegetation → soft/ghosted geometry. Static-scene assumption.
  The literature fix (SpotLessSplats / WildGaussians-style robust losses) is
  CUDA-only research code today; noted as future work.
- `update` is additive only; no change detection/reconciliation.
- Mesh export is approximate (Poisson over splat centers), labeled as such.
- Periphery crop (`clean`) trades background for cleanliness; `--restore`
  undoes. Scene contraction would be the principled fix — needs trainer
  support that doesn't exist on Metal.
- pycolmap 4.1 API notes: `Database.open()` (no constructor),
  `deregister_frame` (rig/frame model), `extraction_options=` /
  `pairing_options=` kwargs, `incremental_mapping(..., input_path=)` is what
  `update` uses to extend the existing model.

## Sensible next steps (in rough value order)

1. **Sky/person masking before training** — small local segmentation model
   (ONNX on CPU) → COLMAP feature masks + Brush alpha masks. Biggest
   remaining win for outdoor scenes.
2. **Update flow on Brush** — works (backend-agnostic), but the redundancy
   merge radius (`updater._merge_splats`) was tuned when models were ~100k
   gaussians; revisit for 800k-gaussian models.
3. **Feed-forward pose backend** (VGGT/π³-class on MPS) behind
   `PoseEstimator` — for low-texture scenes where COLMAP fails.
4. **Change detection** in `update` (v2 scope in the brief).
5. Consider exposing `clean` in the viewer UI as a slider (crop factor →
   re-crop via API) instead of CLI-only.

## Verification recipe (what "working" means here)

```bash
.venv/bin/python -m tests.test_units                       # 7 pass, ~10 s
.venv/bin/python scripts/make_test_video.py testdata/room_main.mp4 --path main
.venv/bin/python -m reconstruct3d build testdata/room_main.mp4 --project projects/smoke \
    --set trainer.brush.iterations=1000                    # ~5 min total
.venv/bin/python -m reconstruct3d view projects/smoke --no-browser --port 8095 &
.venv/bin/python scripts/shot.py http://127.0.0.1:8095/ /tmp/smoke.png 20
# expect: recognizable room render, no NaN warnings in build log
```
