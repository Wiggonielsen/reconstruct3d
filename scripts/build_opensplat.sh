#!/usr/bin/env bash
# Build OpenSplat (3DGS trainer) with Metal/MPS support on Apple Silicon.
# - libtorch comes from the project venv's pip-installed torch
# - OpenCV from Homebrew
# - Works without full Xcode: skips AOT Metal kernel compilation when the
#   `metal` compiler is unavailable; OpenSplat compiles kernels at runtime.
# Produces vendor/OpenSplat/build/opensplat.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/vendor/OpenSplat"
VENV_PY="$ROOT/.venv/bin/python"
# Pinned past v1.1.4 for the Metal sync fix (26993ed) — v1.1.4 produces NaN
# gaussians on MPS — and for upstream torch::linalg_* compatibility.
PIN_COMMIT="${OPENSPLAT_COMMIT:-9fb62fd}"

command -v cmake >/dev/null || { echo "cmake missing: brew install cmake"; exit 1; }
[ -x "$VENV_PY" ] || { echo "venv missing: python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }

if [ ! -d "$VENDOR/.git" ]; then
  git clone https://github.com/pierotofy/OpenSplat "$VENDOR"
  (cd "$VENDOR" && git checkout --quiet "$PIN_COMMIT")
fi
cd "$VENDOR"

# --- patch 1: torch::linalg::* renamed to torch::linalg_* in current libtorch
sed -i '' -e 's/torch::linalg::vector_norm/torch::linalg_vector_norm/g' \
          -e 's/torch::linalg::inv/torch::linalg_inv/g' \
          -e 's/torch::linalg::norm/torch::linalg_norm/g' \
          model.cpp opensfm.cpp 2>/dev/null || true

# --- patch 1b: cull non-finite gaussians at every refinement step. The MPS
# backend sporadically corrupts gaussians (upstream #198); without this the
# corpses eat densification capacity and dominate the final model.
if ! grep -q "Culling.*non-finite" model.cpp; then
  "$VENV_PY" - << 'EOF'
from pathlib import Path
p = Path("model.cpp")
s = p.read_text()
old = """            torch::Tensor culls = (torch::sigmoid(opacities) < cullAlphaThresh).squeeze();
            if (splitsMask.numel()){
                culls |= splitsMask;
            }"""
new = old + """

            // reconstruct3d patch: the MPS backend can sporadically corrupt
            // gaussians (upstream issue #198). Cull non-finite gaussians at
            // every refinement so they don't consume densification capacity.
            {
                torch::Tensor nonFinite = ~torch::isfinite(means).all(-1)
                    | ~torch::isfinite(opacities).all(-1)
                    | ~torch::isfinite(scales).all(-1)
                    | ~torch::isfinite(quats).all(-1);
                int nf = torch::sum(nonFinite).item<int>();
                if (nf > 0){
                    std::cout << "Culling " << nf << " non-finite gaussians" << std::endl;
                    culls |= nonFinite;
                }
            }"""
assert old in s, "model.cpp cull anchor not found"
p.write_text(s.replace(old, new))
print("model.cpp: non-finite cull patch applied")
EOF
fi

# --- patch 2: make the AOT metallib step conditional on the Metal compiler
if ! grep -q "METAL_CC_MISSING" CMakeLists.txt; then
  "$VENV_PY" - << 'EOF'
from pathlib import Path
p = Path("CMakeLists.txt")
s = p.read_text()
anchor = "    add_custom_command("
guard = """    # reconstruct3d patch: skip AOT metallib build when the Metal compiler is
    # unavailable (Command Line Tools only). gsplat_metal.mm falls back to
    # compiling gsplat_metal.metal from source at runtime.
    execute_process(COMMAND xcrun -sdk macosx -f metal RESULT_VARIABLE METAL_CC_MISSING OUTPUT_QUIET ERROR_QUIET)
    if(NOT METAL_CC_MISSING EQUAL 0)
        message(WARNING "Metal compiler not found; relying on runtime shader compilation")
    endif()
    if(METAL_CC_MISSING EQUAL 0)
    add_custom_command("""
assert anchor in s
s = s.replace(anchor, guard, 1)
tail = """    add_custom_target(
        gsplat_metal ALL
        DEPENDS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/default.metallib
    )
endif()"""
assert tail in s
s = s.replace(tail, tail.replace("\nendif()", "\n    endif()\nendif()"), 1)
p.write_text(s)
print("CMakeLists.txt patched")
EOF
fi

TORCH_CMAKE_PATH="$("$VENV_PY" -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')"
OPENCV_PREFIX="$(brew --prefix opencv)"

mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DGPU_RUNTIME=MPS \
      -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PATH;$OPENCV_PREFIX" \
      ..
make -j"$(sysctl -n hw.ncpu)"

# --- patch 3: single OpenMP runtime. Homebrew OpenCV (via OpenBLAS) loads
# brew libomp while libtorch bundles its own copy -> two OpenMP runtimes in
# one process -> crashes. Point torch's copy at brew's so dyld loads one.
TORCH_LIB="$("$VENV_PY" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "lib")')"
BREW_OMP="$(brew --prefix libomp)/lib/libomp.dylib"
if [ -f "$BREW_OMP" ] && [ -f "$TORCH_LIB/libomp.dylib" ] && [ ! -L "$TORCH_LIB/libomp.dylib" ]; then
  mv "$TORCH_LIB/libomp.dylib" "$TORCH_LIB/libomp.dylib.orig"
  ln -s "$BREW_OMP" "$TORCH_LIB/libomp.dylib"
  echo "patched: torch libomp -> brew libomp (original kept as libomp.dylib.orig)"
fi

echo "OK: $VENDOR/build/opensplat"
