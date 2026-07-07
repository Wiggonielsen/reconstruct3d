#!/usr/bin/env bash
# Download the Brush gaussian-splat trainer (Rust/wgpu, Metal via wgpu).
# Prebuilt Apple Silicon binary from the pinned upstream release.
# https://github.com/ArthurBrussee/brush
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/vendor/brush"
VERSION="${BRUSH_VERSION:-v0.3.0}"
URL="https://github.com/ArthurBrussee/brush/releases/download/$VERSION/brush-app-aarch64-apple-darwin.tar.xz"

if [ -x "$DEST/brush-app-aarch64-apple-darwin/brush_app" ]; then
  echo "already present: $DEST/brush-app-aarch64-apple-darwin/brush_app"
  exit 0
fi

mkdir -p "$DEST"
curl -sL "$URL" -o "$DEST/brush.tar.xz"
curl -sL "$URL.sha256" -o "$DEST/brush.tar.xz.sha256" || true
if [ -s "$DEST/brush.tar.xz.sha256" ]; then
  (cd "$DEST" && shasum -a 256 -c <(awk '{print $1"  brush.tar.xz"}' brush.tar.xz.sha256))
fi
tar xf "$DEST/brush.tar.xz" -C "$DEST"
xattr -dr com.apple.quarantine "$DEST/brush-app-aarch64-apple-darwin" 2>/dev/null || true
echo "OK: $DEST/brush-app-aarch64-apple-darwin/brush_app"
