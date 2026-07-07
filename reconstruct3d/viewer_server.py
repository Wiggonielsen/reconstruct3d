"""Offline viewer server: static WebGL splat viewer + tiny project API.

Serves:
  /                  viewer app (viewer/ directory, fully offline)
  /scene.splat       current scene in viewer format
  /api/manifest      manifest.json (captures, provenance, scale state)
  /api/scale  POST   {"scene_length": s, "real_length": r} -> stores factor
  /api/scale  POST   {"factor": f}                         -> stores factor
"""
from __future__ import annotations

import json
import logging
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .scene_store import SceneStore

log = logging.getLogger("viewer")
VIEWER_DIR = Path(__file__).resolve().parent.parent / "viewer"


def make_handler(store: SceneStore):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

        def log_message(self, fmt, *args):
            log.debug(fmt, *args)

        def _send_json(self, obj, status=200):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/scene.splat":
                data = store.splat_viewer.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/api/manifest":
                self._send_json(store.read_manifest())
            elif self.path == "/api/cameras":
                cams_file = store.colmap_dir / "cameras.json"
                if cams_file.exists():
                    self._send_json(json.loads(cams_file.read_text()))
                else:
                    self._send_json({"cameras": {}, "images": []})
            else:
                super().do_GET()

        def do_POST(self):
            if self.path != "/api/scale":
                self._send_json({"error": "not found"}, 404)
                return
            n = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("expected a JSON object")
                if "factor" in payload:
                    factor = float(payload["factor"])
                    ref = payload.get("reference")
                else:
                    factor = float(payload["real_length"]) / float(payload["scene_length"])
                    ref = {"scene_length": payload["scene_length"],
                           "real_length": payload["real_length"],
                           "points": payload.get("points")}
                if not (factor > 0):
                    raise ValueError("factor must be positive")
            except (KeyError, TypeError, ValueError, ZeroDivisionError,
                    json.JSONDecodeError) as e:
                self._send_json({"error": str(e)}, 400)
                return
            store.set_scale(factor, reference=ref)
            log.info("Scale calibrated: 1 scene unit = %.4f m", factor)
            self._send_json({"ok": True, "factor": factor})

    return Handler


def run_viewer(project: Path, port: int | None = None, open_browser: bool = True):
    store = SceneStore.open(Path(project))
    if not store.splat_viewer.exists():
        raise RuntimeError("Project has no scene.splat yet; run `build` first.")
    cfg = store.load_config()
    port = port or int(cfg.get("viewer.port", 8090))
    # Threading matters: browsers hold several keep-alive connections;
    # a single-threaded server deadlocks the asset/API fetches.
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store))
    url = f"http://127.0.0.1:{port}/"
    log.info("Viewer at %s  (Ctrl-C to stop)", url)
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log.info("Viewer stopped")
