// reconstruct3d measurement + scale calibration overlay.
// Picks 3D points by casting a ray through the clicked pixel and selecting
// the best-supported splat center near the ray. Distances are shown in scene
// units until the project is calibrated (then in meters).
(function () {
    "use strict";

    const state = {
        mode: "nav",            // nav | measure
        picks: [],              // [{x,y,z}], max 2
        scale: null,            // meters per scene unit, null = uncalibrated
        view: null, proj: null, viewProj: null,
    };

    const svg = document.getElementById("overlay");
    const gMeasure = document.getElementById("g-measure");
    const gCams = document.getElementById("g-cams");
    const readout = document.getElementById("readout");
    const scaleBanner = document.getElementById("scale-banner");
    const btnMeasure = document.getElementById("btn-measure");
    const btnClear = document.getElementById("btn-clear");
    const btnCalibrate = document.getElementById("btn-calibrate");

    // ---- camera path overlay -------------------------------------------
    state.showCams = new URLSearchParams(location.search).has("campath");
    state.camPath = [];     // [{name, capture, center:[x,y,z]}] in video order
    fetch("/api/cameras").then(r => r.json()).then(cj => {
        const ims = (cj.images || []).slice()
            .sort((a, b) => a.name < b.name ? -1 : 1);
        state.camPath = ims.map(im => ({
            name: im.name,
            capture: im.name.includes("/") ? im.name.split("/")[0] : "cap",
            center: im.center,
        }));
    }).catch(() => {});

    const CAP_COLORS = ["#4fc3f7", "#ffb74d", "#aed581", "#f06292", "#ba68c8"];

    function drawCams() {
        if (!state.showCams || !state.viewProj || !state.camPath.length) {
            gCams.innerHTML = "";
            return;
        }
        const caps = [...new Set(state.camPath.map(c => c.capture))];
        let html = "";
        caps.forEach((cap, ci) => {
            const col = CAP_COLORS[ci % CAP_COLORS.length];
            const pts = state.camPath.filter(c => c.capture === cap)
                .map(c => ({ c, s: project({ x: c.center[0], y: c.center[1], z: c.center[2] }) }));
            const vis = pts.filter(p => p.s);
            if (!vis.length) return;
            // polyline segments (break where projection is behind the camera)
            let seg = [];
            const segs = [];
            for (const p of pts) {
                if (p.s) seg.push(p.s);
                else if (seg.length) { segs.push(seg); seg = []; }
            }
            if (seg.length) segs.push(seg);
            for (const sg of segs) {
                if (sg.length < 2) continue;
                html += `<polyline class="cam-path" style="stroke:${col}" points="` +
                    sg.map(q => q[0].toFixed(1) + "," + q[1].toFixed(1)).join(" ") + `"/>`;
            }
            pts.forEach((p, i) => {
                if (!p.s) return;
                const first = i === 0;
                html += `<circle class="cam-dot${first ? " first" : ""}" style="${first ? "" : `fill:${col}`}" cx="${p.s[0].toFixed(1)}" cy="${p.s[1].toFixed(1)}" r="${first ? 5 : 2.5}"/>`;
            });
            const lbl = pts.find(p => p.s);
            if (lbl) html += `<text class="cam-label" x="${lbl.s[0] + 8}" y="${lbl.s[1] - 8}">${cap} start</text>`;
        });
        gCams.innerHTML = html;
    }

    fetch("/api/manifest").then(r => r.json()).then(m => {
        if (m.scale && m.scale.calibrated) state.scale = m.scale.factor;
        updateScaleBanner();
    }).catch(() => {});

    function updateScaleBanner() {
        if (state.scale) {
            scaleBanner.textContent =
                `calibrated: 1 unit = ${state.scale.toFixed(4)} m`;
            scaleBanner.classList.add("calibrated");
        } else {
            scaleBanner.textContent =
                "⚠ uncalibrated — distances are relative scene units";
            scaleBanner.classList.remove("calibrated");
        }
    }

    function fmtDist(units) {
        return state.scale
            ? (units * state.scale >= 1
                ? (units * state.scale).toFixed(3) + " m"
                : (units * state.scale * 100).toFixed(1) + " cm")
            : units.toFixed(3) + " units";
    }

    // ---- picking ---------------------------------------------------------
    function invert4x4(a) { return invert4(a); }  // from main.js

    function transform4(m, v) { // column-major mat4 * vec4
        return [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
            m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
        ];
    }

    function pick(clientX, clientY) {
        if (!state.viewProj || !window.__r3dGetData) return null;
        const { data, bytes, rowLength } = window.__r3dGetData();
        const n = Math.floor(bytes / rowLength);
        if (!n) return null;
        const f32 = new Float32Array(data.buffer, 0, n * (rowLength / 4));

        const ndcX = (clientX / innerWidth) * 2 - 1;
        const ndcY = -((clientY / innerHeight) * 2 - 1);
        const inv = invert4x4(state.viewProj);
        if (!inv) return null;
        let p0 = transform4(inv, [ndcX, ndcY, -1, 1]);
        let p1 = transform4(inv, [ndcX, ndcY, 1, 1]);
        p0 = p0.map(v => v / p0[3]); p1 = p1.map(v => v / p1[3]);
        const o = [p0[0], p0[1], p0[2]];
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        const dl = Math.hypot(d[0], d[1], d[2]);
        d = [d[0] / dl, d[1] / dl, d[2] / dl];

        // Candidates: splat centers within a small angular cone of the ray.
        // Among them take a low-percentile depth (robust "first surface hit"
        // that tolerates a few floaters).
        const cand = [];
        const stride = rowLength / 4; // floats per row (pos comes first)
        for (let i = 0; i < n; i++) {
            const px = f32[i * stride], py = f32[i * stride + 1], pz = f32[i * stride + 2];
            const vx = px - o[0], vy = py - o[1], vz = pz - o[2];
            const t = vx * d[0] + vy * d[1] + vz * d[2];
            if (t <= 0.05) continue;
            const ex = vx - t * d[0], ey = vy - t * d[1], ez = vz - t * d[2];
            const perp2 = ex * ex + ey * ey + ez * ez;
            if (perp2 < (0.015 * t) * (0.015 * t)) cand.push([t, px, py, pz]);
        }
        if (!cand.length) return null;
        cand.sort((a, b) => a[0] - b[0]);
        const q = cand[Math.min(cand.length - 1, Math.max(2, Math.floor(cand.length * 0.05)))];
        return { x: q[1], y: q[2], z: q[3] };
    }

    // ---- overlay drawing ---------------------------------------------------
    function project(p) {
        const c = transform4(state.viewProj, [p.x, p.y, p.z, 1]);
        if (c[3] <= 0) return null;
        return [(c[0] / c[3] * 0.5 + 0.5) * innerWidth,
                (-c[1] / c[3] * 0.5 + 0.5) * innerHeight];
    }

    function segmentLength() {
        if (state.picks.length !== 2) return null;
        const [a, b] = state.picks;
        return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
    }

    function redraw() {
        let html = "";
        const pts = state.picks.map(project);
        pts.forEach((s, i) => {
            if (!s) return;
            html += `<circle cx="${s[0]}" cy="${s[1]}" r="6" class="marker"/>` +
                    `<circle cx="${s[0]}" cy="${s[1]}" r="2" class="marker-dot"/>`;
        });
        if (pts.length === 2 && pts[0] && pts[1]) {
            html += `<line x1="${pts[0][0]}" y1="${pts[0][1]}" x2="${pts[1][0]}" y2="${pts[1][1]}" class="measure-line"/>`;
            const mx = (pts[0][0] + pts[1][0]) / 2, my = (pts[0][1] + pts[1][1]) / 2;
            html += `<text x="${mx}" y="${my - 10}" class="measure-label">${fmtDist(segmentLength())}</text>`;
        }
        gMeasure.innerHTML = html;
    }

    function updateReadout() {
        const len = segmentLength();
        if (len == null) {
            readout.textContent = state.mode === "measure"
                ? `measure: click ${2 - state.picks.length} point${state.picks.length === 1 ? "" : "s"}`
                : "";
            btnCalibrate.disabled = true;
        } else {
            readout.textContent = "distance: " + fmtDist(len) +
                (state.scale ? "" : "  (uncalibrated)");
            btnCalibrate.disabled = false;
        }
    }

    // ---- events -----------------------------------------------------------
    window.__r3d = {
        onFrame(view, proj, viewProj) {
            state.view = view; state.proj = proj; state.viewProj = viewProj;
            if (state.picks.length) redraw();
            drawCams();
        },
    };

    if (state.showCams)
        document.getElementById("btn-campath").classList.add("active");
    document.getElementById("btn-campath").addEventListener("click", (e) => {
        state.showCams = !state.showCams;
        e.target.classList.toggle("active", state.showCams);
        if (!state.showCams) gCams.innerHTML = "";
    });

    btnMeasure.addEventListener("click", () => {
        state.mode = state.mode === "measure" ? "nav" : "measure";
        btnMeasure.classList.toggle("active", state.mode === "measure");
        document.body.classList.toggle("measuring", state.mode === "measure");
        updateReadout();
    });

    btnClear.addEventListener("click", () => {
        state.picks = [];
        gMeasure.innerHTML = "";
        updateReadout();
    });

    btnCalibrate.addEventListener("click", async () => {
        const len = segmentLength();
        if (len == null) return;
        const val = prompt(
            "Real-world length of the measured segment, in meters:");
        if (!val) return;
        const real = parseFloat(val.replace(",", "."));
        if (!(real > 0)) { alert("Enter a positive number (meters)."); return; }
        const res = await fetch("/api/scale", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                scene_length: len, real_length: real,
                points: state.picks,
            }),
        });
        const out = await res.json();
        if (out.ok) {
            state.scale = out.factor;
            updateScaleBanner(); updateReadout(); redraw();
        } else {
            alert("Calibration failed: " + (out.error || res.status));
        }
    });

    // Click-to-pick without breaking drag navigation: only a "still" click
    // (small movement between down and up) places a point.
    let downAt = null;
    window.addEventListener("pointerdown", (e) => {
        if (state.mode === "measure" && e.target.tagName === "CANVAS")
            downAt = [e.clientX, e.clientY];
    }, true);
    window.addEventListener("pointerup", (e) => {
        if (!downAt || state.mode !== "measure") { downAt = null; return; }
        const moved = Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]);
        downAt = null;
        if (moved > 4) return;
        const p = pick(e.clientX, e.clientY);
        if (!p) return;
        if (state.picks.length >= 2) state.picks = [];
        state.picks.push(p);
        redraw(); updateReadout();
    }, true);

    updateScaleBanner(); updateReadout();
})();
