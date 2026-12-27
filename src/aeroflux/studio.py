"""Interactive dark-mode local web studio for aeroflux (stdlib HTTP server)."""

from __future__ import annotations

import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from aeroflux.presets import ColormapName, get_preset, list_presets
from aeroflux.renderer import render_frame, run_preset

STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>aeroflux studio — 2D Lattice-Boltzmann Wind Tunnel</title>
<style>
:root { color-scheme: dark; }
  :root {
    --bg: #070b14; --panel: #0f1626; --border: #23324d;
    --text: #e6eefc; --muted: #8ea4c8; --accent: #38d9ff; --amber: #ff9f43;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    display: flex; flex-direction: column;
  }
  header {
    padding: 14px 24px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
    background: #0a101d;
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  header span { color: var(--muted); font-size: 13px; font-family: ui-monospace, monospace; }
  main {
    display: grid; grid-template-columns: 310px 1fr; gap: 20px;
    padding: 20px 24px; flex: 1;
  }
  .controls {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px; display: flex; flex-direction: column; gap: 15px;
  }
  label { display: flex; flex-direction: column; gap: 6px; font-size: 13px; color: var(--muted); }
  label .row { display: flex; justify-content: space-between; color: var(--text); font-weight: 600; }
  select, input[type="range"] {
    width: 100%; background: #09101d; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px;
  }
  input[type="range"] { padding: 0; accent-color: var(--accent); }
  .toggle { flex-direction: row; align-items: center; justify-content: space-between; }
  button {
    background: linear-gradient(135deg, #0ea5e9, #38d9ff); color: #05101f;
    border: none; border-radius: 8px; padding: 11px 14px; font-weight: 700;
    cursor: pointer; font-size: 14px;
  }
  button:disabled { opacity: 0.6; cursor: wait; }
  .viewport {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; flex-direction: column; gap: 14px;
  }
  .metrics {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px;
  }
  .card {
    background: #0a101d; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px;
  }
  .card .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .card .v { font-size: 20px; font-weight: 700; font-family: ui-monospace, monospace; color: var(--accent); margin-top: 4px; }
  #frame { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #060912; }
  .status { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }

@media (max-width: 1100px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(min(138px, 100%), 1fr)); }
  .card { overflow-wrap: anywhere; }
  .row { flex-wrap: wrap; }
  .controls, .viewport { padding: 12px; }
}
</style>
</head>
<body>
<header>
  <h1>aeroflux studio</h1>
  <span>2D D2Q9 Lattice-Boltzmann Virtual Wind Tunnel</span>
</header>
<main>
  <aside class="controls">
    <label>
      <span class="row"><span>Preset</span></span>
      <select id="preset"></select>
    </label>
    <label>
      <span class="row"><span>Angle of Attack</span><span id="aoaVal">0 deg</span></span>
      <input id="aoa" type="range" min="-25" max="30" step="1" value="0" />
    </label>
    <label>
      <span class="row"><span>Reynolds Number</span><span id="reVal">180</span></span>
      <input id="re" type="range" min="60" max="420" step="10" value="180" />
    </label>
    <label>
      <span class="row"><span>Inflow Velocity (u0)</span><span id="u0Val">0.09</span></span>
      <input id="u0" type="range" min="0.05" max="0.12" step="0.005" value="0.09" />
    </label>
    <label>
      <span class="row"><span>Colormap</span></span>
      <select id="colormap">
        <option value="vorticity">Vorticity (Curl)</option>
        <option value="speed">Velocity Magnitude</option>
        <option value="pressure">Pressure Coefficient (Cp)</option>
      </select>
    </label>
    <label class="toggle">
      <span style="color:var(--text);font-weight:600;">Smoke Streamlines</span>
      <input id="smoke" type="checkbox" checked />
    </label>
    <button id="runBtn">Run Wind Tunnel</button>
    <div id="status" class="status">Ready</div>
  </aside>
  <section class="viewport">
    <div class="metrics">
      <div class="card"><div class="k">Reynolds</div><div class="v" id="mRe">-</div></div>
      <div class="card"><div class="k">Lift (CL)</div><div class="v" id="mCl">-</div></div>
      <div class="card"><div class="k">Drag (CD)</div><div class="v" id="mCd">-</div></div>
      <div class="card"><div class="k">L / D</div><div class="v" id="mLd">-</div></div>
      <div class="card"><div class="k">Strouhal (St)</div><div class="v" id="mSt">-</div></div>
    </div>
    <img id="frame" alt="Wind tunnel CFD render" />
  </section>
</main>
<script>
const presetsEl = document.getElementById("preset");
const aoaEl = document.getElementById("aoa");
const reEl = document.getElementById("re");
const u0El = document.getElementById("u0");
const cmapEl = document.getElementById("colormap");
const smokeEl = document.getElementById("smoke");
const runBtn = document.getElementById("runBtn");
const statusEl = document.getElementById("status");
let presetMap = {};

function syncLabels() {
  document.getElementById("aoaVal").textContent = aoaEl.value + " deg";
  document.getElementById("reVal").textContent = reEl.value;
  document.getElementById("u0Val").textContent = Number(u0El.value).toFixed(3);
}

async function renderTunnel() {
  runBtn.disabled = true;
  statusEl.textContent = "Solving D2Q9 Navier-Stokes...";
  const q = new URLSearchParams({
    preset: presetsEl.value,
    aoa: aoaEl.value,
    re: reEl.value,
    u0: u0El.value,
    colormap: cmapEl.value,
    smoke: smokeEl.checked ? "1" : "0",
    steps: "900"
  });
  const t0 = performance.now();
  const res = await fetch("/api/render?" + q.toString());
  const data = await res.json();
  document.getElementById("frame").src = "data:image/png;base64," + data.image_base64;
  document.getElementById("mRe").textContent = data.telemetry.reynolds.toFixed(0);
  document.getElementById("mCl").textContent = (data.telemetry.cl >= 0 ? "+" : "") + data.telemetry.cl.toFixed(2);
  document.getElementById("mCd").textContent = data.telemetry.cd.toFixed(2);
  document.getElementById("mLd").textContent = (data.telemetry.ld_ratio >= 0 ? "+" : "") + data.telemetry.ld_ratio.toFixed(2);
  const st = document.getElementById("mSt");
  st.textContent = data.telemetry.strouhal === null ? "n/a" : data.telemetry.strouhal.toFixed(3);
  st.title = data.telemetry.strouhal_status.replaceAll("_", " ");
  statusEl.textContent = "Solved in " + ((performance.now() - t0) / 1000).toFixed(2) + " s";
  runBtn.disabled = false;
}

presetsEl.addEventListener("change", () => {
  const p = presetMap[presetsEl.value];
  if (p) {
    aoaEl.value = p.aoa_deg;
    reEl.value = p.reynolds;
    u0El.value = p.u0;
    cmapEl.value = p.colormap;
    smokeEl.checked = p.smoke;
    syncLabels();
  }
  renderTunnel();
});
[aoaEl, reEl, u0El].forEach(el => el.addEventListener("input", syncLabels));
runBtn.addEventListener("click", renderTunnel);

fetch("/api/presets").then(r => r.json()).then(list => {
  for (const p of list) {
    presetMap[p.key] = p;
    const opt = document.createElement("option");
    opt.value = p.key;
    opt.textContent = p.title;
    presetsEl.appendChild(opt);
  }
  presetsEl.dispatchEvent(new Event("change"));
});
</script>
</body>
</html>
"""


def render_studio_payload(
    preset_key: str,
    aoa: float | None = None,
    reynolds: float | None = None,
    u0: float | None = None,
    colormap: ColormapName = "vorticity",
    smoke: bool = True,
    steps: int = 900,
) -> dict[str, Any]:
    """Run the CFD solver and encode the rendered frame + telemetry as JSON-serializable data."""
    preset = get_preset(preset_key)
    tunnel = run_preset(
        preset,
        aoa_override=aoa,
        re_override=reynolds,
        u0_override=u0,
        steps_override=max(100, min(steps, 3000)),
        smoke_override=smoke,
    )
    telem = tunnel.telemetry()
    img = render_frame(
        tunnel,
        title=preset.title,
        subtitle=f"Angle {tunnel.aoa_deg:+g} deg | Inflow {tunnel.u0:g}",
        colormap=colormap,
        smoke=smoke,
        width=960,
        height=440,
        telemetry=telem,
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "preset": preset.key,
        "image_base64": b64,
        "telemetry": {
            "reynolds": round(telem.reynolds, 2),
            "requested_reynolds": tunnel.reynolds,
            "aoa_deg": tunnel.aoa_deg,
            "secondary_cd": telem.secondary_cd,
            "cd": round(telem.cd, 4),
            "cl": round(telem.cl, 4),
            "ld_ratio": round(telem.ld_ratio, 4),
            "strouhal": round(telem.strouhal, 4) if telem.strouhal is not None else None,
            "strouhal_status": telem.strouhal_status,
            "force_samples": telem.force_samples,
            "sample_interval": telem.sample_interval,
            "mass_drift": round(telem.mass_drift, 6),
            "step": telem.step,
        },
    }


def presets_payload() -> list[dict[str, Any]]:
    """Return JSON-serializable preset metadata for the studio UI."""
    return [
        {
            "key": p.key,
            "title": p.title,
            "subtitle": p.subtitle,
            "description": p.description,
            "reynolds": p.reynolds,
            "u0": p.u0,
            "aoa_deg": p.geometry.aoa_deg,
            "colormap": p.colormap,
            "smoke": p.smoke,
        }
        for p in list_presets()
    ]


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP handler for aeroflux studio."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = STUDIO_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/presets":
            self._send_json(presets_payload())
            return

        if parsed.path == "/api/render":
            qs = parse_qs(parsed.query)
            try:
                preset_key = qs.get("preset", ["karman-vortex"])[0]
                aoa = float(qs["aoa"][0]) if "aoa" in qs else None
                re = float(qs["re"][0]) if "re" in qs else None
                u0 = float(qs["u0"][0]) if "u0" in qs else None
                cmap = qs.get("colormap", ["vorticity"])[0]
                if cmap not in ("vorticity", "speed", "pressure"):
                    cmap = "vorticity"
                smoke = qs.get("smoke", ["1"])[0] not in ("0", "false", "False")
                steps = int(qs.get("steps", ["900"])[0])
                payload = render_studio_payload(
                    preset_key=preset_key,
                    aoa=aoa,
                    reynolds=re,
                    u0=u0,
                    colormap=cmap,  # type: ignore[arg-type]
                    smoke=smoke,
                    steps=steps,
                )
                self._send_json(payload)
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port."""
    return ThreadingHTTPServer((host, port), StudioHandler)


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local aeroflux studio web server."""
    server = create_studio_server(host=host, port=port)
    print(f"aeroflux studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
