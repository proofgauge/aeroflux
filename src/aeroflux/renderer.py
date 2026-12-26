"""Museum-grade scientific renderer for aeroflux wind-tunnel fields, proof sheets, and GIFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aeroflux.physics import AeroTelemetry, WindTunnel
from aeroflux.presets import ColormapName, Preset, list_presets

_FONT_PATHS_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_PATHS_MONO = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def _load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_PATHS_MONO if mono else _FONT_PATHS_SANS
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _interpolate_lut(stops: list[tuple[float, tuple[int, int, int]]], n: int = 256) -> np.ndarray:
    """Build an (n, 3) uint8 RGB lookup table from normalized color stops."""
    xs = np.linspace(0.0, 1.0, n)
    stop_x = np.array([s[0] for s in stops], dtype=np.float64)
    stop_rgb = np.array([s[1] for s in stops], dtype=np.float64)
    lut = np.empty((n, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, stop_x, stop_rgb[:, c]), 0, 255).astype(np.uint8)
    return lut


# Precomputed scientific colormaps
LUT_VORTICITY = _interpolate_lut(
    [
        (0.00, (165, 245, 255)),  # luminous ice-cyan (strong CW)
        (0.18, (0, 185, 255)),    # electric cyan-blue
        (0.35, (18, 72, 175)),    # deep cobalt
        (0.50, (7, 11, 20)),      # obsidian zero vorticity
        (0.65, (158, 34, 98)),    # deep magenta-crimson
        (0.82, (255, 116, 46)),   # luminous amber-orange
        (1.00, (255, 240, 175)),  # bright gold-white (strong CCW)
    ]
)

LUT_SPEED = _interpolate_lut(
    [
        (0.00, (6, 9, 19)),
        (0.22, (16, 38, 92)),
        (0.48, (0, 138, 186)),
        (0.75, (64, 224, 208)),
        (0.92, (245, 220, 135)),
        (1.00, (255, 252, 238)),
    ]
)

LUT_PRESSURE = _interpolate_lut(
    [
        (0.00, (110, 225, 255)),
        (0.22, (0, 112, 245)),
        (0.45, (18, 30, 62)),
        (0.50, (9, 13, 22)),
        (0.58, (88, 28, 48)),
        (0.80, (245, 96, 46)),
        (1.00, (255, 232, 155)),
    ]
)


def _field_to_rgb(
    tunnel: WindTunnel,
    colormap: ColormapName = "vorticity",
    smoke: bool = True,
) -> np.ndarray:
    """Convert live CFD field into an (ny, nx, 3) uint8 RGB image (y flipped to image space)."""
    if colormap == "vorticity":
        curl = tunnel.vorticity()
        # Smooth arcsinh compression reveals both fine shear layers and strong vortex cores
        scale = max(float(np.percentile(np.abs(curl[~tunnel.solid]), 99.2)), 0.008)
        norm = 0.5 + 0.5 * np.tanh(1.85 * curl / scale)
        lut = LUT_VORTICITY
    elif colormap == "speed":
        spd = tunnel.speed()
        norm = np.clip(spd / 1.65, 0.0, 1.0)
        lut = LUT_SPEED
    elif colormap == "pressure":
        cp = tunnel.pressure_coeff()
        norm = 0.5 + 0.5 * np.tanh(0.85 * cp)
        lut = LUT_PRESSURE
    else:
        raise ValueError(f"Unknown colormap: {colormap!r}")

    idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    rgb = lut[idx].astype(np.float32)

    # Subtle pressure contour lines in pressure mode
    if colormap == "pressure":
        cp = tunnel.pressure_coeff()
        contour = np.abs(np.sin(cp * 6.0 * np.pi)) < 0.06
        contour &= ~tunnel.solid
        rgb[contour] = np.clip(rgb[contour] + 28.0, 0, 255)

    # Composite advected smoke-rake streamlines
    if smoke and tunnel.enable_smoke:
        s = np.clip(tunnel.smoke, 0.0, 1.0)
        # Subtle luminous silver-white filaments
        alpha = (0.34 * np.power(s, 0.85))[:, :, None]
        smoke_color = np.array([232.0, 244.0, 255.0], dtype=np.float32)
        rgb = rgb * (1.0 - alpha) + smoke_color * alpha

    # Crisp solid obstacle with metallic fill and luminous rim contour
    solid = tunnel.solid
    if np.any(solid):
        # Detect 1px interior edge of solid obstacle
        eroded = (
            solid
            & np.roll(solid, 1, axis=0)
            & np.roll(solid, -1, axis=0)
            & np.roll(solid, 1, axis=1)
            & np.roll(solid, -1, axis=1)
        )
        rim = solid & (~eroded)
        rgb[solid] = np.array([24.0, 31.0, 44.0], dtype=np.float32)
        rgb[rim] = np.array([216.0, 232.0, 255.0], dtype=np.float32)

    # Flip vertically so Cartesian +y (lift) points upward in image coordinates
    return np.clip(rgb[::-1, :, :], 0, 255).astype(np.uint8)


def render_frame(
    tunnel: WindTunnel,
    title: str = "aeroflux Wind Tunnel",
    subtitle: str = "",
    colormap: ColormapName = "vorticity",
    smoke: bool = True,
    width: int = 960,
    height: int = 440,
    compact: bool = False,
    telemetry: AeroTelemetry | None = None,
) -> Image.Image:
    """Render a publication-grade wind-tunnel frame with non-overlapping HUD header."""
    telem = telemetry or tunnel.telemetry()
    header_h = 46 if compact else 58
    footer_h = 22 if compact else 28
    flow_h = max(64, height - header_h - footer_h)

    canvas = Image.new("RGB", (width, height), (9, 13, 22))
    draw = ImageDraw.Draw(canvas)

    # Render flow viewport
    flow_rgb = _field_to_rgb(tunnel, colormap=colormap, smoke=smoke)
    flow_img = Image.fromarray(flow_rgb, mode="RGB").resize(
        (width, flow_h), resample=Image.Resampling.BICUBIC
    )
    canvas.paste(flow_img, (0, header_h))

    # Subtle framing borders
    draw.line([(0, header_h), (width, header_h)], fill=(38, 52, 76), width=1)
    draw.line([(0, header_h + flow_h), (width, header_h + flow_h)], fill=(38, 52, 76), width=1)

    # Header typography
    font_title = _load_font(14 if compact else 18, mono=False)
    font_sub = _load_font(10 if compact else 12, mono=False)
    font_mono = _load_font(11 if compact else 13, mono=True)
    font_tiny = _load_font(10 if compact else 11, mono=True)

    pad_x = 12 if compact else 16
    draw.text((pad_x, 6 if compact else 8), title, fill=(238, 244, 255), font=font_title)
    if subtitle:
        draw.text((pad_x, 25 if compact else 31), subtitle, fill=(138, 158, 188), font=font_sub)

    # Right-aligned telemetry pills (Re, CL, CD, L/D or St)
    if telem.secondary_cd is not None and tunnel.geometry.kind == "wedge_vs_teardrop":
        metrics = [
            f"Re {telem.reynolds:4.0f}",
            f"CDw {telem.cd:4.2f}",
            f"CDt {telem.secondary_cd:4.2f}",
        ]
    else:
        metrics = [
            f"Re {telem.reynolds:4.0f}",
            f"CL {telem.cl:+5.2f}",
            f"CD {telem.cd:5.2f}",
        ]
        if abs(telem.cl) > 0.12:
            metrics.append(f"L/D {telem.ld_ratio:+5.2f}")
        elif telem.strouhal is not None:
            metrics.append(f"St {telem.strouhal:4.2f}")

    pill_text = " | ".join(metrics) if compact else "  |  ".join(metrics)
    bbox = draw.textbbox((0, 0), pill_text, font=font_mono)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    px = max(pad_x + 180, width - tw - pad_x - 14)
    py = (header_h - th) // 2 - 2
    draw.rounded_rectangle(
        [px - 8, py - 4, px + tw + 8, py + th + 6],
        radius=6,
        fill=(18, 26, 42),
        outline=(52, 74, 108),
        width=1,
    )
    draw.text((px, py), pill_text, fill=(116, 224, 255), font=font_mono)

    # Footer bar with colorbar legend & step counter
    fy = header_h + flow_h
    bar_w = 110 if compact else 150
    bar_h = 8
    bx = pad_x
    by = fy + (footer_h - bar_h) // 2
    lut = {"vorticity": LUT_VORTICITY, "speed": LUT_SPEED, "pressure": LUT_PRESSURE}[colormap]
    bar_arr = np.repeat(lut[np.linspace(0, 255, bar_w).astype(np.int32)][None, :, :], bar_h, axis=0)
    canvas.paste(Image.fromarray(bar_arr, mode="RGB"), (bx, by))
    draw.rectangle([bx, by, bx + bar_w, by + bar_h], outline=(62, 78, 104), width=1)

    label_map = {
        "vorticity": "Vorticity (CW  <->  CCW)",
        "speed": "Speed |u| / u0 (0.0 -> 1.65)",
        "pressure": "Pressure Cp (Suction <-> Stagnation)",
    }
    draw.text(
        (bx + bar_w + 10, fy + (footer_h - 12) // 2),
        label_map[colormap],
        fill=(152, 168, 194),
        font=font_tiny,
    )

    right_note = f"D2Q9 LBM  {tunnel.nx}x{tunnel.ny}  step {telem.step}"
    rb = draw.textbbox((0, 0), right_note, font=font_tiny)
    draw.text(
        (width - (rb[2] - rb[0]) - pad_x, fy + (footer_h - 12) // 2),
        right_note,
        fill=(112, 130, 158),
        font=font_tiny,
    )

    return canvas


def run_preset(
    preset: Preset,
    aoa_override: float | None = None,
    re_override: float | None = None,
    u0_override: float | None = None,
    steps_override: int | None = None,
    smoke_override: bool | None = None,
) -> WindTunnel:
    """Instantiate and advance a WindTunnel for a given Preset."""
    tunnel = WindTunnel(
        nx=preset.nx,
        ny=preset.ny,
        u0=preset.u0 if u0_override is None else u0_override,
        reynolds=preset.reynolds if re_override is None else re_override,
        geometry=preset.geometry,
        aoa_override=aoa_override,
        enable_smoke=preset.smoke if smoke_override is None else smoke_override,
    )
    steps = preset.steps if steps_override is None else steps_override
    if steps < 1:
        raise ValueError("Use a positive number of simulation steps")
    tunnel.step(steps)
    return tunnel


def render_proof_sheet(
    output_path: str | Path,
    steps_scale: float = 1.0,
) -> tuple[Path, dict[str, AeroTelemetry]]:
    """Render the 3x2 comparison proof sheet covering all 6 presets."""
    presets = list_presets()
    panel_w, panel_h = 620, 316
    gap = 14
    margin = 18
    banner_h = 56
    cols, rows = 3, 2

    sheet_w = margin * 2 + cols * panel_w + (cols - 1) * gap
    sheet_h = banner_h + margin + rows * panel_h + (rows - 1) * gap + margin

    sheet = Image.new("RGB", (sheet_w, sheet_h), (6, 9, 16))
    draw = ImageDraw.Draw(sheet)

    font_banner = _load_font(22, mono=False)
    font_meta = _load_font(13, mono=True)
    draw.text(
        (margin, 14),
        "aeroflux v1.0.0 — 2D Lattice-Boltzmann (D2Q9) Virtual Wind Tunnel",
        fill=(242, 247, 255),
        font=font_banner,
    )
    meta = "Pure NumPy D2Q9 BGK-LES | Momentum-Exchange CL/CD | Equilibrium Inflow | Smoke Rake"
    mb = draw.textbbox((0, 0), meta, font=font_meta)
    draw.text(
        (sheet_w - (mb[2] - mb[0]) - margin, 20),
        meta,
        fill=(124, 152, 188),
        font=font_meta,
    )
    draw.line([(margin, banner_h - 4), (sheet_w - margin, banner_h - 4)], fill=(38, 52, 76), width=1)

    telemetries: dict[str, AeroTelemetry] = {}
    for idx, preset in enumerate(presets):
        steps = max(200, int(round(preset.steps * steps_scale)))
        tunnel = run_preset(preset, steps_override=steps)
        telem = tunnel.telemetry()
        telemetries[preset.key] = telem
        panel = render_frame(
            tunnel,
            title=preset.title,
            subtitle=preset.subtitle,
            colormap=preset.colormap,
            smoke=preset.smoke,
            width=panel_w,
            height=panel_h,
            compact=True,
            telemetry=telem,
        )
        r = idx // cols
        c = idx % cols
        x = margin + c * (panel_w + gap)
        y = banner_h + margin // 2 + r * (panel_h + gap)
        sheet.paste(panel, (x, y))
        draw.rectangle([x, y, x + panel_w - 1, y + panel_h - 1], outline=(46, 64, 92), width=1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out, telemetries


def render_demo_gif(
    output_path: str | Path,
    preset: Preset,
    frames: int = 48,
    steps_per_frame: int = 24,
    warmup_steps: int = 900,
    fps: int = 10,
    width: int = 480,
    height: int = 270,
) -> Path:
    """Render a compact 480x270 live vortex-shedding animated GIF (< 8 MB)."""
    tunnel = WindTunnel(
        nx=preset.nx,
        ny=preset.ny,
        u0=preset.u0,
        reynolds=preset.reynolds,
        geometry=preset.geometry,
        enable_smoke=preset.smoke,
    )
    tunnel.step(warmup_steps)

    pil_frames: list[Image.Image] = []
    for _ in range(frames):
        tunnel.step(steps_per_frame)
        frame = render_frame(
            tunnel,
            title=preset.title,
            subtitle=preset.subtitle,
            colormap=preset.colormap,
            smoke=preset.smoke,
            width=width,
            height=height,
            compact=True,
        )
        pil_frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=192))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(fps, 1)))
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out
