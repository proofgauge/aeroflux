"""Command-line interface for aeroflux."""

from __future__ import annotations

import argparse
import json
import sys

from aeroflux._output import PngOutput, check_output
from aeroflux.presets import PRESETS, get_preset, list_presets
from aeroflux.renderer import render_demo_gif, render_frame, render_proof_sheet, run_preset
from aeroflux.studio import serve_studio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aeroflux",
        description="CPU-only 2D Lattice-Boltzmann (D2Q9) virtual wind tunnel simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    sub.add_parser("list", help="List all 6 built-in wind-tunnel presets.")

    # render
    p_render = sub.add_parser("render", help="Render a single preset to a PNG image.")
    p_render.add_argument("preset", choices=list(PRESETS), help="Preset key.")
    p_render.add_argument("-o", "--output", default="aeroflux.png", help="Output PNG path.")
    p_render.add_argument("--aoa", type=float, default=None, help="Angle of attack override (deg).")
    p_render.add_argument("--re", type=float, default=None, help="Reynolds number override.")
    p_render.add_argument("--u0", type=float, default=None, help="Inflow lattice velocity (0.03-0.13).")
    p_render.add_argument("--steps", type=int, default=None, help="Simulation steps.")
    p_render.add_argument(
        "--colormap",
        choices=["vorticity", "speed", "pressure"],
        default=None,
        help="Visualization field colormap.",
    )
    p_render.add_argument(
        "--no-smoke",
        action="store_true",
        help="Disable advected smoke-rake streamlines.",
    )
    p_render.add_argument("--width", type=int, default=960, help="Output width in pixels.")
    p_render.add_argument("--height", type=int, default=440, help="Output height in pixels.")

    # measure
    p_measure = sub.add_parser("measure", help="Run CFD simulation and print aerodynamic telemetry.")
    p_measure.add_argument("preset", choices=list(PRESETS), help="Preset key.")
    p_measure.add_argument("--aoa", type=float, default=None, help="Angle of attack override (deg).")
    p_measure.add_argument("--re", type=float, default=None, help="Reynolds number override.")
    p_measure.add_argument("--u0", type=float, default=None, help="Inflow velocity override.")
    p_measure.add_argument("--steps", type=int, default=None, help="Simulation steps.")
    p_measure.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # sheet
    p_sheet = sub.add_parser("sheet", help="Render the 3x2 comparison proof sheet for all 6 presets.")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path.")
    p_sheet.add_argument(
        "--steps-scale",
        type=float,
        default=1.0,
        help="Scale factor for simulation steps per panel (default 1.0).",
    )

    # demo
    p_demo = sub.add_parser("demo", help="Render an animated 480x270 vortex-shedding demo GIF.")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path.")
    p_demo.add_argument("--preset", choices=list(PRESETS), default="karman-vortex", help="Preset key.")
    p_demo.add_argument("--frames", type=int, default=48, help="Number of GIF frames.")
    p_demo.add_argument("--fps", type=int, default=10, help="Frames per second.")
    p_demo.add_argument("--warmup", type=int, default=900, help="Warmup LBM steps before capture.")
    p_demo.add_argument("--steps-per-frame", type=int, default=24, help="LBM steps between frames.")

    # studio
    p_studio = sub.add_parser("studio", help="Launch the interactive dark-mode local web studio.")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port (default 8765).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:

    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:20s}  Re={p.reynolds:5.0f}  AoA={p.geometry.aoa_deg:+5.1f} deg  {p.title}")
        return 0

    if args.command == "render":
        output = PngOutput(args.output)
        preset = get_preset(args.preset)
        tunnel = run_preset(
            preset,
            aoa_override=args.aoa,
            re_override=args.re,
            u0_override=args.u0,
            steps_override=args.steps,
            smoke_override=not args.no_smoke,
        )
        cmap = args.colormap or preset.colormap
        img = render_frame(
            tunnel,
            title=preset.title,
            subtitle=f"Angle {tunnel.aoa_deg:+g} deg | Inflow {tunnel.u0:g}",
            colormap=cmap,
            smoke=not args.no_smoke,
            width=args.width,
            height=args.height,
        )
        out = output.save(img)
        telem = tunnel.telemetry()
        print(
            f"Saved {out} | Re={telem.reynolds:.1f} CL={telem.cl:+.3f} CD={telem.cd:.3f} L/D={telem.ld_ratio:+.2f}"
        )
        return 0

    if args.command == "measure":
        preset = get_preset(args.preset)
        tunnel = run_preset(
            preset,
            aoa_override=args.aoa,
            re_override=args.re,
            u0_override=args.u0,
            steps_override=args.steps,
            smoke_override=False,
        )
        t = tunnel.telemetry()
        payload = {
            "preset": preset.key,
            "reynolds": round(t.reynolds, 2),
            "cd": round(t.cd, 4),
            "cl": round(t.cl, 4),
            "ld_ratio": round(t.ld_ratio, 4),
            "strouhal": round(t.strouhal, 4) if t.strouhal is not None else None,
            "strouhal_status": t.strouhal_status,
            "force_samples": t.force_samples,
            "sample_interval": t.sample_interval,
            "aoa_deg": tunnel.aoa_deg,
            "requested_reynolds": tunnel.reynolds,
            "reference_length": t.ref_length,
            "mass_drift": round(t.mass_drift, 6),
            "steps": t.step,
            "u0": t.u0,
            "tau": round(t.tau, 4),
        }
        if t.secondary_cd is not None:
            payload["secondary_cd"] = round(t.secondary_cd, 4)

        if args.as_json:
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            print(f"Preset:      {preset.title} ({preset.key})")
            print(f"Reynolds:    {t.reynolds:.1f}")
            print(f"Drag (CD):   {t.cd:.4f}")
            if t.secondary_cd is not None:
                print(f"2nd CD:      {t.secondary_cd:.4f}")
            print(f"Lift (CL):   {t.cl:+.4f}")
            print(f"L/D Ratio:   {t.ld_ratio:+.3f}")
            st = f"{t.strouhal:.4f}" if t.strouhal is not None else f"n/a ({t.strouhal_status})"
            print(f"Strouhal:    {st}")
            print(f"Mass Drift:  {t.mass_drift:.6f}")
        return 0

    if args.command == "sheet":
        out, telems = render_proof_sheet(args.output, steps_scale=args.steps_scale)
        print(f"Saved proof sheet to {out} ({len(telems)} presets)")
        for key, t in telems.items():
            extra = f" CD2={t.secondary_cd:.2f}" if t.secondary_cd is not None else ""
            st = f"{t.strouhal:4.2f}" if t.strouhal is not None else "n/a"
            print(f"  {key:20s} Re={t.reynolds:5.0f} CL={t.cl:+6.2f} CD={t.cd:5.2f}{extra} St={st}")
        return 0

    if args.command == "demo":
        check_output(args.output, ".gif")
        preset = get_preset(args.preset)
        out = render_demo_gif(
            args.output,
            preset=preset,
            frames=args.frames,
            steps_per_frame=args.steps_per_frame,
            warmup_steps=args.warmup,
            fps=args.fps,
        )
        size_mb = out.stat().st_size / (1024 * 1024)
        print(f"Saved demo GIF to {out} ({size_mb:.2f} MB)")
        return 0

    if args.command == "studio":
        serve_studio(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
