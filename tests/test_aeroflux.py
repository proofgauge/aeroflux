"""Comprehensive test suite for aeroflux D2Q9 CFD wind tunnel simulator."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aeroflux.cli import main as cli_main
from aeroflux.physics import (
    GeometrySpec,
    WindTunnel,
    build_geometry,
    compute_equilibrium,
    cylinder_mask,
    naca4_mask,
    teardrop_mask,
    wedge_mask,
)
from aeroflux.presets import PRESETS, get_preset, list_presets
from aeroflux.renderer import render_demo_gif, render_frame, render_proof_sheet, run_preset
from aeroflux.studio import create_studio_server, presets_payload, render_studio_payload


def test_presets_table_complete() -> None:
    expected = {
        "karman-vortex",
        "naca-cruise",
        "naca-stall",
        "race-downforce",
        "wedge-vs-teardrop",
        "tandem-drafting",
    }
    assert set(PRESETS.keys()) == expected
    assert len(list_presets()) == 6
    with pytest.raises(KeyError):
        get_preset("nonexistent-preset")


def test_naca4_geometry_validity() -> None:
    # Symmetric NACA 0012 at 0 deg AoA should be vertically symmetric around cy
    sym = naca4_mask(200, 100, "0012", cx=60.0, cy=50.0, chord=60.0, aoa_deg=0.0)
    assert sym.dtype == bool
    assert int(np.sum(sym)) > 150
    upper_count = int(np.sum(sym[51:, :]))
    lower_count = int(np.sum(sym[:50, :]))
    assert abs(upper_count - lower_count) <= 15

    # Cambered NACA 2412 at 0 deg AoA should have higher centroid y than NACA 0012
    cambered = naca4_mask(200, 100, "2412", cx=60.0, cy=50.0, chord=60.0, aoa_deg=0.0)
    ys_sym = np.nonzero(sym)[0]
    ys_cam = np.nonzero(cambered)[0]
    assert float(np.mean(ys_cam)) > float(np.mean(ys_sym))

    # Positive AoA tilts leading edge upward (+y) and trailing edge downward (-y)
    pitched = naca4_mask(200, 100, "0012", cx=60.0, cy=50.0, chord=60.0, aoa_deg=15.0)
    py, px = np.nonzero(pitched)
    leading_y = float(np.mean(py[px < 60]))
    trailing_y = float(np.mean(py[px > 75]))
    assert leading_y > trailing_y

    with pytest.raises(ValueError):
        naca4_mask(100, 60, "bad", cx=30.0, cy=30.0, chord=30.0, aoa_deg=0.0)


def test_other_geometries_nonempty() -> None:
    assert int(np.sum(cylinder_mask(120, 64, 30.0, 32.0, 8.0))) > 150
    assert int(np.sum(wedge_mask(160, 80, 45.0, 40.0, 36.0, 16.0))) > 150
    assert int(np.sum(teardrop_mask(160, 80, 45.0, 40.0, 36.0, 16.0))) > 150

    for kind in ("cylinder", "naca2412", "naca0012", "race_wing", "wedge_vs_teardrop", "tandem_cylinders"):
        mask, ref, _ = build_geometry(200, 96, GeometrySpec(kind=kind, ref_length=40.0))  # type: ignore[arg-type]
        assert ref == 40.0
        assert int(np.sum(mask)) > 100


def test_equilibrium_conserves_mass_and_momentum() -> None:
    rho = np.full((16, 24), 1.05)
    ux = np.full((16, 24), 0.08)
    uy = np.full((16, 24), -0.02)
    feq = compute_equilibrium(rho, ux, uy)
    assert np.allclose(np.sum(feq, axis=0), rho, atol=1e-12)
    mom_x = feq[1] - feq[3] + feq[5] - feq[6] - feq[7] + feq[8]
    mom_y = feq[2] - feq[4] + feq[5] + feq[6] - feq[7] - feq[8]
    assert np.allclose(mom_x, rho * ux, atol=1e-12)
    assert np.allclose(mom_y, rho * uy, atol=1e-12)


def test_cylinder_mass_conservation_and_positive_drag() -> None:
    tunnel = WindTunnel(
        nx=160,
        ny=64,
        u0=0.08,
        reynolds=140.0,
        geometry=GeometrySpec(kind="cylinder", ref_length=12.0, center_x_frac=0.25),
    )
    tunnel.step(300)
    t = tunnel.telemetry()
    assert np.all(np.isfinite(tunnel.rho))
    assert np.all(np.isfinite(tunnel.ux))
    assert t.mass_drift < 0.03
    assert t.cd > 0.3
    assert abs(t.cl) < t.cd


def test_naca2412_generates_positive_lift_and_drag() -> None:
    tunnel = WindTunnel(
        nx=200,
        ny=88,
        u0=0.09,
        reynolds=220.0,
        geometry=GeometrySpec(kind="naca2412", ref_length=42.0, center_x_frac=0.26, aoa_deg=6.0),
    )
    tunnel.step(350)
    t = tunnel.telemetry()
    assert t.cd > 0.05
    assert t.cl > 0.15
    assert t.ld_ratio > 0.5


def test_race_wing_generates_downforce() -> None:
    tunnel = WindTunnel(
        nx=200,
        ny=88,
        u0=0.09,
        reynolds=220.0,
        geometry=GeometrySpec(
            kind="race_wing",
            ref_length=38.0,
            center_x_frac=0.25,
            center_y_frac=0.30,
            aoa_deg=-9.0,
            ground_effect=True,
        ),
    )
    tunnel.step(320)
    t = tunnel.telemetry()
    assert t.cd > 0.05
    assert t.cl < -0.15


def test_wedge_has_higher_drag_than_teardrop() -> None:
    tunnel = WindTunnel(
        nx=200,
        ny=96,
        u0=0.09,
        reynolds=180.0,
        geometry=GeometrySpec(kind="wedge_vs_teardrop", ref_length=14.0, center_x_frac=0.24),
    )
    tunnel.step(350)
    t = tunnel.telemetry()
    assert t.secondary_cd is not None
    assert t.cd > t.secondary_cd


def test_renderer_colormaps_and_outputs(tmp_path: Path) -> None:
    preset = get_preset("karman-vortex")
    tunnel = run_preset(preset, steps_override=120)
    for cmap in ("vorticity", "speed", "pressure"):
        img = render_frame(tunnel, title="Test", colormap=cmap, smoke=True, width=480, height=240)  # type: ignore[arg-type]
        assert img.size == (480, 240)
        assert img.mode == "RGB"

    gif_path = render_demo_gif(
        tmp_path / "demo.gif",
        preset=preset,
        frames=6,
        steps_per_frame=8,
        warmup_steps=60,
        fps=10,
        width=240,
        height=135,
    )
    assert gif_path.exists()
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert im.size == (240, 135)

    sheet_path, telems = render_proof_sheet(tmp_path / "sheet.png", steps_scale=0.15)
    assert sheet_path.exists()
    assert len(telems) == 6
    with Image.open(sheet_path) as im:
        assert im.format == "PNG"
        assert im.width > 1200


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    assert "karman-vortex" in out
    assert "naca-cruise" in out

    assert cli_main(["measure", "karman-vortex", "--steps", "120", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["preset"] == "karman-vortex"
    assert data["cd"] > 0.0

    png_out = tmp_path / "out.png"
    assert (
        cli_main(
            [
                "render",
                "naca-cruise",
                "-o",
                str(png_out),
                "--steps",
                "100",
                "--colormap",
                "pressure",
                "--no-smoke",
            ]
        )
        == 0
    )
    assert png_out.exists()


def test_studio_api_and_server() -> None:
    plist = presets_payload()
    assert len(plist) == 6

    payload = render_studio_payload("naca-cruise", aoa=8.0, reynolds=220.0, colormap="speed", steps=120)
    assert payload["preset"] == "naca-cruise"
    assert len(payload["image_base64"]) > 1000
    assert payload["telemetry"]["cd"] > 0.0

    server = create_studio_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "aeroflux studio" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/presets") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data) == 6

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/render?preset=karman-vortex&steps=100&colormap=vorticity&smoke=1"
        ) as resp:
            assert resp.status == 200
            rendered = json.loads(resp.read().decode("utf-8"))
            assert rendered["preset"] == "karman-vortex"
            assert rendered["telemetry"]["cd"] > 0.0

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/render?preset=bad")
        with exc.value as response:
            assert response.code == 400
    finally:
        server.shutdown()
        server.server_close()
