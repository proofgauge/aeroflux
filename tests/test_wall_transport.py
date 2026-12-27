"""Independent checks of tangential streaming and geometry overrides."""

import json

import numpy as np
import pytest

from aeroflux.cli import main
from aeroflux.physics import GeometrySpec, WindTunnel, compute_equilibrium
from aeroflux.presets import get_preset


def test_specular_wall_preserves_tangential_travel():
    tunnel = WindTunnel(nx=100, ny=40, enable_smoke=False)
    # Equilibrium is unchanged by collision. A local density marker makes
    # a shift distinguishable from a reflection in place.
    tunnel.rho[[0, -1], 52] = 1.04
    before = compute_equilibrium(tunnel.rho, tunnel.ux, tunnel.uy)
    tunnel.f = before.copy()
    tunnel.step()
    for row, source, dest, dx in (
        (0, 4, 2, 0), (0, 8, 5, 1), (0, 7, 6, -1),
        (-1, 2, 4, 0), (-1, 5, 8, 1), (-1, 6, 7, -1),
    ):
        np.testing.assert_allclose(
            tunnel.f[dest, row, 52 + dx], before[source, row, 52], rtol=0, atol=1e-15
        )


def test_signed_angles_including_zero_change_the_main_element():
    p = get_preset("race-downforce")
    masks = [
        WindTunnel(nx=p.nx, ny=p.ny, geometry=p.geometry, aoa_override=a).solid
        for a in (-8, 0, 8)
    ]
    # Positive pitch raises the nose and lowers the aft chord.
    mid = int(p.geometry.center_x_frac * p.nx)
    for x, sign in [(mid - 8, 1), (mid + 16, -1)]:
        ys = [np.flatnonzero(mask[:, x]).mean() for mask in masks]
        assert np.all(sign * np.diff(ys) > 0)


def test_measure_includes_actual_angle(capsys):
    main(["measure", "race-downforce", "--aoa", "0", "--steps", "2", "--json"])
    assert json.loads(capsys.readouterr().out)["aoa_deg"] == 0


@pytest.mark.parametrize("spec", [
    GeometrySpec("cylinder", 12, center_x_frac=0.05),
    GeometrySpec("cylinder", 12, center_y_frac=0.95),
    GeometrySpec("tandem_cylinders", 26),
])
def test_do_not_measure_clipped_or_missing_bodies(spec):
    with pytest.raises(ValueError, match="body|bodies"):
        WindTunnel(nx=100, ny=48, geometry=spec)
