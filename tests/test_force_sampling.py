"""Small independent reflection and frequency checks."""

import json

import numpy as np
import pytest

from aeroflux.cli import main
from aeroflux.physics import CX, CY, OPP, GeometrySpec, WindTunnel


def tunnel(kind="cylinder"):
    return WindTunnel(nx=120, ny=60, u0=0.08, reynolds=140,
                      geometry=GeometrySpec(kind=kind, ref_length=12), enable_smoke=False)


@pytest.mark.parametrize("kind", ["cylinder", "tandem_cylinders", "wedge_vs_teardrop"])
def test_equilibrium_population_is_reflected_on_same_fluid_node(kind):
    flow = tunnel(kind)
    # At initialization the collision is an identity. Discover links directly
    # from the mask instead of consulting the solver's force bookkeeping.
    before = flow.f.copy()
    flow.step()
    force = np.zeros(2)
    for i in range(1, 9):
        dx, dy = int(CX[i]), int(CY[i])
        hits = np.roll(flow.solid, (-dy, -dx), axis=(0, 1)) & ~flow.solid
        outgoing = before[i, hits]
        reflected = flow.f[OPP[i], hits]
        np.testing.assert_allclose(reflected, outgoing, atol=1e-14, rtol=0)
        force += np.array([dx, dy]) * (outgoing + reflected).sum()
    q = 0.5 * flow.u0**2 * flow.ref_length
    total_cd = flow.cd_history[-1] + (flow.secondary_cd_history or [0])[-1]
    assert total_cd * q == pytest.approx(force[0], abs=1e-12)
    if flow.secondary_mask is None:
        assert flow.cl_history[-1] * q == pytest.approx(force[1], abs=1e-12)


def test_batch_partition_does_not_resample_force():
    a, b = tunnel(), tunnel()
    a.step(17, record_every=4)
    for count in (3, 8, 2, 4):
        b.step(count, record_every=4)
    assert a.force_steps == b.force_steps == [4, 8, 12, 16]
    np.testing.assert_array_equal(a.f, b.f)
    assert a.telemetry() == b.telemetry()
    with pytest.raises(ValueError):
        a.step(1, record_every=0)


def tone(stride=1, st=0.2, steps=9000):
    flow = tunnel()
    t = np.arange(stride, steps + 1, stride)
    flow.force_steps = t.tolist()
    flow.step_count = steps
    flow.cd_history = [1.0] * len(t)
    flow.cl_history = (np.sin(2 * np.pi * st * flow.u0 * t / flow.ref_length) + t * 1e-5).tolist()
    return flow


@pytest.mark.parametrize("stride", [1, 4, 8, 17])
def test_known_frequency_is_independent_of_stride(stride):
    m = tone(stride=stride).telemetry()
    assert m.strouhal == pytest.approx(0.2, abs=0.0005)
    assert m.strouhal_status == "resolved"
    assert m.sample_interval == stride


def test_unresolved_signals_do_not_become_shedding_measurements():
    short = tone(steps=350)
    flat = tone()
    flat.cl_history = [0.4] * len(flat.force_steps)
    noise = tone()
    noise.cl_history = np.random.default_rng(2).normal(size=len(noise.force_steps)).tolist()
    mixed = tone()
    mixed.force_steps[-1] += 1
    for flow in (short, flat, noise, mixed, tone(stride=150), tone(st=1.1), tone(st=0.03)):
        assert flow.telemetry().strouhal is None
        assert flow.telemetry().strouhal_status != "resolved"


def test_cli_short_run_has_no_frequency(capsys):
    assert main(["measure", "karman-vortex", "--steps", "12", "--re", "420", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["strouhal"] is None and payload["strouhal_status"] == "insufficient_data"
    assert payload["requested_reynolds"] == 420 and payload["reynolds"] < 420
    assert payload["force_samples"] == 12


@pytest.mark.parametrize("flags", [["--steps", "0"], ["--u0", "0"], ["--re", "nan"]])
def test_cli_rejects_invalid_measurements(flags, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["measure", "karman-vortex", *flags, "--json"])
    assert exc.value.code == 2 and not capsys.readouterr().out
