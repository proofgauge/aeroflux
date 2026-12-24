"""Declarative preset table for aeroflux's 6 signature wind-tunnel experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from aeroflux.physics import GeometrySpec

ColormapName = Literal["vorticity", "speed", "pressure"]


@dataclass(frozen=True)
class Preset:
    """Declarative wind-tunnel experiment configuration."""

    key: str
    title: str
    subtitle: str
    description: str
    geometry: GeometrySpec
    reynolds: float
    u0: float = 0.10
    steps: int = 2600
    colormap: ColormapName = "vorticity"
    smoke: bool = True
    nx: int = 280
    ny: int = 104


PRESETS: dict[str, Preset] = {
    "karman-vortex": Preset(
        key="karman-vortex",
        title="Karman Vortex Street",
        subtitle="Cylinder | Re = 180",
        description="Classic alternating vortex shedding behind a circular cylinder at Re ~ 180.",
        geometry=GeometrySpec(
            kind="cylinder",
            ref_length=18.0,
            center_x_frac=0.20,
            center_y_frac=0.515,
            aoa_deg=0.0,
        ),
        reynolds=180.0,
        u0=0.10,
        steps=3200,
        colormap="vorticity",
        smoke=True,
    ),
    "naca-cruise": Preset(
        key="naca-cruise",
        title="NACA 2412 Cruise",
        subtitle="Airfoil +6 deg | High L/D",
        description="Cambered NACA 2412 airfoil at 6 deg angle of attack with crisp attached flow and high lift-to-drag.",
        geometry=GeometrySpec(
            kind="naca2412",
            ref_length=52.0,
            center_x_frac=0.24,
            center_y_frac=0.50,
            aoa_deg=6.0,
        ),
        reynolds=260.0,
        u0=0.095,
        steps=2200,
        colormap="vorticity",
        smoke=True,
    ),
    "naca-stall": Preset(
        key="naca-stall",
        title="NACA 2412 Deep Stall",
        subtitle="Airfoil +22 deg | Stall",
        description="NACA 2412 pitched to 22 deg deep stall, shedding energetic separation vortices off the upper surface.",
        geometry=GeometrySpec(
            kind="naca2412",
            ref_length=48.0,
            center_x_frac=0.23,
            center_y_frac=0.52,
            aoa_deg=22.0,
        ),
        reynolds=260.0,
        u0=0.095,
        steps=2800,
        colormap="vorticity",
        smoke=True,
    ),
    "race-downforce": Preset(
        key="race-downforce",
        title="Ground-Effect Race Wing",
        subtitle="Dual-Element Wing | Downforce",
        description="Dual-element F1-style inverted wing in ground effect generating strong negative lift (downforce).",
        geometry=GeometrySpec(
            kind="race_wing",
            ref_length=44.0,
            center_x_frac=0.23,
            center_y_frac=0.28,
            aoa_deg=-8.0,
            ground_effect=True,
        ),
        reynolds=260.0,
        u0=0.095,
        steps=2600,
        colormap="vorticity",
        smoke=True,
    ),
    "wedge-vs-teardrop": Preset(
        key="wedge-vs-teardrop",
        title="Wedge vs Teardrop",
        subtitle="Angular Bluff vs Streamlined",
        description="Side-by-side wind tunnel comparing an angular Cybertruck-style wedge against a streamlined teardrop.",
        geometry=GeometrySpec(
            kind="wedge_vs_teardrop",
            ref_length=14.0,
            center_x_frac=0.21,
            center_y_frac=0.50,
            aoa_deg=0.0,
        ),
        reynolds=160.0,
        u0=0.075,
        steps=2400,
        colormap="vorticity",
        smoke=True,
    ),
    "tandem-drafting": Preset(
        key="tandem-drafting",
        title="Tandem Slipstream Drafting",
        subtitle="Dual Cylinders | Wake Draft",
        description="Two bodies in tandem showing slipstream drag shielding and wake-vortex resonance.",
        geometry=GeometrySpec(
            kind="tandem_cylinders",
            ref_length=16.0,
            center_x_frac=0.17,
            center_y_frac=0.515,
            aoa_deg=0.0,
        ),
        reynolds=180.0,
        u0=0.095,
        steps=3000,
        colormap="vorticity",
        smoke=True,
    ),
}


def get_preset(name: str) -> Preset:
    """Return a preset by key, raising KeyError with valid options if unknown."""
    if name not in PRESETS:
        valid = ", ".join(PRESETS)
        raise KeyError(f"Unknown preset {name!r}. Valid presets: {valid}")
    return PRESETS[name]


def list_presets() -> list[Preset]:
    """Return all 6 presets in display order."""
    return list(PRESETS.values())
