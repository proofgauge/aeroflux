"""aeroflux: CPU-only 2D Lattice-Boltzmann (D2Q9) virtual wind tunnel simulator."""

from aeroflux.physics import AeroTelemetry, GeometrySpec, WindTunnel, build_geometry
from aeroflux.presets import PRESETS, Preset, get_preset, list_presets

__all__ = [
    "AeroTelemetry",
    "GeometrySpec",
    "PRESETS",
    "Preset",
    "WindTunnel",
    "build_geometry",
    "get_preset",
    "list_presets",
]

__version__ = "1.0.0"
