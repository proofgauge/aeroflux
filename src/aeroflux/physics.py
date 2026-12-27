"""First-principles 2D Lattice-Boltzmann (D2Q9) CFD wind tunnel solver.

Implements vectorized BGK collision, exact streaming, half-way bounce-back on
solid obstacles with momentum-exchange aerodynamic force integration (C_D, C_L,
L/D, Re, St), equilibrium velocity inflow, open zero-gradient outflow, and
semi-Lagrangian advected smoke-rake streamlines.

Coordinate convention:
    Array shape is (ny, nx) with Cartesian orientation:
    +x points right (downstream), +y points up (lift direction).
    Renderers flip vertically so y=0 appears at the bottom of the tunnel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

# D2Q9 discrete velocity set (cx, cy), weights, and bounce-back opposites
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int32)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int32)
WEIGHTS = np.array(
    [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36],
    dtype=np.float64,
)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int32)
CS2 = 1.0 / 3.0

GeometryKind = Literal[
    "cylinder",
    "naca2412",
    "naca0012",
    "race_wing",
    "wedge_vs_teardrop",
    "tandem_cylinders",
    "wedge",
    "teardrop",
]


@dataclass(frozen=True)
class GeometrySpec:
    """Declarative specification for a wind-tunnel obstacle geometry."""

    kind: GeometryKind
    ref_length: float
    center_x_frac: float = 0.25
    center_y_frac: float = 0.50
    aoa_deg: float = 0.0
    ground_effect: bool = False


@dataclass(frozen=True)
class AeroTelemetry:
    """Aerodynamic telemetry extracted from the LBM simulation."""

    reynolds: float
    cd: float
    cl: float
    ld_ratio: float
    strouhal: float | None
    mass_drift: float
    step: int
    u0: float
    tau: float
    ref_length: float
    secondary_cd: float | None = None
    strouhal_status: str = "insufficient_data"
    force_samples: int = 0
    sample_interval: int | None = None


def _lift_spectrum(
    lift: list[float], steps: list[int], length: float, u0: float
) -> tuple[float | None, str, int | None]:
    """Dominant dimensionless lift frequency, or why the record cannot support one."""
    if len(lift) != len(steps):
        return None, "missing_timestamps", None
    if len(steps) < 2:
        return None, "insufficient_data", None
    gaps = np.diff(steps)
    interval = int(gaps[0])
    if interval <= 0 or np.any(gaps != interval):
        return None, "irregular_sampling", None
    # A sampling rate that cannot cover the entire search band risks aliasing.
    if 0.5 * length / (interval * u0) <= 0.65:
        return None, "undersampled", interval
    n = len(lift)
    if n < 128 or n * interval * u0 * 0.65 / length < 3:
        return None, "insufficient_data", interval
    signal = np.asarray(lift, dtype=float)
    if not np.isfinite(signal).all():
        return None, "nonfinite", interval
    # Remove constant and linear startup trends before windowing.
    x = np.linspace(-1.0, 1.0, n)
    signal = signal - signal.mean()
    signal -= x * (x @ signal) / (x @ x)
    if signal.std() <= 1e-4:
        return None, "weak_signal", interval
    power = np.abs(np.fft.rfft(signal * np.hanning(n))) ** 2
    power[0] = 0
    k = int(np.argmax(power))
    if k < 3:
        return None, "insufficient_cycles", interval
    if k == len(power) - 1:
        return None, "out_of_band", interval
    if power[k - 1:k + 2].sum() < 0.5 * power.sum():
        return None, "broadband", interval
    # Parabolic interpolation of log-power reduces frequency-bin rounding bias.
    left, centre, right = np.log(np.maximum(power[k - 1:k + 2], 1e-300))
    curvature = left - 2 * centre + right
    offset = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    cycles = k + float(offset)
    st = cycles * length / (n * interval * u0)
    if cycles < 3:
        return None, "insufficient_cycles", interval
    if not 0.05 <= st <= 0.65:
        return None, "out_of_band", interval
    return float(st), "resolved", interval


def naca4_mask(
    nx: int,
    ny: int,
    code: str,
    cx: float,
    cy: float,
    chord: float,
    aoa_deg: float,
) -> np.ndarray:
    """Generate an exact 4-digit NACA airfoil solid mask on a (ny, nx) grid.

    Positive angle of attack tilts the leading edge upward (+y) and trailing
    edge downward (-y) so flow in +x generates positive lift (+y).
    """
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"Expected 4-digit NACA code, got {code!r}")

    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0

    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    # Pivot about quarter-chord point (cx, cy)
    dx = xx - cx
    dy = yy - cy

    # Rotate coordinates into airfoil body frame (airfoil pitched nose-up by +aoa)
    alpha = np.deg2rad(aoa_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)
    xb = (dx * ca - dy * sa) / chord + 0.25
    yb = (dx * sa + dy * ca) / chord

    in_chord = (xb >= 0.0) & (xb <= 1.0)
    xc = np.clip(xb, 0.0, 1.0)

    # Closed trailing-edge NACA thickness distribution
    yt = (
        5.0
        * t
        * (
            0.2969 * np.sqrt(xc)
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1036 * xc**4
        )
    )

    if m > 0.0 and p > 0.0:
        yc = np.where(
            xc < p,
            (m / p**2) * (2.0 * p * xc - xc**2),
            (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2),
        )
    else:
        yc = np.zeros_like(xc)

    mask = in_chord & (yb >= yc - yt) & (yb <= yc + yt)
    return mask


def cylinder_mask(nx: int, ny: int, cx: float, cy: float, radius: float) -> np.ndarray:
    """Circular cylinder solid mask."""
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2


def wedge_mask(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    length: float,
    height: float,
    aoa_deg: float = 0.0,
) -> np.ndarray:
    """Angular Cybertruck-inspired wedge silhouette with sharp apex & blunt transom."""
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    dx = xx - cx
    dy = yy - cy
    alpha = np.deg2rad(aoa_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)
    xb = (dx * ca - dy * sa) / length + 0.35
    yb = (dx * sa + dy * ca) / height

    in_x = (xb >= 0.0) & (xb <= 1.0)
    xc = np.clip(xb, 0.0, 1.0)

    # Flat underbody at -0.45, sharp nose rising to apex at x=0.45, sloped rear deck to blunt tail
    y_bot = np.full_like(xc, -0.45)
    y_top = np.where(
        xc < 0.45,
        -0.12 + (0.67 / 0.45) * xc,
        0.55 - (0.35 / 0.55) * (xc - 0.45),
    )
    return in_x & (yb >= y_bot) & (yb <= y_top)


def teardrop_mask(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    length: float,
    thickness: float,
    aoa_deg: float = 0.0,
) -> np.ndarray:
    """Streamlined teardrop body matching the wedge's frontal thickness."""
    thickness_ratio = max(0.08, min(0.45, thickness / max(length, 1.0)))
    t_code = int(round(thickness_ratio * 100))
    code = f"00{t_code:02d}"
    return naca4_mask(nx, ny, code, cx, cy, length, aoa_deg)


def build_geometry(
    nx: int,
    ny: int,
    spec: GeometrySpec,
    aoa_override: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Construct obstacle mask, reference length, and optional secondary mask.

    Returns:
        (solid_mask, ref_length, secondary_mask)
        where secondary_mask is used by dual-body comparisons (e.g. wedge vs teardrop).
    """
    aoa = spec.aoa_deg if aoa_override is None else aoa_override
    cx = nx * spec.center_x_frac
    cy = ny * spec.center_y_frac
    ref = float(spec.ref_length)

    if spec.kind == "cylinder":
        mask = cylinder_mask(nx, ny, cx, cy, ref * 0.5)
        return mask, ref, None

    if spec.kind in ("naca2412", "naca0012"):
        code = spec.kind[4:]
        mask = naca4_mask(nx, ny, code, cx, cy, ref, aoa)
        return mask, ref, None

    if spec.kind == "race_wing":
        # Inverted high-camber mainplane + slotted trailing flap near ground floor
        main_aoa = aoa
        # Invert camber by mirroring vertically around cy
        main_raw = naca4_mask(nx, ny, "4414", cx, cy, ref, -main_aoa)
        # Flip around cy so camber curves downward (downforce)
        main = _flip_around_y(main_raw, cy)
        flap_cx = cx + ref * 0.62
        flap_cy = cy + ref * 0.16
        flap_raw = naca4_mask(nx, ny, "4412", flap_cx, flap_cy, ref * 0.48, -(main_aoa - 14.0))
        flap = _flip_around_y(flap_raw, flap_cy)
        return (main | flap), ref, None

    if spec.kind == "wedge":
        mask = wedge_mask(nx, ny, cx, cy, ref * 2.2, ref, aoa)
        return mask, ref, None

    if spec.kind == "teardrop":
        mask = teardrop_mask(nx, ny, cx, cy, ref * 2.2, ref, aoa)
        return mask, ref, None

    if spec.kind == "wedge_vs_teardrop":
        # Upper channel: angular wedge; lower channel: streamlined teardrop of equal frontal height
        upper = wedge_mask(nx, ny, cx, ny * 0.72, ref * 2.2, ref, aoa)
        lower = teardrop_mask(nx, ny, cx, ny * 0.28, ref * 2.2, ref, aoa)
        return (upper | lower), ref, lower

    if spec.kind == "tandem_cylinders":
        r = ref * 0.5
        lead = cylinder_mask(nx, ny, cx, cy, r)
        trail = cylinder_mask(nx, ny, cx + ref * 3.4, cy, r)
        return (lead | trail), ref, trail

    raise ValueError(f"Unknown geometry kind: {spec.kind!r}")


def _flip_around_y(mask: np.ndarray, cy: float) -> np.ndarray:
    """Mirror a boolean mask vertically around y = cy."""
    ny = mask.shape[0]
    y_idx = np.arange(ny)
    src_y = np.rint(2.0 * cy - y_idx).astype(np.int32)
    valid = (src_y >= 0) & (src_y < ny)
    out = np.zeros_like(mask)
    out[valid] = mask[src_y[valid]]
    return out


def compute_equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """Compute D2Q9 equilibrium distribution f_eq with shape (9, ny, nx)."""
    u2 = ux * ux + uy * uy
    # Evaluate one direction at a time to avoid several full 9-plane tensors.
    out = np.empty((9, *rho.shape), dtype=np.result_type(rho, ux, uy, np.float64))
    for i in range(9):
        cu = CX[i] * ux + CY[i] * uy
        out[i] = WEIGHTS[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
    return out


class WindTunnel:
    """Vectorized 2D D2Q9 Lattice-Boltzmann virtual wind tunnel."""

    def __init__(
        self,
        nx: int = 320,
        ny: int = 128,
        u0: float = 0.09,
        reynolds: float = 180.0,
        geometry: GeometrySpec | None = None,
        aoa_override: float | None = None,
        enable_smoke: bool = True,
    ) -> None:
        if any(not isinstance(n, (int, np.integer)) for n in (nx, ny)) or nx < 9 or ny < 3:
            raise ValueError("Use integer grid dimensions with room for the inlet, body and outlet")
        self.nx = int(nx)
        self.ny = int(ny)
        if not 0.03 <= u0 <= 0.13:
            raise ValueError("Inflow velocity must be between 0.03 and 0.13")
        if not 20 <= reynolds < np.inf:
            raise ValueError("Reynolds number must be finite and at least 20")
        self.u0 = float(u0)
        self.reynolds = float(reynolds)
        self.geometry = geometry or GeometrySpec(kind="cylinder", ref_length=20.0)
        self.aoa_deg = self.geometry.aoa_deg if aoa_override is None else float(aoa_override)
        if not np.isfinite(self.aoa_deg) or not 0 < self.geometry.ref_length < np.inf:
            raise ValueError("Use a finite angle and positive finite reference length")
        self.enable_smoke = bool(enable_smoke)

        self.solid, self.ref_length, self.secondary_mask = build_geometry(
            self.nx, self.ny, self.geometry, aoa_override=self.aoa_deg
        )
        # Silently erasing or truncating a body would invalidate its reference
        # area and any force comparison, especially for a tandem cylinder.
        if (not self.solid.any() or self.solid[:, :4].any() or self.solid[:, -4:].any()
                or self.solid[[0, -1]].any()):
            raise ValueError("Keep the full body clear of the walls and four end columns")
        if self.secondary_mask is not None and (
            not self.secondary_mask.any() or not (self.solid & ~self.secondary_mask).any()
        ):
            raise ValueError("The grid must resolve both comparison bodies")
        # A free-slip tunnel floor is an idealized boundary, not a moving belt.

        # Kinematic viscosity and BGK relaxation time tau = 3*nu + 0.5
        nu = self.u0 * self.ref_length / self.reynolds
        self.tau = float(max(0.525, 3.0 * nu + 0.5))
        self.omega = 1.0 / self.tau
        self.effective_reynolds = float(self.u0 * self.ref_length / ((self.tau - 0.5) / 3.0))

        # Precompute fluid-to-solid boundary links for exact momentum-exchange forces
        self._primary_links = self._build_boundary_links(
            self.solid & (~self.secondary_mask if self.secondary_mask is not None else True)
            & (~self._floor_mask())
        )
        self._secondary_links = (
            self._build_boundary_links(self.secondary_mask)
            if self.secondary_mask is not None
            else None
        )

        # Reuse the force links for the actual reflection at the fluid node.
        self._wall_links = self._primary_links + (self._secondary_links or [])

        # Initialize macroscopic fields to uniform inflow with tiny transverse seed
        self.rho = np.ones((self.ny, self.nx), dtype=np.float64)
        self.ux = np.full((self.ny, self.nx), self.u0, dtype=np.float64)
        yy = np.linspace(-1.0, 1.0, self.ny)[:, None]
        xx = np.linspace(0.0, 1.0, self.nx)[None, :]
        # Localized antisymmetric perturbation triggers physical vortex shedding without distorting steady forces
        self.uy = 0.015 * self.u0 * np.sin(2.0 * np.pi * yy) * np.exp(-((xx - 0.28) / 0.10) ** 2)
        self.ux[self.solid] = 0.0
        self.uy[self.solid] = 0.0

        self.f = compute_equilibrium(self.rho, self.ux, self.uy)
        self.initial_mass = float(np.sum(self.rho[~self.solid]))
        self.step_count = 0

        # Aerodynamic force history for Strouhal frequency and time-averaged telemetry
        self.force_steps: list[int] = []
        self.cd_history: list[float] = []
        self.cl_history: list[float] = []
        self.secondary_cd_history: list[float] = []

        # Passive smoke-rake dye field
        self.smoke = np.zeros((self.ny, self.nx), dtype=np.float64)
        self._smoke_y_grid, self._smoke_x_grid = np.mgrid[0 : self.ny, 0 : self.nx].astype(np.float64)
        self._rake_profile = self._build_smoke_rake()

    def _floor_mask(self) -> np.ndarray:
        floor = np.zeros((self.ny, self.nx), dtype=bool)
        if self.geometry.ground_effect:
            floor[0, :] = True
        return floor

    def _build_smoke_rake(self) -> np.ndarray:
        """Build 11 evenly spaced horizontal smoke injection nozzles near the inlet."""
        profile = np.zeros(self.ny, dtype=np.float64)
        n_jets = 11
        positions = np.linspace(self.ny * 0.10, self.ny * 0.90, n_jets)
        y = np.arange(self.ny, dtype=np.float64)
        for pos in positions:
            profile += np.exp(-0.5 * ((y - pos) / 0.95) ** 2)
        return np.clip(profile, 0.0, 1.0)

    def _build_boundary_links(
        self, body_mask: np.ndarray
    ) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """Precompute (direction_i, fy, fx) fluid nodes adjacent to body_mask along c_i."""
        links: list[tuple[int, np.ndarray, np.ndarray]] = []
        fluid = ~self.solid
        for i in range(1, 9):
            # A fluid cell (y, x) streams into (y + cy, x + cx)
            shifted_body = np.roll(np.roll(body_mask, -int(CY[i]), axis=0), -int(CX[i]), axis=1)
            # Prevent wrap-around artifacts at domain edges
            if CX[i] == 1:
                shifted_body[:, -1] = False
            elif CX[i] == -1:
                shifted_body[:, 0] = False
            if CY[i] == 1:
                shifted_body[-1, :] = False
            elif CY[i] == -1:
                shifted_body[0, :] = False
            hit = fluid & shifted_body
            fy, fx = np.nonzero(hit)
            if fy.size > 0:
                links.append((i, fy, fx))
        return links

    def _measure_links_force(
        self, f_post: np.ndarray, links: list[tuple[int, np.ndarray, np.ndarray]]
    ) -> tuple[float, float]:
        """Exact momentum-exchange force (Fx, Fy) exerted by fluid on the obstacle."""
        fx_total = 0.0
        fy_total = 0.0
        for i, fy_idx, fx_idx in links:
            contrib = 2.0 * float(np.sum(f_post[i, fy_idx, fx_idx]))
            fx_total += float(CX[i]) * contrib
            fy_total += float(CY[i]) * contrib
        return fx_total, fy_total

    def step(self, n_steps: int = 1, record_every: int = 1) -> None:
        """Advance n_steps and sample forces on global multiples of record_every."""
        if not isinstance(record_every, (int, np.integer)) or record_every < 1:
            raise ValueError("record_every must be a positive integer")
        if not isinstance(n_steps, (int, np.integer)) or n_steps < 0:
            raise ValueError("n_steps must be a nonnegative integer")
        solid = self.solid
        u0 = self.u0
        q_dyn = 0.5 * 1.0 * u0 * u0 * self.ref_length

        for _ in range(n_steps):
            # 1. Macroscopic variables
            rho = np.sum(self.f, axis=0)
            rho = np.maximum(rho, 1e-6)
            ux = (
                self.f[1] - self.f[3] + self.f[5] - self.f[6] - self.f[7] + self.f[8]
            ) / rho
            uy = (
                self.f[2] - self.f[4] + self.f[5] + self.f[6] - self.f[7] - self.f[8]
            ) / rho
            ux[solid] = 0.0
            uy[solid] = 0.0

            # 2. BGK collision with Smagorinsky subgrid eddy-viscosity stabilization (Cs = 0.12)
            f_neq = compute_equilibrium(rho, ux, uy)
            np.subtract(self.f, f_neq, out=f_neq)
            # Non-equilibrium momentum flux tensor norm ||Pi^(1)||_F
            pxx = f_neq[1] + f_neq[3] + f_neq[5] + f_neq[6] + f_neq[7] + f_neq[8]
            pyy = f_neq[2] + f_neq[4] + f_neq[5] + f_neq[6] + f_neq[7] + f_neq[8]
            pxy = f_neq[5] - f_neq[6] + f_neq[7] - f_neq[8]
            pi_norm = np.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy)
            # Smagorinsky eddy relaxation time prevents sharp-corner blowup while preserving laminar Re
            tau_eff = 0.5 * (self.tau + np.sqrt(self.tau * self.tau + 18.0 * 0.0144 * pi_norm / rho))
            omega_eff = 1.0 / tau_eff
            np.multiply(f_neq, omega_eff, out=f_neq)
            f_post = np.subtract(self.f, f_neq, out=f_neq)

            # 3. Momentum-exchange aerodynamic force measurement on post-collision populations
            if (self.step_count + 1) % record_every == 0:
                self.force_steps.append(self.step_count + 1)
                fx_val, fy_val = self._measure_links_force(f_post, self._primary_links)
                self.cd_history.append(fx_val / q_dyn)
                self.cl_history.append(fy_val / q_dyn)
                if self._secondary_links is not None:
                    sfx, _ = self._measure_links_force(f_post, self._secondary_links)
                    self.secondary_cd_history.append(sfx / q_dyn)

            # 4. Streaming step
            f_stream = np.empty_like(f_post)
            f_stream[0] = f_post[0]
            for i in range(1, 9):
                f_stream[i] = np.roll(f_post[i], (CY[i], CX[i]), axis=(0, 1))

            # 5. Half-way bounce-back on solid obstacles
            # A fluid population heading into a wall returns in the opposite
            # direction at that SAME fluid node. Solid storage is inert.
            for i, y, x in self._wall_links:
                f_stream[OPP[i], y, x] = f_post[i, y, x]
            f_stream[:, solid] = self.f[:, solid]

            # 6. Top & bottom tunnel boundaries: free-slip specular reflection
            # Specular reflection reverses only normal momentum. Diagonals
            # still travel one column along the wall. Inlet/outlet rules
            # below fill populations entering through the corner columns.
            for y, normal, east, west, incident, incident_east, incident_west in (
                (0, 2, 5, 6, 4, 8, 7), (-1, 4, 8, 7, 2, 5, 6)
            ):
                f_stream[normal, y, :] = f_post[incident, y, :]
                f_stream[east, y, 1:] = f_post[incident_east, y, :-1]
                f_stream[west, y, :-1] = f_post[incident_west, y, 1:]

            # 7. Open zero-gradient outflow at east boundary (x = nx - 1)
            f_stream[3, :, -1] = f_stream[3, :, -2]
            f_stream[6, :, -1] = f_stream[6, :, -2]
            f_stream[7, :, -1] = f_stream[7, :, -2]

            # 8. Regularized equilibrium velocity inflow at west boundary (x = 0)
            col0 = f_stream[:, :, 0]
            rho_w = np.clip(
                (col0[0] + col0[2] + col0[4] + 2.0 * (col0[3] + col0[6] + col0[7])) / (1.0 - u0),
                0.85,
                1.15,
            )
            cu_in = CX[:, None] * u0
            f_stream[:, :, 0] = (
                WEIGHTS[:, None] * rho_w[None, :] * (1.0 + 3.0 * cu_in + 4.5 * cu_in * cu_in - 1.5 * u0 * u0)
            )

            self.f = f_stream
            self.step_count += 1

            # Advect passive smoke-rake streamlines every 2 steps for speed & crispness
            if self.enable_smoke and (self.step_count % 2 == 0):
                self._advect_smoke(ux, uy, dt=2.0)

        # Update cached macroscopic fields after batch
        self.rho = np.sum(self.f, axis=0)
        self.rho = np.maximum(self.rho, 1e-6)
        self.ux = (
            self.f[1] - self.f[3] + self.f[5] - self.f[6] - self.f[7] + self.f[8]
        ) / self.rho
        self.uy = (
            self.f[2] - self.f[4] + self.f[5] + self.f[6] - self.f[7] - self.f[8]
        ) / self.rho
        self.ux[solid] = 0.0
        self.uy[solid] = 0.0

    def _advect_smoke(self, ux: np.ndarray, uy: np.ndarray, dt: float = 2.0) -> None:
        """Semi-Lagrangian bilinear advection of passive smoke-rake ribbons."""
        # Inject continuous smoke ribbons near inlet
        self.smoke[:, 2:5] = self._rake_profile[:, None]

        # Backtrace positions
        ux_safe = np.nan_to_num(ux, nan=0.0, posinf=0.0, neginf=0.0)
        uy_safe = np.nan_to_num(uy, nan=0.0, posinf=0.0, neginf=0.0)
        bx = np.clip(self._smoke_x_grid - ux_safe * dt, 0.0, self.nx - 1.001)
        by = np.clip(self._smoke_y_grid - uy_safe * dt, 0.0, self.ny - 1.001)

        x0 = bx.astype(np.int32)
        y0 = by.astype(np.int32)
        tx = bx - x0
        ty = by - y0

        s = self.smoke
        adv = (
            (1.0 - tx) * (1.0 - ty) * s[y0, x0]
            + tx * (1.0 - ty) * s[y0, x0 + 1]
            + (1.0 - tx) * ty * s[y0 + 1, x0]
            + tx * ty * s[y0 + 1, x0 + 1]
        )
        # Gentle exponential fade prevents outlet accumulation
        adv *= 0.9985
        adv[self.solid] = 0.0
        self.smoke = adv

    def vorticity(self) -> np.ndarray:
        """Compute signed scalar vorticity curl(u) = d(uy)/dx - d(ux)/dy."""
        duy_dx = 0.5 * (np.roll(self.uy, -1, axis=1) - np.roll(self.uy, 1, axis=1))
        dux_dy = 0.5 * (np.roll(self.ux, -1, axis=0) - np.roll(self.ux, 1, axis=0))
        curl = duy_dx - dux_dy
        curl[:, 0] = 0.0
        curl[:, -1] = 0.0
        curl[0, :] = 0.0
        curl[-1, :] = 0.0
        curl[self.solid] = 0.0
        return curl

    def speed(self) -> np.ndarray:
        """Compute normalized velocity magnitude |u| / u0."""
        spd = np.hypot(self.ux, self.uy) / max(self.u0, 1e-6)
        spd[self.solid] = 0.0
        return spd

    def pressure_coeff(self) -> np.ndarray:
        """Compute pressure coefficient Cp = (p - p0) / (0.5 * rho0 * u0^2)."""
        p0 = CS2 * 1.0
        p = CS2 * self.rho
        q = 0.5 * self.u0 * self.u0
        cp = (p - p0) / max(q, 1e-9)
        cp[self.solid] = 0.0
        return cp

    def telemetry(self, window: int = 200) -> AeroTelemetry:
        """Compute time-averaged aerodynamic telemetry and Strouhal shedding number."""
        if window < 1:
            raise ValueError("Use a positive force averaging window")
        n_hist = len(self.cd_history)
        if n_hist == 0:
            cd_avg, cl_avg = 0.0, 0.0
        else:
            w = min(window, n_hist)
            cd_avg = float(np.mean(self.cd_history[-w:]))
            cl_avg = float(np.mean(self.cl_history[-w:]))

        ld = cl_avg / cd_avg if abs(cd_avg) > 1e-6 else 0.0

        strouhal, status, interval = _lift_spectrum(
            self.cl_history, self.force_steps, self.ref_length, self.u0
        )

        current_mass = float(np.sum(self.rho[~self.solid]))
        mass_drift = abs(current_mass - self.initial_mass) / max(self.initial_mass, 1e-9)

        sec_cd = None
        if self.secondary_cd_history:
            w2 = min(window, len(self.secondary_cd_history))
            sec_cd = float(np.mean(self.secondary_cd_history[-w2:]))

        return AeroTelemetry(
            reynolds=self.effective_reynolds,
            cd=cd_avg,
            cl=cl_avg,
            ld_ratio=ld,
            strouhal=strouhal,
            strouhal_status=status,
            force_samples=n_hist,
            sample_interval=interval,
            mass_drift=mass_drift,
            step=self.step_count,
            u0=self.u0,
            tau=self.tau,
            ref_length=self.ref_length,
            secondary_cd=sec_cd,
        )
