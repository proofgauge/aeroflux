# aeroflux

**CPU-only 2D Lattice-Boltzmann (D2Q9) virtual wind tunnel simulator** with real Navier-Stokes fluid dynamics vectorized in pure NumPy, momentum-exchange aerodynamic force measurement ($C_D$, $C_L$, $L/D$, $Re$, $St$), procedural NACA 4-digit airfoils, advected smoke-rake streamlines, and an interactive dark-mode local studio.

![aeroflux live vortex shedding demo](docs/demo.gif)

---

## Six Built-In Wind Tunnel Presets

![aeroflux 3x2 proof sheet](docs/proof-sheet.png)

| Preset | Geometry | Physics Highlight |
| --- | --- | --- |
| `karman-vortex` | Circular cylinder ($Re = 180$) | Alternating Kármán vortex street & Strouhal shedding |
| `naca-cruise` | NACA 2412 airfoil ($\alpha = +6^\circ$) | Attached laminar flow, positive circulation, high $L/D$ |
| `naca-stall` | NACA 2412 airfoil ($\alpha = +22^\circ$) | Deep stall with energetic upper-surface separation vortices |
| `race-downforce` | Dual-element inverted wing | Ground-effect Venturi suction generating strong downforce ($C_L < 0$) |
| `wedge-vs-teardrop` | Angular wedge vs streamlined teardrop | Side-by-side bluff-body vs streamlined wake & $C_D$ reduction |
| `tandem-drafting` | Dual cylinders in tandem | Slipstream drag shielding & wake-vortex resonance |

---

## First-Principles CFD Physics

`aeroflux` solves the incompressible 2D Navier-Stokes equations via the **D2Q9 Lattice-Boltzmann Method** with **BGK-Smagorinsky collision**, **exact streaming**, **half-way bounce-back** on solid obstacles, **regularized Zou-He velocity inflow**, and **zero-gradient open outflow**:

### 1. D2Q9 Equilibrium & BGK-LES Collision
$$f_i^{\mathrm{eq}}(\rho, \mathbf{u}) = w_i \rho \left(1 + 3(\mathbf{c}_i \cdot \mathbf{u}) + \frac{9}{2}(\mathbf{c}_i \cdot \mathbf{u})^2 - \frac{3}{2}|\mathbf{u}|^2\right)$$

$$f_i^*(\mathbf{x}, t) = f_i(\mathbf{x}, t) - \frac{1}{\tau_{\mathrm{eff}}} \left(f_i(\mathbf{x}, t) - f_i^{\mathrm{eq}}(\rho, \mathbf{u})\right), \qquad \nu = c_s^2 \left(\tau - \frac{1}{2}\right) = \frac{u_0 L_{\mathrm{ref}}}{Re}$$

A local Smagorinsky eddy-viscosity relaxation term $\tau_{\mathrm{eff}}$ based on the non-equilibrium momentum-flux tensor $\|\Pi^{(1)}\|_F$ stabilizes sharp trailing edges and angular bluff bodies without distorting laminar Reynolds numbers.

### 2. Momentum-Exchange Aerodynamic Forces
Across every fluid-to-solid boundary link $(\mathbf{x}_f \to \mathbf{x}_s = \mathbf{x}_f + \mathbf{c}_i)$, the exact momentum transferred from the fluid to the body per time step is:

$$\mathbf{F} = \sum_{\text{links}} 2\,\mathbf{c}_i\, f_i^*(\mathbf{x}_f)$$

yielding real-time nondimensional aerodynamic coefficients:

$$C_D = \frac{F_x}{\frac{1}{2}\rho_0 u_0^2 L_{\mathrm{ref}}}, \qquad C_L = \frac{F_y}{\frac{1}{2}\rho_0 u_0^2 L_{\mathrm{ref}}}, \qquad \frac{L}{D} = \frac{C_L}{C_D}, \qquad St = \frac{f_{\mathrm{shed}} L_{\mathrm{ref}}}{u_0}$$

### 3. Visualization & Smoke Rake
- **Signed Vorticity**: $\omega = \partial u_y / \partial x - \partial u_x / \partial y$ rendered in a luminous cyan/obsidian/amber colormap.
- **Velocity Magnitude**: $|\mathbf{u}| / u_0$.
- **Pressure Coefficient**: $C_p = (p - p_0) / (\frac{1}{2}\rho_0 u_0^2)$ with subtle isobar contours.
- **Advected Smoke Rake**: Passive dye ribbons continuously injected near the inlet and advected via semi-Lagrangian bilinear interpolation.

---

## Installation

```bash
pip install -e .
# With dev tools (pytest, ruff):
pip install -e ".[dev]"
```

---

## CLI Usage

```bash
# List all 6 presets
aeroflux list

# Measure aerodynamic telemetry (CL, CD, L/D, Re, St, mass drift)
aeroflux measure naca-cruise
aeroflux measure karman-vortex --json

# Render a custom wind-tunnel frame
aeroflux render naca-stall -o stall.png --aoa 22 --re 260 --colormap vorticity
aeroflux render naca-cruise -o pressure.png --colormap pressure --no-smoke

# Generate the 3x2 comparison proof sheet
aeroflux sheet -o docs/proof-sheet.png

# Generate an animated 480x270 vortex-shedding GIF
aeroflux demo -o docs/demo.gif --preset naca-stall

# Launch the interactive dark-mode local web studio
aeroflux studio --port 8765
```

---

## Architecture

Lean 5-module pure-Python package (`numpy` + `Pillow` only):

- `src/aeroflux/physics.py` — Vectorized D2Q9 LBM solver, NACA 4-digit & bluff-body geometry generators, momentum-exchange force integration, semi-Lagrangian smoke advection.
- `src/aeroflux/presets.py` — Declarative table of 6 wind-tunnel presets.
- `src/aeroflux/renderer.py` — Pure-NumPy scientific colormaps, telemetry HUD, 3x2 proof sheet, and GIF exporter.
- `src/aeroflux/cli.py` — Full CLI (`list`, `render`, `measure`, `sheet`, `demo`, `studio`).
- `src/aeroflux/studio.py` — Zero-dependency stdlib dark-mode interactive web UI.

---

## License

MIT — see [LICENSE](LICENSE).
