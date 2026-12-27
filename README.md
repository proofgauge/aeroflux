# aeroflux

**CPU-only 2D Lattice-Boltzmann (D2Q9) virtual wind tunnel simulator** with flow dynamics vectorized in NumPy, momentum-exchange aerodynamic force measurement ($C_D$, $C_L$, $L/D$, $Re$, $St$), procedural NACA 4-digit airfoils, advected smoke-rake streamlines, and an interactive dark-mode local studio.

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

`aeroflux` models low-Mach, weakly compressible flow via the **D2Q9 Lattice-Boltzmann Method** with **BGK-Smagorinsky collision**, **exact streaming**, **half-way bounce-back** on solid obstacles, **equilibrium inflow with a density estimate**, and **zero-gradient open outflow**:

### 1. D2Q9 Equilibrium & BGK-LES Collision
$$f_i^{\mathrm{eq}}(\rho, \mathbf{u}) = w_i \rho \left(1 + 3(\mathbf{c}_i \cdot \mathbf{u}) + \frac{9}{2}(\mathbf{c}_i \cdot \mathbf{u})^2 - \frac{3}{2}|\mathbf{u}|^2\right)$$

$$f_i^*(\mathbf{x}, t) = f_i(\mathbf{x}, t) - \frac{1}{\tau_{\mathrm{eff}}} \left(f_i(\mathbf{x}, t) - f_i^{\mathrm{eq}}(\rho, \mathbf{u})\right), \qquad \nu = c_s^2 \left(\tau - \frac{1}{2}\right) = \frac{u_0 L_{\mathrm{ref}}}{Re}$$

A local Smagorinsky eddy-viscosity relaxation term $\tau_{\mathrm{eff}}$ based on the non-equilibrium momentum-flux tensor $\|\Pi^{(1)}\|_F$ adds local dissipation near sharp edges. The solver bounds the base relaxation time below by 0.525. Check the reported Reynolds number when requesting high values.

### 2. Momentum-Exchange Aerodynamic Forces
Across every fluid-to-solid boundary link $(\mathbf{x}_f \to \mathbf{x}_s = \mathbf{x}_f + \mathbf{c}_i)$, the exact momentum transferred from the fluid to the body per time step is:

$$\mathbf{F} = \sum_{\text{links}} 2\,\mathbf{c}_i\, f_i^*(\mathbf{x}_f)$$

yielding real-time nondimensional aerodynamic coefficients:

$$C_D = \frac{F_x}{\frac{1}{2}\rho_0 u_0^2 L_{\mathrm{ref}}}, \qquad C_L = \frac{F_y}{\frac{1}{2}\rho_0 u_0^2 L_{\mathrm{ref}}}, \qquad \frac{L}{D} = \frac{C_L}{C_D}, \qquad St = \frac{f_{\mathrm{shed}} L_{\mathrm{ref}}}{u_0}$$

Each outgoing wall population returns along the opposite lattice direction at its
original fluid node. The same fluid-to-wall links supply the force sum, including
both bodies in the comparison presets. The upper and lower tunnel boundaries use
free slip. The lower boundary is an idealized approximation for the wing preset.

### Reading the telemetry

Run `aeroflux measure karman-vortex --steps 120 --json` to check a short record.
The drag and lift fields are averages over the last 200 available force samples
or fewer if the run is shorter. `requested_reynolds` is the input and `reynolds`
is the value implied by the base relaxation time. The smoke visualization is
passive and is disabled for measurements.

A short run returns `strouhal: null` with a `strouhal_status` explaining why.
The code detrends the lift history, uses a Hann window and estimates the dominant
peak from the spectrum in lattice time. It requires at least 128 regularly
spaced samples, at least three estimated cycles, and a dominant peak in the
0.05 to 0.65 band containing at least half the spectral power across three bins.
A flat signal, broadband noise or an inadequate sample rate produces no estimate.
A resolved estimate describes the recorded oscillation. Startup transients and
finite grid effects can still dominate it. The shipped cylinder settings take
time to develop a wake. With 9,000 steps the example run gave St ≈ 0.218.
The shorter demonstration presets may report no resolved peak.

`WindTunnel.step(n_steps, record_every=4)` records at multiples of four on the
global step counter. Splitting the same run into batches preserves the samples.
Inspect `force_steps` alongside `cl_history` and `cd_history`. Mixing intervals
in a record makes the spectrum unavailable. For a reproducible sensitivity
check, compare multiple run lengths and lattice resolutions.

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
aeroflux measure karman-vortex --steps 9000 --json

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

## Check signed pitch and wall transport

`aeroflux measure race-downforce --aoa 0 --steps 100 --json` sets the
main element to zero degrees. The default is −8°. Positive angles raise
the leading edge. The flap retains its relative deflection. CLI JSON and
Studio include the requested angle, requested Reynolds number and effective
Reynolds number. A circular cylinder has no angle dependence.

At the free-slip walls the normal velocity reverses while diagonal
populations travel one column along the wall. Bodies must be clear of the
walls and the first and last four columns. A clipped body would give a
misleading coefficient for its declared reference length.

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

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `aeroflux studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

## Replacing a PNG

Use `.png` for a still frame or proof sheet and `.gif` for the animated
demo. The CLI checks the extension before rendering.

```sh
aeroflux render karman-vortex -o figures/frame.png
aeroflux sheet -o figures/sheet.png
```

Choose a writable folder with room for a second copy. The exporter checks
the destination before rendering, writes a temporary PNG alongside it and
verifies the format, dimensions and PNG structure before replacement. A
failed or interrupted encode leaves the previous file intact. Choose a
regular file without symbolic or hard links. Avoid concurrent writers.
The final file check cannot prevent every race or protect against power loss.

Run `python -m pytest -q tests/test_png_output.py` to check interrupted
writes, links, output names and the pixels in a successful replacement.

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
