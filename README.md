# TT1-EFIT (T-FIT)

Equilibrium reconstruction for the TT-1 tokamak. `TT1-EFIT` implements an EFIT-style
Picard iteration solver for the Grad–Shafranov equation, fitting plasma equilibria to
magnetic diagnostics (flux loops, poloidal B-probes, Rogowski coil) following the
formalism in Jardin's *Computational Methods in Plasma Physics*.

The project reconstructs, for a single time slice or an entire discharge:

- the poloidal flux ψ(R, Z) and magnetic axis (R₀, Z₀) with uncertainty
- toroidal current density J_φ(R, Z) and plasma pressure p(R, Z)
- global quantities: minor radius, poloidal beta, safety factor q(ψ)
- GEQDSK-format equilibrium files for downstream tools

A PySide6 desktop application is included for interactive reconstruction, either at a
single time step or across a full discharge time series.

---

## Repository layout

```
core/
  EFIT.py                 # Main solver class: reconstruction pipeline, GEQDSK export
  weight.py                # Diagnostic noise calibration (sigma) and weighting
  green_matrix.py           # Green's function matrix generation (coils, plasma, probes)
  equilibrium_grid.py        # (R, Z) computational grid definition
  safety_factor.py           # q(psi): flux-surface tracing and contour integration

reconstruction/
  plasma_model.py           # Basis functions, least-squares fit, coefficient covariance
  extremum_solver.py         # Newton solver for the magnetic axis O-point

data_io/
  tt1_data_handling.py       # IMAS data ingestion (TT1Machine)

gui/
  main_window.py             # Application entry point / toolbar / mode switching
  pages/
    equilibrium_page.py      # Single time-step reconstruction page
    time_series_page.py      # Full discharge time-series page

main.py                     # Scripted batch reconstruction over a list of shots
```

---

## Physics background

Equilibrium reconstruction solves the Grad–Shafranov equation

```
Δ*ψ = -μ₀ R J_φ(R, ψ)
```

by expressing J_φ as a linear combination of basis functions in R and normalized
flux ψₙ (pressure-gradient and toroidal-field terms), then iterating:

1. Assemble contributions from external coils and current plasma estimate.
2. Solve the (constrained) least-squares fit of basis coefficients against
   diagnostic measurements (flux loops, tangential/normal B-probes, Ip), with
   the pressure-gradient constrained to be non-positive at the magnetic axis.
3. Find the new magnetic axis (O-point) from the total poloidal flux via a Newton
   search on the Hessian of ψ.
4. Update the flux map, mix with the previous iterate (`mixing_fraction`), and
   repeat until `|Δψ|` falls below `tolerance`.

Safety factor q(ψ) is computed from Jardin Eqs. 5.35–5.39 via true toroidal
contour integration over traced flux surfaces (not the cylindrical/periodic-R
approximation), including an analytic on-axis limit derived from the Hessian
of ψ at the magnetic axis.

---

## Requirements

- Python 3.10+
- NumPy, SciPy
- Matplotlib
- PySide6
- `freeqdsk` (GEQDSK read/write)
- `h5py`, `pandas`, `tqdm` (batch script / diagnostics)
- Access to TT-1 IMAS data (via `data_io.tt1_data_handling.TT1Machine`)

```bash
pip install numpy scipy matplotlib PySide6 freeqdsk h5py pandas tqdm
```

---

## Usage

### GUI (interactive reconstruction)

The GUI is the primary way to run and inspect reconstructions interactively.

```bash
python -m gui.main_window
```

**1. Load a shot**

At the top toolbar, enter a **Shot** and **Run** number and click **Load**. This
instantiates the `EFIT` solver for that shot/run (computing or loading the cached
Green's function matrices) and immediately runs a reconstruction using the current
toolbar time (single time step) or time step (time series), depending on which mode
tab is active.

**2. Import experimental data**

If IMAS data for a shot/run hasn't been staged yet, click **Import**, enter the
Shot/Run numbers, and select the source IMAS files. They're copied into
`data_io/exp_data/<shot>/<run>/`, with a prompt to overwrite if that folder already
exists.

**3. Choose a mode**

The two tabs at the top switch between the analysis modes, each with its own
toolbar fields:

- **SINGLE TIME STEP** — reconstructs one instant given a **Time [s]** value.
- **TIME SERIES** — reconstructs every instant across the discharge given a
  **Time step [s]** value.

**4. Single Time Step page**

After loading, this page shows:

- **Sidebar — AXIS**: R axis, Z axis (with propagated uncertainty), and minor radius.
- **Sidebar — OPTIMIZATION**: `|Δψ|`, convergence flag, iteration count, residual,
  and poloidal beta (βₚ) for the current solve.
- **Contour row**: poloidal flux ψ, toroidal current density J_φ, and plasma
  pressure, each overlaid with the magnetic axis marker, limiter/vessel geometry,
  and the last-closed-flux-surface (LCFS) contour.
- **Error row**: the corresponding 1σ uncertainty maps for ψ, J_φ, and pressure,
  propagated from the fit's coefficient covariance.
- **Convergence row**: `|Δψ|` and residual vs. iteration (log scale), with a
  dashed vertical line marking the first "warm" iteration.

Editing the **Time** field and clicking **Load** again reruns the reconstruction
at the new time for the same shot/run.

**5. Time Series page**

After loading, this page runs the full-discharge reconstruction and shows:

- **Sidebar — Save contour at each time step**: when checked, writes a GEQDSK
  file for every time step during the series run (can be slow — enable only when
  you need per-slice equilibrium files).
- **Sidebar — DISCHARGE PARAMETERS**: peak plasma current and discharge duration.
- **Sidebar — SIGNALS (3–6)**: pick between 3 and 6 signals to plot from
  displacement quantities (R_axis, Z_axis, a_minor) and diagnostic channels
  (flux loops, GBP*T/GBP*N probes, Ip). Diagnostic signal plots overlay the
  optimized (model) trace against the measured trace, with an RMSE% readout in
  the legend.
- **Main plot area**: stacked, shared-x-axis subplots for the selected signals,
  with a synchronized crosshair and a live "t = ... s" time readout as you move
  the mouse over any panel.

**6. Export**

Clicking **Export** in the toolbar dispatches to whichever mode is active:

- Single time step: writes a GEQDSK file for the currently loaded time
  (`EquilibriumPage.export()` → `solver.save_geqdsk()`).
- Time series: currently a placeholder ("Coming soon").

GEQDSK files are written to `GEQDSK/GEQDSK_<shot>_<time>`.

---

### Scripted batch reconstruction

`main.py` runs reconstruction non-interactively over a list of shots, producing
diagnostics and summary plots without the GUI:

```bash
python main.py
```

Edit `shot_lst` and `run_num` at the top of the file to select shots. For each
shot, the script:

1. Instantiates `EFIT(shot_num, run_num)` and sets optimization parameters
   (`max_iterations`, `tolerance`, `mixing_fraction`).
2. Calibrates diagnostic noise (`calc_sigma`) from a pre-shot time window and
   prints/plots per-channel weights.
3. Runs a two-stage Picard reconstruction at each time step across the
   discharge (higher-order regularized basis, then a first-order unregularized
   refinement using the first stage as a warm start).
4. Extracts magnetic axis position/error and minor radius at each time step via
   `NewtonExtremum`.
5. Saves results to `result/<shot_num>/`: active-coil and diagnostic-weight
   plots, displacement (R/Z-axis, a_minor) vs. time, optimized-vs-measured
   signal comparisons (flux, GBPT, GBPN, Ip) with RMSE, and a poloidal-beta
   histogram. Also appends the shot's macroscopic quantities to
   `result/experiment.h5` and its beta trace to `beta_boronization.pkl`.

Toggle `record_pressure` / `record_psi` / `record_J` at the top of the loop to
additionally save per-time-step contour plots to `result/<shot_num>/{pressure,psi,J}/`.

---

## Known limitations / open items

- Time-series export from the GUI is not yet implemented.
- `qpsi` in GEQDSK export requires proper flux-surface averaging (some paths
  still use placeholder zeros).
- Vacuum toroidal field attribute path in `_cal_bcentr` needs to be wired
  directly to `TT1Machine` instead of the current turns/coils hardcoding.
- All 12 normal-probe (`GBP_N`) weighted residuals currently evaluate to zero —
  suspected bug in the normal-projection row assembly or data loading.
- GBP12T/GBP6T are being investigated as possible sign-flip/installation-error
  outliers.
