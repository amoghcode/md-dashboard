# MD Dashboard Prototype

A Textual terminal prototype for setting up, running, monitoring and analysing
GROMACS molecular-dynamics simulations. It has five tabs:

| Tab | Purpose | State |
| --- | --- | --- |
| Home | Everything needed to set up the machine: tool overview, Python packages (with Install buttons), detected GROMACS, and download + build of any official GROMACS release for CPU or NVIDIA GPU | available |
| GROMACS-TUI | Prepare a system by hand: box, solvate, ions, minimise, equilibrate, production | planned |
| Run | Run systems from GROMACS-TUI or ready-made CHARMM-GUI folders | planned (prepared-system runner available) |
| Monitor | Live dashboard for running simulations | single log |
| Analysis | Structural and thermodynamic analysis, step by step or automated | RMSD, RMSF, RoG |

## Home tab

- **Python packages**: required, development and optional packages with their status. Each missing
  package has an **Install** button (pip, into the Python running the dashboard, using the version
  range in `requirements.txt`); **Install all missing** does them together.
- **GROMACS on this machine**: the detected or saved `gmx`, its version and GPU support. Verify and
  save a different command or executable as the default.
- **Get and build GROMACS**: the newest release is read from the official download page
  (manual.gromacs.org), together with its published MD5; older series are selectable. Choose
  **CPU only** or **GPU (NVIDIA CUDA)** and an install folder (default
  `~/software/gromacs-<version>-<cpu|cuda>`).
  - **Check prerequisites** verifies CMake 3.28+, GCC 11+, make, disk space, memory and, for GPU
    builds, an NVIDIA GPU (compute capability 5.0+), CUDA 12.1+ and a host compiler that nvcc accepts
    (the newest installed g++ that compiles a test kernel is chosen, e.g. g++-13 for CUDA 12.4).
    Missing apt packages can be installed from the dashboard; this is the only step that uses sudo.
  - **Download and build** downloads the source archive, checks the MD5, configures with CMake
    (`GMX_BUILD_OWN_FFTW=ON`), compiles, installs as your user, checks `gmx --version` (and CUDA
    support for GPU builds) and saves the new `gmx` as the default. Output streams live with a
    progress bar and time estimate; the build can be cancelled. The full log is kept in
    `<install folder>/md-dashboard-build.log` and the temporary build folder is removed on success.
  - Building requires Linux; on Windows run the dashboard inside WSL (Ubuntu).

## Install and run

### Windows PowerShell

From the repository folder, create an isolated Python environment, install the
dependencies, and launch the TUI:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
```

The first launch opens the Overview tab. Use the tab bar to move between
screens. Press `Ctrl+Q` to quit.

### Ubuntu or WSL2

```bash
sudo apt-get update
sudo apt-get install -y python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then launch `python dashboard.py` and use the Home tab to install any missing
packages and to download and build GROMACS (see *Home tab* above). Only the
optional prerequisite install step uses sudo; GROMACS itself is built and
installed as your user. A version check verifies the binary, not a real GPU
simulation.

## Usage

Launch the prototype:

```bash
python dashboard.py
```

Run a one-shot environment check or get machine-readable output:

```bash
python dashboard.py --check-environment
python dashboard.py --check-environment --json
```

The standard-library-only inspector can run before Rich is installed:

```bash
python environment.py
python environment.py --json
```

Monitor a completed reference run:

```bash
python dashboard.py \
  --log ~/student_package/exercise_system/reference_output/npt_prod.log \
  --mdp ~/student_package/exercise_system/input/npt_prod.mdp \
  --once
```

Monitor a live run by omitting `--once`:

```bash
python dashboard.py \
  --log ~/student_package/exercise_system/input/npt_prod.log \
  --mdp ~/student_package/exercise_system/input/npt_prod.mdp
```

Press `Ctrl+C` to exit. Use `--refresh 5` to change the two-second polling
interval. The minimum is 0.2 seconds.

## Metric definitions

GROMACS log time is in picoseconds, converted with `1 ns = 1000 ps`.

```text
progress = current step / nsteps × 100
live speed = simulated-time change (ns) / wall-time change (days)
```

Speed and ETA show `calculating…` until a live log advances between at least two
observations. Completed logs use the final `Performance` value written by
GROMACS. Temperature and pressure come from the energy block following the latest
complete Step/Time record, so they may briefly be unavailable while that block
is being written.

## Test the prototype

Run the automated parser and metrics suite from the repository root:

```bash
python -m pytest -q tests --basetemp .pytest_cache/md-tui-run
```

On Windows, use the project interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests --basetemp .pytest_cache/md-tui-run
```

For a manual TUI smoke check, launch `python dashboard.py` and:

1. Confirm the Overview shows the status summary and scrollable environment checks.
2. Open Setup and review the platform-specific guidance. Python and GROMACS
   install actions require confirmation.
3. If GROMACS is installed, enter `gmx` (or its executable path), verify it, and
   optionally save the verified command.
4. Open Analysis and select Structural to reveal RMSD, RMSF, and RoG buttons.
   Confirm that selecting these buttons or Thermodynamic has no effect.
5. Open Monitor, enter a GROMACS log path and optional MDP path, then start
   monitoring. Use a real existing log to see parsed progress and metrics.
6. Press `Ctrl+Q` to exit.

The automated tests cover completed, partial, empty, missing, warning, and
fatal-error logs, plus unit conversion, speed, ETA, and restarted simulations.

## Files

```text
dashboard.py   Rich log dashboard and command-line interface
environment.py Python dependency and GROMACS inspection/configuration
tui.py         Textual app shell and tabs (Monitor, Analysis, placeholders)
home_tab.py    Home tab: overview, packages, GROMACS detection and build UI
gromacs_build.py  Release lookup, prerequisite checks, and the GROMACS builder
ui_common.py   Shared dialog and table helpers
monitor.py     Repeated observations and live metric coordination
parser.py      MDP, progress, energy, warning, and status parsing
metrics.py     Speed and ETA calculations
models.py      Typed application state
tests/         Parser and calculation tests
```

## Limitations

- GROMACS builds need Linux (or WSL) and an internet connection; GPU builds
  support NVIDIA CUDA only. The builder does not edit shell profiles; the new
  `gmx` path is saved in the dashboard settings.
- The older plan-based installer in `environment.py` (`gromacs_install_plan`,
  `install_gromacs`) is no longer used by the TUI and is kept for its tests.
- It monitors existing GROMACS logs; it does not prepare or launch simulations.
- Temperature and pressure are parsed from log text.
- A static partial log cannot reveal speed. Live speed requires observing it
  grow.
- An unfinished log with progress is shown as running even if its external
  process stopped between refreshes.
