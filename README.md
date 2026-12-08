# MD Dashboard Prototype

A Textual terminal prototype for setting up, running, monitoring and analysing
GROMACS molecular-dynamics simulations. A step-by-step tutorial for the whole tool is in
`readme.txt`. It has five tabs:

| Tab | Purpose | State |
| --- | --- | --- |
| Home | Everything needed to set up the machine: tool overview, Python packages (with Install buttons), detected GROMACS, download + build of any official GROMACS release for CPU or NVIDIA GPU, and a benchmark of this machine | available |
| GROMACS-TUI | Build and run a system step by step (topology, box, solvate, ions, minimise, NVT, NPT, production), or run a ready-made CHARMM-GUI folder (CHARMM36 or Amber) with its own protocol; checks after each step | available |
| Tools | Force-field converter (AMBER / CHARMM / GROMACS, via ParmEd), MDP writer, and job-script writer for SLURM, PBS Pro, Torque, SGE and LSF | available |
| Monitor | Every mdrun running on this machine plus watched logs and folders, in one live table with the detailed dashboard for the selected run | available |
| Analysis | Give a simulation folder; choose analyses (RMSD, RMSF, radius of gyration), trajectories, data and plot formats and an output folder; runs one after another with live progress, then one terminal plot per analysis with a cursor and a plain-language guide | RMSD, RMSF, RoG; thermodynamic planned |

## Home tab

- **System tools**: what the dashboard needs outside Python packages — `pip` (used by every package
  Install button), `apt-get` and `sudo` (used to install CMake and compilers), and an internet
  connection to PyPI, manual.gromacs.org, ftp.gromacs.org and mackerell.umaryland.edu (packages,
  latest GROMACS version, GROMACS source, CHARMM36 port). A missing tool is shown with what to do.
- **Python packages**: required, development and optional packages with their status (READY when
  installed; an optional package that is missing shows NOT INSTALLED). Optional: MDAnalysis, biopython,
  pdbfixer, parmed, matplotlib, pymbar (equilibration detection; a built-in version is used without it). Each missing
  package has an **Install** button (pip, into the Python running the dashboard, using the version
  range in `requirements.txt`); **Install all missing** does them together.
- **GROMACS on this machine**: the detected or saved `gmx`, its version and GPU support. Verify and
  save a different command or executable as the default.
- **Benchmark this machine**: how fast GROMACS runs here, in ns/day, for each hardware set-up (CPU only;
  GPU non-bonded with CPU PME; everything on the GPU, with the update step on the GPU when the system
  allows it) and optional thread counts. Systems: water boxes of ~24k, ~96k and ~384k atoms built
  locally (OPLS-AA/SPC/E, PME, 2 fs, briefly minimised) and the MPI-NAT benchmarks benchMEM (82k atoms)
  and benchRIB (2M atoms) downloaded from www.mpinat.mpg.de, widely used to compare hardware. Each run
  times the second half of the steps (`-resethway`) so start-up and PME tuning are not counted. It
  refuses to start while another mdrun is running (the numbers would be wrong and that run would slow
  down) unless confirmed. Results go to the chosen folder: `summary.md`, `results.csv`, `results.png`,
  `machine.txt` and each run's `bench.log`; the same run can be started from a terminal with
  `python benchmark.py` (the card shows the exact command; `--help` lists the options).
  - **CPU threads**: the benchmark tries 1, 2, 4 … up to all logical CPUs (plus the physical-core count)
    for every set-up, and for CPU-only runs can also split all threads into thread-MPI ranks
    (2×8, 4×4 …). It reports the fastest set-up and the smallest one within 5 % of it (fewer threads
    for nearly the same speed leaves cores free), with `threads.csv`, `threads.png` (speed against
    threads) and `recommended.json`. **Use for GROMACS-TUI runs** saves the recommendation: new
    GROMACS-TUI projects start with it in card 5 · *CPU threads* (`auto`, `8`, or `2x8` for ranks ×
    threads), passed to mdrun as `-ntmpi/-ntomp -pin on`.
  - **Your own system**: give a `.tpr` built from your production `.mdp` (`--tpr name=file.tpr`), e.g.
    `gmx grompp -f step7_production.mdp -c step6.6_equilibration.gro -t step6.6_equilibration.cpt -p topol.top -n index.ndx -o bench.tpr`.
    Settings that change speed (cut-offs, constraints, time step, size) are then exactly those of your runs.
  - **Repeats** (`--repeats 3`): each set-up is run several times and reported as mean ± SD. Repeats are
    interleaved (every set-up once, then every set-up again, each round starting at a different
    set-up), so a machine that warms up and slows down
    affects all set-ups alike. Differences smaller than the SD are noise.
  - **Heat**: GPU temperature and clock are recorded for every run. If the clock varies by more than 20 %
    between set-ups the summary warns that heat, not the set-up, explains part of the difference.
    `--cool-down 65` waits before each run until the GPU is at 65 °C (peak speed); without it, after a
    warm-up, runs are compared at the temperature long production runs reach.
  - **Power**: the battery state is recorded for every run. Many laptops cap GPU power while the
    battery charges or runs down: on one laptop the same system ran at 30 ns/day while charging and
    70-90 ns/day with a full battery. Benchmark on mains power with a full battery.
  - **Sustained run** (`--sustained 10`): afterwards the recommended set-up runs 10 minutes, logging speed,
    GPU temperature, clock and power every 30 s (`sustained.csv`, `sustained.png`). Laptops often settle
    well below their short-run speed; plan production with the sustained value.
  - **PME tuning** (`--no-tune-pme`): mdrun balances PME against the non-bonded work at start-up. On a GPU
    that is slowing down when hot, the balance can settle on a long cut-off that stays slow; compare runs
    with and without tuning.
- **Force fields**: lists the force fields of that GROMACS and adds the CHARMM36 port for GROMACS
  (MacKerell lab, https://mackerell.umaryland.edu/charmm_ff.shtml#gromacs), which GROMACS does not ship.
  The default is the lab's default, `charmm36-feb2026_cgenff-5.0` (CHARMM36/36m, standard LJ, as
  CHARMM-GUI uses); CGenFF 4.6, LJ-PME and July 2022 ports are selectable. The archive is checked to
  contain only the one `.ff` folder, extracted safely and moved into `share/gromacs/top`; the lab
  publishes no checksums, so the source URL and the archive's MD5 are written to
  `<name>.ff/md-dashboard-source.txt`.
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

## GROMACS-TUI tab

The left side is filled in from top to bottom; each card unlocks when the one before it is done:

1. **Project folder**: *Create folder* (or *Open* an existing one). Windows paths such as `D:\md\x`
   are accepted under WSL.
2. **Input files**: choose the starting point, then add files with **Import** (copy a file or folder
   into the project) or **Fetch PDB** (download by PDB ID from RCSB; optionally protein only, with
   alternate locations, selenomethionine and chain breaks handled, and missing atoms/loops rebuilt by
   PDBFixer). Then **Create project**.
3. **Force field** and water model.
4. **Box, solvent and ions**: box shape and edge, and one or more salts (NaCl, KCl, MgCl2, CaCl2) with
   their concentrations; the first salt also neutralises the net charge.
5. **Simulation parameters**: temperature, pressure, stage lengths, time step, CPU/GPU.
6. **Save** writes the settings and the MDP files.

The **Status** card on the right then shows *Ready to run*; run the steps one at a time (**Run step**)
or from start to finish (**Run all to the end**). **Close** leaves a project, **Start over** resets it
(the old state is archived) so it can be set up again with another structure.

A project is one folder. Steps use the file names of the standard GROMACS protein-in-water
workflow and run in order:

| Step | Tool | Reads → writes | Check after the step |
| --- | --- | --- | --- |
| 1 Topology | pdb2gmx | input.pdb → processed.gro, topol.top, posre.itp | atoms, total charge |
| 2 Box | editconf | processed.gro → newbox.gro | box vectors, volume |
| 3 Solvate | solvate | newbox.gro → solv.gro | waters added |
| 4 Ions | grompp + genion | solv.gro → solv_ions.gro | ions added, net charge 0 |
| 5 Minimisation | grompp + mdrun | solv_ions.gro → em.gro | Fmax < emtol, Epot < 0 |
| 6 NVT | grompp + mdrun | em.gro → nvt.gro/.cpt | temperature vs target |
| 7 NPT | grompp + mdrun | nvt.gro/.cpt → npt.gro/.cpt | temperature, pressure, density |
| 8 Production | grompp + mdrun | npt.gro/.cpt → md.xtc/.edr/.log | temperature, pressure, ns/day |

- **Starting points**: a protein PDB (runs pdb2gmx with the chosen force field and water model), a
  prepared system — structure + `.top` — entering at Box, Solvate, Ions or Minimisation, or a
  **ready-made system folder** (below). Files the topology `#include`s beside it (e.g. `toppar/*.itp`,
  `posre*.itp`, local `.ff` folders) are copied.
- **Force fields and water models** are listed from the selected GROMACS installation and from `.ff`
  folders in the project; water models come from each force field's `watermodels.dat`.
- **MDP files** (`mdp/ions|em|nvt|npt|md.mdp`) are generated with the nonbonded settings of the force-field
  family (CHARMM: 1.2 nm, force-switch, no dispersion correction; AMBER/OPLS: 1.0 nm with `DispCorr
  EnerPres`), V-rescale thermostat, C-rescale barostat, h-bond constraints, position restraints during
  NVT/NPT, and a recorded velocity seed. They can be edited in the tab before a step runs.
- **Ion names** for `genion` are read from the force field (`NA`/`CL`, `SOD`/`CLA`, `K`/`POT`, `MG`,
  `CAL` …). With several salts, `genion` runs once per salt (extra salts first, then the main salt with
  `-neutral`). The `grompp` that prepares `genion` uses cut-off electrostatics because the system is not
  neutral yet. The water molecule replaced is the one `solvate` wrote (`SOL`, or `TIP3` for CHARMM36).
- **Chain breaks**: residues missing inside a chain are reported after Fetch, and a Topology step whose
  pdb2gmx output reports long bonds fails its check, because pdb2gmx joins the gap with one bond.
- **Running**: each step is written to `.md-dashboard/run_<step>.sh` and started detached, so the exact
  commands are kept with the data and long runs continue if the dashboard is closed (reopen the project
  to follow them). **Stop** sends SIGTERM so mdrun writes a checkpoint; **Continue from checkpoint**
  resumes. **Run all to the end** chains steps and stops at a failure or a failed check. Re-running a step
  marks later steps as needing a re-run. grompp warnings are not allowed unless you raise *Max warns*.
- **Failures** are explained under Checks: grompp warnings with their text (and the advice to fix them
  rather than raise *Max warns*), or GROMACS's fatal error message.
- **Checks** are saved in `.md-dashboard/project.json`; energy series are saved under `checks/` as
  `.xvg`, `.csv` and `.png`. Thresholds marked *rule of thumb* (temperature within 5 K of target,
  density 950–1100 kg/m³) are sanity flags, not pass/fail criteria from the GROMACS documentation.

### Ready-made systems (CHARMM-GUI)

Give the input folder and the project (output) folder. The input is recognised as:

- **CHARMM-GUI** (Solution or Membrane Builder, CHARMM36 or Amber): the download folder or its
  `gromacs/` subfolder with `step*_input.gro`, `topol.top`, `index.ndx`, `toppar/` and the numbered
  `step*_minimization/equilibration/production.mdp` files (e.g. 4.0 → 4.1 → 5, or 6.0 → 6.1 … 6.6 → 7).
  The starting structure is read from the CHARMM-GUI `README` (`set init`).
- **md-dashboard layout** (older prepared-system folders of this tool): `box_mixed.gro`,
  `system.top`, `em.mdp` → `npt_eq.mdp` → `npt_prod.mdp`.

The structure, topology and included files, index and MDPs are copied into the project (the input folder
is not changed) and each MDP becomes one step, run with the commands of the CHARMM-GUI README:
`grompp -c <previous>.gro -r <input>.gro -n index.ndx` (`-r` only when the MDP's `define` turns on
position restraints) and `mdrun -deffnm <mdp name>`. In addition, each stage after a dynamics stage
reads the previous checkpoint with `-t`, which continues exactly instead of from the velocities stored
in the `.gro`. Production runs as one `step7_production` (or `step5_production`) run rather than the
README's 10 chunks; extend it with Continue. The step list shows each stage's ensemble, length,
temperature and restraint strengths read from its MDP, and follows edits made in the MDP panel.

The force field is taken from the topology: an `#include`d `<name>.ff`, or for CHARMM-GUI's own
`toppar/forcefield.itp` from its `[ defaults ]` 1-4 scaling (CHARMM 1.0/1.0, Amber 0.5/0.8333,
OPLS 0.5/0.5). CHARMM-GUI minimises for a fixed number of steps and goes on to restrained equilibration
whether or not Fmax reached `emtol`; for ready-made systems this is therefore a warning, not a failure.

## Tools tab

- **Force-field converter** (needs ParmEd, installable on the Home tab): AMBER `prmtop` + `inpcrd/rst7`
  → GROMACS `.top/.gro`; CHARMM `psf` + `crd/pdb` + parameter files (or a `toppar` folder) → GROMACS;
  GROMACS → AMBER; GROMACS → CHARMM (`psf/crd` + generated `prm/rtf`). Always compare atom count and
  total charge and run a short minimisation on the result.
- **MDP writer**: minimisation, NVT, NPT, production or the ions `.tpr`, with the nonbonded settings of
  the chosen force-field family; edit the text before saving.
- **Job-script writer**: SLURM, PBS Pro, Torque, SGE, LSF or plain bash. Sets nodes, MPI ranks,
  OpenMP threads, GPUs, memory and walltime; runs `mdrun -cpi` with `-maxh` just under the walltime so a
  resubmitted job continues from the checkpoint; optionally builds the `.tpr` with grompp first.

## Analysis tab

Laid out like GROMACS-TUI: numbered input cards on the left, checklist, progress and plots on the right.

- **1 Simulation folder**: give the folder and press *Find files*; `.tpr`, `.xtc/.trr` (with time span and
  frame count from the frame headers), `.ndx` and `.edr` are found up to three levels down. Starts from the
  project open in GROMACS-TUI.
- **2 Analyses** (one or more): RMSD (`gmx rms`), RMSF (`gmx rmsf`), radius of gyration (`gmx gyrate`), each
  with its group chosen from a drop-down of the run's groups (`gmx make_ndx` on the `.tpr`, or the chosen
  index file); shared time window and whole-molecule option.
- **3 Files**: one or more trajectories (the longest with a matching `.tpr` is preselected); each is paired
  with the `.tpr` of the same name (`.partNNNN` stripped), or one chosen `.tpr`; optional index.
- **4 Data output**: `.csv`, `.tsv`, `.xvg`. **5 Plot output**: `.png` (300 dpi), `.svg`, `.pdf`, `.html`.
- **6 Output folder** (default `<folder>/analysis`): each run writes `<rmsd|rmsf|rog>_<trajectory>/`; reruns
  ask before replacing.
- Every analysis × trajectory pair runs one after another. **Progress**: phase, overall and per-run bars,
  frames done of the total, simulated time, frames/s and time left (projected between gmx's sparse progress
  prints), and a scrolling log. **Stop** ends the run's process group and cancels the rest.
- **Plots**: one tab per analysis type with every result of that type in the output folder overlaid (up to
  6, colour key), a braille line plot with running means, a cursor (←/→, PgUp/PgDn, Home/End, click; `S`
  toggles the mean) with each result's value, and a plain-language guide with each run's numbers, a
  side-by-side comparison, gmx's warnings and the statistical checks.

## Monitor tab

- **Runs on this machine are found automatically**: every `mdrun` process (`gmx`, `gmx_mpi` or
  `mdrun`, started from the dashboard, a terminal or a script) is read from `/proc` — its folder, its
  log (`-g`, `-deffnm`, or `md.log`; `-noappend` part files resolved) and any `-nsteps` override. MPI
  ranks of one run show as one row. Runs that end stay in the list for the session.
- **Watch** adds a log file or a folder (searched four levels deep and rescanned every 30 s), e.g. a
  drive of production runs or a folder synced from a cluster. Only real mdrun logs are picked up (files
  that start with the mdrun banner). The watch list is saved in the dashboard settings.
- **The table** shows, for each run: status, progress, simulated / target time, ns/day, time left,
  temperature, warnings and how long ago the log was last written; the GPU line above shows
  utilisation and memory (`nvidia-smi`).
- **Speed** is measured from the log itself: simulated time since the last `Started mdrun` divided by
  the wall time from that start to the latest write. It is available as soon as a run is found and is
  not confused by earlier segments of a continued run.
- **Status**: *running* (an mdrun on this machine writes the log), *complete*, *stopped* (stopped by a
  signal — the log's `Received the TERM signal`, also remote and second signals — or by `-maxh`, or its
  process ended this session), *error* (fatal error in the log), *waiting* (log written, no step yet),
  and *not running here* for unfinished logs with no local process: they may be running on another
  machine or have stopped; *Last write* tells which.
- **The selected run** is shown with the repository's dashboard panels plus its folder, PID, running time
  and command line. **Stop run** sends SIGTERM so mdrun writes a checkpoint; for a GROMACS-TUI step it
  goes through the project, so the step is recorded as stopped and can be continued. **Open in
  GROMACS-TUI** opens the run's project.
- Logs are read incrementally (only new bytes); a large log is caught up at most 32 MB per refresh
  while its row shows the end of the file, so one huge log never stalls the others.

## Install and run

### Windows PowerShell

From the repository folder, create an isolated Python environment, install the
dependencies, and launch the TUI:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
```

The first launch opens the Home tab. Use the tab bar to move between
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
  --log ~/md/run1/md.log \
  --mdp ~/md/run1/mdp/md.mdp \
  --once
```

Monitor a live run by omitting `--once`:

```bash
python dashboard.py \
  --log ~/md/run1/md.log \
  --mdp ~/md/run1/mdp/md.mdp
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

1. Confirm the Home tab shows the package checks, the detected GROMACS and the
   build, force-field and benchmark cards. Install actions ask for confirmation.
2. If GROMACS is installed, enter `gmx` (or its executable path), verify it, and
   optionally save the verified command.
3. In GROMACS-TUI, create a folder, fetch 1L2Y, Create project, choose
   amber99sb-ildn/tip3p, short stages, Save, then Run all to the end.
4. Open Analysis: the project folder is filled in and its files found. Tick RMSD,
   RMSF and RoG and two trajectories, Run: six runs follow one another with live
   progress, then each analysis tab shows both trajectories in one plot.
5. Start an mdrun (from GROMACS-TUI or a terminal) and open Monitor: it appears within two seconds.
   Watch a folder of finished runs to see them listed as complete.
6. Press `Ctrl+Q` to exit.

The automated tests cover completed, partial, empty, missing, warning, and
fatal-error logs, plus unit conversion, speed, ETA, and restarted simulations.

## Files

```text
dashboard.py   Rich log dashboard and command-line interface
environment.py Python dependency and GROMACS inspection/configuration
tui.py         Textual app shell and tabs (Home, GROMACS-TUI, Tools, Monitor, Analysis)
jobs.py        Monitor: mdrun process discovery, incremental log following, run status
monitor_tab.py Monitor tab UI
home_tab.py    Home tab: overview, packages, GROMACS detection and build UI
gromacs_build.py  Release lookup, prerequisite checks, and the GROMACS builder
ui_common.py   Shared dialog and table helpers
prep_pipeline.py  GROMACS-TUI steps: settings, MDP generation, scripts, detached runs, checks
gromacs_tui_tab.py  GROMACS-TUI tab UI
tools_tab.py   Tools tab UI (converter, MDP writer, job-script writer)
workflow_ui.py Analysis tab: file detection, run queue, live progress, terminal plots and guide
workflow_worker.py  Analysis worker process (runs the analysis backend, writes CSV/PNG/HTML)
workflow_validation.py  Fast input checks before an analysis
analysis_backend/  RMSD, RMSF and radius-of-gyration wrappers around gmx, with statistics
ff_convert.py  AMBER / CHARMM / GROMACS conversion with ParmEd
job_scripts.py Cluster job scripts (SLURM, PBS Pro, Torque, SGE, LSF)
benchmark.py   GROMACS benchmark of this machine (also a command-line script)
benchmark_card.py  Home tab benchmark card
forcefields.py  CHARMM36 port download and installation into a GROMACS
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
- Building in GROMACS-TUI targets soluble proteins in water; membranes and ligands should be built in
  CHARMM-GUI and run as a ready-made system. Enhanced sampling is not covered.
- Time steps above 2 fs (hydrogen mass repartitioning) must be set by editing the MDP.
- Temperature and pressure are parsed from log text.
- The Monitor sees processes of this machine only (inside WSL: Linux processes, not Windows ones).
  Runs elsewhere are followed through their logs and shown as *not running here*.
