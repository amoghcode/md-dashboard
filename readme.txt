MD DASHBOARD - TUTORIAL
=======================

A terminal application for running GROMACS molecular dynamics: set up the machine,
build a system, run it step by step, watch every run, and analyse the results.
This tutorial walks through the whole tool in the order you will use it.
README.md has the technical reference (every option and file format).


CONTENTS
--------
   1. Install and start
   2. The screen
   3. Home tab: set up the machine
        3.1 Python packages
        3.2 GROMACS on this machine
        3.3 Get and build GROMACS
        3.4 Force fields
        3.5 Benchmark this machine
   4. GROMACS-TUI tab: build and run a simulation
        4.1 The six cards
        4.2 Walk-through A: a protein from the PDB
        4.3 Walk-through B: a prepared system (structure + topology)
        4.4 Walk-through C: a CHARMM-GUI system (membrane or solution)
        4.5 Running, stopping, continuing
        4.6 Checks and what to do when a step fails
   5. Monitor tab: follow every run
   6. Tools tab: converter, MDP writer, cluster job scripts
   7. Analysis tab: RMSD, RMSF, radius of gyration
   8. Command-line use (without the interface)
   9. Where things are saved
  10. Troubleshooting
  11. Quick reference


======================================================================================
1. INSTALL AND START
======================================================================================

You need Python 3.10 or newer. On Windows, use WSL (Ubuntu) to run simulations:
GROMACS builds and runs under Linux.

Ubuntu or WSL:

    sudo apt-get update
    sudo apt-get install -y python3-venv
    cd md-dashboard
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python dashboard.py

Windows PowerShell (interface only; simulations need WSL):

    py -3 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe dashboard.py

Next time, only the last two lines are needed:

    source .venv/bin/activate
    python dashboard.py

Quit with Ctrl+Q. The mouse works everywhere; Tab and Shift+Tab move between fields.


======================================================================================
2. THE SCREEN
======================================================================================

Five tabs across the top:

    Home         set up the machine: packages, GROMACS, force fields, benchmark
    GROMACS-TUI  build a system and run it step by step
    Monitor      every mdrun on this machine and any logs you choose to watch
    Tools        force-field converter, MDP writer, cluster job-script writer
    Analysis     RMSD, RMSF and radius of gyration of a trajectory

Cards with a title in their border group related settings. Grey (disabled) fields
and buttons wait for an earlier step; a short line under them usually says which.

Paths: type Linux paths (/home/me/md/run1) or Windows paths (D:\md\run1, D:/md/run1).
Under WSL, Windows paths are translated to /mnt/d/... for you.

Keys: Ctrl+Q quit, Ctrl+R re-run the Home checks.


======================================================================================
3. HOME TAB: SET UP THE MACHINE
======================================================================================

Do this once per machine. The left side checks the software; the right side has four
cards, top to bottom: GROMACS on this machine, Get and build GROMACS, Force fields,
Benchmark this machine.

3.1 PYTHON PACKAGES  (left side)
--------------------------------
Lists system tools (pip, apt-get, sudo, internet access to the sites the tool uses)
and Python packages: required, development and optional.

  - A missing package has an Install button; "Install all missing" installs them all
    into the Python running the dashboard.
  - "Refresh checks" (or Ctrl+R) scans again.
  - Optional packages and what they add:
        pdbfixer     rebuild missing atoms and loops of fetched PDB structures
        parmed       force-field converter in the Tools tab
        matplotlib   charts (benchmark, energy plots)

3.2 GROMACS ON THIS MACHINE
---------------------------
Shows the gmx the tool found: its version, precision and GPU support.

  - To use another GROMACS, type its command or full path (gmx, gmx_mpi, or
    /home/me/software/gromacs-2026.4-cuda/bin/gmx), press "Verify command", then
    "Save as default". Every tab then uses it.

3.3 GET AND BUILD GROMACS
-------------------------
Downloads an official GROMACS release and compiles it for you, as your user (no
administrator rights needed except for the optional prerequisite step).

  1. Version: the newest release is preselected; older series are in the list.
  2. Build for: "CPU only", or "GPU (NVIDIA CUDA)" if you have an NVIDIA GPU.
  3. Install folder: default ~/software/gromacs-<version>-<cpu|cuda>.
  4. "Check prerequisites": CMake, compilers, disk space, memory, and for GPU builds
     the NVIDIA driver, CUDA toolkit and a compatible host compiler.
  5. If something is missing: "Install missing prerequisites (sudo)" (asks for your
     password; the only step that uses sudo).
  6. "Download and build". The log streams live with a progress bar and time left.
     A build takes roughly 15-60 minutes. "Cancel build" stops it.

When it finishes, the new gmx is checked and saved as the default automatically.

3.4 FORCE FIELDS
----------------
Lists the force fields inside the selected GROMACS. GROMACS does not ship CHARMM36,
so this card can add the CHARMM36 port for GROMACS from the MacKerell lab.

  - Choose the port (the default matches what CHARMM-GUI uses) and press
    "Add to this GROMACS". It then appears in GROMACS-TUI's force-field list.

3.5 BENCHMARK THIS MACHINE
--------------------------
Measures how fast GROMACS runs on this computer, in ns/day, and finds the best number
of CPU threads. Run it once after installing GROMACS, and again after hardware or
driver changes.

Before you start:
  - Nothing else heavy should be running. The card refuses to start while another
    mdrun is running (it would slow that run and give wrong numbers) unless you
    confirm.
  - LAPTOPS: plug in and wait until the battery is FULL. Many laptops cap the GPU's
    power while the battery charges or on battery; speed can drop by half and even
    change which set-up wins. The benchmark records the battery state and warns.

Settings:
  Systems           test systems. Water boxes (~24k, ~96k, ~384k atoms) are built
                    locally; benchMEM (82k-atom membrane channel) and benchRIB
                    (2M-atom ribosome) are the standard MPI-NAT benchmarks, good for
                    comparing machines.
  Your own system   (recommended) a .tpr made from YOUR production settings. This
                    answers "what should I use for my runs" most directly, because
                    cut-offs, constraints and size change which set-up is best.
                    For a CHARMM-GUI system, from its gromacs folder:
                        gmx grompp -f step7_production.mdp -c step6.6_equilibration.gro \
                                   -t step6.6_equilibration.cpt -p topol.top \
                                   -n index.ndx -o bench.tpr
  Hardware set-ups  CPU only; GPU non-bonded with PME on the CPU; everything on the
                    GPU (non-bonded, PME, bonded, and the update step when the
                    system allows it).
  CPU threads       tick "Find the best number of CPU threads" to try 1, 2, 4 ... up
                    to all CPUs. "Also split into thread-MPI ranks" adds 2x8, 4x4 ...
                    for CPU-only runs.
  MD steps          per run (default 10000). Only the second half is timed, so
                    start-up and PME tuning are not counted.
  Repeats           runs per set-up (default 3). Results are mean +/- SD; repeats
                    are interleaved so heating affects every set-up alike.
                    Differences smaller than the SD are noise.
  Sustained min     afterwards, run the best set-up for this many minutes (10 is
                    good) and log speed, GPU temperature, clock and power every 30 s.
                    Laptops often settle well below their short-run speed.
  Cool-down C       wait before each run until the GPU is this cool (e.g. 65) to
                    measure peak speed. 0 = compare at working temperature.
  Results folder    where the results go.

The card shows how many runs are planned and the same run as a terminal command.

Press "Run benchmark". Progress appears in the log; "Stop" ends it early (finished
results are kept). When it ends, the table shows ns/day for each set-up (fastest in
green) and:
  - "Best CPU threads": the fewest threads within 5 % of the fastest, for GPU runs
    and for CPU-only runs. Fewer threads for nearly the same speed leaves cores free.
  - A heat warning if the GPU clock differed a lot between runs, a power warning if
    the battery was charging, and the sustained result (start -> end speed).

"Use for GROMACS-TUI runs" saves the recommended thread count; new GROMACS-TUI
projects then start with it (card 5, CPU threads).

Reading the results:
  - Plan long production runs with the SUSTAINED value, not the short-run value.
    A laptop GPU at its temperature limit may run 20-40 % slower than when cool.
  - On laptops, more CPU threads can make GPU runs SLOWER: CPU and GPU share cooling
    and power, so busy CPU cores force the GPU to clock down. Trust the scan.
  - 16 threads on an 8-core CPU (hyperthreading) is often slower with a GPU.
  - Files: summary.md (read this first), results.csv, results.png, threads.csv,
    threads.png, recommended.json, sustained.csv/.png, machine.txt, runs/*/bench.log.


======================================================================================
4. GROMACS-TUI TAB: BUILD AND RUN A SIMULATION
======================================================================================

Left half: six numbered cards, filled in from top to bottom; each unlocks when the
one before it is done. Right half: Status (is it ready to run?), the step list with
Run buttons, the MDP editor and the log of the selected step.

A project is one folder. Everything for the simulation lives in it: inputs, MDP
files, run scripts, logs, checks and outputs.

4.1 THE SIX CARDS
-----------------
  1 Project folder
        Type a path. "Create folder" makes a new empty folder and opens it;
        "Open" opens an existing one (and lists any structures in it).
        "Close" leaves the project. "Start over" resets it (the old state is
        archived) and clears every field.

  2 Input files
        Choose what you start from (you can choose before the folder exists):
          - Protein structure (PDB -> pdb2gmx): a protein in water, built here.
          - Prepared system (structure + topology): your own .gro/.pdb + .top.
          - Ready-made system folder: a CHARMM-GUI download (CHARMM36 or Amber).
        Add files with "Import" (copy a file or folder into the project) or
        "Fetch PDB" (download by PDB ID). Then "Create project".
        Once a project is created, the input type is fixed; Close or Start over to
        change it.

  3 Force field
        Force field and water model, listed from your GROMACS and from any .ff
        folder in the project. "Ignore hydrogens in the PDB and rebuild them (-ignh)"
        is on by default (recommended for PDB files).

  4 Box, solvent and ions
        Box shape (dodecahedron saves water), Edge (nm) = minimum distance from
        protein to box edge (1.0-1.2 is usual), Water name, and salts:
        NaCl, KCl, MgCl2, CaCl2 with concentrations (mol/L). "+ Add salt" adds
        more; the FIRST salt also neutralises the net charge.

  5 Simulation parameters
        Temp (K), Pressure (bar), NVT (ps), NPT (ps), Prod. (ns), dt (fs),
        Run on (auto / GPU / CPU), Max warns (keep 0), CPU threads (auto, 8, or
        2x8 for ranks x threads; the benchmark's suggestion is shown below it).

  6 Save
        "Save settings and write MDP files". The Status card then turns to
        READY TO RUN.

4.2 WALK-THROUGH A: A PROTEIN FROM THE PDB
------------------------------------------
Example: the Trp-cage mini-protein 1L2Y (fast, good for a first test).

  1. Card 1: type /home/me/md/trpcage (or D:\md\trpcage), press "Create folder".
  2. Card 2: "Protein structure" is selected. Press "Fetch PDB", type 1L2Y, leave
     chains empty, keep both boxes ticked:
       - Protein only: model 1, altloc A, MSE->MET, drop waters/ligands/ions
       - Rebuild missing atoms and internal loops (PDBFixer)
     Press "Fetch". The status line reports any missing residues (chain breaks).
     The structure is selected automatically. Press "Create project".
  3. Card 3: choose a force field, e.g. charmm36 (with water tip3p) or
     amber99sb-ildn (with tip3p).
  4. Card 4: dodecahedron, Edge 1.0, NaCl 0.15.
  5. Card 5: for a first test, short stages: NVT 50, NPT 50, Prod. 1.
  6. Card 6: "Save settings and write MDP files".
  7. Right side: Status shows READY TO RUN. Press "Run all to the end", or select
     a step and press "Run step" to go one at a time.

The steps, in order:
    1 Topology      pdb2gmx: coordinates + topology
    2 Box           editconf: put the protein in the box
    3 Solvate       solvate: fill with water
    4 Ions          grompp + genion: add salt, neutralise
    5 Minimisation  remove clashes
    6 NVT           heat to the target temperature (restrained)
    7 NPT           reach the target pressure and density (restrained)
    8 Production    the real simulation

About chain breaks: if residues are missing INSIDE a chain, pdb2gmx joins the gap
with one long bond, which is wrong. Keep "Rebuild missing ... loops (PDBFixer)"
ticked; if the gap cannot be rebuilt, the Topology check fails and says so. Choose
another structure or fill the gap (e.g. with a modelling tool) first.

4.3 WALK-THROUGH B: A PREPARED SYSTEM (STRUCTURE + TOPOLOGY)
------------------------------------------------------------
Use this when you already have a .gro/.pdb and a .top (e.g. from another tool).

  1. Card 1: create the project folder.
  2. Card 2: choose "Prepared system". "Import" the folder holding the structure,
     topology and any .itp files (files the .top #includes are copied too).
     Choose the structure and the topology, and "Start at": Box, Solvate, Ions or
     Minimisation, depending on how far your system already is.
  3. "Create project", then cards 3-6 as before.

4.4 WALK-THROUGH C: A CHARMM-GUI SYSTEM (MEMBRANE OR SOLUTION)
--------------------------------------------------------------
Membranes, ligands and complex systems are best built in CHARMM-GUI, then run here.
The tool runs CHARMM-GUI's own protocol (its numbered MDP files) exactly as its
README does, and adds checkpoint continuation between stages.

  1. In CHARMM-GUI, choose GROMACS output and download the archive; unpack it.
  2. Card 1: create a NEW, empty project folder (the output folder).
  3. Card 2: choose "Ready-made system folder". Give the CHARMM-GUI folder (or its
     gromacs/ subfolder) as the input folder. It is recognised and described
     (CHARMM36 or Amber, stages found). If the folder holds several structures,
     choose the starting one. The input folder is copied; the original is never
     changed.
  4. "Create project". Cards 3-4 become "Run settings" and "Save": set where to run
     (GPU/CPU), CPU threads and Max warns, then Save.
  5. The step list shows each stage (e.g. 6.0 minimisation, 6.1-6.6 equilibration,
     7 production) with its ensemble, length, temperature and restraints read from
     its MDP. Press "Run all to the end".

Notes:
  - CHARMM-GUI minimises for a fixed number of steps; if the force has not fallen
    below emtol, the check is a warning, not a failure (as in CHARMM-GUI itself).
  - Production runs as one continuous run instead of CHARMM-GUI's 10 chunks; extend
    it with "Continue from checkpoint" after raising nsteps in the MDP editor.

4.5 RUNNING, STOPPING, CONTINUING
---------------------------------
  - "Run step": runs the selected step. "Run all to the end": runs every remaining
    step in order and stops at a failure or a failed check.
  - "Stop": stops mdrun cleanly (it writes a checkpoint).
  - "Continue from checkpoint": resumes a stopped step from its checkpoint.
  - Each step is a script (.md-dashboard/run_<step>.sh) started in the background,
    so runs CONTINUE IF YOU CLOSE THE DASHBOARD. Reopen the project (card 1, Open)
    to follow them again.
  - MDP parameters panel: view or edit the selected step's MDP before it runs, then
    "Save MDP". Re-running a step marks the later steps as needing a re-run.
  - Step log panel: the live output of the selected step.

4.6 CHECKS AND WHAT TO DO WHEN A STEP FAILS
-------------------------------------------
After each step, checks run automatically and appear under the step:
    Topology      atom count, total charge, no long bonds
    Box/Solvate   box size and volume, waters added
    Ions          ions added, net charge 0
    Minimisation  maximum force below emtol, potential energy negative
    NVT           temperature near the target
    NPT           temperature, pressure, density
    Production    temperature, pressure, ns/day
Energy curves are saved as .xvg, .csv and .png under checks/ in the project.
Thresholds marked "rule of thumb" are sanity flags, not strict rules.

If a step fails, the Status card says which; the step shows the reason:
  - grompp warnings are listed with their text. Fix the cause; raise "Max warns"
    only if you understand and accept the warning.
  - GROMACS errors are shown with GROMACS's own message.
  - Fix the input or the MDP, then "Run step" again.


======================================================================================
5. MONITOR TAB: FOLLOW EVERY RUN
======================================================================================

Shows every simulation in one live table:
  - Runs on this machine are found automatically: any mdrun, whether started from
    GROMACS-TUI, a terminal or a script ("Find mdrun runs on this machine
    automatically" must be ticked).
  - "Watch" adds a log file or a folder (searched four levels deep, rescanned every
    30 s), e.g. a drive of finished runs or a folder synced from a cluster.
    "Stop watching" removes it. The watch list is remembered.

Columns: status, progress, simulated / target time, ns/day, time left, temperature,
warnings, and how long ago the log was last written. The line above shows GPU use.

Status meanings:
    running            an mdrun on this machine is writing the log
    complete           finished normally
    stopped            stopped by a signal, or its process ended
    error              GROMACS wrote a fatal error
    not running here   unfinished log with no local process: running elsewhere, or
                       stopped; "last write" tells you which

Select a row to see its details (folder, PID, command line, energies).
  - "Stop run (writes checkpoint)" stops it cleanly.
  - "Open in GROMACS-TUI" opens the run's project.


======================================================================================
6. TOOLS TAB
======================================================================================

6.1 FORCE-FIELD CONVERTER  (needs parmed: install it on the Home tab)
  Conversions: AMBER (prmtop + inpcrd/rst7) -> GROMACS; CHARMM (psf + crd/pdb +
  parameter files or a toppar folder) -> GROMACS; GROMACS -> AMBER; GROMACS -> CHARMM.
  Choose the conversion, give the input files, an output folder and a file name,
  press "Convert". ALWAYS compare atom count and total charge, and run a short
  minimisation of the result before trusting it.

6.2 MDP WRITER
  Stage (minimisation, NVT, NPT, production, ions), force-field family (sets the
  correct cut-offs: CHARMM 1.2 nm with force-switch; AMBER/OPLS 1.0 nm), temperature,
  pressure, time step, length, position restraints. "Generate", edit the text if
  needed, "Save MDP".

6.3 CLUSTER JOB SCRIPT
  Scheduler: SLURM, PBS Pro, Torque, SGE, LSF or plain bash. Set job name,
  walltime, nodes, MPI ranks, OpenMP threads, GPUs, memory, output name and the
  environment set-up lines your cluster needs (e.g. module load gromacs).
  Optionally build the .tpr inside the job with grompp. The script runs mdrun with
  -cpi and a -maxh just under the walltime, so when the job hits its time limit you
  can simply resubmit the same script and it continues from the checkpoint.
  "Generate", check, "Save script", then on the cluster: sbatch job.sh (SLURM),
  qsub job.sh (PBS/Torque/SGE) or bsub < job.sh (LSF).


======================================================================================
7. ANALYSIS TAB
======================================================================================

Press "Structural", then RMSD, RMSF or RoG (radius of gyration). Give:
  - Topology (.tpr) and trajectory (.xtc/.trr) of the same system
  - an optional index (.ndx) and the group to analyse (e.g. Backbone, C-alpha)
  - start and end time in ns (-1 = to the end)
  - a folder for the results
Results are saved as data and plots in the chosen folder. "Back" returns.
Thermodynamic analysis is planned and not yet active.


======================================================================================
8. COMMAND-LINE USE (WITHOUT THE INTERFACE)
======================================================================================

  python dashboard.py                          start the interface
  python dashboard.py --check-environment      check packages and GROMACS, then exit
  python dashboard.py --log run.log --mdp run.mdp        live dashboard of one run
  python dashboard.py --log run.log --mdp run.mdp --once one snapshot

  python benchmark.py --help                   all benchmark options
  Examples:
    python benchmark.py --preset quick
    python benchmark.py --tpr mine=bench.tpr --modes gpu-all --threads scan \
                        --repeats 3 --sustained 10 --out ~/bench_results
    python benchmark.py --tpr mine=bench.tpr --modes gpu-all --threads 2,4,8 \
                        --no-tune-pme --out ~/bench_notune


======================================================================================
9. WHERE THINGS ARE SAVED
======================================================================================

  Project folder (GROMACS-TUI):
    downloads/               fetched PDB files
    mdp/                     MDP files of each step
    checks/                  energy curves (.xvg, .csv, .png)
    *.gro *.tpr *.xtc *.edr *.log *.cpt      GROMACS inputs and outputs
    .md-dashboard/project.json               settings, step states and checks
    .md-dashboard/run_<step>.sh              the exact commands of each step
  Benchmark results folder: summary.md and the files listed in 3.5.
  GROMACS builds: ~/software/gromacs-<version>-<cpu|cuda>, with the build log
    md-dashboard-build.log.
  Dashboard settings (chosen gmx, watched folders, benchmark thread advice): saved
    automatically in your user settings.


======================================================================================
10. TROUBLESHOOTING
======================================================================================

  "Permission denied: /mnt/D"
      Use the drive letter in lower case (/mnt/d/...) or a Windows path (D:\...);
      the tool converts it.

  A field or button is grey
      An earlier card is not done yet; the hint line under it says what to do.
      In card 2 the input type is fixed while a project is open: Close or Start over.

  Old text appears after reopening
      Fields start empty at every launch; use "Start over" to clear an open project.

  Ions step: "No such group"
      "Water name" (card 4) must be the molecule name in the topology (SOL, or TIP3
      for CHARMM36), not the water model name. The tool falls back to the water
      molecule solvate wrote.

  Topology step fails with "Long Bond"
      The structure has a gap inside a chain. Fetch again with PDBFixer ticked, or
      use another structure.

  GPU not used
      Check the Home tab: GROMACS must say "GPU support: CUDA". Otherwise build the
      GPU version (Get and build GROMACS, "GPU (NVIDIA CUDA)").

  Simulation slower than expected
      Laptop: run on mains power with a full battery and good airflow (a cooling
      pad helps). Run the benchmark with your own system to choose CPU threads.

  The dashboard was closed during a run
      The run continues. Reopen the project (GROMACS-TUI card 1, Open) or find it in
      the Monitor tab.


======================================================================================
11. QUICK REFERENCE
======================================================================================

  First time on a machine:
    Home: install missing packages -> check GROMACS (or build it) -> add CHARMM36
    if needed -> benchmark with your own system on full power -> "Use for
    GROMACS-TUI runs".

  A new simulation:
    GROMACS-TUI: 1 Create folder -> 2 choose input, Import or Fetch, Create project
    -> 3 force field -> 4 box, water, salts -> 5 parameters -> 6 Save ->
    Run all to the end.

  Watching:
    Monitor tab: everything running here appears by itself; Watch a folder for
    other runs.

  On a cluster:
    Tools -> Cluster job script -> Save script -> submit; resubmit to continue.
