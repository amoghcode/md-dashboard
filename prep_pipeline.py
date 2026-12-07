"""Step-by-step GROMACS system preparation and simulation (the GROMACS-TUI tab).

A project is one folder using the file names of the standard GROMACS protein-in-water
workflow (processed.gro -> newbox.gro -> solv.gro -> solv_ions.gro -> em -> nvt -> npt -> md).

Every step is written to `.md-dashboard/run_<step>.sh` and launched detached, so the
exact commands are kept with the data and long runs survive closing the dashboard.
The script records its exit code; stopping sends SIGTERM, which makes mdrun write a
checkpoint that "continue" resumes from. After a step succeeds, `check_step` reads its
outputs and reports what a person would look at before going on (charge, box, ions,
minimisation convergence, temperature, pressure, density, performance).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Sequence

META = ".md-dashboard"


# ----------------------------------------------------------------------------- steps

@dataclass(frozen=True)
class Step:
    key: str
    title: str
    tool: str
    summary: str
    mdp: str | None = None       # MDP file used (in mdp/)
    mdrun: bool = False          # long-running; has a progress view and checkpoint


STEPS: tuple[Step, ...] = (
    Step("topology", "Topology", "pdb2gmx",
         "Build the topology from the protein structure with the chosen force field and water model."),
    Step("box", "Box", "editconf",
         "Centre the molecule and put it in a periodic box with a minimum distance to the box edge."),
    Step("solvate", "Solvate", "solvate", "Fill the box with water and add the waters to the topology."),
    Step("ions", "Ions", "grompp + genion",
         "Replace water molecules with ions to neutralise the system and reach the salt concentration.",
         mdp="ions"),
    Step("em", "Minimisation", "grompp + mdrun",
         "Steepest-descent energy minimisation to remove clashes before dynamics.", mdp="em", mdrun=True),
    Step("nvt", "NVT", "grompp + mdrun",
         "Equilibrate temperature at constant volume with heavy atoms position-restrained.", mdp="nvt", mdrun=True),
    Step("npt", "NPT", "grompp + mdrun",
         "Equilibrate pressure and density at constant pressure, still position-restrained.", mdp="npt", mdrun=True),
    Step("md", "Production", "grompp + mdrun",
         "Unrestrained production run; this is the trajectory you analyse.", mdp="md", mdrun=True),
)
STEP_KEYS = tuple(step.key for step in STEPS)
STEP_BY_KEY = {step.key: step for step in STEPS}

# File each step reads as its starting coordinates, and writes.
INPUT_COORDINATES = {"box": "processed.gro", "solvate": "newbox.gro", "ions": "solv.gro",
                     "em": "solv_ions.gro", "nvt": "em.gro", "npt": "nvt.gro", "md": "npt.gro"}
START_STEPS = ("box", "solvate", "ions", "em")  # where a prepared system may enter


# -------------------------------------------------------------------------- settings

@dataclass
class Settings:
    mode: str = "pdb"                 # "pdb" (run pdb2gmx) or "prepared" (structure + topology)
    structure: str = ""
    topology: str = ""
    start_at: str = "box"
    forcefield: str = ""
    water: str = ""
    ignh: bool = True
    family: str = ""                  # charmm | amber | opls | gromos | generic
    box_type: str = "dodecahedron"
    box_distance: float = 1.0
    salt: str = "NaCl"
    concentration: float = 0.15
    neutralize: bool = True
    solvent_group: str = "SOL"
    temperature: float = 300.0
    pressure: float = 1.0
    dt_fs: float = 2.0
    nvt_ps: float = 100.0
    npt_ps: float = 100.0
    md_ns: float = 10.0
    device: str = "auto"              # auto | cpu | gpu
    maxwarn: int = 0
    seed: int = field(default_factory=lambda: random.randint(1, 2**31 - 1))

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def forcefield_family(name: str) -> str:
    lowered = name.lower()
    for prefix, family in (("charmm", "charmm"), ("amber", "amber"), ("opls", "opls"), ("gromos", "gromos")):
        if lowered.startswith(prefix):
            return family
    return "generic"


# Nonbonded settings recommended for each force-field family.
NONBONDED = {
    "charmm": ("CHARMM: 1.2 nm cut-offs with force-switched LJ from 1.0 nm, no dispersion correction",
               {"rcoulomb": "1.2", "vdwtype": "Cut-off", "vdw-modifier": "Force-switch",
                "rvdw-switch": "1.0", "rvdw": "1.2", "DispCorr": "no"}),
    "amber": ("AMBER: 1.0 nm cut-offs with long-range dispersion correction",
              {"rcoulomb": "1.0", "vdwtype": "Cut-off", "vdw-modifier": "Potential-shift",
               "rvdw": "1.0", "DispCorr": "EnerPres"}),
    "opls": ("OPLS-AA: 1.0 nm cut-offs with long-range dispersion correction",
             {"rcoulomb": "1.0", "vdwtype": "Cut-off", "vdw-modifier": "Potential-shift",
              "rvdw": "1.0", "DispCorr": "EnerPres"}),
    "gromos": ("GROMOS: 1.4 nm cut-offs (check the recommendation for your parameter set)",
               {"rcoulomb": "1.4", "vdwtype": "Cut-off", "vdw-modifier": "Potential-shift",
                "rvdw": "1.4", "DispCorr": "EnerPres"}),
    "generic": ("Unknown force field: generic 1.0 nm cut-offs; set these from your force field's documentation",
                {"rcoulomb": "1.0", "vdwtype": "Cut-off", "vdw-modifier": "Potential-shift",
                 "rvdw": "1.0", "DispCorr": "EnerPres"}),
}


def _mdp(lines: list[tuple[str, object]], header: str) -> str:
    width = max(len(key) for key, _ in lines if key)
    out = [f"; {line}" for line in header.splitlines()]
    for key, value in lines:
        out.append("" if not key else f"{key:<{width}} = {value}")
    return "\n".join(out) + "\n"


def mdp_text(kind: str, s: Settings) -> str:
    """Generated MDP for ions | em | nvt | npt | md."""
    family = s.family or "generic"
    note, nb = NONBONDED[family]
    dt_ps = s.dt_fs / 1000.0
    nonbonded = [("", ""), ("cutoff-scheme", "Verlet"), ("nstlist", 10), ("pbc", "xyz"),
                 ("coulombtype", "PME"), *nb.items()]
    header = f"Generated by md-dashboard ({kind}). {note}.\nEdit freely; the dashboard keeps your changes."
    if kind == "ions":
        # Only used to build the .tpr that genion reads. The system is not neutral yet, so
        # use plain cut-off electrostatics (as the GROMACS tutorial does) instead of PME,
        # which would rightly warn about a net charge.
        plain = [(k, v) for k, v in nonbonded if k != "coulombtype"]
        body = [("integrator", "steep"), ("emtol", "1000.0"), ("emstep", "0.01"), ("nsteps", 50000),
                *plain[:4], ("coulombtype", "Cut-off"), *plain[4:]]
        return _mdp(body, header)
    if kind == "em":
        body = [("integrator", "steep"), ("emtol", "1000.0"), ("emstep", "0.01"), ("nsteps", 50000),
                ("nstenergy", 100), *nonbonded]
        return _mdp(body, header)

    temperature = f"{s.temperature:g}"
    steps = {"nvt": s.nvt_ps / dt_ps, "npt": s.npt_ps / dt_ps, "md": s.md_ns * 1000 / dt_ps}[kind]
    output_every = 5000 if kind == "md" else 500
    body: list[tuple[str, object]] = []
    if kind in ("nvt", "npt"):
        body.append(("define", "-DPOSRES"))
    body += [
        ("integrator", "md"), ("dt", f"{dt_ps:g}"), ("nsteps", int(round(steps))),
        ("", ""),
        ("nstxout-compressed", output_every), ("nstvout", 0), ("nstfout", 0),
        ("nstenergy", output_every), ("nstlog", output_every), ("nstcalcenergy", 100),
        ("", ""),
        ("continuation", "no" if kind == "nvt" else "yes"),
        ("constraint-algorithm", "lincs"), ("constraints", "h-bonds"), ("lincs-iter", 1), ("lincs-order", 4),
        *nonbonded,
        ("", ""),
        ("tcoupl", "V-rescale"), ("tc-grps", "System"), ("tau-t", "0.1"), ("ref-t", temperature),
    ]
    if kind == "nvt":
        body += [("pcoupl", "no"), ("", ""), ("gen-vel", "yes"), ("gen-temp", temperature),
                 ("gen-seed", s.seed)]
    else:
        body += [("pcoupl", "C-rescale"), ("pcoupltype", "isotropic"), ("tau-p", "2.0"),
                 ("ref-p", f"{s.pressure:g}"), ("compressibility", "4.5e-5")]
        if kind == "npt":
            body.append(("refcoord-scaling", "com"))
        body += [("", ""), ("gen-vel", "no")]
    return _mdp(body, header)


# --------------------------------------------------------------- force-field files

def gromacs_data_top(gmx: Sequence[str], env: dict[str, str] | None = None) -> Path | None:
    """share/gromacs/top of the gmx installation (from `gmx --version`)."""
    try:
        result = subprocess.run([*gmx, "--version"], capture_output=True, text=True, timeout=20,
                                check=False, errors="replace", env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"Data prefix:\s*(.+)", result.stdout + result.stderr)
    if not match:
        return None
    top = Path(match.group(1).strip()) / "share" / "gromacs" / "top"
    return top if top.is_dir() else None


def list_forcefields(top: Path | None, project: Path | None) -> list[tuple[str, Path]]:
    """(name, folder) of *.ff folders in the project (custom) and the GROMACS data directory."""
    found: dict[str, Path] = {}
    for base in (project, top):
        if base and base.is_dir():
            for folder in sorted(base.glob("*.ff")):
                if (folder / "forcefield.itp").exists():
                    found.setdefault(folder.name[:-3], folder)
    return list(found.items())


def water_models(ff_dir: Path) -> list[tuple[str, str, bool]]:
    """(name, description, recommended) from watermodels.dat."""
    models = []
    try:
        lines = (ff_dir / "watermodels.dat").read_text(errors="replace").splitlines()
    except OSError:
        return models
    for line in lines:
        parts = line.split(None, 2)
        if len(parts) >= 2 and not line.startswith((";", "#")):
            description = parts[2].strip() if len(parts) > 2 else parts[1]
            models.append((parts[0], description, "recommended" in description.lower()))
    return models


def solvent_box(water: str) -> str:
    """Pre-equilibrated water box shipped with GROMACS matching the number of sites."""
    lowered = water.lower()
    if lowered.startswith("tip5p"):
        return "tip5p.gro"
    if lowered.startswith(("tip4p", "opc")) and lowered != "opc3":
        return "tip4p.gro"
    return "spc216.gro"


ION_NAMES = {"NA": ("NA", "SOD", "NA+", "Na+", "Na"), "K": ("K", "POT", "K+"), "CL": ("CL", "CLA", "CL-", "Cl-", "Cl")}


def molecule_types(folders: Sequence[Path]) -> set[str]:
    names: set[str] = set()
    for folder in folders:
        if not folder.is_dir():
            continue
        for itp in folder.rglob("*.itp"):
            try:
                text = itp.read_text(errors="replace")
            except OSError:
                continue
            for match in re.finditer(r"\[\s*moleculetype\s*\][^\n]*\n(?:\s*;[^\n]*\n|\s*\n)*\s*(\S+)", text):
                names.add(match.group(1))
    return names


def ion_names(salt: str, folders: Sequence[Path]) -> tuple[str | None, str | None]:
    """Cation and anion molecule names the force field defines for NaCl or KCl."""
    available = molecule_types(folders)
    cation_key = "K" if salt.upper() == "KCL" else "NA"
    pick = lambda key: next((n for n in ION_NAMES[key] if n in available), None)  # noqa: E731
    return pick(cation_key), pick("CL")


def copy_includes(topology: Path, destination: Path) -> list[str]:
    """Copy every file the topology #includes (recursively) that lives beside it, keeping
    relative paths. Includes found only in the GROMACS data directory are left to grompp."""
    base = topology.parent.resolve()
    queue, seen, copied = [topology.resolve()], set(), []
    while queue:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        for include in topology_includes(current):
            candidate = (current.parent / include).resolve()
            if not candidate.is_file() or (base not in candidate.parents):
                continue
            relative = candidate.relative_to(base)
            target = destination / relative
            if candidate not in seen:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, target)
                copied.append(str(relative))
                queue.append(candidate)
    return copied


def topology_includes(top_file: Path) -> list[str]:
    try:
        return re.findall(r'^\s*#include\s+"([^"]+)"', top_file.read_text(errors="replace"), re.MULTILINE)
    except OSError:
        return []


def detect_from_topology(top_file: Path) -> tuple[str, str]:
    """(force field, water model) named in a topology's #include lines, if any."""
    forcefield = water = ""
    for include in topology_includes(top_file):
        parts = Path(include).parts
        if len(parts) >= 2 and parts[0].endswith(".ff"):
            if parts[1] == "forcefield.itp":
                forcefield = parts[0][:-3]
            elif re.fullmatch(r"(tip\w+|spc\w*|opc\w*)\.itp", parts[1]):
                water = parts[1][:-4]
    return forcefield, water


def topology_molecules(top_file: Path) -> list[tuple[str, int]]:
    try:
        text = top_file.read_text(errors="replace")
    except OSError:
        return []
    section = re.split(r"\[\s*molecules\s*\]", text)
    if len(section) < 2:
        return []
    molecules = []
    for line in section[-1].splitlines():
        line = line.split(";")[0].strip()
        if line.startswith("["):
            break
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            molecules.append((parts[0], int(parts[1])))
    return molecules


# ------------------------------------------------------------------------- project

@dataclass
class Check:
    level: str          # ok | warn | fail | info
    message: str


@dataclass
class StepRecord:
    status: str = "pending"
    started: float | None = None
    finished: float | None = None
    exit_code: int | None = None
    checks: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class Project:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        self.meta = self.root / META
        self.settings = Settings()
        self.records: dict[str, StepRecord] = {key: StepRecord() for key in STEP_KEYS}

    # -- persistence
    @property
    def state_file(self) -> Path:
        return self.meta / "project.json"

    def exists(self) -> bool:
        return self.state_file.exists()

    def load(self) -> "Project":
        data = json.loads(self.state_file.read_text())
        self.settings = Settings.from_dict(data.get("settings", {}))
        for key, record in data.get("steps", {}).items():
            if key in self.records:
                self.records[key] = StepRecord(**{k: v for k, v in record.items()
                                                  if k in StepRecord.__dataclass_fields__})
        return self

    def save(self) -> None:
        self.meta.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "settings": asdict(self.settings),
                "steps": {key: asdict(record) for key, record in self.records.items()}}
        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(self.state_file)

    # -- set-up
    def create(self, settings: Settings) -> list[str]:
        """Create the folder layout, copy inputs and write MDPs. Returns what was done."""
        done = []
        self.settings = settings
        for sub in ("mdp", "logs", "checks", META):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        structure = Path(settings.structure).expanduser()
        if not structure.is_file():
            raise ValueError(f"Structure file not found: {structure}")
        if settings.mode == "pdb":
            target = self.root / f"input{structure.suffix.lower()}"
            shutil.copy2(structure, target)
            done.append(f"Copied {structure.name} → {target.name}")
        else:
            topology = Path(settings.topology).expanduser()
            if not topology.is_file():
                raise ValueError(f"Topology file not found: {topology}")
            if settings.start_at not in START_STEPS:
                raise ValueError(f"A prepared system can start at {', '.join(START_STEPS)}.")
            if structure.suffix.lower() == ".gro":
                target = self.root / INPUT_COORDINATES[settings.start_at]
            elif settings.start_at == "box":
                target = self.root / f"input{structure.suffix.lower()}"
            else:
                raise ValueError("Starting after the Box step needs a .gro structure (with its box vectors).")
            shutil.copy2(structure, target)
            done.append(f"Copied {structure.name} → {target.name}")
            shutil.copy2(topology, self.root / "topol.top")
            done.append(f"Copied {topology.name} → topol.top")
            copied = copy_includes(topology, self.root)
            if copied:
                done.append(f"Copied {len(copied)} included file(s): " + ", ".join(copied[:6])
                            + (" …" if len(copied) > 6 else ""))
            shutil.copy2(self.root / "topol.top", self.meta / f"topol.after-{self._before(settings.start_at)}.top")
            for key in STEP_KEYS[: STEP_KEYS.index(settings.start_at)]:
                self.records[key] = StepRecord(status="provided")
        done += self.write_mdps(overwrite=True)
        self.save()
        return done

    def _before(self, key: str) -> str:
        index = STEP_KEYS.index(key)
        return STEP_KEYS[index - 1] if index else "input"

    def mdp_path(self, kind: str) -> Path:
        return self.root / "mdp" / f"{kind}.mdp"

    def write_mdps(self, overwrite: bool = False) -> list[str]:
        written = []
        (self.root / "mdp").mkdir(parents=True, exist_ok=True)
        for kind in ("ions", "em", "nvt", "npt", "md"):
            path = self.mdp_path(kind)
            if overwrite or not path.exists():
                path.write_text(mdp_text(kind, self.settings))
                written.append(f"Wrote mdp/{kind}.mdp")
        return written

    def forcefield_folders(self, data_top: Path | None) -> list[Path]:
        folders = [self.root]
        name = self.settings.forcefield
        if name:
            for base in (self.root, data_top):
                if base and (base / f"{name}.ff").is_dir():
                    folders.append(base / f"{name}.ff")
                    break
        return folders

    # -- status
    def _exit_file(self, key: str) -> Path:
        return self.meta / f"{key}.exit"

    def _pid_file(self, key: str) -> Path:
        return self.meta / f"{key}.pid"

    def log_file(self, key: str) -> Path:
        return self.root / "logs" / f"{key}.log"

    def script_file(self, key: str) -> Path:
        return self.meta / f"run_{key}.sh"

    def _alive(self, key: str) -> bool:
        try:
            pid = int(self._pid_file(key).read_text().strip())
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
        except (OSError, ValueError):
            return False
        return f"run_{key}.sh" in cmdline

    def refresh(self) -> list[str]:
        """Update records from pid/exit files. Returns keys that just finished."""
        finished = []
        for key, record in self.records.items():
            if record.status != "running":
                continue
            exit_file = self._exit_file(key)
            if exit_file.exists():
                try:
                    code = int(exit_file.read_text().strip() or "1")
                except ValueError:
                    code = 1
                record.exit_code = code
                record.finished = time.time()
                record.status = "done" if code == 0 else "stopped" if code in (130, 143) else "failed"
                finished.append(key)
            elif not self._alive(key):
                record.status, record.finished = "stopped", time.time()
                finished.append(key)
        if finished:
            self.save()
        return finished

    def display_status(self, key: str) -> str:
        """Record status, or 'stale' when an earlier step was re-run after this one finished."""
        record = self.records[key]
        if record.status != "done":
            return record.status
        for earlier in STEP_KEYS[: STEP_KEYS.index(key)]:
            other = self.records[earlier]
            if other.status == "done" and other.finished and record.finished and other.finished > record.finished:
                return "stale"
        return "done"

    def running_step(self) -> str | None:
        return next((k for k, r in self.records.items() if r.status == "running"), None)

    def next_step(self) -> str | None:
        for key in STEP_KEYS:
            if self.display_status(key) not in ("done", "provided"):
                return key
        return None

    def blocker(self, key: str) -> str | None:
        """Why `key` cannot run now, or None."""
        running = self.running_step()
        if running:
            return f"{STEP_BY_KEY[running].title} is running."
        for earlier in STEP_KEYS[: STEP_KEYS.index(key)]:
            status = self.display_status(earlier)
            if status not in ("done", "provided"):
                return f"Run {STEP_BY_KEY[earlier].title} first ({status})."
        if self.records[key].status == "provided":
            return "This step was provided by your prepared system."
        return None

    def can_continue(self, key: str) -> bool:
        return (STEP_BY_KEY[key].mdrun and self.records[key].status == "stopped"
                and (self.root / f"{key}.cpt").exists() and (self.root / f"{key}.tpr").exists())

    # -- scripts
    def commands(self, key: str, gmx: Sequence[str], data_top: Path | None, resume: bool = False) -> list[str]:
        s = self.settings
        g = '"${GMX[@]}"'
        maxwarn = f" -maxwarn {int(s.maxwarn)}" if s.maxwarn else ""
        gpu = {"auto": "", "cpu": " -nb cpu -pme cpu -bonded cpu",
               "gpu": " -nb gpu -pme gpu -bonded gpu"}.get(s.device, "")
        if key == "topology":
            source = next(self.root.glob("input.*"), None)
            if not source:
                raise ValueError("No input structure in the project; set up the project again.")
            ignh = " -ignh" if s.ignh else ""
            return [f"{g} pdb2gmx -f {shlex.quote(source.name)} -o processed.gro -p topol.top -i posre.itp "
                    f"-ff {shlex.quote(s.forcefield)} -water {shlex.quote(s.water)}{ignh}"]
        if key == "box":
            source = "processed.gro" if (self.root / "processed.gro").exists() else \
                next((p.name for p in self.root.glob("input.*")), "processed.gro")
            return [f"{g} editconf -f {shlex.quote(source)} -o newbox.gro -c "
                    f"-d {s.box_distance:g} -bt {shlex.quote(s.box_type)}"]
        if key == "solvate":
            return [f"cp {META}/topol.after-box.top topol.top",
                    f"{g} solvate -cp newbox.gro -cs {solvent_box(s.water)} -o solv.gro -p topol.top"]
        if key == "ions":
            cation, anion = ion_names(s.salt, self.forcefield_folders(data_top))
            if not cation or not anion:
                raise ValueError(f"Could not find {s.salt} ion names in the force field "
                                 f"({s.forcefield or 'topology folder'}).")
            neutral = " -neutral" if s.neutralize else ""
            return [f"cp {META}/topol.after-solvate.top topol.top",
                    f"{g} grompp -f mdp/ions.mdp -c solv.gro -p topol.top -o ions.tpr{maxwarn}",
                    f"printf '%s\\n' {shlex.quote(s.solvent_group)} | {g} genion -s ions.tpr -o solv_ions.gro "
                    f"-p topol.top -pname {cation} -nname {anion} -conc {s.concentration:g}{neutral}"]
        step = STEP_BY_KEY[key]
        energy = {
            "em": ["Potential"],
            "nvt": ["Temperature"],
            "npt": ["Temperature", "Pressure", "Density"],
            "md": ["Temperature", "Pressure", "Potential"],
        }[key]
        extract = [f"printf '%s\\n\\n' {term} | {g} energy -f {key}.edr -o checks/{key}_{term.lower()}.xvg"
                   for term in energy]
        if resume:
            return [f"{g} mdrun -deffnm {key} -cpi {key}.cpt{gpu}", *extract]
        coordinates = INPUT_COORDINATES[key]
        grompp = f"{g} grompp -f mdp/{step.mdp}.mdp -c {coordinates} -p topol.top -o {key}.tpr{maxwarn}"
        if key in ("nvt", "npt"):
            grompp += f" -r {coordinates}"
        if key in ("npt", "md"):
            grompp += f" -t {INPUT_COORDINATES[key].replace('.gro', '.cpt')}"
        mdrun = f"{g} mdrun -deffnm {key}{'' if key == 'em' else gpu}"
        return [grompp, mdrun, *extract]

    def write_script(self, key: str, gmx: Sequence[str], data_top: Path | None, resume: bool = False) -> Path:
        lines = self.commands(key, gmx, data_top, resume)
        body = "\n".join(lines)
        script = f"""#!/usr/bin/env bash
# md-dashboard step '{key}' ({STEP_BY_KEY[key].title}) — generated {time.strftime('%Y-%m-%d %H:%M:%S')}
# Re-run by hand from the project folder with: bash {META}/run_{key}.sh
set -euo pipefail
trap 'exit 143' TERM INT
trap 'echo $? > {META}/{key}.exit' EXIT
cd {shlex.quote(str(self.root))}
GMX=({' '.join(shlex.quote(part) for part in gmx)})
export GMX_MAXBACKUP=-1
PS4='+ '
set -x
{body}
cp topol.top {META}/topol.after-{key}.top 2>/dev/null || true
"""
        path = self.script_file(key)
        path.write_text(script)
        path.chmod(0o755)
        return path

    def launch(self, key: str, gmx: Sequence[str], env: dict[str, str], data_top: Path | None,
               resume: bool = False) -> None:
        problem = self.blocker(key) if not resume else (self.running_step() and "Another step is running.")
        if problem:
            raise ValueError(problem)
        script = self.write_script(key, gmx, data_top, resume)
        for path in (self._exit_file(key), self._pid_file(key)):
            path.unlink(missing_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        log = self.log_file(key)
        with open(log, "a" if resume else "w") as handle:
            handle.write(f"### {'Continuing' if resume else 'Running'} {STEP_BY_KEY[key].title} "
                         f"at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            handle.flush()
            process = subprocess.Popen(["bash", str(script)], cwd=self.root, stdout=handle,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       env=env, start_new_session=True)
        self._pid_file(key).write_text(str(process.pid))
        record = self.records[key]
        record.status, record.started, record.finished = "running", time.time(), None
        record.exit_code = None
        if not resume:
            record.checks, record.metrics = [], {}
        self.save()

    def stop(self, key: str) -> None:
        try:
            pid = int(self._pid_file(key).read_text().strip())
        except (OSError, ValueError):
            return
        if self._alive(key):
            os.killpg(pid, signal.SIGTERM)


# --------------------------------------------------------------------------- checks

def read_xvg(path: Path) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return xs, ys
    for line in lines:
        if line.startswith(("#", "@")) or not line.strip():
            continue
        parts = line.split()
        try:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
        except (IndexError, ValueError):
            continue
    return xs, ys


def save_series(xvg: Path, x_label: str, y_label: str, title: str) -> tuple[list[float], list[float]]:
    """Write <name>.csv and, when matplotlib is available, <name>.png next to the .xvg."""
    xs, ys = read_xvg(xvg)
    if not xs:
        return xs, ys
    csv = xvg.with_suffix(".csv")
    csv.write_text(f"{x_label},{y_label}\n" + "".join(f"{x:g},{y:g}\n" for x, y in zip(xs, ys)))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
        ax.plot(xs, ys, linewidth=0.8)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(xvg.with_suffix(".png"))
        plt.close(fig)
    except Exception:
        pass
    return xs, ys


def _mean_sd(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _mdp_value(path: Path, key: str) -> str | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    pattern = re.compile(rf"^\s*{key.replace('-', '[-_]')}\s*=\s*([^;\n]+)", re.IGNORECASE | re.MULTILINE)
    match = pattern.search(text)
    return match.group(1).strip() if match else None


def _gro_atoms_and_box(path: Path) -> tuple[int | None, list[float]]:
    try:
        lines = path.read_text(errors="replace").splitlines()
        return int(lines[1].strip()), [float(v) for v in lines[-1].split()]
    except (OSError, IndexError, ValueError):
        return None, []


def check_step(project: Project, key: str) -> tuple[list[Check], dict]:
    root, s = project.root, project.settings
    log = project.log_file(key).read_text(errors="replace") if project.log_file(key).exists() else ""
    checks: list[Check] = []
    metrics: dict = {}
    add = lambda level, message: checks.append(Check(level, message))  # noqa: E731

    if key == "topology":
        charges = re.findall(r"Total charge(?: in system)?\s+(-?\d+\.?\d*)", log)
        atoms, _ = _gro_atoms_and_box(root / "processed.gro")
        if atoms:
            add("ok", f"processed.gro written: {atoms} atoms.")
            metrics["atoms"] = atoms
        if charges:
            charge = float(charges[-1])
            metrics["charge"] = charge
            add("info", f"Total charge {charge:+g} e; the Ions step neutralises it.")
        add("info", f"Force field {s.forcefield}, water {s.water}.")
    elif key == "box":
        atoms, box = _gro_atoms_and_box(root / "newbox.gro")
        if box:
            metrics["box_nm"] = box[:3]
            add("ok", f"{s.box_type} box, {s.box_distance:g} nm to the edge; box vectors "
                      f"{' × '.join(f'{v:.2f}' for v in box[:3])} nm.")
        volume = re.findall(r"new box volume\s*:\s*([\d.]+)", log)
        if volume:
            metrics["volume_nm3"] = float(volume[-1])
            add("info", f"Box volume {float(volume[-1]):.1f} nm³.")
    elif key == "solvate":
        waters = dict(topology_molecules(root / "topol.top")).get(s.solvent_group)
        if waters:
            metrics["waters"] = waters
            add("ok", f"Added {waters} {s.solvent_group} molecules ({solvent_box(s.water)}).")
        else:
            add("warn", f"No '{s.solvent_group}' entry in [ molecules ]; check the solvent group name.")
    elif key == "ions":
        before = re.findall(r"System has non-zero total charge:\s*(-?\d+\.?\d*)", log)
        added = re.search(r"Will try to add (\d+) (\S+) ions and (\d+) (\S+) ions", log)
        if added:
            n_pos, cation, n_neg, anion = int(added.group(1)), added.group(2), int(added.group(3)), added.group(4)
            metrics.update(cations=n_pos, anions=n_neg, cation=cation, anion=anion)
            add("ok", f"Added {n_pos} {cation} and {n_neg} {anion}.")
            charge = float(before[-1]) if before else 0.0
            final = charge + n_pos - n_neg
            metrics["net_charge"] = final
            if s.neutralize and abs(final) > 1e-3:
                add("fail", f"Net charge after ions is {final:+g} e (expected 0).")
            else:
                add("ok", f"Net charge {charge:+g} e → {final:+g} e.")
        else:
            add("warn", "Could not read the number of ions added from the genion output.")
    elif key == "em":
        converged = re.search(r"converged to Fmax < (\S+) in (\d+) steps", log)
        epot = re.search(r"Potential Energy\s*=\s*(-?[\d.eE+]+)", log)
        fmax = re.search(r"Maximum force\s*=\s*([\d.eE+]+) on atom (\d+)", log)
        emtol = float(_mdp_value(project.mdp_path("em"), "emtol") or 1000)
        if epot:
            metrics["potential_kj_mol"] = float(epot.group(1))
        if fmax:
            metrics["fmax"] = float(fmax.group(1))
        if converged:
            add("ok", f"Converged in {converged.group(2)} steps (Fmax < {emtol:g} kJ/mol/nm).")
        elif fmax and float(fmax.group(1)) < emtol:
            add("ok", f"Fmax {float(fmax.group(1)):.1f} < {emtol:g} kJ/mol/nm.")
        else:
            add("fail", "Minimisation did not reach Fmax < emtol"
                        + (f" (Fmax {float(fmax.group(1)):.3g} on atom {fmax.group(2)})." if fmax else "."))
        if epot:
            value = float(epot.group(1))
            add("ok" if value < 0 else "fail", f"Potential energy {value:.4g} kJ/mol"
                + ("" if value < 0 else " is positive; the structure has severe clashes."))
        save_series(root / "checks" / "em_potential.xvg", "Step", "Potential (kJ/mol)", "Energy minimisation")
    elif key in ("nvt", "npt", "md"):
        target_t = float(_mdp_value(project.mdp_path(key), "ref-t") or s.temperature)
        _, temps = save_series(root / "checks" / f"{key}_temperature.xvg", "Time (ps)", "Temperature (K)",
                               f"{key.upper()} temperature")
        if temps:
            mean, sd = _mean_sd(temps)
            metrics["temperature_mean"], metrics["temperature_sd"] = mean, sd
            off = abs(mean - target_t)
            add("ok" if off <= 5 else "warn",
                f"Temperature {mean:.1f} ± {sd:.1f} K (target {target_t:g} K"
                + ("" if off <= 5 else "; average more than 5 K off — rule of thumb") + ").")
        if key in ("npt", "md"):
            _, pressures = save_series(root / "checks" / f"{key}_pressure.xvg", "Time (ps)", "Pressure (bar)",
                                       f"{key.upper()} pressure")
            if pressures:
                mean, sd = _mean_sd(pressures)
                metrics["pressure_mean"], metrics["pressure_sd"] = mean, sd
                add("info", f"Pressure {mean:.1f} ± {sd:.1f} bar (target {s.pressure:g} bar; "
                            "fluctuations of hundreds of bar are normal for small boxes).")
        if key == "npt":
            _, densities = save_series(root / "checks" / "npt_density.xvg", "Time (ps)", "Density (kg/m³)",
                                       "NPT density")
            if densities:
                mean, sd = _mean_sd(densities)
                metrics["density_mean"], metrics["density_sd"] = mean, sd
                half = densities[len(densities) // 2:]
                drift = _mean_sd(half)[0] - _mean_sd(densities[: len(densities) // 2])[0]
                add("ok" if 950 <= mean <= 1100 else "warn",
                    f"Density {mean:.1f} ± {sd:.1f} kg/m³; second half differs from first by {drift:+.1f}"
                    + ("" if 950 <= mean <= 1100 else " — outside 950–1100, unusual for an aqueous system "
                       "(rule of thumb)") + ".")
        if key == "md":
            save_series(root / "checks" / "md_potential.xvg", "Time (ps)", "Potential (kJ/mol)", "Production potential")
        md_log = root / f"{key}.log"
        text = md_log.read_text(errors="replace") if md_log.exists() else ""
        perf = re.search(r"Performance:\s+([\d.]+)", text)
        if perf:
            metrics["ns_per_day"] = float(perf.group(1))
            add("info", f"Performance {float(perf.group(1)):.1f} ns/day.")
        if "Finished mdrun" in text:
            add("ok", f"{STEP_BY_KEY[key].title} finished.")
        lincs = len(re.findall(r"LINCS WARNING", text))
        if lincs:
            add("warn", f"{lincs} LINCS warnings in {key}.log.")
    return checks, metrics
