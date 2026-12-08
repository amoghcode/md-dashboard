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
    kind: str = ""               # em | equil | prod for mdrun steps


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
         "Steepest-descent energy minimisation to remove clashes before dynamics.", mdp="em", mdrun=True,
         kind="em"),
    Step("nvt", "NVT", "grompp + mdrun",
         "Equilibrate temperature at constant volume with heavy atoms position-restrained.", mdp="nvt", mdrun=True,
         kind="equil"),
    Step("npt", "NPT", "grompp + mdrun",
         "Equilibrate pressure and density at constant pressure, still position-restrained.", mdp="npt", mdrun=True,
         kind="equil"),
    Step("md", "Production", "grompp + mdrun",
         "Unrestrained production run; this is the trajectory you analyse.", mdp="md", mdrun=True,
         kind="prod"),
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
    mode: str = "pdb"                 # pdb (run pdb2gmx) | prepared (structure + topology) | readymade
    structure: str = ""
    topology: str = ""
    start_at: str = "box"
    forcefield: str = ""
    water: str = ""
    ignh: bool = True
    family: str = ""                  # charmm | amber | opls | gromos | generic
    box_type: str = "dodecahedron"
    box_distance: float = 1.0
    salt: str = "NaCl"                # main salt: also neutralises the system
    concentration: float = 0.15
    extra_salts: list = field(default_factory=list)  # [[salt, molar], ...] added before the main salt
    neutralize: bool = True
    solvent_group: str = "SOL"
    temperature: float = 300.0
    pressure: float = 1.0
    dt_fs: float = 2.0
    nvt_ps: float = 100.0
    npt_ps: float = 100.0
    md_ns: float = 10.0
    device: str = "auto"              # auto | cpu | gpu
    threads: str = "auto"             # CPU threads for mdrun: auto | N | RxT (thread-MPI ranks x OpenMP)
    maxwarn: int = 0
    seed: int = field(default_factory=lambda: random.randint(1, 2**31 - 1))
    # Ready-made systems (CHARMM-GUI or the md-dashboard layout): run their own MDPs in order.
    source: str = ""                  # folder the system was copied from
    layout: str = ""                  # CHARMM-GUI | md-dashboard
    index: str = ""                   # index file in the project, passed to grompp -n
    stages: list = field(default_factory=list)   # dicts: key title kind tool summary coords ref cpt
    configured: bool = False          # simulation settings saved (MDPs written): steps may run

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        known = {f.name for f in fields(cls)}
        data = {"configured": True, **data}  # projects made before this flag were configured at creation
        return cls(**{k: v for k, v in data.items() if k in known})

    def salts(self) -> list[tuple[str, float]]:
        """Salts in the order genion adds them: extra salts first, the main (neutralising) salt last."""
        extra = [(str(name), float(conc)) for name, conc in self.extra_salts if float(conc) > 0]
        return extra + [(self.salt, float(self.concentration))]


def _copy(source: Path, target: Path) -> None:
    """copy2 that does nothing when the file is already in place (e.g. picked from the project folder)."""
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)


def thread_flags(threads: str, mpi: bool = False, pme_gpu: bool = False) -> str:
    """mdrun options for a CPU-threads setting: auto (mdrun decides), N (one rank, N OpenMP threads) or
    RxT (R thread-MPI ranks with T threads each). An MPI build (gmx_mpi) takes its ranks from mpirun, so
    only -ntomp is set; PME on the GPU with several ranks needs one separate PME rank (-npme 1)."""
    text = str(threads if threads is not None else "auto").strip().lower().replace("×", "x") or "auto"
    if text == "auto":
        return ""
    match = re.fullmatch(r"(?:(\d+)x)?(\d+)", text)
    if not match or int(match.group(2)) < 1 or (match.group(1) and int(match.group(1)) < 1):
        raise ValueError(f"CPU threads '{threads}': use auto, a number (8) or ranks x threads (2x8).")
    ranks, per_rank = int(match.group(1) or 1), int(match.group(2))
    if ranks * per_rank > 4 * (os.cpu_count() or 1):
        raise ValueError(f"CPU threads '{threads}': {ranks * per_rank} threads is far more than this machine's "
                         f"{os.cpu_count()} CPUs.")
    if mpi:
        if ranks > 1:
            raise ValueError("CPU threads: with an MPI build (gmx_mpi) set ranks with mpirun; give one number here.")
        return f" -ntomp {per_rank} -pin on"
    return f" -ntmpi {ranks} -ntomp {per_rank}" + (" -npme 1" if ranks > 1 and pme_gpu else "") + " -pin on"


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


ION_NAMES = {"NA": ("NA", "SOD", "NA+", "Na+", "Na"), "K": ("K", "POT", "K+"), "CL": ("CL", "CLA", "CL-", "Cl-", "Cl"),
             "MG": ("MG", "MG2+", "Mg2+", "Mg"), "CA": ("CAL", "CA", "CA2+", "Ca2+", "Ca")}
# salt -> (cation key, cation charge, anion key, anion charge)
SALTS = {"NaCl": ("NA", 1, "CL", -1), "KCl": ("K", 1, "CL", -1),
         "MgCl2": ("MG", 2, "CL", -1), "CaCl2": ("CA", 2, "CL", -1)}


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
    """Cation and anion molecule names the force field defines for a salt in SALTS."""
    available = molecule_types(folders)
    cation_key, _, anion_key, _ = SALTS.get(salt, SALTS["NaCl"])
    pick = lambda key: next((n for n in ION_NAMES[key] if n in available), None)  # noqa: E731
    return pick(cation_key), pick(anion_key)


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
                _copy(candidate, target)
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


def user_path(text: str) -> Path:
    """A path typed by the user. Accepts quotes, ~ and Windows paths (D:\\x -> /mnt/d/x under WSL)."""
    raw = text.strip().strip('"').strip("'")
    match = re.match(r"^([A-Za-z]):(?:[\\/](.*))?$", raw)  # D:\x, D:/x or just D:
    if match and Path("/mnt").is_dir():
        raw = f"/mnt/{match.group(1).lower()}/" + (match.group(2) or "").replace("\\", "/")
    # WSL mounts drives in lower case: /mnt/D/x -> /mnt/d/x
    drive = re.match(r"^/mnt/([A-Z])(/.*)?$", raw)
    if drive and not Path(f"/mnt/{drive.group(1)}").exists() and Path(f"/mnt/{drive.group(1).lower()}").is_dir():
        raw = f"/mnt/{drive.group(1).lower()}" + (drive.group(2) or "")
    return Path(raw).expanduser()


def topology_atom_count(top_file: Path) -> int | None:
    """Atoms the topology expects: [ molecules ] counts x atoms per [ moleculetype ], reading the
    files it #includes beside it. None if a molecule type cannot be found (e.g. in the GROMACS data dir)."""
    sizes: dict[str, int] = {}
    queue, seen = [top_file.resolve()], set()
    while queue:
        current = queue.pop()
        if current in seen or not current.is_file():
            continue
        seen.add(current)
        text = current.read_text(errors="replace")
        name, section = None, ""
        for line in text.splitlines():
            line = line.split(";")[0].strip()
            if not line or line.startswith("#"):
                continue
            header = re.match(r"\[\s*(\w+)\s*\]", line)
            if header:
                section = header.group(1).lower()
                continue
            if section == "moleculetype":
                name = line.split()[0]
                sizes.setdefault(name, 0)
                section = "moleculetype-done"
            elif section == "atoms" and name:
                sizes[name] += 1
        queue += [(current.parent / inc).resolve() for inc in topology_includes(current)]
    total = 0
    for molecule, count in topology_molecules(top_file):
        if molecule not in sizes:
            return None
        total += sizes[molecule] * count
    return total or None


# ------------------------------------------------------------------ fetch from the PDB

RCSB_DOWNLOAD = "https://files.rcsb.org/download/{id}.pdb"
RCSB_ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{id}"
WATER_NAMES = {"HOH", "WAT", "SOL", "TIP3", "DOD"}
SOLVENT_MOLECULES = ("SOL", "TIP3", "TIP4", "TIP5", "SPC", "WAT", "HOH")


def water_group(top_file: Path, wanted: str) -> str:
    """Name genion must replace: `wanted` if the topology has that molecule, otherwise the water
    molecule solvate added (SOL for most force fields, TIP3 for CHARMM36). Falls back to `wanted`."""
    molecules = [name for name, _ in topology_molecules(top_file)] if top_file.is_file() else []
    if wanted in molecules:
        return wanted
    waters = [name for name in molecules if name.upper() in SOLVENT_MOLECULES]
    return waters[-1] if waters else wanted
# Modified residues stored as HETATM inside protein chains, mapped to the standard residue
# (atom renames as needed). Removing them would break the chain.
MODIFIED_RESIDUES = {"MSE": ("MET", {"SE": "SD"})}


@dataclass
class PdbFetch:
    path: Path                 # the file to use (cleaned if asked)
    raw: Path                  # the file as downloaded
    title: str = ""
    method: str = ""
    resolution: float | None = None
    chains: list[str] = field(default_factory=list)
    removed: dict[str, int] = field(default_factory=dict)   # residue name -> count removed
    notes: list[str] = field(default_factory=list)


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    import urllib.request
    request = urllib.request.Request(url, headers={"User-Agent": "md-dashboard"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_pdb(pdb_id: str, destination: Path, protein_only: bool = True, chains: Sequence[str] = (),
              get=_http_get) -> PdbFetch:
    """Download PDB entry `pdb_id` (legacy .pdb format) from RCSB into `destination`. With protein_only,
    also write <ID>_clean.pdb: first model, alternate locations reduced to A, waters/ligands/ions
    (HETATM) removed, and only the listed chains kept."""
    import urllib.error
    code = pdb_id.strip().upper()
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", code):
        raise ValueError(f"'{pdb_id}' is not a PDB ID (four characters, e.g. 1L2Y).")
    destination.mkdir(parents=True, exist_ok=True)
    try:
        data = get(RCSB_DOWNLOAD.format(id=code))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ValueError(f"{code}: no .pdb file at RCSB. The entry may not exist, or it is too large for "
                             "the PDB format (mmCIF only), which pdb2gmx cannot read.") from None
        raise ValueError(f"{code}: download failed (HTTP {error.code}).") from None
    except (urllib.error.URLError, OSError) as error:
        raise ValueError(f"{code}: cannot reach files.rcsb.org ({getattr(error, 'reason', error)}).") from None
    raw = destination / f"{code}.pdb"
    raw.write_bytes(data)
    result = PdbFetch(path=raw, raw=raw)
    try:
        entry = json.loads(get(RCSB_ENTRY.format(id=code), timeout=15))
        result.title = entry.get("struct", {}).get("title", "")
        result.method = ", ".join(e.get("method", "") for e in entry.get("exptl", []))
        res = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        result.resolution = float(res[0]) if res else None
    except Exception:  # the description is a nice-to-have
        pass
    text = data.decode(errors="replace")
    result.chains = sorted({line[21] for line in text.splitlines()
                            if line.startswith("ATOM") and len(line) > 21 and line[21].strip()})
    if not protein_only:
        hetero = {line[17:20].strip() for line in text.splitlines() if line.startswith("HETATM")} - WATER_NAMES
        if hetero:
            result.notes.append("Contains " + ", ".join(sorted(hetero)) + ": pdb2gmx stops at residues its force "
                                "field does not know; tick 'Protein only' or provide a topology for them.")
        return result
    wanted = {c.strip() for c in chains if c.strip()}
    missing = wanted - set(result.chains)
    if missing:
        raise ValueError(f"{code} has no chain(s) {', '.join(sorted(missing))}; chains: {', '.join(result.chains)}.")
    kept, models, altlocs, converted = [], 0, 0, {}
    total_models = sum(1 for line in text.splitlines() if line.startswith("MODEL"))
    for line in text.splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            models += 1
            if models > 1:
                break
            continue
        if record in ("ENDMDL", "END", "CONECT", "MASTER", "ANISOU"):
            continue
        if record == "HETATM":
            name = line[17:20].strip()
            if name not in MODIFIED_RESIDUES:
                continue
            standard, renames = MODIFIED_RESIDUES[name]
            atom = line[12:16].strip()
            new_atom = renames.get(atom, atom)
            atom_field = f" {new_atom:<3}" if len(new_atom) < 4 else new_atom
            element = "S" if atom == "SE" else line[76:78].strip()
            line = ("ATOM  " + line[6:12] + atom_field + line[16:17] + f"{standard:>3}" + line[20:76]
                    + f"{element:>2}" + line[78:])
            converted.setdefault(name, set()).add((line[21], line[22:27]))
            record = "ATOM"
        if record in ("ATOM", "TER"):
            if wanted and len(line) > 21 and line[21] not in wanted:
                continue
            if record == "ATOM" and len(line) > 16 and line[16] not in (" ", "A"):
                altlocs += 1
                continue
            if record == "ATOM" and len(line) > 16:
                line = line[:16] + " " + line[17:]
            kept.append(line)
        elif record == "CRYST1":
            kept.append(line)
        elif record == "SEQRES" and (not wanted or (len(line) > 11 and line[11] in wanted)):
            for name, (standard, _) in MODIFIED_RESIDUES.items():  # keep it matching the converted residues
                line = line[:19] + re.sub(rf"\b{name}\b", standard, line[19:])
            kept.append(line)  # the full sequence: PDBFixer needs it to see missing residues
    if not any(line.startswith("ATOM") for line in kept):
        raise ValueError(f"{code}: no protein atoms left after cleaning.")
    kept.append("END")
    clean = destination / f"{code}_clean.pdb"
    clean.write_text("\n".join(kept) + "\n")
    result.path = clean
    # HETATM counts are atoms; report residues
    residues: dict[str, set] = {}
    for line in text.splitlines():
        if line.startswith("HETATM"):
            residues.setdefault(line[17:20].strip(), set()).add((line[21], line[22:27]))
    result.removed = {name: len(ids) for name, ids in residues.items() if name not in MODIFIED_RESIDUES}
    for name, ids in converted.items():
        result.notes.append(f"Converted {len(ids)} {name} to {MODIFIED_RESIDUES[name][0]} (kept in the chain).")
    if total_models > 1:
        result.notes.append(f"{total_models} models in the file (NMR); kept model 1.")
    if altlocs:
        result.notes.append(f"Dropped {altlocs} alternate-location atoms (kept location A).")
    if wanted:
        result.notes.append("Kept chain(s) " + ", ".join(sorted(wanted)) + ".")
    result.notes += [f"Gap: {gap}." for gap in chain_gaps(clean)]
    return result


def chain_gaps(pdb: Path) -> list[str]:
    """Internal breaks in each chain from residue numbering, e.g. 'chain A: residues 123-135 missing'.
    pdb2gmx would join the residues on either side with one long bond."""
    previous: dict[str, int] = {}
    gaps = []
    for line in pdb.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM") or len(line) < 27:
            continue
        chain = line[21]
        try:
            number = int(line[22:26])
        except ValueError:
            continue
        last = previous.get(chain)
        if last is not None and number > last + 1:
            gaps.append(f"chain {chain.strip() or '-'}: residues {last + 1}-{number - 1} missing"
                        if number - last > 2 else f"chain {chain.strip() or '-'}: residue {last + 1} missing")
        previous[chain] = number
    return gaps


def pdbfixer_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("pdbfixer") is not None


def repair_pdb(path: Path) -> tuple[Path, list[str]]:
    """Rebuild missing heavy atoms and internal missing loops with PDBFixer (OpenMM), replace
    non-standard residues by their standard parents, and write <name>_fixed.pdb. Missing residues
    at chain ends are not built (floppy, invented tails). Hydrogens are left to pdb2gmx."""
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile
    fixer = PDBFixer(filename=str(path))
    fixer.findMissingResidues()
    chains = list(fixer.topology.chains())
    for key in list(fixer.missingResidues):
        if key[1] == 0 or key[1] == len(list(chains[key[0]].residues())):
            del fixer.missingResidues[key]
    loops = {key: len(residues) for key, residues in fixer.missingResidues.items()}
    fixer.findNonstandardResidues()
    replaced = [f"{residue.name}{residue.id}->{standard}" for residue, standard in fixer.nonstandardResidues]
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    atoms = {f"{residue.name}{residue.id}": len(missing) for residue, missing in fixer.missingAtoms.items()}
    fixer.addMissingAtoms()
    out = path.with_name(path.stem.removesuffix("_clean") + "_fixed.pdb")
    with open(out, "w") as handle:
        PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)
    notes = []
    if atoms:
        notes.append(f"Rebuilt {sum(atoms.values())} missing atoms in {len(atoms)} residues ("
                     + ", ".join(list(atoms)[:6]) + (" …" if len(atoms) > 6 else "") + ").")
    if loops:
        notes.append(f"Built {sum(loops.values())} missing residues in {len(loops)} internal gap(s); "
                     "check these loops before trusting them.")
    if replaced:
        notes.append("Replaced non-standard residues: " + ", ".join(replaced[:6]) + ".")
    if not notes:
        notes.append("PDBFixer found nothing missing.")
    remaining = chain_gaps(out)
    if remaining:
        notes.append("Still missing (not rebuilt): " + "; ".join(remaining)
                     + ". pdb2gmx will join across these gaps; check the structure.")
    return out, notes


STRUCTURE_SUFFIXES = (".pdb", ".gro", ".ent")


def find_structures(folder: Path) -> list[Path]:
    """Structure files in a folder and its downloads/ subfolder, newest first."""
    found = [p for base in (folder, folder / "downloads") if base.is_dir()
             for p in base.iterdir() if p.is_file() and p.suffix.lower() in STRUCTURE_SUFFIXES]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def import_into(source: Path, folder: Path) -> tuple[Path, list[Path], list[Path]]:
    """Copy a file into `folder`, or a folder into `folder`/<its name>/ (keeping .itp includes beside
    their topology). Returns (copied path, structures found, topologies found) in what was copied."""
    source, folder = source.expanduser().resolve(), folder.expanduser().resolve()
    if source == folder or folder in source.parents:
        target = source  # already inside the project folder: nothing to copy
    elif source.is_dir():
        if source in folder.parents:
            raise ValueError("Cannot import a folder that contains the project folder.")
        target = folder / source.name
        shutil.copytree(source, target, dirs_exist_ok=True)
    elif source.is_file():
        target = folder / source.name
        shutil.copy2(source, target)
    else:
        raise ValueError(f"{source} is not a file or folder.")
    files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
    structures = sorted(p for p in files if p.suffix.lower() in STRUCTURE_SUFFIXES)
    topologies = sorted(p for p in files if p.suffix.lower() == ".top")
    return target, structures, topologies


def looks_ready_made(folder: Path) -> bool:
    return any(base.is_dir() and (base / "topol.top").is_file() and any(base.glob("step*_input*.gro"))
               for base in (folder, folder / "gromacs"))


# ------------------------------------------------------------------ ready-made systems

MD_DASHBOARD_LAYOUT = ("box_mixed.gro", "system.top", "em.mdp", "npt_eq.mdp", "npt_prod.mdp")
RESTRAINT_LABELS = {"BB": "backbone", "SC": "side chains", "LIPID": "lipids", "CARB": "carbohydrates",
                    "LIG": "ligand"}


def mdp_values(path: Path) -> dict[str, str]:
    """MDP options with keys lower-cased and '_' written as '-' (GROMACS treats them alike)."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.split(";")[0]
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().lower().replace("_", "-")] = value.strip()
    return values


def _first_number(text: str | None) -> float | None:
    try:
        return float(text.split()[0]) if text else None
    except (ValueError, IndexError):
        return None


def _length(ps: float) -> str:
    return f"{ps / 1000:g} ns" if ps >= 1000 else f"{ps:g} ps"


def describe_stage(kind: str, values: dict[str, str]) -> tuple[str, str]:
    """(short label for the step list, one-line summary) from a stage's MDP."""
    nsteps = int(_first_number(values.get("nsteps")) or 0)
    if kind == "em":
        emtol = values.get("emtol", "10")
        return (f"{values.get('integrator', 'steep')}, ≤{nsteps:,} steps",
                f"Energy minimisation ({values.get('integrator', 'steep')}) for up to {nsteps:,} steps, "
                f"until Fmax < {emtol} kJ/mol/nm.")
    dt = _first_number(values.get("dt")) or 0.001
    pcoupl = values.get("pcoupl", "no").lower()
    ensemble = "NVT" if pcoupl in ("no", "") else "NPT"
    temperature = _first_number(values.get("ref-t"))
    summary = f"{ensemble}, {_length(nsteps * dt)} ({nsteps:,} steps of {dt * 1000:g} fs)"
    if temperature:
        summary += f" at {temperature:g} K"
    if ensemble == "NPT":
        summary += f", {values.get('pcoupl')} {values.get('pcoupltype', 'isotropic')}"
    define = values.get("define", "")
    if "POSRES" in define:
        forces = dict(re.findall(r"-DPOSRES_FC_(\w+)=([\d.]+)", define))
        parts = [f"{RESTRAINT_LABELS.get(name, name.lower())} {float(value):g}"
                 for name, value in forces.items() if float(value) > 0]
        dihedral = re.search(r"-DDIHRES_FC=([\d.]+)", define)
        if dihedral and float(dihedral.group(1)) > 0:
            parts.append(f"dihedrals {float(dihedral.group(1)):g}")
        summary += ("; restraints: " + ", ".join(parts) + " kJ/mol/nm²") if parts else "; position restraints"
    elif kind == "prod":
        summary += "; unrestrained"
    if values.get("gen-vel", "no").lower() == "yes":
        summary += "; new velocities"
    return f"{ensemble} · {_length(nsteps * dt)}", summary + "."


def forcefield_of_topology(topology: Path) -> tuple[str, str]:
    """(description, family) of the force field a topology uses."""
    name, _ = detect_from_topology(topology)
    if name:
        return name, forcefield_family(name)
    # CHARMM-GUI writes its own toppar/forcefield.itp; its [ defaults ] 1-4 scaling tells the family.
    for include in topology_includes(topology):
        candidate = topology.parent / include
        if Path(include).name != "forcefield.itp" or not candidate.is_file():
            continue
        text = candidate.read_text(errors="replace")
        match = re.search(r"\[\s*defaults\s*\][^\[]*?^\s*\d+\s+\d+\s+\w+\s+([\d.]+)\s+([\d.]+)", text,
                          re.MULTILINE)
        fudge = (round(float(match.group(1)), 3), round(float(match.group(2)), 3)) if match else None
        named = sorted({m.lower() for m in re.findall(r"\bff\d\d\w*|\blipid\d\d|\bgaff2?\b|charmm36m?|cgenff",
                                                      text, re.IGNORECASE)})
        extra = f" ({', '.join(named)})" if named else ""
        if fudge == (1.0, 1.0):
            return f"CHARMM{extra or ' (CHARMM-GUI toppar)'}", "charmm"
        if fudge == (0.5, 0.833):
            return f"Amber{extra or ' (CHARMM-GUI toppar)'}", "amber"
        if fudge == (0.5, 0.5):
            return f"OPLS-AA{extra}", "opls"
        return f"unrecognised force field (fudgeLJ/QQ {fudge})", "generic"
    return "unknown force field", "generic"


_DESCRIBED: dict[tuple[str, float], tuple[str, str]] = {}


def steps_from_stages(stages: list[dict], mdp_dir: Path | None = None) -> tuple[Step, ...]:
    """Steps for a ready-made system. Labels are re-read from the project's MDP files (cached by
    modification time), so the list follows edits made in the MDP editor."""
    steps = []
    for d in stages:
        tool, summary = d.get("tool", "grompp + mdrun"), d.get("summary", "")
        path = mdp_dir / f"{d['key']}.mdp" if mdp_dir else None
        try:
            stamp = (str(path), path.stat().st_mtime) if path else None
        except OSError:
            stamp = None
        if stamp:
            if stamp not in _DESCRIBED:
                _DESCRIBED[stamp] = describe_stage(d["kind"], mdp_values(path))
            tool, summary = _DESCRIBED[stamp]
        steps.append(Step(d["key"], d["title"], tool, summary, mdp=d["key"], mdrun=True, kind=d["kind"]))
    return tuple(steps)


@dataclass
class ReadyMade:
    layout: str
    folder: Path
    structure: Path
    topology: Path
    index: Path | None
    stages: list[dict]
    forcefield: str
    family: str
    atoms: int | None
    notes: list[str]
    candidates: list[tuple[str, int | None]] = field(default_factory=list)  # (file name, atoms)
    expected_atoms: int | None = None  # what topol.top describes


def _stage_order(stem: str) -> tuple[int, int]:
    match = re.match(r"step(\d+)(?:\.(\d+))?", stem)
    return (int(match.group(1)), int(match.group(2) or -1)) if match else (10**6, 0)


def _stage_kind(stem: str, values: dict[str, str]) -> str:
    lowered = stem.lower()
    if "minimi" in lowered or values.get("integrator", "md").lower() in ("steep", "cg", "l-bfgs"):
        return "em"
    if "prod" in lowered:
        return "prod"
    return "equil"


def _build_stages(base: Path, stems: list[str], init: str, titles: dict[str, str] | None = None) -> list[dict]:
    stages: list[dict] = []
    equil_count = 0
    for stem in stems:
        values = mdp_values(base / f"{stem}.mdp")
        kind = _stage_kind(stem, values)
        previous = stages[-1] if stages else None
        tool, summary = describe_stage(kind, values)
        if titles and stem in titles:
            title = titles[stem]
        elif kind == "em":
            title = "Minimisation"
        elif kind == "prod":
            title = "Production"
        else:
            equil_count += 1
            number = re.match(r"step(\d+\.\d+)", stem)
            title = f"Equilibration {number.group(1) if number else equil_count}"
        stages.append({
            "key": stem, "title": title, "kind": kind, "tool": tool, "summary": summary,
            "coords": f"{previous['key']}.gro" if previous else init,
            "ref": init if "POSRES" in values.get("define", "") else "",
            "cpt": f"{previous['key']}.cpt" if previous and previous["kind"] != "em" else "",
        })
    return stages


def _structure_choice(base: Path, names: list[str], preferred: str, wanted: str | None,
                      expected: int | None, notes: list[str]) -> tuple[str, list[tuple[str, int | None]]]:
    """Pick the starting structure among several .gro files: the user's choice, else the one whose atom
    count matches the topology, else `preferred`. Adds a note when the choice is ambiguous or mismatched."""
    candidates = [(name, _gro_atoms_and_box(base / name)[0]) for name in names]
    atoms = dict(candidates)
    if wanted:
        if wanted not in atoms:
            raise ValueError(f"{wanted} is not in {base}.")
        choice = wanted
    else:
        matching = [name for name, n in candidates if expected and n == expected]
        choice = preferred if preferred in matching or not matching else matching[0]
        if len(candidates) > 1:
            notes.append(f"{len(candidates)} structures found; using {choice}. Choose another under Structure.")
    if expected and atoms.get(choice) and atoms[choice] != expected:
        notes.append(f"WARNING: {choice} has {atoms[choice]:,} atoms but topol.top describes {expected:,}; "
                     "grompp will refuse it. Choose the structure that belongs to this topology.")
    return choice, candidates


def detect_ready_made(folder: Path, structure: str | None = None) -> ReadyMade:
    """Recognise a CHARMM-GUI GROMACS folder or the md-dashboard prepared layout.
    `structure` picks the starting .gro by file name when the folder holds several."""
    folder = folder.expanduser()
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    for base in (folder / "gromacs", folder):
        inputs = sorted(base.glob("step*_input.gro"), key=lambda p: _stage_order(p.stem))
        mdps = sorted((p.stem for p in base.glob("step*.mdp")), key=_stage_order)
        if not ((base / "topol.top").is_file() and inputs and mdps):
            continue
        notes = []
        readme = base / "README"
        readme_text = readme.read_text(errors="replace") if readme.is_file() else ""
        init_match = re.search(r"^\s*set\s+init\s*=\s*(\S+)", readme_text, re.MULTILINE)
        init = f"{init_match.group(1)}.gro" if init_match and (base / f"{init_match.group(1)}.gro").is_file() \
            else inputs[-1].name
        stage_outputs = {f"{stem}.gro" for stem in mdps}
        names = sorted({p.name for p in base.glob("*.gro")} - stage_outputs, key=lambda n: (_stage_order(n), n))
        expected = topology_atom_count(base / "topol.top")
        init, candidates = _structure_choice(base, names, init, structure, expected, notes)
        version = re.search(r"CHARMM-GUI[^\n]*?\bv(\d[\w.]*)", readme_text)
        if version:
            notes.append(f"CHARMM-GUI v{version.group(1)}")
        rest = re.search(r"^\s*set\s+rest_prefix\s*=\s*(\S+)", readme_text, re.MULTILINE)
        if rest and f"{rest.group(1)}.gro" != init:
            notes.append(f"README restrains to {rest.group(1)}.gro; using {init} (usually the same file).")
        if not (base / "index.ndx").is_file():
            notes.append("No index.ndx: MDP groups other than System will fail in grompp.")
        stages = _build_stages(base, mdps, init)
        forcefield, family = forcefield_of_topology(base / "topol.top")
        atoms, _ = _gro_atoms_and_box(base / init)
        return ReadyMade("CHARMM-GUI", base, base / init, base / "topol.top",
                         base / "index.ndx" if (base / "index.ndx").is_file() else None,
                         stages, forcefield, family, atoms, notes, candidates, expected)
    if all((folder / name).is_file() for name in MD_DASHBOARD_LAYOUT):
        notes: list[str] = []
        outputs = {"em.gro", "npt_eq.gro", "npt_prod.gro"}
        names = sorted({p.name for p in folder.glob("*.gro")} - outputs)
        expected = topology_atom_count(folder / "system.top")
        init, candidates = _structure_choice(folder, names, "box_mixed.gro", structure, expected, notes)
        stages = _build_stages(folder, ["em", "npt_eq", "npt_prod"], init,
                               {"em": "Minimisation", "npt_eq": "NPT equilibration", "npt_prod": "Production"})
        forcefield, family = forcefield_of_topology(folder / "system.top")
        atoms = dict(candidates).get(init)
        index = folder / "index.ndx"
        return ReadyMade("md-dashboard", folder, folder / init, folder / "system.top",
                         index if index.is_file() else None, stages, forcefield, family, atoms, notes,
                         candidates, expected)
    found = sorted(p.name for p in folder.iterdir() if p.suffix in (".gro", ".top", ".mdp"))[:12]
    raise ValueError(
        "Not a recognised ready-made system. Expected a CHARMM-GUI download (the folder or its gromacs/ "
        "subfolder: step*_input.gro, topol.top, step*.mdp) or box_mixed.gro + system.top + em.mdp, "
        "npt_eq.mdp, npt_prod.mdp. Found: " + (", ".join(found) or "no .gro/.top/.mdp files") + ".")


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
        self.records: dict[str, StepRecord] = {}
        self._reset_records()

    # -- steps (fixed for pdb/prepared, read from the system's MDPs for ready-made)
    @property
    def steps(self) -> tuple[Step, ...]:
        if self.settings.mode != "readymade":
            return STEPS
        return steps_from_stages(self.settings.stages, self.root / "mdp")

    @property
    def step_keys(self) -> tuple[str, ...]:
        return tuple(step.key for step in self.steps)

    @property
    def step_by_key(self) -> dict[str, Step]:
        return {step.key: step for step in self.steps}

    def _reset_records(self) -> None:
        self.records = {key: StepRecord() for key in self.step_keys}

    # -- persistence
    @property
    def state_file(self) -> Path:
        return self.meta / "project.json"

    def exists(self) -> bool:
        return self.state_file.exists()

    def load(self) -> "Project":
        data = json.loads(self.state_file.read_text())
        self.settings = Settings.from_dict(data.get("settings", {}))
        self._reset_records()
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
        self._reset_records()
        for sub in ("mdp", "logs", "checks", META):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        if settings.mode == "readymade":
            done += self._create_ready_made(settings)
            settings.configured = True  # a ready-made system brings its own MDPs
            self.save()
            return done
        structure = Path(settings.structure).expanduser()
        if not structure.is_file():
            raise ValueError(f"Structure file not found: {structure}")
        for old in self.root.glob("input.*"):  # left by an earlier set-up of this folder (Start over)
            if old.resolve() != structure.resolve():
                old.unlink()
        if settings.mode == "pdb":
            target = self.root / f"input{structure.suffix.lower()}"
            _copy(structure, target)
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
            _copy(structure, target)
            done.append(f"Copied {structure.name} → {target.name}")
            _copy(topology, self.root / "topol.top")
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

    def _create_ready_made(self, settings: Settings) -> list[str]:
        chosen = Path(settings.structure).name if settings.structure else None
        system = detect_ready_made(Path(settings.source), chosen)
        done = [f"Detected a {system.layout} system in {system.folder} ({system.forcefield})."]
        shutil.copy2(system.structure, self.root / system.structure.name)
        shutil.copy2(system.topology, self.root / "topol.top")
        done.append(f"Copied {system.structure.name}, {system.topology.name} → topol.top")
        copied = copy_includes(system.topology, self.root)
        if copied:
            done.append(f"Copied {len(copied)} included file(s): " + ", ".join(copied[:6])
                        + (" …" if len(copied) > 6 else ""))
        if system.index:
            shutil.copy2(system.index, self.root / "index.ndx")
            done.append("Copied index.ndx")
        for stage in system.stages:
            shutil.copy2(system.folder / f"{stage['key']}.mdp", self.mdp_path(stage["key"]))
        done.append(f"Copied {len(system.stages)} MDP files into mdp/ (unchanged).")
        readme = system.folder / "README"
        if readme.is_file():
            shutil.copy2(readme, self.meta / "source-README")
        settings.source, settings.layout = str(system.folder), system.layout
        settings.structure, settings.topology = str(system.structure), str(system.topology)
        settings.index = "index.ndx" if system.index else ""
        settings.stages, settings.forcefield, settings.family = system.stages, system.forcefield, system.family
        settings.water = ""
        dynamics = [mdp_values(self.mdp_path(s["key"])) for s in system.stages if s["kind"] != "em"]
        if dynamics:
            settings.temperature = _first_number(dynamics[-1].get("ref-t")) or settings.temperature
            settings.pressure = _first_number(dynamics[-1].get("ref-p")) or settings.pressure
        self._reset_records()
        return done

    def _before(self, key: str) -> str:
        index = STEP_KEYS.index(key)
        return STEP_KEYS[index - 1] if index else "input"

    def mdp_path(self, kind: str) -> Path:
        return self.root / "mdp" / f"{kind}.mdp"

    def write_mdps(self, overwrite: bool = False) -> list[str]:
        if self.settings.mode == "readymade":
            return []  # a ready-made system keeps its own MDPs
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
        keys = self.step_keys
        for earlier in keys[: keys.index(key)]:
            other = self.records[earlier]
            if other.status == "done" and other.finished and record.finished and other.finished > record.finished:
                return "stale"
        return "done"

    def running_step(self) -> str | None:
        return next((k for k, r in self.records.items() if r.status == "running"), None)

    def next_step(self) -> str | None:
        for key in self.step_keys:
            if self.display_status(key) not in ("done", "provided"):
                return key
        return None

    def blocker(self, key: str) -> str | None:
        """Why `key` cannot run now, or None."""
        running = self.running_step()
        if running:
            return f"{self.step_by_key[running].title} is running."
        if not self.settings.configured:
            return "Save the simulation settings first (left panel: Save settings and write MDP files)."
        keys, by_key = self.step_keys, self.step_by_key
        for earlier in keys[: keys.index(key)]:
            status = self.display_status(earlier)
            if status not in ("done", "provided"):
                return f"Run {by_key[earlier].title} first ({status})."
        if self.records[key].status == "provided":
            return "This step was provided by your prepared system."
        return None

    def can_continue(self, key: str) -> bool:
        return (self.step_by_key[key].mdrun and self.records[key].status == "stopped"
                and (self.root / f"{key}.cpt").exists() and (self.root / f"{key}.tpr").exists())

    def _input_file(self) -> Path | None:
        """The structure copied in by create(); the newest input.* if several are left from older set-ups."""
        found = sorted(self.root.glob("input.*"), key=lambda p: p.stat().st_mtime, reverse=True)
        return found[0] if found else None

    # -- scripts
    def commands(self, key: str, gmx: Sequence[str], data_top: Path | None, resume: bool = False) -> list[str]:
        s = self.settings
        g = '"${GMX[@]}"'
        maxwarn = f" -maxwarn {int(s.maxwarn)}" if s.maxwarn else ""
        gpu = {"auto": "", "cpu": " -nb cpu -pme cpu -bonded cpu",
               "gpu": " -nb gpu -pme gpu -bonded gpu"}.get(s.device, "")
        mpi = any(Path(part).name.endswith("_mpi") for part in gmx[:1])
        cpu_threads = thread_flags(s.threads, mpi=mpi, pme_gpu=s.device == "gpu")
        if s.mode == "readymade":
            return self._ready_made_commands(key, g, maxwarn, gpu, resume, cpu_threads)
        if key == "topology":
            source = self._input_file()
            if not source:
                raise ValueError("No input structure in the project; set up the project again.")
            ignh = " -ignh" if s.ignh else ""
            return [f"{g} pdb2gmx -f {shlex.quote(source.name)} -o processed.gro -p topol.top -i posre.itp "
                    f"-ff {shlex.quote(s.forcefield)} -water {shlex.quote(s.water)}{ignh}"]
        if key == "box":
            # a prepared system starting at Box uses its own input; otherwise pdb2gmx's output
            given = self._input_file() if s.mode == "prepared" and s.start_at == "box" else None
            source = given.name if given else "processed.gro"
            return [f"{g} editconf -f {shlex.quote(source)} -o newbox.gro -c "
                    f"-d {s.box_distance:g} -bt {shlex.quote(s.box_type)}"]
        if key == "solvate":
            return [f"cp {META}/topol.after-box.top topol.top",
                    f"{g} solvate -cp newbox.gro -cs {solvent_box(s.water)} -o solv.gro -p topol.top"]
        if key == "ions":
            group = water_group(self.meta / "topol.after-solvate.top", s.solvent_group)
            folders = self.forcefield_folders(data_top)
            commands = [f"cp {META}/topol.after-solvate.top topol.top"]
            salts = s.salts()
            coordinates = "solv.gro"
            for index, (salt, molar) in enumerate(salts):
                cation, anion = ion_names(salt, folders)
                if not cation or not anion:
                    raise ValueError(f"Could not find {salt} ion names in the force field "
                                     f"({s.forcefield or 'topology folder'}).")
                _, pq, _, nq = SALTS.get(salt, SALTS["NaCl"])
                last = index == len(salts) - 1
                output = "solv_ions.gro" if last else f"ions_{index + 1}.gro"
                neutral = " -neutral" if last and s.neutralize else ""
                charges = (f" -pq {pq}" if pq != 1 else "") + (f" -nq {nq}" if nq != -1 else "")
                commands += [
                    f"{g} grompp -f mdp/ions.mdp -c {coordinates} -p topol.top -o ions.tpr{maxwarn}",
                    f"printf '%s\\n' {shlex.quote(group)} | {g} genion -s ions.tpr -o {output} "
                    f"-p topol.top -pname {cation} -nname {anion}{charges} -conc {molar:g}{neutral}"]
                coordinates = output
            return commands
        step = STEP_BY_KEY[key]
        extract = [f"printf '%s\\n\\n' {term} | {g} energy -f {key}.edr -o checks/{key}_{term.lower()}.xvg"
                   for term in self.energy_terms(key)]
        if resume:
            return [f"{g} mdrun -deffnm {key} -cpi {key}.cpt{gpu}{cpu_threads}", *extract]
        coordinates = INPUT_COORDINATES[key]
        grompp = f"{g} grompp -f mdp/{step.mdp}.mdp -c {coordinates} -p topol.top -o {key}.tpr{maxwarn}"
        if key in ("nvt", "npt"):
            grompp += f" -r {coordinates}"
        if key in ("npt", "md"):
            grompp += f" -t {INPUT_COORDINATES[key].replace('.gro', '.cpt')}"
        mdrun = f"{g} mdrun -deffnm {key}{'' if key == 'em' else gpu}{cpu_threads}"
        return [grompp, mdrun, *extract]

    def energy_terms(self, key: str) -> list[str]:
        """Energy terms extracted after an mdrun step (what its checks need)."""
        step = self.step_by_key[key]
        if self.settings.mode != "readymade":
            return {"em": ["Potential"], "nvt": ["Temperature"], "npt": ["Temperature", "Pressure", "Density"],
                    "md": ["Temperature", "Pressure", "Potential"]}[key]
        if step.kind == "em":
            return ["Potential"]
        pressure = mdp_values(self.mdp_path(key)).get("pcoupl", "no").lower() not in ("no", "")
        terms = ["Temperature"] + (["Pressure", "Density"] if pressure else [])
        return terms + (["Potential"] if step.kind == "prod" else [])

    def _ready_made_commands(self, key: str, g: str, maxwarn: str, gpu: str, resume: bool,
                             cpu_threads: str = "") -> list[str]:
        """The CHARMM-GUI README's commands for one stage, plus -t from the previous checkpoint."""
        stage = next(d for d in self.settings.stages if d["key"] == key)
        q = shlex.quote
        extract = [f"printf '%s\\n\\n' {term} | {g} energy -f {q(key)}.edr -o checks/{q(key)}_{term.lower()}.xvg"
                   for term in self.energy_terms(key)]
        mdrun_flags = ("" if stage["kind"] == "em" else gpu) + cpu_threads
        if resume:
            return [f"{g} mdrun -deffnm {q(key)} -cpi {q(key)}.cpt{mdrun_flags}", *extract]
        grompp = f"{g} grompp -f mdp/{q(key)}.mdp -c {q(stage['coords'])} -p topol.top -o {q(key)}.tpr"
        if stage.get("ref"):
            grompp += f" -r {q(stage['ref'])}"
        if stage.get("cpt"):
            grompp += f" -t {q(stage['cpt'])}"
        if self.settings.index:
            grompp += f" -n {q(self.settings.index)}"
        return [grompp + maxwarn, f"{g} mdrun -deffnm {q(key)}{mdrun_flags}", *extract]

    def write_script(self, key: str, gmx: Sequence[str], data_top: Path | None, resume: bool = False) -> Path:
        lines = self.commands(key, gmx, data_top, resume)
        body = "\n".join(lines)
        script = f"""#!/usr/bin/env bash
# md-dashboard step '{key}' ({self.step_by_key[key].title}) — generated {time.strftime('%Y-%m-%d %H:%M:%S')}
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
            handle.write(f"### {'Continuing' if resume else 'Running'} {self.step_by_key[key].title} "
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

    def stop(self, key: str, force: bool = False) -> bool:
        """SIGTERM the step's process group (mdrun checkpoints, then exits); SIGKILL with force.
        A step whose process is already gone is marked stopped. Returns True if a signal was sent."""
        try:
            pid = int(self._pid_file(key).read_text().strip())
        except (OSError, ValueError):
            pid = None
        if pid and self._alive(key):
            try:
                os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
                return True
            except ProcessLookupError:
                pass
        record = self.records[key]
        if record.status == "running":
            record.status, record.finished = "stopped", time.time()
            self.save()
        return False

    def start_over(self) -> Path | None:
        """Forget this project's setup and step states so it can be set up again (new structure, force
        field, ...). Files are kept; project.json is archived beside it. Refuses while a step runs."""
        if any(self._alive(key) for key in self.records):
            raise ValueError("A step is still running; stop it first.")
        if not self.state_file.exists():
            return None
        archive = self.meta / f"project.{time.strftime('%Y%m%d-%H%M%S')}.json"
        self.state_file.replace(archive)
        for path in self.meta.glob("*.exit"):
            path.unlink(missing_ok=True)
        for path in self.meta.glob("*.pid"):
            path.unlink(missing_ok=True)
        return archive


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
        long_bonds = sorted(set(re.findall(r"Long Bond \((\d+)-(\d+) = ([\d.]+) nm\)", log)))
        if long_bonds:
            first = long_bonds[0]
            add("fail", f"{len(long_bonds)} bond(s) longer than normal, e.g. atoms {first[0]}-{first[1]} at "
                        f"{float(first[2]):.2f} nm: a chain break (missing residues) was joined by one bond. "
                        "Rebuild the gap (Fetch PDB with PDBFixer, or model it) before going on.")
            metrics["long_bonds"] = len(long_bonds)
        source = next(root.glob("input.pdb"), None)
        if source:
            for gap in chain_gaps(source):
                add("warn", f"Input structure gap: {gap}.")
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
        group = water_group(root / "topol.top", s.solvent_group)
        waters = dict(topology_molecules(root / "topol.top")).get(group)
        if waters:
            metrics["waters"] = waters
            add("ok", f"Added {waters} {group} molecules ({solvent_box(s.water)}).")
            if group != s.solvent_group:
                add("info", f"Water molecules are named {group} in this force field; Ions will use {group} "
                            f"(not '{s.solvent_group}').")
        else:
            add("warn", f"No water entry in [ molecules ]; check the solvent group name.")
    elif key == "ions":
        before = re.findall(r"System has non-zero total charge:\s*(-?\d+\.?\d*)", log)
        blocks = re.findall(r"Will try to add (\d+) (\S+) ions and (\d+) (\S+) ions", log)
        if blocks:
            salts = s.salts()[-len(blocks):] if len(s.salts()) >= len(blocks) else [(s.salt, 0)] * len(blocks)
            charge = float(before[0]) if before else 0.0
            final = charge
            added_text = []
            for (n_pos, cation, n_neg, anion), (salt, _) in zip(blocks, salts):
                _, pq, _, nq = SALTS.get(salt, SALTS["NaCl"])
                final += int(n_pos) * pq + int(n_neg) * nq
                added_text.append(f"{n_pos} {cation} and {n_neg} {anion}")
            n_pos, cation, n_neg, anion = blocks[-1]
            metrics.update(cations=int(n_pos), anions=int(n_neg), cation=cation, anion=anion)
            add("ok", "Added " + "; ".join(added_text) + ".")
            metrics["net_charge"] = final
            if s.neutralize and abs(final) > 1e-3:
                add("fail", f"Net charge after ions is {final:+g} e (expected 0).")
            else:
                add("ok", f"Net charge {charge:+g} e → {final:+g} e.")
        else:
            add("warn", "Could not read the number of ions added from the genion output.")
    elif project.step_by_key.get(key) and project.step_by_key[key].kind == "em":
        converged = re.search(r"converged to Fmax < (\S+) in (\d+) steps", log)
        epot = re.search(r"Potential Energy\s*=\s*(-?[\d.eE+]+)", log)
        fmax = re.search(r"Maximum force\s*=\s*([\d.eE+]+) on atom (\d+)", log)
        emtol = float(_mdp_value(project.mdp_path(key), "emtol") or 1000)
        if epot:
            metrics["potential_kj_mol"] = float(epot.group(1))
        if fmax:
            metrics["fmax"] = float(fmax.group(1))
        if converged:
            add("ok", f"Converged in {converged.group(2)} steps (Fmax < {emtol:g} kJ/mol/nm).")
        elif fmax and float(fmax.group(1)) < emtol:
            add("ok", f"Fmax {float(fmax.group(1)):.1f} < {emtol:g} kJ/mol/nm.")
        elif s.mode == "readymade":
            # CHARMM-GUI minimises for a fixed number of steps and continues into restrained 1-fs
            # equilibration whether or not Fmax reached emtol; follow the source protocol.
            add("warn", "Minimisation stopped before Fmax < emtol"
                        + (f" (Fmax {float(fmax.group(1)):.3g} on atom {fmax.group(2)})" if fmax else "")
                        + ". The system's own protocol continues into restrained equilibration; watch the next "
                          "step for LINCS warnings.")
        else:
            add("fail", "Minimisation did not reach Fmax < emtol"
                        + (f" (Fmax {float(fmax.group(1)):.3g} on atom {fmax.group(2)})." if fmax else "."))
        if epot:
            value = float(epot.group(1))
            add("ok" if value < 0 else "fail", f"Potential energy {value:.4g} kJ/mol"
                + ("" if value < 0 else " is positive; the structure has severe clashes."))
        save_series(root / "checks" / f"{key}_potential.xvg", "Step", "Potential (kJ/mol)", "Energy minimisation")
    elif project.step_by_key.get(key) and project.step_by_key[key].mdrun:
        title = project.step_by_key[key].title
        target_t = _first_number(_mdp_value(project.mdp_path(key), "ref-t")) or s.temperature
        target_p = _first_number(_mdp_value(project.mdp_path(key), "ref-p")) or s.pressure
        _, temps = save_series(root / "checks" / f"{key}_temperature.xvg", "Time (ps)", "Temperature (K)",
                               f"{title} temperature")
        if temps:
            mean, sd = _mean_sd(temps)
            metrics["temperature_mean"], metrics["temperature_sd"] = mean, sd
            off = abs(mean - target_t)
            add("ok" if off <= 5 else "warn",
                f"Temperature {mean:.1f} ± {sd:.1f} K (target {target_t:g} K"
                + ("" if off <= 5 else "; average more than 5 K off — rule of thumb") + ").")
        if (root / "checks" / f"{key}_pressure.xvg").exists():
            _, pressures = save_series(root / "checks" / f"{key}_pressure.xvg", "Time (ps)", "Pressure (bar)",
                                       f"{title} pressure")
            if pressures:
                mean, sd = _mean_sd(pressures)
                metrics["pressure_mean"], metrics["pressure_sd"] = mean, sd
                add("info", f"Pressure {mean:.1f} ± {sd:.1f} bar (target {target_p:g} bar; "
                            "fluctuations of hundreds of bar are normal for small boxes).")
        if (root / "checks" / f"{key}_density.xvg").exists():
            _, densities = save_series(root / "checks" / f"{key}_density.xvg", "Time (ps)", "Density (kg/m³)",
                                       f"{title} density")
            if densities:
                mean, sd = _mean_sd(densities)
                metrics["density_mean"], metrics["density_sd"] = mean, sd
                half = densities[len(densities) // 2:]
                drift = _mean_sd(half)[0] - _mean_sd(densities[: len(densities) // 2])[0]
                add("ok" if 950 <= mean <= 1100 else "warn",
                    f"Density {mean:.1f} ± {sd:.1f} kg/m³; second half differs from first by {drift:+.1f}"
                    + ("" if 950 <= mean <= 1100 else " — outside 950–1100, unusual for an aqueous system "
                       "(rule of thumb)") + ".")
        if (root / "checks" / f"{key}_potential.xvg").exists():
            save_series(root / "checks" / f"{key}_potential.xvg", "Time (ps)", "Potential (kJ/mol)",
                        f"{title} potential")
        md_log = root / f"{key}.log"
        text = md_log.read_text(errors="replace") if md_log.exists() else ""
        perf = re.search(r"Performance:\s+([\d.]+)", text)
        if perf:
            metrics["ns_per_day"] = float(perf.group(1))
            add("info", f"Performance {float(perf.group(1)):.1f} ns/day.")
        if "Finished mdrun" in text:
            add("ok", f"{title} finished.")
        lincs = len(re.findall(r"LINCS WARNING", text))
        if lincs:
            add("warn", f"{lincs} LINCS warnings in {key}.log.")
    return checks, metrics


def failure_checks(project: Project, key: str) -> list[Check]:
    """Why a step failed, read from its log: grompp warnings or GROMACS's fatal error text."""
    try:
        log = project.log_file(key).read_text(errors="replace")
    except OSError:
        log = ""
    checks: list[Check] = []
    record = project.records.get(key)
    if record and record.status == "stopped":
        return [Check("info", "Stopped. If mdrun wrote a checkpoint, Continue from checkpoint resumes it.")]
    too_many = re.search(r"Too many warnings \((\d+)\)", log)
    if too_many:
        checks.append(Check("fail", f"grompp stopped on {too_many.group(1)} warning(s). Fix the MDP or topology; "
                                    "raise Max warns only after checking each warning is harmless."))
        for match in list(re.finditer(r"WARNING \d+ \[([^\]]*)\]:\n((?:[ \t]+\S.*\n?)+)", log))[:4]:
            text = " ".join(line.strip() for line in match.group(2).splitlines())
            checks.append(Check("warn", f"{match.group(1).removeprefix('file ')}: {text[:400]}"))
        return checks
    fatal = re.search(r"Fatal error:\n(.*?)(?:\n\s*\n|For more information|-{10})", log, re.DOTALL)
    if fatal:
        checks.append(Check("fail", "GROMACS: " + " ".join(fatal.group(1).split())[:500]))
    else:
        tail = [line for line in log.splitlines() if line.strip() and not line.startswith("+ ")][-3:]
        checks.append(Check("fail", f"Exit code {record.exit_code if record else '?'}. Last lines: "
                                    + " | ".join(tail)[:400]))
    return checks
