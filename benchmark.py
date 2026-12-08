"""GROMACS benchmark for this machine: how fast does mdrun run on the CPU and on the GPU?

Runs short simulations of standard systems with different hardware set-ups and reports ns/day.
Systems: water boxes built locally (no download), and the MPI-NAT benchmarks benchMEM (82k atoms)
and benchRIB (2M atoms) that are widely used to compare hardware (Kutzner et al.).

    python benchmark.py                      # standard set, all modes the machine supports
    python benchmark.py --preset quick
    python benchmark.py --systems water-96k,benchMEM --modes gpu-all --threads 4,8,16
    python benchmark.py --threads scan --rank-scan   # find the best number of CPU threads (and ranks)

Writes results.csv, results.png (if matplotlib is installed), machine.txt and summary.md to --out;
with a thread scan also threads.csv, threads.png and recommended.json (the CPU set-up to use).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

WATER_DENSITY = 33.4  # water molecules per nm^3 at 300 K


@dataclass(frozen=True)
class System:
    key: str
    title: str
    kind: str            # water | download | file
    edge_nm: float = 0.0
    url: str = ""
    tpr: str = ""


SYSTEMS: dict = {
    "water-24k": System("water-24k", "Water box, ~24k atoms (built locally)", "water", edge_nm=6.24),
    "water-96k": System("water-96k", "Water box, ~96k atoms (built locally)", "water", edge_nm=9.90),
    "water-384k": System("water-384k", "Water box, ~384k atoms (built locally)", "water", edge_nm=15.7),
    "benchMEM": System("benchMEM", "MPI-NAT benchMEM: membrane channel, 82k atoms (download 2 MB)", "download",
                       url="https://www.mpinat.mpg.de/benchMEM", tpr="benchMEM.tpr"),
    "benchRIB": System("benchRIB", "MPI-NAT benchRIB: ribosome, 2M atoms (download, large)", "download",
                       url="https://www.mpinat.mpg.de/benchRIB", tpr="benchRIB.tpr"),
}
BUILTIN_SYSTEMS = frozenset(SYSTEMS)
MODES = {
    "cpu": ("CPU only", ["-nb", "cpu", "-pme", "cpu", "-bonded", "cpu", "-update", "cpu"]),
    "gpu-nb": ("GPU non-bonded, CPU PME", ["-nb", "gpu", "-pme", "cpu", "-bonded", "cpu", "-update", "cpu"]),
    "gpu-all": ("GPU non-bonded + PME + bonded (+ update when possible)",
                ["-nb", "gpu", "-pme", "gpu", "-bonded", "auto", "-update", "auto"]),
}
SHORT = {"cpu": ("CPU only", "#8a8f98"), "gpu-nb": ("GPU non-bonded", "#e8a33d"),
         "gpu-all": ("GPU all (NB + PME + bonded + update)", "#2f6fb3")}
PRESETS = {
    "quick": (["water-24k", "benchMEM"], 10000),
    "standard": (["water-24k", "water-96k", "benchMEM"], 10000),
    "full": (["water-24k", "water-96k", "water-384k", "benchMEM", "benchRIB"], 20000),
}
PERFORMANCE = re.compile(r"^Performance:\s+([\d.]+)\s+([\d.]+)(?:\s+([\d.]+))?", re.M)
WATER_MDP = """\
; md-dashboard benchmark: water box, PME, 2 fs, h-bond constraints (SETTLE)
integrator           = md
dt                   = 0.002
nsteps               = -1
cutoff-scheme        = Verlet
coulombtype          = PME
rcoulomb             = 1.0
rvdw                 = 1.0
DispCorr             = EnerPres
constraints          = h-bonds
tcoupl               = V-rescale
tc-grps              = System
tau-t                = 0.1
ref-t                = 300
pcoupl               = no
gen-vel              = yes
gen-temp             = 300
gen-seed             = 1
nstcalcenergy        = 100
nstenergy            = 0
nstlog               = 0
nstxout-compressed   = 0
"""
EM_MDP = """\
integrator    = steep
emtol         = 1000
nsteps        = 500
cutoff-scheme = Verlet
coulombtype   = PME
rcoulomb      = 1.0
rvdw          = 1.0
"""
WATER_TOP = """\
#include "oplsaa.ff/forcefield.itp"
#include "oplsaa.ff/spce.itp"

[ system ]
md-dashboard benchmark water box

[ molecules ]
"""


@dataclass
class Result:
    system: str
    title: str
    mode: str
    mode_title: str
    threads: str                 # total CPU threads, or auto
    ranks: int = 1               # thread-MPI ranks (threads are split evenly over them)
    atoms: int | None = None
    nsteps: int = 0
    ns_per_day: float | None = None
    hours_per_ns: float | None = None
    ms_per_step: float | None = None
    matom_steps_per_s: float | None = None
    wall_s: float | None = None
    repeats: int = 0             # successful repeats behind ns_per_day (their mean)
    sd: float | None = None      # standard deviation of ns/day over the repeats
    samples: str = ""            # each repeat's ns/day
    gpu_temp_c: float | None = None       # mean GPU temperature while timed (all repeats)
    gpu_clock_mhz: float | None = None    # mean GPU SM clock while timed: a low value means heat throttling
    power: str = ""              # battery state during the run: Full, Not charging, Charging, Discharging
    status: str = "pending"      # ok | failed | skipped
    note: str = ""


def say(message: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


# ---------------------------------------------------------------------------- machine

def gmx_info(gmx: list[str], env: dict[str, str]) -> dict[str, str]:
    try:
        text = subprocess.run([*gmx, "--version"], capture_output=True, text=True, timeout=60, env=env,
                              errors="replace").stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"Cannot run GROMACS ({' '.join(gmx)}): {error}")
    info = {}
    for key, label in (("version", "GROMACS version"), ("precision", "Precision"), ("gpu", "GPU support"),
                       ("simd", "SIMD instructions"), ("fft", "CPU FFT library"), ("mpi", "MPI library")):
        match = re.search(rf"^{label}:\s*(.+)$", text, re.M)
        info[key] = match.group(1).strip() if match else ""
    match = re.search(r"Data prefix:\s*(.+)", text)
    info["data_top"] = str(Path(match.group(1).strip()) / "share" / "gromacs" / "top") if match else ""
    return info


def battery_state() -> str:
    """The laptop battery's status ('' on desktops). Many laptops cap GPU power while charging or on battery,
    which can halve GROMACS speed, so it is recorded for every run."""
    for supply in sorted(Path("/sys/class/power_supply").glob("*")):
        try:
            if (supply / "type").read_text().strip() == "Battery":
                return (supply / "status").read_text().strip()
        except OSError:
            continue
    return ""


LIMITED_POWER = ("Charging", "Discharging")


def machine_info() -> dict[str, str]:
    info = {"os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "logical_cpus": str(os.cpu_count() or "")}
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
        model = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
        info["cpu"] = model.group(1).strip() if model else platform.processor()
        cores = {(m.group(1), n.group(1)) for m, n in zip(re.finditer(r"^physical id\s*:\s*(\d+)", cpuinfo, re.M),
                                                          re.finditer(r"^core id\s*:\s*(\d+)", cpuinfo, re.M))}
        info["physical_cores"] = str(len(cores) or "")
        memory = re.search(r"^MemTotal:\s*(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
        info["memory_gb"] = f"{int(memory.group(1)) / 1024 ** 2:.1f}" if memory else ""
    except OSError:
        info["cpu"] = platform.processor()
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
            info["gpus"] = "; ".join(line.strip() for line in out.splitlines() if line.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass
    return info


def gpu_available(gmx: dict[str, str], machine: dict[str, str]) -> bool:
    """GROMACS built with GPU support, and (for CUDA) nvidia-smi sees a GPU."""
    support = gmx.get("gpu", "").lower()
    if support in ("", "disabled"):
        return False
    return bool(machine.get("gpus")) if support == "cuda" else True


def running_mdruns(exclude: set[int] = frozenset()) -> list[tuple[int, str]]:
    """Other mdrun processes on this machine: they would compete for the CPU/GPU and skew the results."""
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        pid = int(entry.name)
        if pid in exclude or pid == os.getpid():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        words = [a.decode(errors="replace") for a in args if a]
        if len(words) >= 2 and "mdrun" in words[1:3] and Path(words[0]).name.startswith("gmx"):
            found.append((pid, " ".join(words)[:160]))
    return found


# ---------------------------------------------------------------------------- inputs

def _run(cmd: list[str], cwd: Path, env: dict[str, str], stdin: str | None = None, timeout: int = 1800) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, input=stdin, capture_output=True, text=True, timeout=timeout,
                            errors="replace")
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"{' '.join(cmd[-6:])} failed:\n{tail}")
    return result.stdout + result.stderr


def prepare(system: System, inputs: Path, gmx: list[str], env: dict[str, str], data_top: str) -> Path:
    """The system's .tpr, built or downloaded once and reused."""
    folder = inputs / system.key
    folder.mkdir(parents=True, exist_ok=True)
    tpr = folder / "bench.tpr"
    if system.kind == "file":
        source = Path(system.tpr)
        if not source.is_file():
            raise RuntimeError(f"{source} not found.")
        return source
    if tpr.is_file():
        return tpr
    if system.kind == "download":
        say(f"  downloading {system.url}")
        import urllib.request
        request = urllib.request.Request(system.url, headers={"User-Agent": "md-dashboard"})
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            name = next((n for n in archive.namelist() if n.endswith(".tpr")), None)
            if not name:
                raise RuntimeError(f"No .tpr in the {system.key} download.")
            tpr.write_bytes(archive.read(name))
        return tpr
    edge = f"{system.edge_nm:g}"
    say(f"  building a {edge} nm water box (about {int(WATER_DENSITY * system.edge_nm ** 3 * 3):,} atoms)")
    if not data_top or not (Path(data_top) / "oplsaa.ff").is_dir():
        raise RuntimeError("Cannot find the GROMACS data folder (oplsaa.ff) to build the water box.")
    (folder / "topol.top").write_text(WATER_TOP)
    (folder / "bench.mdp").write_text(WATER_MDP)
    (folder / "em.mdp").write_text(EM_MDP)
    _run([*gmx, "solvate", "-cs", "spc216.gro", "-box", edge, edge, edge, "-o", "water.gro", "-p", "topol.top"],
         folder, env)
    say("  short minimisation of the box")
    _run([*gmx, "grompp", "-f", "em.mdp", "-c", "water.gro", "-p", "topol.top", "-o", "em.tpr"], folder, env)
    _run([*gmx, "mdrun", "-deffnm", "em", "-ntmpi", "1"], folder, env)
    _run([*gmx, "grompp", "-f", "bench.mdp", "-c", "em.gro", "-p", "topol.top", "-o", "bench.tpr"], folder, env)
    return tpr


# ---------------------------------------------------------------------------- runs

def parse_log(log: str) -> dict:
    found: dict = {}
    performance = PERFORMANCE.search(log)
    if performance:
        found["ns_per_day"] = float(performance.group(1))
        found["hours_per_ns"] = float(performance.group(2))
        if performance.group(3):
            found["ms_per_step"] = float(performance.group(3))
    atoms = re.search(r"There are:\s+(\d+) Atoms", log)
    if atoms:
        found["atoms"] = int(atoms.group(1))
    dt = re.search(r"^\s*dt\s*=\s*([\d.eE+-]+)", log, re.M)
    if "ms_per_step" not in found and "hours_per_ns" in found and dt:
        steps_per_ns = 1000.0 / float(dt.group(1))
        found["ms_per_step"] = found["hours_per_ns"] * 3.6e6 / steps_per_ns
    if found.get("ms_per_step") and found.get("atoms"):
        found["matom_steps_per_s"] = found["atoms"] / (found["ms_per_step"] / 1000.0) / 1e6
    update = re.search(r"update and constrain coordinates on the GPU|^Update task on the GPU", log, re.M)
    found["gpu_update"] = bool(update)
    return found


def thread_ladder(logical: int, physical: int | None = None) -> list[int]:
    """Thread counts to try: 1, 2, 4, 8 … up to all logical CPUs, plus the physical-core count."""
    counts, n = {logical}, 1
    while n < logical:
        counts.add(n)
        n *= 2
    if physical and physical <= logical:
        counts.add(physical)
    return sorted(counts)


def rank_splits(total: int) -> list[int]:
    """Thread-MPI rank counts that divide `total` threads evenly (2, 4, 8 … ranks)."""
    return [r for r in (2 ** k for k in range(1, 8)) if r <= total and total % r == 0]


def thread_flags(ranks: int, threads: str) -> list[str]:
    if threads == "auto":
        return []
    return ["-ntmpi", str(ranks), "-ntomp", str(int(threads) // ranks)]


def mdrun_command(gmx: list[str], tpr: Path, deffnm: str, mode: str, threads: str, nsteps: int,
                  tune_pme: bool = True, ranks: int = 1) -> list[str]:
    command = [*gmx, "mdrun", "-s", str(tpr), "-deffnm", deffnm, "-nsteps", str(nsteps), "-resethway",
               "-noconfout", "-pin", "on", *MODES[mode][1]]
    if mode != "cpu":
        command += ["-ntmpi", "1"] + (["-ntomp", threads] if threads != "auto" else [])
    else:
        command += thread_flags(ranks, threads)
    if not tune_pme:
        command.append("-notunepme")
    return command


def run_one(result: Result, tpr: Path, runs: Path, gmx: list[str], env: dict[str, str], nsteps: int,
            timeout: int, suffix: str = "", tune_pme: bool | None = None) -> bool:
    """One mdrun. Returns whether PME tuning was on; tune_pme fixes it (repeats copy the first run's)."""
    folder = runs / f"{result.system}_{result.mode}_r{result.ranks}_t{result.threads}{suffix}"
    folder.mkdir(parents=True, exist_ok=True)
    # PME tuning must settle before the halfway reset. Runs with PME on the GPU are fast, so they get a
    # longer second try; with PME on the CPU a longer run is costly, so tuning is switched off instead.
    pme_on_gpu = result.mode == "gpu-all"
    if tune_pme is not None:
        attempts = [(nsteps, tune_pme)] + ([(nsteps, False)] if tune_pme else [])
    else:
        attempts = [(nsteps, True), (nsteps * 2, True), (nsteps * 2, False)] if pme_on_gpu else \
            [(nsteps, True), (nsteps, False)]
    for steps, tune in attempts:
        command = mdrun_command(gmx, tpr, "bench", result.mode, result.threads, steps, tune, result.ranks)
        for old in folder.glob("*bench*"):
            if old.name.startswith("#") or old.name == "bench.log":
                old.unlink(missing_ok=True)  # GROMACS keeps #bench.log.N# backups and refuses at 99
        (folder / "command.txt").write_text(" ".join(command) + "\n")
        start = time.time()
        watch = GpuWatch()
        try:
            proc = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, timeout=timeout,
                                  errors="replace")
        except subprocess.TimeoutExpired:
            watch.stop()
            result.status, result.note = "failed", f"took longer than {timeout} s; use fewer steps"
            return tune
        result.gpu_temp_c, result.gpu_clock_mhz = watch.stop()
        result.power = battery_state()
        result.wall_s = round(time.time() - start, 1)
        (folder / "mdrun.out").write_text(proc.stdout + proc.stderr)
        output = proc.stdout + proc.stderr
        if proc.returncode == 0:
            log = (folder / "bench.log").read_text(errors="replace") if (folder / "bench.log").exists() else ""
            found = parse_log(log)
            for key in ("atoms", "ns_per_day", "hours_per_ns", "ms_per_step", "matom_steps_per_s"):
                if found.get(key) is not None:
                    setattr(result, key, round(found[key], 3) if isinstance(found[key], float) else found[key])
            result.nsteps, result.status = steps, "ok" if result.ns_per_day else "failed"
            notes = []
            if result.mode == "gpu-all":
                notes.append("update on GPU" if found.get("gpu_update") else "update on CPU")
            if not tune:
                notes.append("PME tuning off")
            result.note = ", ".join(notes) if result.status == "ok" else "no Performance line in the log"
            for name in ("bench.trr", "bench.edr", "bench.xtc", "bench.cpt", "bench_prev.cpt"):
                (folder / name).unlink(missing_ok=True)  # keep only the log
            return tune
        if "PME tuning was still active" in output:
            continue  # run longer, then without tuning
        error = re.search(r"(?:Fatal error|Inconsistency in user input):\s*\n(.+?)(?:\n\n|For more information)",
                          output, re.S)
        result.status = "failed"
        lines = output.strip().splitlines()
        reason = error.group(1) if error else (lines[-1] if lines else f"mdrun exited with code {proc.returncode}")
        result.note = " ".join(reason.split())[:240]
        return tune
    result.status, result.note = "failed", "PME tuning did not settle; try more steps"
    return False


def finalise(result: Result, samples: list[Result]) -> None:
    """Fold the repeats of one set-up into `result`: ns/day is their mean, sd their spread."""
    last = samples[-1]
    for key in ("atoms", "nsteps", "note", "status"):
        setattr(result, key, getattr(last, key))
    for key in ("hours_per_ns", "matom_steps_per_s"):
        values = [getattr(t, key) for t in samples if getattr(t, key) is not None]
        setattr(result, key, round(sum(values) / len(values), 3) if values else None)
    states = list(dict.fromkeys(t.power for t in samples if t.power))
    result.power = "/".join(states)
    speeds = [t.ns_per_day for t in samples]
    mean = sum(speeds) / len(speeds)
    result.ns_per_day = round(mean, 3)
    result.repeats = len(speeds)
    result.samples = ";".join(f"{v:g}" for v in speeds)
    result.sd = round((sum((v - mean) ** 2 for v in speeds) / (len(speeds) - 1)) ** 0.5, 3) if len(speeds) > 1 else None
    steps_ms = [t.ms_per_step for t in samples if t.ms_per_step]
    result.ms_per_step = round(sum(steps_ms) / len(steps_ms), 4) if steps_ms else None
    result.wall_s = round(sum(t.wall_s or 0 for t in samples), 1)
    for key in ("gpu_temp_c", "gpu_clock_mhz"):
        values = [getattr(t, key) for t in samples if getattr(t, key) is not None]
        setattr(result, key, round(sum(values) / len(values), 1) if values else None)


class GpuWatch:
    """Samples GPU temperature and clock every few seconds while a run is going."""

    def __init__(self, every: float = 3.0) -> None:
        import threading
        self.values: list[dict] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, args=(every,), daemon=True)
        self.thread.start()

    def _loop(self, every: float) -> None:
        while not self.done.wait(every):
            sample = gpu_sample()
            if sample:
                self.values.append(sample)

    def stop(self) -> tuple[float | None, float | None]:
        self.done.set()
        self.thread.join(timeout=15)
        values = self.values[len(self.values) // 2:]  # the timed second half (-resethway)
        if not values:
            return None, None
        return (round(sum(v["gpu_temp_c"] for v in values) / len(values), 1),
                round(sum(v["gpu_sm_clock_mhz"] for v in values) / len(values)))


def cool_down(limit: float, stop: dict, longest: float = 600) -> None:
    """Wait until the GPU is at or below `limit` °C so each run starts from the same temperature."""
    if limit <= 0:
        return
    first = gpu_sample()
    if not first or first["gpu_temp_c"] <= limit:
        return
    say(f"    cooling down: GPU {first['gpu_temp_c']:.0f} °C, waiting for {limit:.0f} °C")
    start = time.time()
    while time.time() - start < longest and not stop.get("now"):
        time.sleep(5)
        sample = gpu_sample()
        if not sample or sample["gpu_temp_c"] <= limit:
            return
    say(f"    still above {limit:.0f} °C after {longest / 60:.0f} min; running anyway")


# ---------------------------------------------------------------------------- sustained check

def gpu_sample() -> dict:
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=10).stdout.splitlines()[0]
        temp, clock, power = (part.strip() for part in line.split(","))
        return {"gpu_temp_c": float(temp), "gpu_sm_clock_mhz": float(clock), "gpu_power_w": float(power)}
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return {}


def sustained(result: Result, tpr: Path, out: Path, gmx: list[str], env: dict[str, str], minutes: float,
              interval: float = 30.0, stop: dict | None = None) -> dict:
    """Run the chosen set-up for `minutes` and record speed, GPU temperature and clock every `interval` s.
    A laptop that heats up and lowers its clocks shows a falling speed here that a short run cannot."""
    folder = out / "sustained"
    folder.mkdir(parents=True, exist_ok=True)
    command = mdrun_command(gmx, tpr, "sustained", result.mode, result.threads, -1, True, result.ranks)
    command = [c for c in command if c != "-resethway"] + ["-maxh", f"{minutes / 60:.4f}", "-v"]
    (folder / "command.txt").write_text(" ".join(command) + "\n")
    # dt from the short runs: ns/day and ms/step give it without reading the .tpr
    dt_fs = result.ns_per_day * 1e6 * result.ms_per_step / 86400e3 if result.ms_per_step else 2.0
    proc = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    import threading
    latest = {"step": 0}

    def read() -> None:
        buffer = ""
        while True:
            # os.read returns whatever has arrived; a fixed-size read would wait for that many characters
            # and deliver mdrun's short progress lines in late batches
            chunk = os.read(proc.stderr.fileno(), 4096).decode(errors="replace")
            if not chunk:
                break
            buffer = (buffer + chunk)[-4096:]
            found = re.findall(r"step (\d+)", buffer)
            if found:
                latest["step"] = int(found[-1])
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    start = time.time()
    points: list[dict] = []
    last_t, last_step = start, 0
    # mdrun's progress lines can arrive late (seconds to minutes). Speed is measured between two moments
    # when the step count moved, so a late report is averaged over the whole gap rather than read as a
    # stall followed by a burst.
    tick = start
    while proc.poll() is None:
        time.sleep(1)
        if stop and stop.get("now"):
            proc.terminate()  # mdrun stops cleanly on TERM
            proc.wait(timeout=60)
            break
        now = time.time()
        if now - tick < interval:
            continue
        tick = now
        step = latest["step"]
        speed = None
        if step > last_step:
            if last_step:  # the first report includes start-up: not a speed
                speed = (step - last_step) * dt_fs * 1e-6 / ((now - last_t) / 86400)
            last_t, last_step = now, step
        point = {"minute": round((now - start) / 60, 2), "ns_per_day": round(speed, 2) if speed else None,
                 **gpu_sample()}
        points.append(point)
        label = f"{speed:.1f} ns/day" if speed else ("starting" if not last_step or len(points) == 1
                                                      else "no progress report yet")
        say(f"    {point['minute']:5.1f} min: " + label
            + (f" · GPU {point['gpu_temp_c']:.0f} °C, {point['gpu_sm_clock_mhz']:.0f} MHz, "
               f"{point['gpu_power_w']:.0f} W" if "gpu_temp_c" in point else ""))
    reader.join(timeout=5)
    if proc.returncode not in (0, None, -15) and not (stop and stop.get("now")):
        say(f"    the sustained mdrun ended with code {proc.returncode}; see {folder / 'sustained.log'}")
    for name in ("sustained.trr", "sustained.edr", "sustained.xtc", "sustained.cpt", "sustained_prev.cpt",
                 "sustained.gro"):
        (folder / name).unlink(missing_ok=True)
    measured = [p for p in points if p["ns_per_day"]]
    summary: dict = {"system": result.system, "mode": result.mode, "cpu": cpu_label(result), "minutes": minutes,
                     "short_run_ns_per_day": result.ns_per_day, "short_run_sd": result.sd}
    log = folder / "sustained.log"
    whole = parse_log(log.read_text(errors="replace")).get("ns_per_day") if log.is_file() else None
    if whole:
        summary["whole_run_ns_per_day"] = round(whole, 2)  # mdrun's own average over the full run
    if len(measured) >= 2:
        k = max(1, len(measured) // 4)
        early = sum(p["ns_per_day"] for p in measured[:k]) / k
        late = sum(p["ns_per_day"] for p in measured[-k:]) / k
        summary.update(early_ns_per_day=round(early, 1), late_ns_per_day=round(late, 1),
                       change_percent=round(100 * (late - early) / early, 1),
                       vs_short_run_percent=round(100 * (late - result.ns_per_day) / result.ns_per_day, 1))
        temps = [p["gpu_temp_c"] for p in measured if "gpu_temp_c" in p]
        clocks = [p["gpu_sm_clock_mhz"] for p in measured if "gpu_sm_clock_mhz" in p]
        if temps:
            summary.update(gpu_temp_max_c=max(temps), gpu_clock_early_mhz=clocks[0], gpu_clock_late_mhz=clocks[-1])
    with open(out / "sustained.csv", "w", newline="") as handle:
        keys = ["minute", "ns_per_day", "gpu_temp_c", "gpu_sm_clock_mhz", "gpu_power_w"]
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for p in points:
            writer.writerow({k: p.get(k, "") for k in keys})
    (out / "sustained.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_sustained(out, points, result)
    return summary


def plot_sustained(out: Path, points: list[dict], result: Result) -> None:
    points = [p for p in points if p.get("ns_per_day")]
    if len(points) < 2:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    minutes = [p["minute"] for p in points]
    ax.plot(minutes, [p["ns_per_day"] for p in points], marker="o", color="#2f6fb3", label="ns/day")
    ax.axhline(result.ns_per_day, color="#2f6fb3", linestyle=":", linewidth=1,
               label=f"short benchmark runs ({result.ns_per_day:.1f})")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("minutes")
    ax.set_ylabel("ns/day")
    ax.spines[["top"]].set_visible(False)
    if "gpu_temp_c" in points[0]:
        ax2 = ax.twinx()
        ax2.plot(minutes, [p.get("gpu_temp_c") for p in points], color="#c0504d", linewidth=1, label="GPU °C")
        ax2.set_ylabel("GPU temperature (°C)", color="#c0504d")
        ax2.set_ylim(20, 100)
        ax2.spines[["top"]].set_visible(False)
    handles = ax.get_legend_handles_labels()
    if "gpu_temp_c" in points[0]:
        extra = ax2.get_legend_handles_labels()
        handles = (handles[0] + extra[0], handles[1] + extra[1])
    ax.legend(*handles, loc="lower left", frameon=False, fontsize=8)
    ax.set_title(f"Sustained run: {result.system}, {SHORT[result.mode][0]}, CPU {cpu_label(result)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "sustained.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- reports

def pm(r: Result) -> str:
    return f"{r.ns_per_day} ± {r.sd}" if r.sd is not None else f"{r.ns_per_day}"


def cpu_label(r: Result) -> str:
    if r.threads == "auto":
        return "auto"
    return f"{r.ranks}×{int(r.threads) // r.ranks}" if r.ranks > 1 else r.threads


def optimise(results: list[Result], tolerance: float = 0.95) -> list[dict]:
    """Per system and set-up: the fastest CPU set-up, and the smallest one within `tolerance` of it
    (fewer threads for nearly the same speed leaves cores for other work)."""
    rows = []
    for system in dict.fromkeys(r.system for r in results):
        for mode in dict.fromkeys(r.mode for r in results):
            ok = [r for r in results if r.system == system and r.mode == mode and r.status == "ok"
                  and r.threads != "auto"]
            if not ok:
                continue
            best = max(ok, key=lambda r: r.ns_per_day)
            good = [r for r in ok if r.ns_per_day >= tolerance * best.ns_per_day]
            efficient = min(good, key=lambda r: (int(r.threads), r.ranks))
            single = [r for r in ok if r.ranks == 1]
            base = min(single, key=lambda r: int(r.threads)) if single else None
            rows.append({"system": system, "atoms": best.atoms, "mode": mode, "best": best,
                         "efficient": efficient, "base": base})
    return rows


def flags_for(r: Result) -> str:
    gpu = {"cpu": "-nb cpu -pme cpu", "gpu-nb": "-nb gpu -pme cpu", "gpu-all": "-nb gpu -pme gpu -update auto"}
    threads = " ".join(thread_flags(r.ranks, r.threads)) if r.mode == "cpu" else f"-ntmpi 1 -ntomp {r.threads}"
    return f"gmx mdrun {gpu[r.mode]} {threads} -pin on"


def recommendation(rows: list[dict]) -> dict:
    """What GROMACS-TUI should use: for GPU runs (gpu-all, else gpu-nb) and CPU-only runs, the efficient
    set-up measured on the user's own system (--tpr) if one was run, else on the largest system."""
    out: dict = {}
    for key, modes in (("gpu", ("gpu-all", "gpu-nb")), ("cpu", ("cpu",))):
        for mode in modes:
            candidates = [row for row in rows if row["mode"] == mode]
            own = [row for row in candidates if SYSTEMS.get(row["system"]) and SYSTEMS[row["system"]].kind == "file"]
            candidates = own or candidates  # the user's own system answers "what is best for my runs"
            if candidates:
                row = max(candidates, key=lambda row: row["atoms"] or 0)
                r = row["efficient"]
                out[key] = {"ranks": r.ranks, "threads": int(r.threads), "setting": cpu_label(r).replace("×", "x"),
                            "mode": mode, "system": row["system"], "ns_per_day": r.ns_per_day,
                            "fastest": cpu_label(row["best"]).replace("×", "x"),
                            "fastest_ns_per_day": row["best"].ns_per_day}
                break
    return out


def write_thread_reports(out: Path, results: list[Result]) -> list[str]:
    rows = optimise(results)
    if not rows or not any(len({r.threads for r in results if r.system == row["system"] and r.mode == row["mode"]
                                and r.status == "ok"}) > 1 or row["best"].ranks > 1 for row in rows):
        return []
    with open(out / "threads.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["system", "atoms", "mode", "ranks", "threads", "threads_per_rank", "ns_per_day",
                         "sd", "repeats", "speedup_vs_fewest_threads", "parallel_efficiency"])
        for r in results:
            if r.status != "ok" or r.threads == "auto":
                continue
            row = next(x for x in rows if x["system"] == r.system and x["mode"] == r.mode)
            base = row["base"]
            speedup = r.ns_per_day / base.ns_per_day if base else None
            efficiency = speedup / (int(r.threads) / int(base.threads)) if base else None
            writer.writerow([r.system, r.atoms, r.mode, r.ranks, r.threads, int(r.threads) // r.ranks, r.ns_per_day,
                             r.sd if r.sd is not None else "", r.repeats,
                             f"{speedup:.3f}" if speedup else "", f"{efficiency:.3f}" if efficiency else ""])
    recommended = recommendation(rows)
    (out / "recommended.json").write_text(json.dumps(recommended, indent=2) + "\n")
    lines = ["## CPU threads", "",
             "| System | Set-up | Fastest | ns/day | Within 5% with fewest threads | ns/day | mdrun |",
             "| --- | --- | --- | ---: | --- | ---: | --- |"]
    for row in rows:
        b, e = row["best"], row["efficient"]
        lines.append(f"| {row['system']} | {SHORT[row['mode']][0]} | {cpu_label(b)} | {pm(b)} | "
                     f"{cpu_label(e)} | {pm(e)} | `{flags_for(e)}` |")
    lines += ["", "Ranks×threads (e.g. 4×4) split the CPU threads into thread-MPI ranks; a plain number is one "
              "rank with that many OpenMP threads. Fewer threads within 5% of the best leave cores free."]
    plot_threads(out, results)
    return lines


def plot_threads(out: Path, results: list[Result]) -> None:
    ok = [r for r in results if r.status == "ok" and r.threads != "auto" and r.ranks == 1]
    if not ok:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    systems = list(dict.fromkeys(r.system for r in ok))
    fig, axes = plt.subplots(1, len(systems), figsize=(4.2 * len(systems) + 1, 4.2), squeeze=False)
    for ax, system in zip(axes[0], systems):
        for mode in dict.fromkeys(r.mode for r in ok):
            points = sorted((int(r.threads), r.ns_per_day, r.sd or 0) for r in ok if r.system == system and r.mode == mode)
            if not points:
                continue
            label, colour = SHORT[mode]
            ax.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[p[2] for p in points], marker="o",
                        color=colour, label=label, capsize=3)
            points = [p[:2] for p in points]
            best = max(points, key=lambda p: p[1])
            ax.annotate(f"{best[1]:.0f}", best, textcoords="offset points", xytext=(0, 6), ha="center",
                        fontsize=8, color=colour)
        threads = sorted({int(r.threads) for r in ok if r.system == system})
        ax.set_xscale("log", base=2)
        ax.set_xticks(threads, [str(t) for t in threads])
        ax.set_xlabel("CPU threads")
        ax.set_title(system, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("ns/day (higher is faster)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Speed against the number of CPU threads", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "threads.png", dpi=150)
    plt.close(fig)


def write_reports(out: Path, results: list[Result], machine: dict, gmx: dict, started: str) -> None:
    fields_ = list(asdict(results[0]).keys()) if results else []
    with open(out / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields_)
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))
    lines = [f"{key}: {value}" for key, value in machine.items()]
    lines += [f"gromacs_{key}: {value}" for key, value in gmx.items() if key != "data_top"]
    (out / "machine.txt").write_text("\n".join(lines) + "\n")
    rows = ["| System | Atoms | Mode | CPU threads | ns/day | ± SD | n | ms/step | GPU °C / MHz | Note |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in results:
        gpu = f"{r.gpu_temp_c:.0f} / {r.gpu_clock_mhz:.0f}" if r.gpu_temp_c is not None and r.mode != "cpu" else ""
        rows.append(f"| {r.system} | {r.atoms or ''} | {r.mode_title} | {cpu_label(r)} | "
                    f"{r.ns_per_day if r.ns_per_day is not None else r.status} | {r.sd if r.sd is not None else ''} | "
                    f"{r.repeats or ''} | {r.ms_per_step or ''} | {gpu} | {r.note} |")
    best = {}
    for r in results:
        if r.status == "ok" and (r.system not in best or r.ns_per_day > best[r.system].ns_per_day):
            best[r.system] = r
    summary = [f"# GROMACS benchmark ({started})", "",
               f"Machine: {machine.get('cpu', '')}, {machine.get('logical_cpus', '')} logical CPUs"
               + (f", GPU: {machine['gpus']}" if machine.get("gpus") else ", no NVIDIA GPU found"),
               f"GROMACS {gmx.get('version', '')} ({gmx.get('precision', '')}, SIMD {gmx.get('simd', '')}, "
               f"GPU support {gmx.get('gpu', '')})", "", *rows, "", "## Fastest set-up per system", ""]
    summary += [f"- **{s}**: {r.mode_title}, CPU {cpu_label(r)}: {r.ns_per_day} ns/day" for s, r in best.items()]
    thread_lines = write_thread_reports(out, results)
    if thread_lines:
        summary += ["", *thread_lines]
    sustained_file = out / "sustained.json"
    if sustained_file.is_file():
        info = json.loads(sustained_file.read_text())
        if "late_ns_per_day" in info:
            summary += ["", "## Sustained run", "",
                        f"{info['system']}, {SHORT[info['mode']][0]}, CPU {info['cpu']}, {info['minutes']:g} min: "
                        f"{info['early_ns_per_day']} ns/day at the start, {info['late_ns_per_day']} at the end "
                        f"({info['change_percent']:+} %)"
                        + (f", {info['whole_run_ns_per_day']} ns/day over the whole run (mdrun's own figure)"
                           if info.get("whole_run_ns_per_day") else "")
                        + f"; short runs gave {info['short_run_ns_per_day']} ns/day."
                        + (f" GPU up to {info['gpu_temp_max_c']:.0f} °C, clock {info['gpu_clock_early_mhz']:.0f} → "
                           f"{info['gpu_clock_late_mhz']:.0f} MHz." if "gpu_temp_max_c" in info else ""),
                        "A drop of more than a few percent means the machine slows down under long runs "
                        "(heat or power limits): expect the end value in production."]
    limited = sorted({r.power for r in results if any(state in r.power for state in LIMITED_POWER)})
    if limited:
        summary += ["", f"**Power warning:** the battery was {' / '.join(limited).lower()} during some runs. Many "
                    "laptops cap the GPU (and CPU) power while charging or on battery, which can halve the speed "
                    "and change which set-up wins. Rerun on mains power with a full battery."]
    clocks = [r.gpu_clock_mhz for r in results if r.gpu_clock_mhz and r.mode != "cpu" and r.status == "ok"]
    if clocks and min(clocks) < 0.8 * max(clocks):
        summary += ["", f"**Heat warning:** the GPU clock ranged from {min(clocks):.0f} to {max(clocks):.0f} MHz between "
                    "set-ups, so part of the differences is the GPU slowing down when hot, not the set-up itself. "
                    "Rerun with --cool-down 65, and improve cooling for long runs."]
    summary += ["", "ns/day depends on the time step (2 fs here, 4 fs for benchRIB with virtual sites) and on "
                "the system; compare machines on the same system. Counters are reset halfway (-resethway) so "
                "start-up and PME tuning are not timed."]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    plot(out, results)


def plot(out: Path, results: list[Result]) -> None:
    ok = [r for r in results if r.status == "ok"]
    if not ok:
        return
    if len({cpu_label(r) for r in ok}) > 3:  # a thread scan: chart the fastest CPU set-up of each mode
        fastest: dict[tuple[str, str], Result] = {}
        for r in ok:
            key = (r.system, r.mode)
            if key not in fastest or r.ns_per_day > fastest[key].ns_per_day:
                fastest[key] = r
        ok = [Result(**{**asdict(r), "threads": "best"}) for r in fastest.values()]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        say("matplotlib is not installed: results.png skipped (results.csv has the numbers)")
        return
    systems = list(dict.fromkeys(r.system for r in ok))
    series = list(dict.fromkeys((r.mode, r.threads) for r in ok))
    width = 0.8 / len(series)
    thread_counts = {threads for _, threads in series}
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(systems) + 2), 4.8))
    for index, (mode, threads) in enumerate(series):
        values = [next((r.ns_per_day for r in ok if r.system == s and r.mode == mode and r.threads == threads),
                       float("nan")) for s in systems]  # not run: no bar, no label
        positions = [i + (index - (len(series) - 1) / 2) * width for i in range(len(systems))]
        label, colour = SHORT[mode]
        if len(thread_counts) > 1:
            label += f", {threads} threads"
        elif threads == "best":
            label += " (fastest CPU set-up)"
        shade = 1.0 - 0.45 * sorted(thread_counts, key=lambda t: (not str(t).isdigit(), int(t) if str(t).isdigit() else 0, str(t))).index(threads) / max(1, len(thread_counts) - 1) \
            if len(thread_counts) > 1 else 1.0
        bars = ax.bar(positions, values, width * 0.92, label=label, color=colour, alpha=shade)
        ax.bar_label(bars, labels=["" if v != v else f"{v:.0f}" for v in values], fontsize=8, padding=2)
    ax.set_xticks(range(len(systems)), systems)
    ax.set_ylabel("ns/day (higher is faster)")
    ax.set_title("GROMACS performance on this machine")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=min(3, len(series)))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- main

def default_gmx() -> list[str]:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import environment
        saved = environment.load_settings().get("gromacs_command")
        if isinstance(saved, list) and saved:
            return saved
    except Exception:
        pass
    return ["gmx"]


def gmx_environment(gmx: list[str]) -> dict[str, str]:
    try:
        import environment
        return environment.gromacs_environment(tuple(gmx))
    except Exception:
        return dict(os.environ)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gmx", help="GROMACS command (default: the one chosen on the Home tab, else gmx)")
    parser.add_argument("--out", default="gromacs_benchmark", help="output folder (default: %(default)s)")
    parser.add_argument("--preset", choices=PRESETS, default="standard")
    parser.add_argument("--systems", help="comma list, overrides the preset: " + ", ".join(SYSTEMS))
    parser.add_argument("--modes", default="auto", help="comma list of " + ", ".join(MODES)
                        + "; auto = CPU plus the GPU modes when a GPU is usable")
    parser.add_argument("--threads", default="auto",
                        help="auto, a comma list of thread counts, or scan (1, 2, 4 … all CPUs)")
    parser.add_argument("--rank-scan", action="store_true",
                        help="CPU-only runs: also split all CPU threads into 2, 4, 8 … thread-MPI ranks")
    parser.add_argument("--tpr", action="append", default=[], metavar="[NAME=]FILE",
                        help="benchmark your own .tpr (repeatable); with no --systems/--preset only these run")
    parser.add_argument("--repeats", type=int, default=1,
                        help="runs per set-up; ns/day is their mean ± SD (default %(default)s; 3 recommended)")
    parser.add_argument("--sustained", type=float, default=0, metavar="MIN",
                        help="afterwards run the recommended GPU (else CPU) set-up for MIN minutes and record "
                             "whether speed drops as the machine heats up")
    parser.add_argument("--no-tune-pme", action="store_true",
                        help="switch off mdrun's PME load balancing (-notunepme). On a GPU that slows down when hot "
                             "the tuning can settle on a long cut-off that stays slow; compare with and without")
    parser.add_argument("--cool-down", type=float, default=0, metavar="C",
                        help="before each run wait (up to 10 min) until the GPU is at or below C °C, so every run "
                             "starts equally cool; useful on laptops (e.g. 65). 0 = off")
    parser.add_argument("--steps", type=int, help="MD steps per run (default from the preset)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds allowed per run")
    parser.add_argument("--force", action="store_true", help="run even if another mdrun is running")
    args = parser.parse_args(argv)

    gmx = shlex.split(args.gmx) if args.gmx else default_gmx()
    env = gmx_environment(gmx)
    systems, steps = PRESETS[args.preset]
    systems = list(systems)
    own = []
    for item in args.tpr:
        # NAME=FILE, or just FILE (a path may itself contain "=")
        name, _, path = ("", "", item) if Path(item).expanduser().is_file() else item.rpartition("=")
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            parser.error(f"--tpr: {path} not found")
        base = re.sub(r"[^\w.-]", "_", name or path.stem) or "own"
        if base in BUILTIN_SYSTEMS:
            base = f"own-{base}"  # never replace a standard system
        name, n = base, 2
        while name in own or (name in SYSTEMS and SYSTEMS[name].tpr != str(path)):
            name, n = f"{base}_{n}", n + 1
        SYSTEMS[name] = System(name, f"Your system ({path.name})", "file", tpr=str(path))
        if name not in own:
            own.append(name)
    given = sys.argv[1:] if argv is None else argv
    preset_given = any(a == "--preset" or a.startswith("--preset=") for a in given)
    if own and not preset_given:
        systems = []
    if args.systems:
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    systems = list(dict.fromkeys(systems + own))
    if not systems:
        parser.error("no systems to run: give --systems, --preset or --tpr")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        parser.error(f"unknown system(s): {', '.join(unknown)}")
    steps = args.steps or steps
    out = Path(args.out).expanduser().resolve()
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M")

    say(f"GROMACS benchmark → {out}")
    busy = running_mdruns()
    if busy and not args.force:
        say("Another mdrun is running on this machine; it would slow down and skew the benchmark:")
        for pid, command in busy:
            say(f"  pid {pid}: {command}")
        say("Wait until it finishes (or stop it), or add --force to benchmark anyway.")
        return 2
    info, machine = gmx_info(gmx, env), machine_info()
    say(f"GROMACS {info['version']} · SIMD {info['simd']} · GPU support {info['gpu'] or 'none'}")
    say(f"CPU {machine.get('cpu', '?')} · {machine.get('logical_cpus', '?')} logical CPUs"
        + (f" · GPU {machine['gpus']}" if machine.get("gpus") else " · no NVIDIA GPU found"))
    has_gpu = gpu_available(info, machine)
    battery = battery_state()
    if battery in LIMITED_POWER:
        say(f"Warning: the battery is {battery.lower()}. Laptops often cap GPU power while charging or on "
            "battery, which can halve the speed; benchmark on mains power with a full battery.")
    if args.modes == "auto":
        modes = ["cpu"] + (["gpu-nb", "gpu-all"] if has_gpu else [])
    else:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if not modes:
            parser.error("--modes: give at least one of " + ", ".join(MODES))
        bad = [m for m in modes if m not in MODES]
        if bad:
            parser.error(f"unknown mode(s): {', '.join(bad)}")
    logical = os.cpu_count() or 1
    physical = int(machine.get("physical_cores") or 0) or None
    scan = args.threads.strip() == "scan"
    if scan:
        threads = [str(n) for n in thread_ladder(logical, physical)]
    else:
        threads = [t.strip() for t in args.threads.split(",") if t.strip()] or ["auto"]
        bad = [t for t in threads if t != "auto" and not (t.isdigit() and 0 < int(t) <= logical)]
        if bad:
            parser.error(f"thread counts must be auto or 1-{logical}: {', '.join(bad)}")
        if "auto" in threads and len(threads) > 1:
            parser.error("--threads: give auto, or a list of numbers, not both")
    say(f"CPU threads to try: {', '.join(threads)}" + (" (from 2 when PME runs on the CPU)" if scan else "")
        + (f"; CPU-only also as {', '.join(f'{r}×{logical // r}' for r in rank_splits(logical))} ranks×threads"
           if args.rank_scan else ""))

    # One CPU thread doing all of PME (CPU only, or GPU non-bonded) is never a useful set-up and is
    # by far the slowest run, so a scan starts those at 2 threads.
    results = [Result(s, SYSTEMS[s].title, m, MODES[m][0], t) for s in systems for m in modes for t in threads
               if not (scan and t == "1" and m != "gpu-all" and logical > 1)]
    if args.rank_scan and "cpu" in modes:
        results += [Result(s, SYSTEMS[s].title, "cpu", MODES["cpu"][0], str(logical), ranks=r)
                    for s in systems for r in rank_splits(logical)]
        results.sort(key=lambda r: (systems.index(r.system), modes.index(r.mode)))
    for name in ("summary.md", "results.csv", "results.png", "threads.csv", "threads.png", "recommended.json",
                 "sustained.json", "sustained.csv", "sustained.png"):
        (out / name).unlink(missing_ok=True)  # never report a previous run's results as this one's
    (out / "plan.json").write_text(json.dumps({"systems": systems, "modes": modes, "threads": threads,
                                               "steps": steps, "total": len(results)}))
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    done_times: list[float] = []
    tprs: dict[str, Path | None] = {}
    runnable: list[Result] = []
    for result in results:
        if stop["now"]:
            result.status, result.note = "skipped", "benchmark stopped"
            continue
        if result.mode != "cpu" and not has_gpu:
            result.status, result.note = "skipped", "no usable GPU"
            continue
        if result.system not in tprs:
            say(f"Preparing {result.system}: {SYSTEMS[result.system].title}")
            try:
                tprs[result.system] = prepare(SYSTEMS[result.system], out / "inputs", gmx, env, info["data_top"])
            except Exception as error:  # network or GROMACS problems: skip this system, keep going
                say(f"  could not prepare {result.system}: {error}")
                tprs[result.system] = None
        if tprs[result.system] is None:
            result.status, result.note = "failed", "input could not be prepared"
            continue
        runnable.append(result)
    # Repeats are interleaved (every set-up once, then every set-up again ...) and each round starts at a
    # different set-up, so that a machine warming up and slowing down affects all set-ups alike instead of
    # favouring whichever runs first.
    state = {id(r): {"samples": [], "tune": False if args.no_tune_pme else None, "steps": steps, "dead": False}
             for r in runnable}
    total, count = len(runnable) * args.repeats, 0
    for round_ in range(args.repeats):
        if args.repeats > 1 and not stop["now"]:
            say(f"Round {round_ + 1}/{args.repeats}")
        # each round starts one set-up later, so no set-up always runs first (on a cooler machine)
        shift = round_ % len(runnable) if runnable else 0
        for result in runnable[shift:] + runnable[:shift]:
            st = state[id(result)]
            if st["dead"] or stop["now"]:
                continue
            cool_down(args.cool_down, stop)
            count += 1
            eta = ""
            # runs still to do (set-ups that failed on their first run are not repeated)
            order = runnable[shift:] + runnable[:shift]
            alive = sum(1 for r in runnable if not state[id(r)]["dead"])
            left_this_round = sum(1 for r in order[order.index(result):] if not state[id(r)]["dead"])
            total = count - 1 + left_this_round + alive * (args.repeats - round_ - 1)
            if done_times:
                left = sum(done_times) / len(done_times) * (total - count + 1)
                eta = f" · about {left / 60:.0f} min left" if left >= 60 else f" · about {left:.0f} s left"
            say(f"[{count}/{total}] {result.system} · {result.mode_title} · CPU {cpu_label(result)}{eta}")
            trial = Result(**asdict(result))
            st["tune"] = run_one(trial, tprs[result.system], out / "runs", gmx, env, st["steps"], args.timeout,
                                 f"_rep{round_ + 1}" if args.repeats > 1 else "", st["tune"])
            if stop["now"]:
                say("    stopped: this run is discarded (it was interrupted, so its timing is not valid)")
                break
            if trial.wall_s:
                done_times.append(trial.wall_s)
            gpu = (f" · GPU {trial.gpu_temp_c:.0f} °C, {trial.gpu_clock_mhz:.0f} MHz"
                   if trial.gpu_temp_c is not None and result.mode != "cpu" else "")
            if trial.status != "ok":
                say(f"    {trial.status}: {trial.note}")
                if not st["samples"]:
                    for key, value in asdict(trial).items():
                        setattr(result, key, value)
                    st["dead"] = True
                continue
            st["steps"] = trial.nsteps
            st["samples"].append(trial)
            finalise(result, st["samples"])
            say(f"    {trial.ns_per_day:.1f} ns/day" + (f" · {trial.ms_per_step} ms/step" if trial.ms_per_step else "")
                + (f" · {trial.atoms:,} atoms" if trial.atoms else "") + gpu
                + (f" · battery {trial.power.lower()}" if trial.power in LIMITED_POWER else "")
                + (f" · {trial.note}" if trial.note else ""))
            write_reports(out, results, machine, info, started)  # partial results survive a stop
    for result in runnable:
        if not state[id(result)]["samples"] and result.status == "pending":
            result.status, result.note = "skipped", "benchmark stopped"
    if args.repeats > 1:
        say("Mean ± SD over the repeats:")
        for result in runnable:
            if result.status == "ok":
                say(f"    {result.system} · {SHORT[result.mode][0]} · CPU {cpu_label(result)}: "
                    f"{result.ns_per_day:.1f}" + (f" ± {result.sd:.1f}" if result.sd is not None else "")
                    + f" ns/day (n={result.repeats})"
                    + (f" · GPU {result.gpu_temp_c:.0f} °C, {result.gpu_clock_mhz:.0f} MHz"
                       if result.gpu_temp_c is not None and result.mode != "cpu" else ""))

    (out / "sustained.json").unlink(missing_ok=True)
    rec_file = out / "recommended.json"
    if args.sustained > 0 and not stop["now"] and rec_file.is_file():
        rec = json.loads(rec_file.read_text())
        choice = rec.get("gpu") or rec.get("cpu")
        if choice:
            pick = next((r for r in results if r.status == "ok" and r.system == choice["system"]
                         and r.mode == choice["mode"] and r.ranks == choice["ranks"]
                         and r.threads == str(choice["threads"])), None)
            if pick:
                say(f"Sustained run: {pick.system} · {SHORT[pick.mode][0]} · CPU {cpu_label(pick)} · "
                    f"{args.sustained:g} min")
                info_s = sustained(pick, tprs[pick.system], out, gmx, env, args.sustained, stop=stop)
                if "late_ns_per_day" in info_s:
                    say(f"    start {info_s['early_ns_per_day']} → end {info_s['late_ns_per_day']} ns/day "
                        f"({info_s['change_percent']:+} %)"
                        + (f"; whole run {info_s['whole_run_ns_per_day']} ns/day (mdrun)"
                           if info_s.get("whole_run_ns_per_day") else "")
                        + f"; short runs {pick.ns_per_day:.1f}")
    elif args.sustained > 0 and not stop["now"] and not rec_file.is_file():
        say("Sustained run skipped: it needs a thread scan (--threads scan or a list) to choose the set-up.")

    write_reports(out, results, machine, info, started)
    ok = [r for r in results if r.status == "ok"]
    say(f"Done: {len(ok)}/{len(results)} runs succeeded. Results: {out / 'summary.md'}, results.csv"
        + (", results.png" if (out / "results.png").exists() else ""))
    recommended = out / "recommended.json"
    if recommended.exists():
        for key, rec in json.loads(recommended.read_text()).items():
            say(f"Recommended for {key.upper()} runs: {rec['setting']} CPU threads ({rec['ns_per_day']} ns/day on "
                f"{rec['system']}; fastest {rec['fastest']} at {rec['fastest_ns_per_day']} ns/day)")
    if stop["now"]:
        say("Stopped.")
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
