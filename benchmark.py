"""GROMACS benchmark for this machine: how fast does mdrun run on the CPU and on the GPU?

Runs short simulations of standard systems with different hardware set-ups and reports ns/day.
Systems: water boxes built locally (no download), and the MPI-NAT benchmarks benchMEM (82k atoms)
and benchRIB (2M atoms) that are widely used to compare hardware (Kutzner et al.).

    python benchmark.py                      # standard set, all modes the machine supports
    python benchmark.py --preset quick
    python benchmark.py --systems water-96k,benchMEM --modes gpu-all --threads 4,8,16

Writes results.csv, results.png (if matplotlib is installed), machine.txt and summary.md to --out.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import re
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
    kind: str            # water | download
    edge_nm: float = 0.0
    url: str = ""
    tpr: str = ""


SYSTEMS = {
    "water-24k": System("water-24k", "Water box, ~24k atoms (built locally)", "water", edge_nm=6.24),
    "water-96k": System("water-96k", "Water box, ~96k atoms (built locally)", "water", edge_nm=9.90),
    "water-384k": System("water-384k", "Water box, ~384k atoms (built locally)", "water", edge_nm=15.7),
    "benchMEM": System("benchMEM", "MPI-NAT benchMEM: membrane channel, 82k atoms (download 2 MB)", "download",
                       url="https://www.mpinat.mpg.de/benchMEM", tpr="benchMEM.tpr"),
    "benchRIB": System("benchRIB", "MPI-NAT benchRIB: ribosome, 2M atoms (download, large)", "download",
                       url="https://www.mpinat.mpg.de/benchRIB", tpr="benchRIB.tpr"),
}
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
    threads: str
    atoms: int | None = None
    nsteps: int = 0
    ns_per_day: float | None = None
    hours_per_ns: float | None = None
    ms_per_step: float | None = None
    matom_steps_per_s: float | None = None
    wall_s: float | None = None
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


def mdrun_command(gmx: list[str], tpr: Path, deffnm: str, mode: str, threads: str, nsteps: int,
                  tune_pme: bool = True) -> list[str]:
    command = [*gmx, "mdrun", "-s", str(tpr), "-deffnm", deffnm, "-nsteps", str(nsteps), "-resethway",
               "-noconfout", "-pin", "on", *MODES[mode][1]]
    if mode != "cpu":
        command += ["-ntmpi", "1"] + (["-ntomp", threads] if threads != "auto" else [])
    elif threads != "auto":
        command += ["-nt", threads]
    if not tune_pme:
        command.append("-notunepme")
    return command


def run_one(result: Result, tpr: Path, runs: Path, gmx: list[str], env: dict[str, str], nsteps: int,
            timeout: int) -> None:
    folder = runs / f"{result.system}_{result.mode}_t{result.threads}"
    folder.mkdir(parents=True, exist_ok=True)
    attempts = [(nsteps, True), (nsteps * 2, True), (nsteps * 2, False)]
    for steps, tune in attempts:
        command = mdrun_command(gmx, tpr, "bench", result.mode, result.threads, steps, tune)
        (folder / "command.txt").write_text(" ".join(command) + "\n")
        start = time.time()
        try:
            proc = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, timeout=timeout,
                                  errors="replace")
        except subprocess.TimeoutExpired:
            result.status, result.note = "failed", f"took longer than {timeout} s; use fewer steps"
            return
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
            return
        if "PME tuning was still active" in output:
            continue  # run longer, then without tuning
        error = re.search(r"(?:Fatal error|Inconsistency in user input):\s*\n(.+?)(?:\n\n|For more information)",
                          output, re.S)
        result.status = "failed"
        result.note = " ".join((error.group(1) if error else output.strip().splitlines()[-1]).split())[:240]
        return
    result.status, result.note = "failed", "PME tuning did not settle; try more steps"


# ---------------------------------------------------------------------------- reports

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
    rows = ["| System | Atoms | Mode | Threads | ns/day | ms/step | Note |", "| --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for r in results:
        rows.append(f"| {r.system} | {r.atoms or ''} | {r.mode_title} | {r.threads} | "
                    f"{r.ns_per_day if r.ns_per_day is not None else r.status} | {r.ms_per_step or ''} | {r.note} |")
    best = {}
    for r in results:
        if r.status == "ok" and (r.system not in best or r.ns_per_day > best[r.system].ns_per_day):
            best[r.system] = r
    summary = [f"# GROMACS benchmark ({started})", "",
               f"Machine: {machine.get('cpu', '')}, {machine.get('logical_cpus', '')} logical CPUs"
               + (f", GPU: {machine['gpus']}" if machine.get("gpus") else ", no NVIDIA GPU found"),
               f"GROMACS {gmx.get('version', '')} ({gmx.get('precision', '')}, SIMD {gmx.get('simd', '')}, "
               f"GPU support {gmx.get('gpu', '')})", "", *rows, "", "## Fastest set-up per system", ""]
    summary += [f"- **{s}**: {r.mode_title}, {r.threads} threads: {r.ns_per_day} ns/day" for s, r in best.items()]
    summary += ["", "ns/day depends on the time step (2 fs here, 4 fs for benchRIB with virtual sites) and on "
                "the system; compare machines on the same system. Counters are reset halfway (-resethway) so "
                "start-up and PME tuning are not timed."]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    plot(out, results)


def plot(out: Path, results: list[Result]) -> None:
    ok = [r for r in results if r.status == "ok"]
    if not ok:
        return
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
        shade = 1.0 - 0.45 * sorted(thread_counts).index(threads) / max(1, len(thread_counts) - 1) \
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
    parser.add_argument("--threads", default="auto", help="comma list of thread counts to scan, or auto")
    parser.add_argument("--steps", type=int, help="MD steps per run (default from the preset)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds allowed per run")
    parser.add_argument("--force", action="store_true", help="run even if another mdrun is running")
    args = parser.parse_args(argv)

    gmx = args.gmx.split() if args.gmx else default_gmx()
    env = gmx_environment(gmx)
    systems, steps = PRESETS[args.preset]
    if args.systems:
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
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
    if args.modes == "auto":
        modes = ["cpu"] + (["gpu-nb", "gpu-all"] if has_gpu else [])
    else:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        bad = [m for m in modes if m not in MODES]
        if bad:
            parser.error(f"unknown mode(s): {', '.join(bad)}")
    threads = [t.strip() for t in args.threads.split(",") if t.strip()] or ["auto"]

    results = [Result(s, SYSTEMS[s].title, m, MODES[m][0], t) for s in systems for m in modes for t in threads]
    (out / "plan.json").write_text(json.dumps({"systems": systems, "modes": modes, "threads": threads,
                                               "steps": steps, "total": len(results)}))
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    done_times: list[float] = []
    tprs: dict[str, Path | None] = {}
    for index, result in enumerate(results, 1):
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
        tpr = tprs[result.system]
        if tpr is None:
            result.status, result.note = "failed", "input could not be prepared"
            continue
        eta = ""
        if done_times:
            left = sum(done_times) / len(done_times) * (len(results) - index + 1)
            eta = f" · about {left / 60:.0f} min left" if left >= 60 else f" · about {left:.0f} s left"
        say(f"[{index}/{len(results)}] {result.system} · {result.mode_title} · threads {result.threads}{eta}")
        run_one(result, tpr, out / "runs", gmx, env, steps, args.timeout)
        if result.wall_s:
            done_times.append(result.wall_s)
        if result.status == "ok":
            say(f"    {result.ns_per_day:.1f} ns/day · {result.ms_per_step} ms/step"
                + (f" · {result.atoms:,} atoms" if result.atoms else "") + (f" · {result.note}" if result.note else ""))
        else:
            say(f"    {result.status}: {result.note}")
        write_reports(out, results, machine, info, started)  # partial results survive a stop

    write_reports(out, results, machine, info, started)
    ok = [r for r in results if r.status == "ok"]
    say(f"Done: {len(ok)}/{len(results)} runs succeeded. Results: {out / 'summary.md'}, results.csv"
        + (", results.png" if (out / "results.png").exists() else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
