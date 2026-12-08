"""Find and follow GROMACS mdrun jobs (the Monitor tab).

Jobs come from three places:
  * mdrun processes running on this machine (found in /proc: working folder, log file, -nsteps);
  * log files or folders the user asked to watch (e.g. runs on another drive or synced from a cluster);
  * both of the above when they are the same log.

Logs are read incrementally: each refresh reads only the bytes written since the last one, so a
multi-gigabyte production log costs no more than a new one. Speed is measured from the log itself
(simulated time since the last "Started mdrun" ÷ wall time between that start and the latest write),
so it is available as soon as a job is found, without watching it grow.
"""
from __future__ import annotations

import json
import os
import re
import signal
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from metrics import calculate_eta_seconds
from models import RunStatus, SimulationState
from parser import FLOAT, STEP_TIME_PATTERN, WARNING_PATTERN, parse_log_text

TAIL_BYTES = 256 * 1024
CHUNK_BYTES = 4 * 1024 * 1024
READ_BUDGET = 32 * 1024 * 1024   # per log per refresh; a large log is caught up over several refreshes
STARTED = re.compile(r"^Started mdrun on rank 0 (.+?)\s*$", re.MULTILINE)
NSTEPS = re.compile(r"^\s*nsteps\s*=\s*(-?\d+)\s*$", re.MULTILINE)
DT = re.compile(rf"^\s*dt\s*=\s*({FLOAT})\s*$", re.MULTILINE)
OVERRIDE = re.compile(r"^Overriding nsteps with value passed on the command line: (-?\d+) steps", re.MULTILINE)
INTEGRATOR = re.compile(r"^\s*integrator\s*=\s*(\S+)\s*$", re.MULTILINE)
SIGNAL = re.compile(r"^Received the (?:remote |second )?(\w+(?:/\w+)?) signal|^(?:Step \d+: )?(Run time exceeded)", re.MULTILINE)
FOLDER_RESCAN_SECONDS = 30.0
FOLDER_DEPTH = 4


# ----------------------------------------------------------------------- processes

@dataclass(frozen=True)
class MdrunProcess:
    pid: int
    cwd: Path
    log: Path
    args: tuple[str, ...]
    started: float | None          # epoch seconds
    nsteps: int | None             # -nsteps on the command line overrides the .tpr


def _option(args: list[str], name: str) -> str | None:
    if name in args:
        index = args.index(name)
        if index + 1 < len(args):
            return args[index + 1]
    return None


def log_from_args(args: list[str], cwd: Path) -> Path:
    """The log mdrun writes, from -g, -deffnm or the default md.log; -noappend parts resolved."""
    log = _option(args, "-g")
    if not log:
        deffnm = _option(args, "-deffnm")
        log = f"{deffnm}.log" if deffnm else "md.log"
    path = Path(os.path.normpath((cwd / log) if not os.path.isabs(log) else Path(log)))
    if not path.exists():
        parts = sorted(path.parent.glob(f"{path.stem}.part*.log"))
        if parts:
            return parts[-1]
    return path


def is_mdrun_command(args: list[str]) -> bool:
    if not args:
        return False
    program = Path(args[0]).name
    if program.startswith("mdrun"):
        return True
    # gmx [global options such as -quiet -nobackup] mdrun ...
    for arg in args[1:]:
        if arg == "mdrun":
            return program.startswith("gmx")
        if not arg.startswith("-"):
            return False
    return False


def _boot_time(proc: Path) -> float | None:
    try:
        for line in (proc / "stat").read_text().splitlines():
            if line.startswith("btime "):
                return float(line.split()[1])
    except OSError:
        pass
    return None


def find_mdrun_processes(proc: Path = Path("/proc")) -> list[MdrunProcess]:
    """mdrun processes of this machine (one per log; MPI ranks of one run collapse to one)."""
    found: dict[Path, MdrunProcess] = {}
    boot = _boot_time(proc)
    ticks = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    for entry in proc.iterdir() if proc.is_dir() else ():
        if not entry.name.isdigit():
            continue
        try:
            args = [a for a in (entry / "cmdline").read_bytes().decode(errors="replace").split("\0") if a]
            if not is_mdrun_command(args):
                continue
            cwd = Path(os.readlink(entry / "cwd"))
        except OSError:
            continue
        started = None
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if boot is not None:
                started = boot + int(fields[19]) / ticks
        except (OSError, IndexError, ValueError):
            pass
        nsteps = _option(args, "-nsteps")
        log = log_from_args(args, cwd)
        process = MdrunProcess(int(entry.name), cwd, log, tuple(args), started,
                               int(nsteps) if nsteps and nsteps.lstrip("-").isdigit() else None)
        if log not in found or process.pid < found[log].pid:
            found[log] = process
    return list(found.values())


def is_mdrun_log(path: Path) -> bool:
    """An mdrun log (-g / -deffnm .log) starts with the mdrun banner; terminal captures of a run do not."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(4096).decode(errors="replace")
    except OSError:
        return False
    first = next((line.strip() for line in head.splitlines() if line.strip()), "")
    return (":-) GROMACS - " in first and "mdrun" in first) or first.startswith("Log file opened")


def find_logs(folder: Path, depth: int = FOLDER_DEPTH) -> list[Path]:
    """mdrun logs in a folder and its subfolders (hidden folders skipped)."""
    logs: list[Path] = []
    base_depth = len(folder.parts)
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if len(Path(root).parts) - base_depth >= depth:
            dirs[:] = []
        for name in sorted(files):
            if name.endswith(".log") and is_mdrun_log(Path(root) / name):
                logs.append(Path(root) / name)
    return logs


# ------------------------------------------------------------------------ log reading

def _parse_started(text: str) -> float | None:
    try:
        return datetime.strptime(" ".join(text.split()), "%a %b %d %H:%M:%S %Y").timestamp()
    except ValueError:
        return None


class LogTracker:
    """Incrementally follows one mdrun log."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.tail = ""
        self.partial = ""
        self.warnings = 0
        self.total_steps: int | None = None
        self.nsteps_seen = False                # nsteps = -1 means "no target", not "unknown"
        self.dt_ps: float | None = None
        self.start_wall: float | None = None   # last "Started mdrun" (epoch)
        self.start_ps: float | None = None     # simulated time of the first step after it
        self.signal: str | None = None          # "TERM"/"INT"... when mdrun was stopped by a signal
        self.integrator: str | None = None
        self.mtime: float | None = None
        self.size = 0
        self.preview = ""                       # end of the file while catching up
        self.identity: tuple[int, int] | None = None  # (device, inode): a rerun replaces the file
        self.exists = False

    @property
    def catching_up(self) -> bool:
        return self.offset < self.size

    @property
    def read_fraction(self) -> float:
        return self.offset / self.size if self.size else 1.0

    def update(self, budget: int = READ_BUDGET) -> bool:
        """Read what was written since last time. Returns True when anything changed."""
        try:
            stat = self.path.stat()
        except OSError:
            changed, self.exists = self.exists, False
            return changed
        self.exists = True
        identity = (stat.st_dev, stat.st_ino)
        if stat.st_size < self.offset or (self.identity and identity != self.identity):  # truncated or replaced
            self.__init__(self.path)
            self.identity = identity
            self.exists = True
        self.identity = identity
        if stat.st_size == self.offset and self.mtime == stat.st_mtime:
            return False
        self.mtime, self.size = stat.st_mtime, stat.st_size
        with open(self.path, "rb") as handle:
            handle.seek(self.offset)
            remaining = budget
            while remaining > 0 and (chunk := handle.read(min(CHUNK_BYTES, remaining))):
                self.offset += len(chunk)
                remaining -= len(chunk)
                self._consume(chunk.decode(errors="replace"))
            if self.catching_up:
                handle.seek(max(0, self.size - TAIL_BYTES))
                self.preview = handle.read().decode(errors="replace")
            else:
                self.preview = ""
        return True

    def _consume(self, chunk: str) -> None:
        text = self.partial + chunk
        cut = text.rfind("\n") + 1
        complete, self.partial = text[:cut], text[cut:]
        if not complete:
            return
        window = self.tail[-4096:] + complete      # lets two-line patterns span chunks
        self.warnings += sum(1 for line in complete.splitlines() if WARNING_PATTERN.search(line))
        targets = [(m.start(), int(m.group(1))) for pattern in (NSTEPS, OVERRIDE) for m in pattern.finditer(complete)]
        if targets:
            value = max(targets)[1]               # the later of the parameter dump and a -nsteps override
            self.nsteps_seen = True
            self.total_steps = value if value >= 0 else None
        integrators = INTEGRATOR.findall(complete)
        if integrators:
            self.integrator = integrators[-1].lower()
        dts = DT.findall(complete)
        if dts:
            self.dt_ps = float(dts[-1])
        offset = len(window) - len(complete)
        starts = list(STARTED.finditer(complete))
        signals = list(SIGNAL.finditer(complete))
        if signals and (not starts or signals[-1].start() > starts[-1].start()):
            self.signal = signals[-1].group(1) or ("-maxh time limit" if signals[-1].group(2) else None)
        elif starts:
            self.signal = None
        if starts:
            self.start_wall = _parse_started(starts[-1].group(1))
            self.start_ps = None
            search_from = offset + starts[-1].end()
        else:
            search_from = offset
        if self.start_wall is not None and self.start_ps is None:
            first = STEP_TIME_PATTERN.search(window, search_from)
            if first:
                self.start_ps = float(first.group(2))
        self.tail = (self.tail + complete)[-TAIL_BYTES:]

    def state(self) -> SimulationState:
        if not self.exists:
            return SimulationState(status=RunStatus.WAITING, total_steps=self.total_steps, dt_ps=self.dt_ps,
                                   error_message=f"Waiting for log file: {self.path}")
        state = parse_log_text(self.preview if self.catching_up else self.tail)
        return replace(state, total_steps=self.total_steps if self.nsteps_seen else state.total_steps,
                       dt_ps=self.dt_ps if self.dt_ps is not None else state.dt_ps,
                       warning_count=self.warnings,
                       last_log_update=datetime.fromtimestamp(self.mtime).astimezone() if self.mtime else None)

    def speed_ns_day(self, state: SimulationState) -> float | None:
        """Simulated ns per day since the last mdrun start, from the log alone."""
        if state.final_performance_ns_day is not None and state.status is RunStatus.COMPLETE:
            return state.final_performance_ns_day
        if self.catching_up or None in (self.start_wall, self.start_ps, state.simulated_time_ps, self.mtime):
            return None
        elapsed = self.mtime - self.start_wall
        simulated = state.simulated_time_ps - self.start_ps
        if elapsed < 1 or simulated <= 0:
            return None
        return simulated / 1000.0 * 86400.0 / elapsed


# ----------------------------------------------------------------------------- jobs

@dataclass
class JobView:
    """One row of the Monitor table."""
    key: str
    name: str
    folder: Path
    log: Path
    state: SimulationState
    status: str                     # running | complete | error | stopped | not running here | waiting
    speed_ns_day: float | None
    eta_seconds: float | None
    last_write_age: float | None
    process: MdrunProcess | None
    project_root: Path | None = None
    step_key: str | None = None
    watched: bool = False
    reading: float | None = None    # fraction of a large log read so far, while catching up
    minimisation: bool = False      # steep/cg/l-bfgs: steps, not simulated time


def _project_step(folder: Path, log: Path) -> tuple[Path | None, str | None, str | None]:
    """(project root, step key, title) when the log belongs to a GROMACS-TUI project."""
    state_file = folder / ".md-dashboard" / "project.json"
    try:
        data = json.loads(state_file.read_text())
    except (OSError, ValueError):
        return None, None, None
    key = log.name[:-4].split(".part")[0]
    stages = {s.get("key"): s.get("title") for s in data.get("settings", {}).get("stages", [])}
    titles = {"em": "Minimisation", "nvt": "NVT", "npt": "NPT", "md": "Production", **stages}
    return (folder, key, titles.get(key)) if key in data.get("steps", {}) else (None, None, None)


@dataclass
class JobBoard:
    """All jobs the Monitor shows, refreshed together."""
    watch: list[str] = field(default_factory=list)          # log files or folders
    find_processes: bool = True
    proc: Path = Path("/proc")
    trackers: dict[str, LogTracker] = field(default_factory=dict)
    seen_processes: dict[str, MdrunProcess] = field(default_factory=dict)
    folder_logs: dict[str, list[Path]] = field(default_factory=dict)
    folder_scanned: dict[str, float] = field(default_factory=dict)

    def _watched_logs(self, now: float) -> set[Path]:
        logs: set[Path] = set()
        for entry in self.watch:
            path = Path(entry).expanduser()
            if path.is_dir():
                if now - self.folder_scanned.get(entry, -1e9) >= FOLDER_RESCAN_SECONDS:
                    self.folder_logs[entry] = find_logs(path)
                    self.folder_scanned[entry] = now
                logs.update(self.folder_logs.get(entry, []))
            else:
                logs.add(path)
        return logs

    def refresh(self, now: float | None = None) -> list[JobView]:
        now = time.time() if now is None else now
        running = {str(p.log): p for p in find_mdrun_processes(self.proc)} if self.find_processes else {}
        self.seen_processes.update(running)  # finished runs stay listed for this session
        watched = {str(p) for p in self._watched_logs(now)}
        keys = list(dict.fromkeys([*self.seen_processes, *sorted(watched)]))
        for gone in set(self.trackers) - set(keys):
            del self.trackers[gone]
        views = []
        for key in keys:
            tracker = self.trackers.setdefault(key, LogTracker(Path(key)))
            tracker.update()
            views.append(self._view(key, tracker, running.get(key), now, key in watched))
        order = {"running": 0, "not running here": 1, "stopped": 1, "waiting": 2, "error": 3, "complete": 4}
        return sorted(views, key=lambda v: (order.get(v.status, 5), v.name))

    def _view(self, key: str, tracker: LogTracker, process: MdrunProcess | None, now: float,
              watched: bool) -> JobView:
        log = Path(key)
        state = tracker.state()
        if process and process.nsteps is not None and process.nsteps >= 0:
            state = replace(state, total_steps=process.nsteps)
        folder = log.parent
        root, step_key, title = _project_step(folder, log)
        name = f"{folder.name} · {title}" if title else f"{folder.name}/{log.stem}"
        reached = state.total_steps is not None and state.current_step is not None \
            and state.current_step >= state.total_steps
        # stopped early: a TERM/INT signal (local, remote or second) or the -maxh time limit
        elif_stopped = state.status is RunStatus.COMPLETE and not reached and bool(tracker.signal)
        if state.status is RunStatus.ERROR:
            status = "error"
        elif elif_stopped:
            status = "stopped"
            at = f"step {state.current_step:,}" if state.current_step is not None else "an early step"
            why = (f"mdrun stopped ({tracker.signal})" if tracker.signal and "limit" in tracker.signal else
                   f"mdrun received the {tracker.signal} signal and stopped")
            state = replace(state, error_message=f"{why} at {at}; it wrote a checkpoint (continue with -cpi).")
        elif state.status is RunStatus.COMPLETE:
            status = "complete"
        elif process:
            status = "running"
        elif state.status is RunStatus.WAITING:
            status = "waiting"
        elif key in self.seen_processes:
            status = "stopped"           # its process was seen this session and has gone
        else:
            status = "not running here"  # may be running elsewhere (cluster) or stopped
        minimisation = tracker.integrator in ("steep", "cg", "l-bfgs")
        speed = None if minimisation else tracker.speed_ns_day(state)
        eta = None
        if status == "running":
            eta = calculate_eta_seconds(state.current_step, state.total_steps, state.dt_ps, speed)
            if eta is not None and tracker.mtime:
                eta = max(0.0, eta - (now - tracker.mtime))
        age = now - tracker.mtime if tracker.mtime else None
        return JobView(key, name, folder, log, state, status, speed, eta, age, process, root, step_key,
                       watched, tracker.read_fraction if tracker.catching_up else None, minimisation)


def same_process(process: MdrunProcess) -> bool:
    """True if the PID still belongs to this mdrun (same command line), not a reused PID."""
    try:
        args = Path(f"/proc/{process.pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return tuple(a.decode(errors="replace") for a in args if a) == tuple(process.args)


def stop_process(process: MdrunProcess) -> None:
    """SIGTERM: mdrun finishes the current step, writes a checkpoint and exits."""
    if not same_process(process):
        raise ValueError("that mdrun has already ended")
    os.kill(process.pid, signal.SIGTERM)


# ------------------------------------------------------------------------------ GPU

def gpu_summary() -> list[str]:
    """One line per NVIDIA GPU: utilisation and memory (empty when nvidia-smi is unavailable)."""
    import subprocess
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return []
    lines = []
    for row in result.stdout.strip().splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 5:
            index, name, util, used, total = parts
            try:
                lines.append(f"GPU {index} {name}: {util}% busy, {float(used) / 1024:.1f}/{float(total) / 1024:.1f} GB")
            except ValueError:
                continue
    return lines
