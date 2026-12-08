"""Home tab card: benchmark GROMACS on this machine (runs benchmark.py detached and follows it)."""
from __future__ import annotations

import csv
import math
from functools import lru_cache
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

from rich import box
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical
from textual.widgets import Button, Checkbox, Input, RichLog, Static

import benchmark as bm
import prep_pipeline as pp
from ui_common import ConfirmDialog

SCRIPT = Path(__file__).resolve().parent / "benchmark.py"


@lru_cache(maxsize=1)
def _physical_cores() -> int | None:
    cores = bm.machine_info().get("physical_cores")
    return int(cores) if cores else None


class BenchmarkCard(Vertical):
    DEFAULT_CSS = """
    BenchmarkCard { height: auto; }
    BenchmarkCard .bench-grid { grid-size: 4; grid-columns: 14 1fr 14 1fr; grid-gutter: 0 1; height: auto; }
    BenchmarkCard .bench-grid > Static { padding-top: 1; color: $text-muted; }
    BenchmarkCard #bench-systems, BenchmarkCard #bench-modes { height: auto; }
    BenchmarkCard #bench-command { height: auto; color: ansi_cyan; margin-top: 1; }
    BenchmarkCard #bench-results { height: auto; margin-top: 1; }
    BenchmarkCard #bench-log { height: 12; border: round $primary; margin-top: 1; display: none; }
    """

    def __init__(self) -> None:
        super().__init__(classes="home-card", id="bench-card")
        self.border_title = "Benchmark this machine"
        self.process: subprocess.Popen | None = None
        self.log_offset = 0
        self.out: Path | None = None
        self.recommended: dict = {}
        self.log_rest, self.stopped = b"", False

    def compose(self) -> ComposeResult:
        yield Static("How fast does GROMACS run here, on the CPU and on the GPU? Short runs of standard systems, "
                     "reported in ns/day. Run it when nothing else is running.", classes="status-line")
        yield Static("Systems", classes="field-label")
        with Vertical(id="bench-systems"):
            for key, system in bm.SYSTEMS.items():
                yield Checkbox(system.title, value=key in bm.PRESETS["standard"][0], id=f"bench-sys-{key}")
        yield Static("Your own system (optional): a .tpr made from your production .mdp, e.g. "
                     "gmx grompp -f step7_production.mdp -c step6.6_equilibration.gro -p topol.top -o bench.tpr",
                     classes="field-label")
        yield Input("", id="bench-tpr", placeholder="path to a .tpr (Windows paths work too); "
                                                   "this answers 'what is best for my runs' most directly")
        yield Static("Hardware set-ups (GPU ones are skipped if no GPU is usable)", classes="field-label")
        with Vertical(id="bench-modes"):
            for key, (title, _) in bm.MODES.items():
                yield Checkbox(title, value=True, id=f"bench-mode-{key}")
        yield Static("CPU threads", classes="field-label")
        yield Checkbox(f"Find the best number of CPU threads: try "
                       f"{', '.join(map(str, bm.thread_ladder(os.cpu_count() or 1, _physical_cores())))} "
                       "(from 2 when PME runs on the CPU)",
                       value=True, id="bench-scan")
        yield Checkbox("CPU only: also split all threads into thread-MPI ranks ("
                       + ", ".join(f"{r}×{(os.cpu_count() or 1) // r}" for r in bm.rank_splits(os.cpu_count() or 1))
                       + ")", value=False, id="bench-rankscan")
        with Grid(classes="bench-grid"):
            yield Static("MD steps")
            yield Input("10000", id="bench-steps", tooltip="Per run; timing starts halfway (-resethway)")
            yield Static("Threads")
            yield Input("auto", id="bench-threads", disabled=True,
                        tooltip="Without the scan: auto, or a list to compare, e.g. 4,8,16")
            yield Static("Repeats")
            yield Input("3", id="bench-repeats", tooltip="Runs per set-up; ns/day is their mean ± SD")
            yield Static("Sustained min")
            yield Input("0", id="bench-sustained",
                        tooltip="Afterwards run the best set-up this many minutes (10 is good) to see whether "
                                "the machine slows down as it heats up. 0 = skip")
            yield Static("Cool-down °C")
            yield Input("0", id="bench-cooldown",
                        tooltip="Before each run wait until the GPU is this cool (e.g. 65 on laptops), so heat "
                                "from earlier runs does not slow later ones. 0 = off")
        yield Static("Results folder", classes="field-label")
        yield Input(str(Path.home() / "gromacs_benchmark"), id="bench-out")
        with Horizontal(classes="home-actions"):
            yield Button("Run benchmark", id="bench-run", variant="success")
            yield Button("Stop", id="bench-stop", variant="error", disabled=True)
            yield Button("Show results", id="bench-show")
            yield Button("Use for GROMACS-TUI runs", id="bench-apply", disabled=True)
        yield Static("", id="bench-plan", classes="status-line")
        yield Static("", id="bench-command")
        yield Static("", id="bench-status", classes="status-line")
        yield RichLog(id="bench-log", max_lines=2000, wrap=True, markup=False)
        yield Static("", id="bench-results")

    def on_mount(self) -> None:
        self.set_interval(1.0, self._poll)
        self._update_command()

    def on_input_changed(self) -> None:
        self._update_command()

    def on_checkbox_changed(self) -> None:
        self.query_one("#bench-threads", Input).disabled = self.query_one("#bench-scan", Checkbox).value
        self._update_command()

    # ------------------------------------------------------------------ command
    def _gmx(self) -> list[str]:
        try:
            from home_tab import parse_command
            command = parse_command(self.app.query_one("#gromacs-command", Input).value)
            if command:
                return list(command)
        except Exception:
            pass
        return bm.default_gmx()

    def _arguments(self) -> list[str]:
        systems = [key for key in bm.SYSTEMS if bm.SYSTEMS[key].kind != "file"
                   and self.query_one(f"#bench-sys-{key}", Checkbox).value]
        modes = [key for key in bm.MODES if self.query_one(f"#bench-mode-{key}", Checkbox).value]
        own = self.query_one("#bench-tpr", Input).value.strip()
        if own:
            own_path = pp.user_path(own).expanduser().resolve()
            if own_path.suffix != ".tpr" or not own_path.is_file():
                raise ValueError(f"Your system: {own_path} is not a .tpr file.")
        if not systems and not own:
            raise ValueError("Choose at least one system, or give your own .tpr.")
        if not modes:
            raise ValueError("Choose at least one hardware set-up.")
        try:
            steps = int(self.query_one("#bench-steps", Input).value)
        except ValueError:
            raise ValueError("MD steps: enter a whole number, e.g. 10000.") from None
        if steps < 2000:
            raise ValueError("Use at least 2000 MD steps (timing starts halfway).")
        if self.query_one("#bench-scan", Checkbox).value:
            threads = "scan"
        else:
            threads = self.query_one("#bench-threads", Input).value.replace(" ", "") or "auto"
            if threads != "auto" and not all(part.isdigit() and 0 < int(part) <= (os.cpu_count() or 1)
                                             for part in threads.split(",")):
                raise ValueError(f"Threads: auto, or numbers from 1 to {os.cpu_count()} such as 4,8,16.")
        try:
            repeats = int(self.query_one("#bench-repeats", Input).value)
            minutes = float(self.query_one("#bench-sustained", Input).value or 0)
            cool = float(self.query_one("#bench-cooldown", Input).value or 0)
            if not (math.isfinite(minutes) and math.isfinite(cool)):
                raise ValueError
        except ValueError:
            raise ValueError("Repeats, Sustained min and Cool-down: enter numbers, e.g. 3, 10 and 65.") from None
        if not 1 <= repeats <= 10 or not 0 <= minutes <= 240 or not 0 <= cool <= 100:
            raise ValueError("Repeats: 1-10. Sustained min: 0-240. Cool-down °C: 0 (off) to 100.")
        compared = threads == "scan" or len(threads.split(",")) > 1 or self.query_one("#bench-rankscan", Checkbox).value
        if minutes and (threads == "auto" or not compared):
            raise ValueError("The sustained run uses the best set-up from a comparison: tick the thread scan "
                             "(or give several thread counts).")
        out = self.query_one("#bench-out", Input).value.strip()
        if not out:
            raise ValueError("Choose a results folder.")
        args = ["--gmx", shlex.join(self._gmx()), "--out", str(pp.user_path(out).expanduser().resolve())]
        if systems:
            args += ["--systems", ",".join(systems)]
        if own:
            args += ["--tpr", f"own={own_path}"]
        args += ["--modes", ",".join(modes), "--threads", threads, "--steps", str(steps), "--repeats", str(repeats)]
        if minutes:
            args += ["--sustained", f"{minutes:g}"]
        if cool:
            args += ["--cool-down", f"{cool:g}"]
        if self.query_one("#bench-rankscan", Checkbox).value and "cpu" in modes:
            args.append("--rank-scan")
        return args

    def _planned_runs(self, args: list[str]) -> int:
        systems = (len(args[args.index("--systems") + 1].split(",")) if "--systems" in args else 0) \
            + args.count("--tpr")
        modes = args[args.index("--modes") + 1].split(",")
        threads = args[args.index("--threads") + 1]
        logical = os.cpu_count() or 1
        if threads == "scan":
            ladder = len(bm.thread_ladder(logical, _physical_cores()))
            runs = systems * sum(ladder - (1 if mode != "gpu-all" and logical > 1 else 0) for mode in modes)
        else:
            runs = systems * len(modes) * len(threads.split(","))
        if "--rank-scan" in args:
            runs += systems * len(bm.rank_splits(logical))
        return runs * int(args[args.index("--repeats") + 1])

    def _update_command(self) -> None:
        try:
            args = self._arguments()
        except ValueError as error:
            self.query_one("#bench-command", Static).update(Text(str(error), style="yellow"))
            return
        command = shlex.join([sys.executable, str(SCRIPT), *args])
        self.query_one("#bench-command", Static).update(
            Text("Same run from a terminal:\n", style="dim") + Text(command, style="cyan"))
        runs = self._planned_runs(args)
        self.query_one("#bench-plan", Static).update(Text(
            f"{runs} runs planned" + (" (the GPU ones are skipped without a usable GPU)" if runs else "")
            + (f", then a {args[args.index('--sustained') + 1]}-minute sustained run" if "--sustained" in args else "")
            + ("; large systems and CPU-only runs with few threads take longest." if runs > 12 else "."),
            style="dim"))

    # ------------------------------------------------------------------ run
    def _run(self, force: bool = False) -> None:
        status = self.query_one("#bench-status", Static)
        try:
            args = self._arguments()
        except ValueError as error:
            status.update(Text(str(error), style="red"))
            return
        busy = bm.running_mdruns()
        if busy and not force:
            listing = "\n".join(f"  pid {pid}: {command}" for pid, command in busy[:4])
            self.app.push_screen(ConfirmDialog(
                f"Another mdrun is running on this machine:\n{listing}\n\nA benchmark now would slow it down "
                "and give low, misleading numbers. Benchmark anyway?"),
                lambda ok: ok and self._run(force=True))
            return
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        log_path = out / "benchmark.log"
        command = [sys.executable, "-u", str(SCRIPT), *args] + (["--force"] if force else [])
        with open(log_path, "w") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=out,
                                            start_new_session=True)
        self.out, self.log_offset, self.log_rest, self.stopped = out, 0, b"", False
        self.query_one("#bench-log", RichLog).clear()
        self.query_one("#bench-log").display = True
        self.query_one("#bench-results", Static).update("")
        self.query_one("#bench-run", Button).disabled = True
        self.query_one("#bench-stop", Button).disabled = False
        status.update(Text(f"Running… log: {log_path}", style="yellow"))

    def _stop(self) -> None:
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)  # mdrun stops cleanly; remaining runs are skipped
            self.stopped = True
            self.query_one("#bench-status", Static).update(Text("Stopping…", style="yellow"))

    def _poll(self) -> None:
        if not self.out:
            return
        log_path = self.out / "benchmark.log"
        try:
            size = log_path.stat().st_size
        except OSError:
            size = 0
        if size > self.log_offset:
            with open(log_path, "rb") as handle:
                handle.seek(self.log_offset)
                data = self.log_rest + handle.read(size - self.log_offset)
            self.log_offset = size
            # write whole lines only, so multi-byte characters and lines are never split between polls
            complete, _, self.log_rest = data.rpartition(b"\n")
            if complete:
                self.query_one("#bench-log", RichLog).write(complete.decode(errors="replace"))
        if self.process and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            self.query_one("#bench-run", Button).disabled = False
            self.query_one("#bench-stop", Button).disabled = True
            if self.log_rest:
                self.query_one("#bench-log", RichLog).write(self.log_rest.decode(errors="replace"))
                self.log_rest = b""
            label, style = (("Stopped; results so far are kept. ", "yellow") if self.stopped or code == 3 else
                            ("Finished. ", "green") if code == 0 else (f"Ended (exit {code}); see the log. ", "red"))
            self.query_one("#bench-status", Static).update(
                Text(label, style=style)
                + Text(f"Files in {self.out}: summary.md, results.csv, results.png", style="dim"))
            self._show_results()

    def _show_results(self) -> None:
        try:
            self._render_results()
        except (OSError, ValueError, KeyError, TypeError) as error:  # a file being rewritten by the run
            self.query_one("#bench-results", Static).update(
                Text(f"Results are being written; try Show results again in a moment ({error}).", style="dim"))

    def _render_results(self) -> None:
        out = self.out or pp.user_path(self.query_one("#bench-out", Input).value or ".").expanduser().resolve()
        widget = self.query_one("#bench-results", Static)
        path = out / "results.csv"
        if not path.is_file():
            widget.update(Text(f"No results in {out} yet.", style="dim"))
            return
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        table = Table(box=box.SIMPLE_HEAD, expand=True, title="ns/day (higher is faster)")
        for column, justify in (("System", "left"), ("Atoms", "right"), ("Set-up", "left"), ("Threads", "right"),
                                ("ns/day", "right"), ("Note", "left")):
            table.add_column(column, justify=justify)
        best: dict[str, float] = {}
        for row in rows:
            if row["status"] == "ok":
                best[row["system"]] = max(best.get(row["system"], 0.0), float(row["ns_per_day"]))
        for row in rows:
            value = row["ns_per_day"]
            if row["status"] == "ok":
                cell = Text(f"{float(value):.1f}" + (f" ± {float(row['sd']):.1f}" if row.get("sd") else ""),
                            style="bold green" if float(value) == best[row["system"]] else "")
            else:
                cell = Text(row["status"], style="red" if row["status"] == "failed" else "dim")
            ranks = int(row.get("ranks") or 1)
            cpu = f"{ranks}×{int(row['threads']) // ranks}" if ranks > 1 and row["threads"].isdigit() else row["threads"]
            table.add_row(row["system"], row["atoms"], row["mode_title"], cpu, cell, row["note"])
        parts: list = [table]
        if any(state in (r.get("power") or "") for r in rows for state in bm.LIMITED_POWER):
            parts.append(Text("Power warning: the battery was charging or discharging during some runs. Laptops "
                              "often cap GPU power then, which can halve the speed. Rerun with a full battery.",
                              style="yellow"))
        clocks = [float(r["gpu_clock_mhz"]) for r in rows if r.get("gpu_clock_mhz") and r["mode"] != "cpu"
                  and r["status"] == "ok"]
        if clocks and min(clocks) < 0.8 * max(clocks):
            parts.append(Text(f"Heat warning: GPU clock {min(clocks):.0f}-{max(clocks):.0f} MHz across runs, so part of "
                              "the differences is the GPU slowing when hot. Rerun with a cool-down (e.g. 65 °C).",
                              style="yellow"))
        self.recommended = {}
        rec_path = out / "recommended.json"
        if rec_path.is_file():
            import json
            self.recommended = json.loads(rec_path.read_text())
            text = Text("Best CPU threads (fewest within 5 % of the fastest, on the largest system run):\n",
                        style="bold")
            for key, rec in self.recommended.items():
                text.append(f"  {key.upper()} runs: {rec['setting']} ({rec['ns_per_day']} ns/day)", style="green")
                text.append(f"  · fastest {rec['fastest']} at {rec['fastest_ns_per_day']} ns/day · {rec['system']}\n",
                            style="dim")
            text.append("See threads.png and threads.csv for the full scan.", style="dim")
            parts.append(text)
        sustained_path = out / "sustained.json"
        if sustained_path.is_file():
            import json
            info = json.loads(sustained_path.read_text())
            if "late_ns_per_day" in info:
                drop = info["change_percent"]
                parts.append(Text(
                    f"Sustained {info['minutes']:g} min ({info['system']}, CPU {info['cpu']}): "
                    f"{info['early_ns_per_day']} → {info['late_ns_per_day']} ns/day ({drop:+} %)"
                    + (f", GPU up to {info['gpu_temp_max_c']:.0f} °C" if "gpu_temp_max_c" in info else "")
                    + (". Expect the end value in long runs." if drop < -3 else ". No slowdown under load."),
                    style="yellow" if drop < -3 else "green"))
        self.query_one("#bench-apply", Button).disabled = not self.recommended
        from rich.console import Group
        widget.update(Group(*parts))

    def _apply(self) -> None:
        if not self.recommended:
            return
        from environment import save_user_setting
        save_user_setting("mdrun_threads", self.recommended)
        summary = ", ".join(f"{k.upper()} {v['setting']}" for k, v in self.recommended.items())
        self.app.notify(f"GROMACS-TUI will suggest these CPU threads for new projects: {summary}.")
        self.query_one("#bench-status", Static).update(Text(
            f"Saved for GROMACS-TUI ({summary}). New projects start with it; open projects can set it under "
            "card 5 · CPU threads.", style="green"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {"bench-run": self._run, "bench-stop": self._stop, "bench-show": self._show_results,
                    "bench-apply": self._apply}
        handler = handlers.get(event.button.id or "")
        if handler:
            event.stop()
            handler()
