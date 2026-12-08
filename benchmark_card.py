"""Home tab card: benchmark GROMACS on this machine (runs benchmark.py detached and follows it)."""
from __future__ import annotations

import csv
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

    def compose(self) -> ComposeResult:
        yield Static("How fast does GROMACS run here, on the CPU and on the GPU? Short runs of standard systems, "
                     "reported in ns/day. Run it when nothing else is running.", classes="status-line")
        yield Static("Systems", classes="field-label")
        with Vertical(id="bench-systems"):
            for key, system in bm.SYSTEMS.items():
                yield Checkbox(system.title, value=key in bm.PRESETS["standard"][0], id=f"bench-sys-{key}")
        yield Static("Hardware set-ups (GPU ones are skipped if no GPU is usable)", classes="field-label")
        with Vertical(id="bench-modes"):
            for key, (title, _) in bm.MODES.items():
                yield Checkbox(title, value=True, id=f"bench-mode-{key}")
        with Grid(classes="bench-grid"):
            yield Static("MD steps")
            yield Input("10000", id="bench-steps", tooltip="Per run; timing starts halfway (-resethway)")
            yield Static("Threads")
            yield Input("auto", id="bench-threads", tooltip="auto, or a list to compare, e.g. 4,8,16")
        yield Static("Results folder", classes="field-label")
        yield Input(str(Path.home() / "gromacs_benchmark"), id="bench-out")
        with Horizontal(classes="home-actions"):
            yield Button("Run benchmark", id="bench-run", variant="success")
            yield Button("Stop", id="bench-stop", variant="error", disabled=True)
            yield Button("Show results", id="bench-show")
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
        systems = [key for key in bm.SYSTEMS if self.query_one(f"#bench-sys-{key}", Checkbox).value]
        modes = [key for key in bm.MODES if self.query_one(f"#bench-mode-{key}", Checkbox).value]
        if not systems:
            raise ValueError("Choose at least one system.")
        if not modes:
            raise ValueError("Choose at least one hardware set-up.")
        try:
            steps = int(self.query_one("#bench-steps", Input).value)
        except ValueError:
            raise ValueError("MD steps: enter a whole number, e.g. 10000.") from None
        if steps < 2000:
            raise ValueError("Use at least 2000 MD steps (timing starts halfway).")
        threads = self.query_one("#bench-threads", Input).value.replace(" ", "") or "auto"
        if threads != "auto" and not all(part.isdigit() and int(part) > 0 for part in threads.split(",")):
            raise ValueError("Threads: auto, or numbers such as 4,8,16.")
        out = self.query_one("#bench-out", Input).value.strip()
        if not out:
            raise ValueError("Choose a results folder.")
        return ["--gmx", " ".join(self._gmx()), "--out", str(pp.user_path(out)), "--systems", ",".join(systems),
                "--modes", ",".join(modes), "--threads", threads, "--steps", str(steps)]

    def _update_command(self) -> None:
        try:
            args = self._arguments()
        except ValueError as error:
            self.query_one("#bench-command", Static).update(Text(str(error), style="yellow"))
            return
        command = shlex.join([sys.executable, str(SCRIPT), *args])
        self.query_one("#bench-command", Static).update(
            Text("Same run from a terminal:\n", style="dim") + Text(command, style="cyan"))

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
        self.out, self.log_offset = out, 0
        self.query_one("#bench-log", RichLog).clear()
        self.query_one("#bench-log").display = True
        self.query_one("#bench-results", Static).update("")
        self.query_one("#bench-run", Button).disabled = True
        self.query_one("#bench-stop", Button).disabled = False
        status.update(Text(f"Running… log: {log_path}", style="yellow"))

    def _stop(self) -> None:
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)  # mdrun stops cleanly; remaining runs are skipped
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
                chunk = handle.read(size - self.log_offset).decode(errors="replace")
            self.log_offset = size
            self.query_one("#bench-log", RichLog).write(chunk.rstrip("\n"))
        if self.process and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            self.query_one("#bench-run", Button).disabled = False
            self.query_one("#bench-stop", Button).disabled = True
            self.query_one("#bench-status", Static).update(
                Text("Finished. " if code == 0 else f"Ended (exit {code}); see the log. ",
                     style="green" if code == 0 else "red")
                + Text(f"Files in {self.out}: summary.md, results.csv, results.png", style="dim"))
            self._show_results()

    def _show_results(self) -> None:
        out = self.out or pp.user_path(self.query_one("#bench-out", Input).value or ".")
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
                cell = Text(f"{float(value):.1f}", style="bold green" if float(value) == best[row["system"]] else "")
            else:
                cell = Text(row["status"], style="red" if row["status"] == "failed" else "dim")
            table.add_row(row["system"], row["atoms"], row["mode_title"], row["threads"], cell, row["note"])
        widget.update(table)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {"bench-run": self._run, "bench-stop": self._stop, "bench-show": self._show_results}
        handler = handlers.get(event.button.id or "")
        if handler:
            event.stop()
            handler()
