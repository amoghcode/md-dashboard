"""Monitor tab: every GROMACS run on this machine, plus logs and folders you choose to watch."""
from __future__ import annotations

import shlex
import time
from pathlib import Path

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, DataTable, Input, Static

import jobs
from dashboard import build_dashboard, format_duration
from environment import load_settings, save_user_setting
from models import MonitorSnapshot
from ui_common import ConfirmDialog

STATUS_STYLE = {"running": "bold green", "complete": "cyan", "error": "bold red", "stopped": "yellow",
                "not running here": "yellow", "waiting": "dim"}
COLUMNS = (("job", "Job"), ("status", "Status"), ("progress", "Progress"), ("time", "Simulated"),
           ("speed", "ns/day"), ("eta", "Time left"), ("temp", "T (K)"), ("warn", "Warnings"),
           ("age", "Last write"))
GPU_EVERY = 5.0


def _bar(percent: float | None, width: int = 12) -> Text:
    if percent is None:
        return Text("—", style="dim")
    filled = int(round(percent / 100 * width))
    text = Text("█" * filled, style="green")
    text.append("░" * (width - filled), style="dim")
    text.append(f" {percent:5.1f}%")
    return text


def _age(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 90:
        return f"{seconds:.0f} s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} h ago"
    return f"{seconds / 86400:.0f} d ago"


def row_cells(view: jobs.JobView) -> dict[str, object]:
    state = view.state
    simulated = "—"
    if view.minimisation:
        simulated = f"{state.current_step:,} EM steps" if state.current_step is not None else "minimisation"
    elif state.simulated_time_ns is not None:
        total = state.total_steps * state.dt_ps / 1000 if state.total_steps and state.dt_ps else None
        simulated = f"{state.simulated_time_ns:,.3f}" + (f" / {total:,.3g} ns" if total else " ns")
    warnings = f"{state.warning_count}" if view.reading is None else f"≥{state.warning_count} (reading {view.reading:.0%})"
    return {
        "job": Text(view.name, style="bold" if view.status == "running" else ""),
        "status": Text(view.status, style=STATUS_STYLE.get(view.status, "")),
        "progress": _bar(100.0 if view.status == "complete" else state.progress_percent),
        "time": simulated,
        "speed": f"{view.speed_ns_day:.1f}" if view.speed_ns_day else "—",
        "eta": format_duration(view.eta_seconds) if view.eta_seconds is not None else "—",
        "temp": f"{state.temperature_k:.1f}" if state.temperature_k else "—",
        "warn": Text(warnings, style="yellow" if state.warning_count else "dim"),
        "age": _age(view.last_write_age),
    }


class MonitorPane(Vertical):
    DEFAULT_CSS = """
    MonitorPane { height: 1fr; }
    #mon-controls { height: auto; }
    #mon-path { width: 1fr; }
    #mon-controls Button { margin-left: 1; }
    #mon-summary { height: auto; margin: 1 0; }
    #mon-table { height: auto; max-height: 16; border: round $primary; }
    #mon-bottom { height: 1fr; margin-top: 1; }
    #mon-detail-scroll { width: 1fr; }
    #mon-actions { width: 30; height: auto; padding-left: 1; }
    #mon-actions Button { width: 100%; margin-bottom: 1; }
    #mon-action-note { color: $text-muted; }
    """

    def __init__(self) -> None:
        super().__init__(id="monitor-pane")
        self.board = jobs.JobBoard()
        self.views: dict[str, jobs.JobView] = {}
        self.order: list[str] = []
        self.selected: str | None = None
        self.gpu_lines: list[str] = []
        self.gpu_checked = 0.0
        self.busy = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="mon-controls"):
            yield Input(placeholder="Also watch a GROMACS log or a folder of runs (e.g. /data/md_runs)",
                        id="mon-path")
            yield Button("Watch", id="mon-add", variant="primary")
            yield Button("Stop watching", id="mon-remove")
        yield Checkbox("Find mdrun runs on this machine automatically", value=True, id="mon-auto")
        yield Static("Looking for runs…", id="mon-summary")
        table = DataTable(id="mon-table", cursor_type="row", zebra_stripes=True)
        for key, label in COLUMNS:
            table.add_column(label, key=key)
        yield table
        with Horizontal(id="mon-bottom"):
            with VerticalScroll(id="mon-detail-scroll"):
                yield Static("Select a run to see its details.", id="mon-detail")
            with Vertical(id="mon-actions"):
                yield Button("Stop run (writes checkpoint)", id="mon-stop", variant="error", disabled=True)
                yield Button("Open in GROMACS-TUI", id="mon-open", disabled=True)
                yield Static("", id="mon-action-note")

    def on_mount(self) -> None:
        saved = load_settings().get("monitor_watch", [])
        self.board.watch = [entry for entry in saved if isinstance(entry, str)]
        self.refresh_jobs()
        self.set_interval(2.0, self.refresh_jobs)

    # ---------------------------------------------------------------- refresh
    def refresh_jobs(self) -> None:
        if not self.busy:
            self.busy = True
            self._worker()

    @work(thread=True, exclusive=True, group="monitor")
    def _worker(self) -> None:
        try:
            views = self.board.refresh()
            if time.monotonic() - self.gpu_checked >= GPU_EVERY:
                self.gpu_lines, self.gpu_checked = jobs.gpu_summary(), time.monotonic()
            self.app.call_from_thread(self._apply, views)
        except Exception as error:  # a bad file must not stop the monitor
            self.app.call_from_thread(self._failed, str(error))

    def _failed(self, message: str) -> None:
        self.busy = False
        self.query_one("#mon-summary", Static).update(Text(f"Refresh failed: {message}", style="red"))

    def _apply(self, views: list[jobs.JobView]) -> None:
        self.busy = False
        self.views = {view.key: view for view in views}
        order = [view.key for view in views]
        table = self.query_one("#mon-table", DataTable)
        if order != self.order:
            table.clear()
            for key in order:
                cells = row_cells(self.views[key])
                table.add_row(*(cells[column] for column, _ in COLUMNS), key=key)
            self.order = order
            if self.selected in order:
                table.move_cursor(row=order.index(self.selected))
        else:
            for key in order:
                for column, value in row_cells(self.views[key]).items():
                    table.update_cell(key, column, value)
        if self.selected not in self.views:
            self.selected = order[0] if order else None
        self._summary()
        self._detail()

    def _summary(self) -> None:
        counts: dict[str, int] = {}
        for view in self.views.values():
            counts[view.status] = counts.get(view.status, 0) + 1
        text = Text()
        if not self.views:
            text.append("No runs found. Runs started on this machine appear automatically; add a log or a "
                        "folder above to follow others.", style="dim")
        for status in ("running", "not running here", "stopped", "error", "complete", "waiting"):
            if counts.get(status):
                if text:
                    text.append(" · ")
                text.append(f"{counts[status]} {status}", style=STATUS_STYLE[status])
        if self.board.watch:
            text.append(f"   watching {len(self.board.watch)} path(s)", style="dim")
        for line in self.gpu_lines:
            text.append(f"\n{line}", style="cyan")
        self.query_one("#mon-summary", Static).update(text)

    def _detail(self) -> None:
        view = self.views.get(self.selected) if self.selected else None
        stop, open_ = self.query_one("#mon-stop", Button), self.query_one("#mon-open", Button)
        stop.disabled = not (view and view.process)
        open_.disabled = not (view and view.project_root)
        if not view:
            self.query_one("#mon-detail", Static).update(Text("Select a run to see its details.", style="dim"))
            self.query_one("#mon-action-note", Static).update("")
            return
        snapshot = MonitorSnapshot(state=view.state, speed_ns_day=view.speed_ns_day, eta_seconds=view.eta_seconds,
                                   speed_source="from the log since mdrun started" if view.speed_ns_day else None)
        dashboard = build_dashboard(snapshot, view.log)
        parts = list(dashboard.renderables[:-1])   # drop the CLI's "Ctrl+C to quit" footer
        info = Table.grid(padding=(0, 2))
        info.add_column(style="bold cyan")
        info.add_column()
        info.add_row("Folder", str(view.folder))
        if view.process:
            process = view.process
            info.add_row("Process", f"PID {process.pid}"
                         + (f", running for {format_duration(time.time() - process.started)}"
                            if process.started else ""))
            info.add_row("Command", shlex.join(process.args))
        elif view.status == "not running here":
            info.add_row("Process", Text("No mdrun on this machine writes this log. It may be running elsewhere "
                                         "(e.g. a cluster) or have stopped; see Last write.", style="yellow"))
        if view.project_root:
            info.add_row("Project", f"GROMACS-TUI project, step {view.step_key}")
        if view.reading is not None:
            info.add_row("Reading", f"{view.reading:.0%} of a large log read; warnings counted so far")
        parts.insert(1, Panel(info, title="Run"))
        self.query_one("#mon-detail", Static).update(Group(*parts))
        note = ""
        if view.process and view.project_root:
            note = "Stop goes through the GROMACS-TUI project, so the step is recorded as stopped."
        elif view.process:
            note = "Stop sends SIGTERM to this mdrun only; a script that started it may go on to its next step."
        self.query_one("#mon-action-note", Static).update(note)

    @on(DataTable.RowHighlighted, "#mon-table")
    def _row(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key and event.row_key.value != self.selected:
            self.selected = event.row_key.value
            self._detail()

    # ---------------------------------------------------------------- actions
    def _save_watch(self) -> None:
        save_user_setting("monitor_watch", self.board.watch)

    def _add(self) -> None:
        raw = self.query_one("#mon-path", Input).value.strip().strip('"')
        if not raw:
            self.app.notify("Enter a log file or a folder.", severity="warning")
            return
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            self.app.notify(f"Not found: {path}", severity="error")
            return
        if path.is_file() and not jobs.is_mdrun_log(path):
            self.app.notify(f"{path.name} does not look like an mdrun log.", severity="error")
            return
        if str(path) not in self.board.watch:
            self.board.watch.append(str(path))
            self._save_watch()
        self.query_one("#mon-path", Input).value = ""
        self.app.notify(f"Watching {path}" + (" (folder: rescanned every 30 s)" if path.is_dir() else ""))
        self.refresh_jobs()

    def _remove(self) -> None:
        raw = self.query_one("#mon-path", Input).value.strip()
        view = self.views.get(self.selected) if self.selected else None
        targets = [str(Path(raw).expanduser().resolve())] if raw else []
        if not targets and view and view.watched:
            targets = [entry for entry in self.board.watch
                       if entry == str(view.log) or view.log.is_relative_to(Path(entry))]
        removed = [entry for entry in self.board.watch if entry in targets]
        if not removed:
            self.app.notify("Select a watched run, or type the watched path, to stop watching it.",
                            severity="warning")
            return
        self.board.watch = [entry for entry in self.board.watch if entry not in removed]
        self._save_watch()
        self.app.notify("Stopped watching " + ", ".join(removed))
        self.refresh_jobs()

    def _stop(self) -> None:
        view = self.views.get(self.selected) if self.selected else None
        if not view or not view.process:
            return

        def go(ok: bool | None) -> None:
            if not ok:
                return
            process = view.process
            if not jobs.same_process(process):  # it ended while the dialog was open (the PID may be reused)
                self.app.notify(f"{view.name} has already stopped.")
                return
            try:
                stopped = False
                if view.project_root and view.step_key:
                    import prep_pipeline as pp
                    stopped = bool(pp.Project(view.project_root).load().stop(view.step_key))
                if not stopped:  # not started by GROMACS-TUI (or its record is gone): stop the mdrun itself
                    jobs.stop_process(process)
            except (OSError, ValueError) as error:
                self.app.notify(f"Could not stop: {error}", severity="error")
                return
            self.app.notify(f"Stopping {view.name}; mdrun writes a checkpoint first.")

        state = view.state
        where = f"step {state.current_step:,}" if state.current_step is not None else "its current step"
        self.app.push_screen(ConfirmDialog(
            f"Stop {view.name} (PID {view.process.pid}) at {where}?\n\nmdrun finishes the step it is on, writes "
            f"a checkpoint and exits; continue later with -cpi (Continue from checkpoint in GROMACS-TUI)."), go)

    def _open_project(self) -> None:
        view = self.views.get(self.selected) if self.selected else None
        if not view or not view.project_root:
            return
        from textual.widgets import TabbedContent
        pane = self.app.query_one("GromacsPrepPane")
        if not pane.project or pane.project.root != view.project_root.resolve():
            pane.query_one("#prep-folder", Input).value = str(view.project_root)
            pane._open_project(view.project_root)  # noqa: SLF001 - same app
        self.app.set_focus(None)  # otherwise focus moving inside Monitor switches the tab straight back
        self.app.query_one(TabbedContent).active = "gromacs-tui"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handler = {"mon-add": self._add, "mon-remove": self._remove, "mon-stop": self._stop,
                   "mon-open": self._open_project}.get(event.button.id or "")
        if handler:
            event.stop()
            handler()

    @on(Input.Submitted, "#mon-path")
    def _submitted(self) -> None:
        self._add()

    @on(Checkbox.Changed, "#mon-auto")
    def _auto(self, event: Checkbox.Changed) -> None:
        self.board.find_processes = event.value
        if not event.value:
            self.board.seen_processes.clear()
        self.refresh_jobs()

