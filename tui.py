from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from environment import EnvironmentReport
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Static, TabbedContent, TabPane

from home_tab import HomePane
from ui_common import render_checks


def build_environment_view(report: EnvironmentReport) -> Group:
    """Full environment report, used by `dashboard.py --check-environment`."""
    system = Table.grid(expand=True, padding=(0, 2))
    system.add_column(style="bold cyan", ratio=1)
    system.add_column(ratio=3)
    system.add_row("Operating system", report.operating_system)
    system.add_row("Python", report.python_check.detail)
    system.add_row("Python executable", report.python_executable)
    system.add_row("GROMACS", report.gromacs_check.detail)
    if report.installation:
        system.add_row("GROMACS command", shlex.join(report.installation.command))
        system.add_row("Discovery", report.installation.source)
    system.add_row("GMXLIB", report.gmxlib or "Not set")
    system.add_row("GMXDATA", report.gmxdata or "Not set")
    system.add_row("Saved settings", report.config_path)

    checks = [report.python_check, report.gromacs_check]
    if report.wsl_check:
        checks.append(report.wsl_check)

    sections = [
        Panel(system, title="Environment overview", border_style="cyan"),
        render_checks(tuple(checks), "System checks"),
        render_checks(report.required_packages, "Required Python packages"),
    ]
    if report.development_packages:
        sections.append(render_checks(report.development_packages, "Development packages"))
    if report.optional_packages:
        sections.append(render_checks(report.optional_packages, "Optional analysis packages"))
    return Group(*sections)


PLANNED_GROMACS_TUI = """\
[b]GROMACS-TUI[/b] — prepare a system by hand, one step at a time  [dim](coming next)[/dim]

  1. Structure and force field     pdb2gmx
  2. Simulation box                editconf
  3. Solvate                       solvate
  4. Add ions and neutralise       grompp + genion
  5. Energy minimisation           grompp + mdrun
  6. Equilibration                 NVT, then NPT
  7. Production run                grompp + mdrun

Each step will show its command and inputs, run it, and check its output before the next step unlocks.
"""

PLANNED_RUN = """\
[b]Run[/b] — run a prepared system  [dim](coming next)[/dim]

Choose an input and an output folder. The tool will detect what the input is:
  • a system prepared in GROMACS-TUI, or
  • a ready-made CHARMM-GUI GROMACS folder (step*.mdp, topol.top, index.ndx …)
and run minimisation → equilibration → production on CPU or GPU.

Until then, the existing prepared-system runner is available below.
"""


class MDPipelineApp(App[None]):
    """Textual front-end for the MD workflow."""

    TITLE = "Molecular Dynamics Pipeline"
    SUB_TITLE = "Set up · run · monitor · analyse"
    BINDINGS = [("ctrl+q", "quit", "Quit"), ("ctrl+r", "refresh_environment", "Refresh checks")]

    CSS = """
    Screen {
        background: $surface;
    }
    TabPane {
        padding: 1 2;
    }
    TabPane > VerticalScroll {
        height: 1fr;
    }
    #monitor-actions, #run-actions {
        height: auto;
        margin: 1 0;
    }
    #analysis-intro, .planned {
        height: auto;
        margin-bottom: 1;
    }
    #analysis-structural-view {
        display: none;
        height: auto;
        margin-top: 1;
    }
    Button {
        margin-right: 1;
    }
    .field-label {
        color: $text-muted;
        margin-top: 1;
    }
    #monitor-status {
        height: auto;
        color: $text-muted;
        margin: 1 0;
    }
    #monitor-view {
        height: 1fr;
        min-height: 12;
        border: round $primary;
        padding: 1;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.report: EnvironmentReport | None = None
        self.monitor: Any | None = None
        self.monitor_log_path: Path | None = None
        self.monitor_refresh_in_progress = False

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="home"):
            with TabPane("Home", id="home"):
                yield HomePane()
            with TabPane("GROMACS-TUI", id="gromacs-tui"):
                with VerticalScroll():
                    yield Static(PLANNED_GROMACS_TUI, classes="planned")
            with TabPane("Run", id="run"):
                with VerticalScroll():
                    yield Static(PLANNED_RUN, classes="planned")
                    with Horizontal(id="run-actions"):
                        yield Button("Run prepared simulation", id="run-simulation", variant="primary")
            with TabPane("Monitor", id="monitor"):
                with VerticalScroll():
                    yield Static("Watch an existing GROMACS log.")
                    yield Static("GROMACS log path", classes="field-label")
                    yield Input(placeholder="/path/to/md.log", id="monitor-log-path")
                    yield Static("Optional MDP file", classes="field-label")
                    yield Input(placeholder="/path/to/run.mdp", id="monitor-mdp-path")
                    with Horizontal(id="monitor-actions"):
                        yield Button("Start monitoring", id="start-monitor", variant="primary")
                    yield Static("Enter a log path to begin.", id="monitor-status")
                    yield Static("", id="monitor-view")
            with TabPane("Analysis", id="analysis"):
                with VerticalScroll():
                    yield Static(
                        "Select Structural to run RMSD, RMSF or RoG. Thermodynamic analysis is planned.",
                        id="analysis-intro",
                    )
                    with Horizontal(id="analysis-categories"):
                        yield Button("Structural", id="analysis-structural", variant="primary")
                        yield Button("Thermodynamic", id="analysis-thermodynamic")
                    with Vertical(id="analysis-structural-view"):
                        yield Static("Select a method to configure and run an analysis.")
                        with Horizontal(id="analysis-methods"):
                            yield Button("RMSD", id="analysis-rmsd")
                            yield Button("RMSF", id="analysis-rmsf")
                            yield Button("RoG", id="analysis-rog")
        yield Footer()

    def on_mount(self) -> None:
        self.set_interval(2.0, self._refresh_monitor)

    def action_refresh_environment(self) -> None:
        self.query_one(HomePane).scan()

    def gromacs_command_text(self) -> str:
        return self.query_one("#gromacs-command", Input).value

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id in {"analysis-rmsd", "analysis-rmsf", "analysis-rog", "run-simulation"}:
            from workflow_ui import WorkflowScreen
            mode = {"analysis-rmsd": "RMSD", "analysis-rmsf": "RMSF", "analysis-rog": "RoG",
                    "run-simulation": "Simulation"}[button_id]
            self.push_screen(WorkflowScreen(mode, self.gromacs_command_text()))
        elif button_id == "analysis-structural":
            self.query_one("#analysis-structural-view", Vertical).display = True
        elif button_id == "start-monitor":
            self._start_monitor()

    def _start_monitor(self) -> None:
        raw_log = self.query_one("#monitor-log-path", Input).value.strip().strip('"')
        raw_mdp = self.query_one("#monitor-mdp-path", Input).value.strip().strip('"')
        if not raw_log:
            self.query_one("#monitor-status", Static).update("Enter a GROMACS log path first.")
            return
        from monitor import SimulationMonitor

        self.monitor_log_path = Path(raw_log).expanduser()
        mdp_path = Path(raw_mdp).expanduser() if raw_mdp else None
        self.monitor = SimulationMonitor(self.monitor_log_path, mdp_path)
        self.query_one("#monitor-status", Static).update(f"Monitoring {self.monitor_log_path}")
        self._refresh_monitor()

    def _refresh_monitor(self) -> None:
        if (
            self.monitor is None
            or self.monitor_log_path is None
            or self.monitor_refresh_in_progress
        ):
            return
        self.monitor_refresh_in_progress = True
        self._monitor_worker(self.monitor, self.monitor_log_path)

    @work(thread=True, exclusive=True)
    def _monitor_worker(self, monitor: Any, log_path: Path) -> None:
        from dashboard import build_dashboard

        try:
            snapshot = monitor.snapshot()
            renderable = build_dashboard(snapshot, log_path)
        except Exception as error:
            self.call_from_thread(self._show_monitor_error, str(error))
            return
        self.call_from_thread(self._show_monitor_renderable, renderable)

    def _show_monitor_renderable(self, renderable: Any) -> None:
        self.query_one("#monitor-view", Static).update(renderable)
        self.monitor_refresh_in_progress = False

    def _show_monitor_error(self, message: str) -> None:
        self.query_one("#monitor-status", Static).update(f"Monitor refresh failed: {message}")
        self.monitor_refresh_in_progress = False


def launch_tui() -> None:
    MDPipelineApp().run()


if __name__ == "__main__":
    launch_tui()
