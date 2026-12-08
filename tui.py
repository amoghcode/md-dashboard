from __future__ import annotations

import shlex

from environment import EnvironmentReport
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Static, TabbedContent, TabPane

from gromacs_tui_tab import GromacsPrepPane
from home_tab import HomePane
from monitor_tab import MonitorPane
from tools_tab import ToolsPane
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
        *([render_checks(report.system_tools, "System tools")] if report.system_tools else []),
        render_checks(report.required_packages, "Required Python packages"),
    ]
    if report.development_packages:
        sections.append(render_checks(report.development_packages, "Development packages"))
    if report.optional_packages:
        sections.append(render_checks(report.optional_packages, "Optional analysis packages"))
    return Group(*sections)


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
    """

    def __init__(self) -> None:
        super().__init__()
        self.report: EnvironmentReport | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="home"):
            with TabPane("Home", id="home"):
                yield HomePane()
            with TabPane("GROMACS-TUI", id="gromacs-tui"):
                yield GromacsPrepPane()
            with TabPane("Monitor", id="monitor"):
                yield MonitorPane()
            with TabPane("Tools", id="tools"):
                yield ToolsPane()
            with TabPane("Analysis", id="analysis"):
                with VerticalScroll():
                    yield Static(
                        "Structural analyses run one at a time with live progress (frames, time left) and show "
                        "their result as a plot you can read in the terminal, with a plain-language guide. "
                        "Pick one to start; you can switch type on the analysis screen. "
                        "Thermodynamic analysis is planned.",
                        id="analysis-intro",
                    )
                    with Horizontal(id="analysis-categories"):
                        yield Button("Structural", id="analysis-structural", variant="primary")
                        yield Button("Thermodynamic", id="analysis-thermodynamic")
                    with Vertical(id="analysis-structural-view"):
                        yield Static("RMSD: has the structure changed?  RMSF: which parts move most?  "
                                     "RoG: does it stay compact?")
                        with Horizontal(id="analysis-methods"):
                            yield Button("RMSD", id="analysis-rmsd")
                            yield Button("RMSF", id="analysis-rmsf")
                            yield Button("Radius of gyration", id="analysis-rog")
        yield Footer()

    def action_refresh_environment(self) -> None:
        self.query_one(HomePane).scan()

    def gromacs_command_text(self) -> str:
        return self.query_one("#gromacs-command", Input).value

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id in {"analysis-rmsd", "analysis-rmsf", "analysis-rog"}:
            from workflow_ui import WorkflowScreen
            mode = {"analysis-rmsd": "RMSD", "analysis-rmsf": "RMSF", "analysis-rog": "RoG"}[button_id]
            self.push_screen(WorkflowScreen(mode, self.gromacs_command_text()))
        elif button_id == "analysis-structural":
            view = self.query_one("#analysis-structural-view", Vertical)
            view.display = not view.display
        elif button_id == "analysis-thermodynamic":
            self.notify("Thermodynamic analysis (energy, temperature, pressure, density) is not built yet.")


def launch_tui() -> None:
    MDPipelineApp().run()


if __name__ == "__main__":
    launch_tui()
