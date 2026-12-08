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
                from workflow_ui import AnalysisPane
                yield AnalysisPane()
        yield Footer()

    def action_refresh_environment(self) -> None:
        self.query_one(HomePane).scan()

    def gromacs_command_text(self) -> str:
        return self.query_one("#gromacs-command", Input).value

def launch_tui() -> None:
    MDPipelineApp().run()


if __name__ == "__main__":
    launch_tui()
