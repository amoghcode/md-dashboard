"""Widgets and Rich helpers shared by the dashboard tabs."""
from __future__ import annotations

from rich import box
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from environment import EnvironmentCheck

STATUS_STYLE = {
    "ready": "bold green",
    "missing": "bold red",
    "action": "bold yellow",
    "optional": "yellow",
    "not installed": "yellow",
    "info": "cyan",
}


def status_text(check: EnvironmentCheck) -> Text:
    return Text(check.status.upper(), style=STATUS_STYLE.get(check.status, "white"))


def render_checks(checks: tuple[EnvironmentCheck, ...], title: str) -> Panel:
    table = Table(box=box.SIMPLE, expand=True, show_header=True, header_style="bold")
    table.add_column("Check", style="cyan", no_wrap=True)
    table.add_column("Status", width=12)
    table.add_column("Details", ratio=3)
    for check in checks:
        table.add_row(check.name, status_text(check), check.detail)
    return Panel(table, title=title, border_style="blue")


class ConfirmDialog(ModalScreen[bool]):
    """A small confirmation dialog for setup and configuration actions."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    CSS = """
    ConfirmDialog {
        align: center middle;
    }
    #confirm-dialog {
        width: 80;
        height: auto;
        max-height: 80%;
        border: round $accent;
        padding: 1 2;
        background: $panel;
    }
    #confirm-message {
        height: auto;
        margin-bottom: 1;
    }
    #confirm-buttons {
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="confirm-dialog"):
            yield Static(self.message, id="confirm-message", markup=False)
            with Horizontal(id="confirm-buttons"):
                yield Button("Cancel", id="cancel")
                yield Button("Continue", variant="primary", id="confirm")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "confirm")

    def action_cancel(self) -> None:
        self.dismiss(False)
