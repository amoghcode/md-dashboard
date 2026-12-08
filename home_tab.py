"""Home tab: tool overview, Python packages and GROMACS setup in one place."""
from __future__ import annotations

import os
import platform
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button, Input, ProgressBar, RadioButton, RadioSet, RichLog, Select, Static,
)

import forcefields as ffs
from benchmark_card import BenchmarkCard
import gromacs_build as gb
from environment import (
    EnvironmentCheck,
    EnvironmentReport,
    GromacsInstallation,
    gromacs_environment,
    gromacs_prefix,
    inspect_environment,
    install_python_packages,
    probe_gromacs,
    save_gromacs_command,
)
from ui_common import ConfirmDialog, status_text

TAB_GUIDE = (
    ("Home", "Set up this machine: Python packages, download and build GROMACS (CPU or GPU), benchmark it.", "ready"),
    ("GROMACS-TUI", "Build a system step by step (topology, box, solvate, ions, minimise, NVT, NPT, production) "
                    "or run a ready-made CHARMM-GUI folder (CHARMM36 or Amber), with checks after each step.",
     "ready"),
    ("Monitor", "Every running mdrun on this machine and any watched logs or folders, live: progress, ns/day, "
                "time left, stop with checkpoint.", "ready"),
    ("Analysis", "Structural and thermodynamic analysis, one step at a time or automated.", "partial"),
)
TAB_STATE_STYLE = {"ready": ("available", "green"), "partial": ("in progress", "yellow"), "planned": ("planned", "dim")}


def parse_command(value: str) -> tuple[str, ...]:
    raw = value.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
        raw = raw[1:-1]
    path = Path(raw).expanduser()
    if path.exists():
        return (str(path.resolve()),)
    try:
        return tuple(shlex.split(raw, posix=True))
    except ValueError:
        return ()


def create_project_venv() -> str:
    """Create the project .venv and install requirements.txt into it."""
    project_root = Path(__file__).resolve().parent
    venv_dir = project_root / ".venv"
    python_path = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    requirements = project_root / "requirements.txt"
    if not python_path.exists():
        try:
            created = subprocess.run([sys.executable, "-m", "venv", str(venv_dir)],
                                     check=False, capture_output=True, text=True)
        except OSError as error:
            return f"Could not create the virtual environment: {error}"
        if created.returncode != 0 or not python_path.exists():
            detail = created.stderr.strip() or created.stdout.strip()
            return f"Virtual environment creation failed (exit {created.returncode}). {detail}".strip()
    try:
        installed = subprocess.run([str(python_path), "-m", "pip", "install", "-r", str(requirements)],
                                   check=False, capture_output=True, text=True)
    except OSError as error:
        return f"Could not install Python requirements: {error}"
    if installed.returncode != 0:
        detail = installed.stderr.strip() or installed.stdout.strip()
        return f"Dependency installation failed (exit {installed.returncode}). {detail}".strip()
    return f"Project .venv is ready. Quit and relaunch with: {python_path} dashboard.py"


def package_sections(report: EnvironmentReport) -> list[tuple[str, tuple[EnvironmentCheck, ...]]]:
    sections = [("System tools", report.system_tools)] if report.system_tools else []
    sections.append(("Required Python packages", report.required_packages))
    if report.development_packages:
        sections.append(("Development packages", report.development_packages))
    if report.optional_packages:
        sections.append(("Optional analysis packages", report.optional_packages))
    return sections


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


ETA_WINDOW = 300  # seconds of recent compile progress used for the time estimate


def estimate_remaining(samples: list[tuple[float, float]], now: float) -> float | None:
    """Seconds left from the recent compile rate; None until there is enough signal.

    CMake's percentage counts files, not time, and GROMACS's slow CUDA/SIMD kernels
    come late, so the rate over the last few minutes beats the whole-run average.
    """
    if len(samples) < 2 or samples[-1][1] < 0.03:
        return None
    recent = [s for s in samples if now - s[0] <= ETA_WINDOW] or samples[-2:]
    start = recent[0] if len(recent) >= 2 else samples[-2]
    end = samples[-1]
    if end[0] - start[0] < 30 or end[1] <= start[1]:
        return None
    rate = (end[1] - start[1]) / (end[0] - start[0])
    return (1 - end[1]) / rate


class HomePane(Horizontal):
    """Everything needed to make this machine ready to run the pipeline."""

    DEFAULT_CSS = """
    HomePane { height: 1fr; }
    #home-left { width: 2fr; padding-right: 1; }
    #home-right { width: 3fr; min-width: 60; padding-left: 1; }
    #home-intro, #home-cards { height: auto; margin-bottom: 1; }
    .home-card {
        height: auto;
        border: round ansi_blue;
        border-title-align: center;
        border-title-color: ansi_blue;
        padding: 0 1;
        margin-bottom: 1;
    }
    .home-actions { height: auto; margin: 1 0 0 0; }
    .home-actions Button { margin-right: 1; }
    .field-label { color: $text-muted; margin-top: 1; }
    .status-line { height: auto; color: $text-muted; margin: 1 0 0 0; }
    #package-sections { height: auto; }
    .package-row { height: auto; min-height: 1; }
    .package-header { text-style: bold; border-bottom: solid $foreground 50%; }
    .package-name { width: 16; color: ansi_cyan; }
    .package-header .package-name { color: $foreground; }
    .package-status { width: 12; }
    .package-detail { width: 1fr; }
    .package-action { width: 12; height: auto; }
    .package-action Button { margin: 0; min-width: 10; }
    #build-options { height: auto; }
    #build-options > Vertical { width: 1fr; height: auto; }
    #build-version { width: 100%; }
    #build-mode { width: 100%; height: auto; }
    #prereq-view, #build-phase { height: auto; margin-top: 1; }
    #build-progress { margin-top: 1; display: none; }
    #build-log { height: 16; border: round $primary; display: none; margin-top: 1; }
    #install-prereqs, #cancel-build { display: none; }
    """

    def __init__(self) -> None:
        super().__init__(id="home-pane")
        self.report: EnvironmentReport | None = None
        self.ff_top: Path | None = None
        self.ff_busy = False
        self.gpu: tuple[str, float, str] | None = None
        self.latest: gb.Release | None = None
        self.release_note = ""
        self.install_targets: dict[str, EnvironmentCheck] = {}
        self.render_generation = 0
        self.package_busy = False
        self.gromacs_candidate: GromacsInstallation | None = None
        self.prereqs: gb.PrerequisiteReport | None = None
        self.auto_prefix = ""
        self.builder: gb.GromacsBuilder | None = None
        self.build_lines: deque[str] = deque()
        self.build_state: tuple[str, float | None] = ("", None)
        self.build_started = 0.0
        self.compile_started = 0.0
        self.compile_samples: list[tuple[float, float]] = []
        self.lock = threading.Lock()
        self.can_build = platform.system() == "Linux"

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with VerticalScroll(id="home-left"):
            yield Static(self._intro(), id="home-intro")
            yield Static("Scanning this machine…", id="home-cards")
            yield Vertical(id="package-sections")
            with Horizontal(classes="home-actions"):
                yield Button("Install all missing", id="install-all-packages", variant="success", disabled=True)
                yield Button("Refresh checks", id="refresh-environment", variant="primary")
                if sys.prefix == sys.base_prefix:
                    yield Button("Create project .venv", id="create-venv")
            yield Static("", id="package-status", classes="status-line")
        with VerticalScroll(id="home-right"):
            with Vertical(classes="home-card", id="gromacs-card") as card:
                card.border_title = "GROMACS on this machine"
                yield Static("Looking for GROMACS…", id="gromacs-current")
                yield Static("Use a different GROMACS command or executable", classes="field-label")
                yield Input(value="gmx", placeholder="gmx, gmx_mpi, or a full path to gmx", id="gromacs-command")
                with Horizontal(classes="home-actions"):
                    yield Button("Verify command", id="verify-gromacs", variant="primary")
                    yield Button("Save as default", id="save-gromacs", disabled=True)
                yield Static("", id="gromacs-status", classes="status-line")
            with Vertical(classes="home-card", id="build-card") as card:
                card.border_title = "Get and build GROMACS"
                yield Static("Looking up the latest GROMACS release…", id="build-intro")
                with Horizontal(id="build-options"):
                    with Vertical():
                        yield Static("Version", classes="field-label")
                        yield Select([], id="build-version", prompt="Loading releases…", allow_blank=True)
                    with Vertical():
                        yield Static("Build for", classes="field-label")
                        with RadioSet(id="build-mode"):
                            yield RadioButton("CPU only", id="mode-cpu")
                            yield RadioButton("GPU (NVIDIA CUDA)", id="mode-gpu")
                yield Static("Install folder (built as your user; no administrator rights)", classes="field-label")
                yield Input(id="build-prefix")
                with Horizontal(classes="home-actions"):
                    yield Button("Check prerequisites", id="check-prereqs")
                    yield Button("Install missing prerequisites (sudo)", id="install-prereqs", variant="warning")
                    yield Button("Download and build", id="start-build", variant="success", disabled=not self.can_build)
                    yield Button("Cancel build", id="cancel-build", variant="error")
                yield Static("", id="prereq-view")
                yield Static("", id="build-phase")
                yield ProgressBar(total=100, id="build-progress", show_eta=False)
                yield RichLog(id="build-log", max_lines=5000, wrap=False, markup=False)
            with Vertical(classes="home-card", id="ff-card") as card:
                card.border_title = "Force fields"
                yield Static("Waiting for GROMACS…", id="ff-view")
                yield Static("Add the CHARMM36 port for GROMACS (MacKerell lab) to the GROMACS above",
                             classes="field-label")
                yield Select([(f"{port.name} — {port.description}", port.name) for port in ffs.CHARMM36_PORTS],
                             value=ffs.CHARMM36_PORTS[0].name, allow_blank=False, id="ff-port")
                with Horizontal(classes="home-actions"):
                    yield Button("Add to this GROMACS", id="ff-install", variant="success", disabled=True)
                yield Static("", id="ff-status", classes="status-line")
            yield BenchmarkCard()

    def on_mount(self) -> None:
        self.scan()
        self.load_releases()
        self.set_interval(0.25, self._flush_build_output)

    def on_unmount(self) -> None:
        if self.builder:
            self.builder.cancel()

    def _intro(self) -> Group:
        guide = Table.grid(padding=(0, 2), expand=True)
        guide.add_column(style="bold cyan", no_wrap=True)
        guide.add_column(ratio=1)
        guide.add_column(no_wrap=True)
        for name, text, state in TAB_GUIDE:
            label, style = TAB_STATE_STYLE[state]
            guide.add_row(name, text, Text(label, style=style))
        return Group(
            Panel(
                Group(
                    Text("Molecular Dynamics Pipeline", style="bold white"),
                    Text("Set up, run, monitor and analyse GROMACS simulations from one terminal.\n"),
                    guide,
                ),
                title="Overview", border_style="bright_blue",
            )
        )

    # ------------------------------------------------------------ environment
    @work(thread=True, exclusive=True, group="home-scan")
    def scan(self) -> None:
        report = inspect_environment()
        gpu = gb.detect_gpu() if self.can_build else None
        self.app.call_from_thread(self._apply_scan, report, gpu)

    def _apply_scan(self, report: EnvironmentReport, gpu: tuple[str, float, str] | None) -> None:
        self.report, self.gpu = report, gpu
        self.app.report = report
        self._render_cards()
        self._render_packages()
        self._render_gromacs_current()
        mode_gpu = self.query_one("#mode-gpu", RadioButton)
        if gpu and gpu[1] >= gb.MIN_COMPUTE_CAPABILITY:
            mode_gpu.label = f"GPU (NVIDIA CUDA) · {gpu[0]}"
            mode_gpu.disabled = False
        else:
            mode_gpu.label = "GPU (no NVIDIA GPU found)"
            mode_gpu.disabled = True
        if not self.query_one("#build-mode", RadioSet).pressed_button:
            self.query_one("#mode-gpu" if not mode_gpu.disabled else "#mode-cpu", RadioButton).value = True
        command_input = self.query_one("#gromacs-command", Input)
        if command_input.value == "gmx" and report.installation:
            command_input.value = shlex.join(report.installation.command)

    def _render_cards(self) -> None:
        report = self.report
        assert report is not None
        required_missing = sum(c.status == "missing" for c in report.required_packages)
        in_venv = sys.prefix != sys.base_prefix
        cards = Table.grid(expand=True, padding=(0, 1))
        cards.add_column(ratio=1)
        cards.add_column(ratio=1)
        cards.add_column(ratio=1)

        python_ok = report.python_check.status == "ready" and required_missing == 0
        python_body = Text("READY" if python_ok else f"{required_missing} REQUIRED MISSING" if required_missing else "ACTION NEEDED",
                           style="bold green" if python_ok else "bold yellow")
        python_body.append(f"\nPython {report.python_version}" + (" · venv" if in_venv else " · system"), style="dim")

        if report.installation:
            gmx_body = Text("READY", style="bold green")
            gpu_text = f" · {report.installation.gpu_backend}" if report.installation.gpu_backend else " · CPU only"
            gmx_body.append(f"\n{report.installation.version or '?'}{gpu_text}", style="dim")
            if self.latest and report.installation.version and \
                    gb.version_tuple(self.latest.version) > gb.version_tuple(report.installation.version):
                gmx_body.append(f"\n{self.latest.version} available", style="yellow")
        else:
            gmx_body = Text("NOT FOUND", style="bold red")
            gmx_body.append("\nBuild it on the right →", style="dim")

        if self.gpu:
            gpu_body = Text("NVIDIA", style="bold green")
            gpu_body.append(f"\n{self.gpu[0]}\ncompute {self.gpu[1]} · driver {self.gpu[2]}", style="dim")
        else:
            gpu_body = Text("NONE", style="bold yellow")
            gpu_body.append("\nCPU builds only", style="dim")

        cards.add_row(
            Panel(python_body, title="Python"),
            Panel(gmx_body, title="GROMACS"),
            Panel(gpu_body, title="GPU"),
        )
        self.query_one("#home-cards", Static).update(cards)

    def _render_packages(self) -> None:
        report = self.report
        assert report is not None
        container = self.query_one("#package-sections", Vertical)
        container.remove_children()
        # Old widgets are removed asynchronously; a fresh id prefix avoids duplicate ids.
        self.render_generation += 1
        prefix = f"install-package-{self.render_generation}"
        self.install_targets = {}
        sections: list[Vertical] = []
        for title, checks in package_sections(report):
            rows = [Horizontal(
                Static("Check", classes="package-name"),
                Static("Status", classes="package-status"),
                Static("Details", classes="package-detail"),
                Static("", classes="package-action"),
                classes="package-row package-header",
            )]
            for check in checks:
                if check.install_spec:
                    button_id = f"{prefix}-{len(self.install_targets)}"
                    self.install_targets[button_id] = check
                    action = Vertical(Button("Install", id=button_id, variant="success", compact=True,
                                             disabled=self.package_busy), classes="package-action")
                else:
                    action = Static("", classes="package-action")
                rows.append(Horizontal(
                    Static(check.name, classes="package-name"),
                    Static(status_text(check), classes="package-status"),
                    Static(check.detail, classes="package-detail"),
                    action,
                    classes="package-row",
                ))
            section = Vertical(*rows, classes="home-card")
            section.border_title = title
            sections.append(section)
        container.mount_all(sections)
        self.query_one("#install-all-packages", Button).disabled = self.package_busy or not self.install_targets

    def _render_gromacs_current(self) -> None:
        report = self.report
        assert report is not None
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column()
        if report.installation:
            grid.add_row("Status", Text("READY", style="bold green"))
            grid.add_row("Version", report.installation.version or "unknown")
            grid.add_row("GPU support", report.installation.gpu_backend or "none (CPU only)")
            grid.add_row("Command", shlex.join(report.installation.command))
            grid.add_row("Found via", report.installation.source)
        else:
            grid.add_row("Status", Text("NOT FOUND", style="bold red"))
            grid.add_row("", report.gromacs_check.detail)
        grid.add_row("GMXDATA", report.gmxdata or "not set")
        grid.add_row("Settings", report.config_path)
        parts: list = [grid]
        if report.installation:
            prefix = gromacs_prefix(report.installation.command)
            clean = gromacs_environment(report.installation.command)
            if prefix and (clean.get("LD_LIBRARY_PATH") != os.environ.get("LD_LIBRARY_PATH")
                           or clean.get("GMXDATA") != os.environ.get("GMXDATA")):
                shell_install = Path(os.environ.get("GMXBIN") or os.environ.get("GMXDATA") or "?")
                note = Text("\nYour shell has another GROMACS loaded ", style="yellow")
                note.append(f"({shell_install})", style="yellow")
                note.append(". The dashboard ignores it when running this gmx. To use this one in your own "
                            "terminals too, replace the GMXRC line in ~/.bashrc with:\n", style="yellow")
                note.append(f"source {prefix / 'bin' / 'GMXRC'}", style="bold")
                parts.append(note)
        self.query_one("#gromacs-current", Static).update(Group(*parts))
        if report.installation:
            self._forcefield_worker(report.installation.command)
        else:
            self.ff_top = None
            self.query_one("#ff-view", Static).update(Text("Needs a working GROMACS.", style="dim"))
            self.query_one("#ff-install", Button).disabled = True

    # ------------------------------------------------------------ force fields
    @work(thread=True, exclusive=True, group="ff-scan")
    def _forcefield_worker(self, command: tuple[str, ...]) -> None:
        import prep_pipeline as pp
        top = pp.gromacs_data_top(command, gromacs_environment(command))
        names = [name for name, _ in pp.list_forcefields(top, None)]
        self.app.call_from_thread(self._show_forcefields, top, names)

    def _show_forcefields(self, top: Path | None, names: list[str]) -> None:
        self.ff_top = top
        view = self.query_one("#ff-view", Static)
        if not top:
            view.update(Text("Could not find this GROMACS's share/gromacs/top folder.", style="yellow"))
            self.query_one("#ff-install", Button).disabled = True
            return
        charmm36 = [n for n in names if n.lower().startswith("charmm36")]
        text = Text()
        text.append(f"{len(names)} force fields in {top}\n", style="bold")
        text.append(", ".join(names) + "\n", style="dim")
        text.append("CHARMM36: ", style="bold")
        text.append(", ".join(charmm36) if charmm36 else "not installed (GROMACS ships only CHARMM27)",
                    style="green" if charmm36 else "yellow")
        view.update(text)
        self._update_ff_button()

    @on(Select.Changed, "#ff-port")
    def _update_ff_button(self) -> None:
        name = self.query_one("#ff-port", Select).value
        top = self.ff_top
        done = ffs.installed(top, str(name))
        button = self.query_one("#ff-install", Button)
        button.disabled = not top or done or self.ff_busy
        button.label = "Already installed" if done else "Add to this GROMACS"

    def _confirm_ff_install(self) -> None:
        top = self.ff_top
        port = next(p for p in ffs.CHARMM36_PORTS if p.name == self.query_one("#ff-port", Select).value)
        if not top:
            return

        def confirmed(ok: bool | None) -> None:
            if ok:
                self.ff_busy = True
                self._update_ff_button()
                self.query_one("#ff-status", Static).update("Downloading…")
                self._ff_install_worker(port, top)

        self.app.push_screen(ConfirmDialog(
            f"Download {port.name} from the MacKerell lab (about 2 MB) and add it to\n{top}?\n\n"
            f"{port.description}.\n\nThe source URL and the archive's MD5 are saved inside the folder."),
            confirmed)

    @work(thread=True, group="ff-install")
    def _ff_install_worker(self, port: "ffs.ForceFieldPort", top: Path) -> None:
        lines: list[str] = []
        try:
            folder = ffs.install_forcefield(port, top, log=lines.append)
            ok, message = True, f"Installed {folder.name}. It is now in the GROMACS-TUI force-field list."
        except Exception as error:  # noqa: BLE001 - network/archive errors of any kind are shown, not fatal
            ok, message = False, str(error)
        self.app.call_from_thread(self._ff_installed, ok, message, lines)

    def _ff_installed(self, ok: bool, message: str, lines: list[str]) -> None:
        self.ff_busy = False
        detail = "\n".join(lines[1:]) if ok else message
        self.query_one("#ff-status", Static).update(Text(detail if ok else message, style="green" if ok else "red"))
        self.app.notify(message, severity="information" if ok else "error")
        if self.report and self.report.installation:
            self._forcefield_worker(self.report.installation.command)
        for pane in self.app.query("GromacsPrepPane").results():
            pane.load_forcefields()

    # -------------------------------------------------------------- packages
    def _install(self, checks: list[EnvironmentCheck]) -> None:
        if self.package_busy:
            self.app.notify("A package installation is already running.", severity="warning")
            return
        specs = [c.install_spec or c.name for c in checks]
        where = (f"the virtual environment at {sys.prefix}" if sys.prefix != sys.base_prefix
                 else f"the Python at {sys.executable} (not a virtual environment)")

        def confirmed(ok: bool | None) -> None:
            if ok:
                self._start_install(checks, specs)

        self.app.push_screen(ConfirmDialog(
            f"Install {', '.join(specs)} with pip into {where}?\n\n"
            "pip downloads the packages and their dependencies from PyPI. Checks refresh when it finishes."
        ), confirmed)

    def _start_install(self, checks: list[EnvironmentCheck], specs: list[str]) -> None:
        self.package_busy = True
        names = {c.name for c in checks}
        for button_id, target in self.install_targets.items():
            for button in self.query(f"#{button_id}").results(Button):
                button.disabled = True
                if target.name in names:
                    button.label = "Installing…"
        self.query_one("#install-all-packages", Button).disabled = True
        self.query_one("#package-status", Static).update(
            f"Installing {', '.join(specs)} with pip… this can take a minute for large packages.")
        self._pip_worker(specs)

    @work(thread=True, group="package-install")
    def _pip_worker(self, specs: list[str]) -> None:
        ok, message = install_python_packages(specs)
        self.app.call_from_thread(self._finish_install, ok, message)

    def _finish_install(self, ok: bool, message: str) -> None:
        self.package_busy = False
        self.query_one("#package-status", Static).update(Text(message, style="green" if ok else "red"))
        self.app.notify(message.splitlines()[0], severity="information" if ok else "error")
        self.scan()

    @work(thread=True, exclusive=True, group="venv")
    def _venv_worker(self) -> None:
        message = create_project_venv()
        self.app.call_from_thread(self.query_one("#package-status", Static).update, message)

    # ------------------------------------------------------- GROMACS command
    def _verify_command(self) -> None:
        command = parse_command(self.query_one("#gromacs-command", Input).value)
        self.query_one("#save-gromacs", Button).disabled = True
        self.gromacs_candidate = None
        if not command:
            self.query_one("#gromacs-status", Static).update("Enter an executable path or command, such as gmx.")
            return
        self.query_one("#gromacs-status", Static).update("Checking the command's --version response…")
        self._verify_worker(command)

    @work(thread=True, exclusive=True, group="verify")
    def _verify_worker(self, command: tuple[str, ...]) -> None:
        installation = probe_gromacs(command)
        self.app.call_from_thread(self._show_verification, installation)

    def _show_verification(self, installation: GromacsInstallation | None) -> None:
        self.gromacs_candidate = installation
        status = self.query_one("#gromacs-status", Static)
        if installation:
            status.update(f"Verified: {installation.detail}")
            self.query_one("#save-gromacs", Button).disabled = False
        else:
            status.update("Verification failed; check that the command exists and runs `--version`.")

    def _save_command(self) -> None:
        installation = self.gromacs_candidate
        if not installation:
            return
        path = save_gromacs_command(installation.command, installation.version)
        self.query_one("#gromacs-status", Static).update(f"Saved as the default GROMACS in {path}")
        self.query_one("#save-gromacs", Button).disabled = True
        self.scan()

    # ---------------------------------------------------------- releases/build
    @work(thread=True, exclusive=True, group="releases")
    def load_releases(self) -> None:
        latest, note = gb.fetch_release("current")
        versions = gb.fetch_release_versions()
        self.app.call_from_thread(self._apply_releases, latest, note, versions)

    def _apply_releases(self, latest: gb.Release | None, note: str, versions: list[str]) -> None:
        self.latest = latest
        select = self.query_one("#build-version", Select)
        if latest and latest.version not in versions:
            versions = [latest.version, *versions]
        if not versions:
            self.query_one("#build-intro", Static).update(
                Text(note or "Could not reach the GROMACS release server. Check the internet connection.", style="red"))
            return
        options = [(f"{v} (latest)" if latest and v == latest.version else v, v) for v in versions]
        select.set_options(options)
        select.value = versions[0]
        intro = Text()
        if latest:
            intro.append(f"Latest release: GROMACS {latest.version}", style="bold")
            intro.append(f"\nOfficial source archive, checked against the MD5 published on {latest.source}.", style="dim")
        if note:
            intro.append(f"\n{note}", style="yellow")
        if not self.can_build:
            intro.append("\nBuilding needs Linux. On Windows, start the dashboard inside WSL (Ubuntu).", style="yellow")
        self.query_one("#build-intro", Static).update(intro)
        if self.report:
            self._render_cards()
        self._update_prefix()

    def _mode(self) -> str:
        return "gpu" if self.query_one("#mode-gpu", RadioButton).value else "cpu"

    def _version(self) -> str | None:
        value = self.query_one("#build-version", Select).value
        return value if isinstance(value, str) else None

    def _update_prefix(self) -> None:
        version = self._version()
        if not version:
            return
        prefix_input = self.query_one("#build-prefix", Input)
        if prefix_input.value and prefix_input.value != self.auto_prefix:
            return  # keep a folder the user typed
        self.auto_prefix = str(gb.default_prefix(version, self._mode()))
        prefix_input.value = self.auto_prefix
        self._clear_prereqs()

    def _clear_prereqs(self) -> None:
        self.prereqs = None
        self.query_one("#prereq-view", Static).update("")
        self.query_one("#install-prereqs", Button).display = False

    @on(Select.Changed, "#build-version")
    def _version_changed(self) -> None:
        self._update_prefix()

    @on(RadioSet.Changed, "#build-mode")
    def _mode_changed(self) -> None:
        self._update_prefix()

    @on(Input.Changed, "#build-prefix")
    def _prefix_changed(self) -> None:
        self._clear_prereqs()

    def _prefix(self) -> Path:
        return Path(self.query_one("#build-prefix", Input).value.strip()).expanduser()

    def _scratch(self) -> Path:
        return self._prefix().parent / ".md-dashboard-build"

    @work(thread=True, exclusive=True, group="prereqs")
    def _prereq_worker(self, mode: str, prefix: Path, scratch: Path, then_build: bool) -> None:
        report = gb.check_prerequisites(mode, prefix, scratch)
        release, note = (None, "")
        if then_build and report.ready:
            release, note = gb.fetch_release(self._version() or "current")
        self.app.call_from_thread(self._show_prereqs, report, then_build, release, note)

    def _check_prereqs(self, then_build: bool) -> None:
        if not self._version() or not self.query_one("#build-prefix", Input).value.strip():
            self.app.notify("Choose a version and an install folder first.", severity="warning")
            return
        self.query_one("#prereq-view", Static).update("Checking build prerequisites…")
        self._prereq_worker(self._mode(), self._prefix(), self._scratch(), then_build)

    def _show_prereqs(self, report: gb.PrerequisiteReport, then_build: bool,
                      release: gb.Release | None, note: str) -> None:
        self.prereqs = report
        table = Table(box=box.SIMPLE, expand=True, show_header=False, padding=(0, 1))
        table.add_column(width=2)
        table.add_column(style="cyan", no_wrap=True)
        table.add_column(ratio=1)
        for check in report.checks:
            table.add_row(Text("✓", style="green") if check.ok else Text("✗", style="bold red"), check.name, check.detail)
        apt = report.apt_command()
        footer = Text()
        if report.ready:
            footer.append("All prerequisites met.", style="green")
        elif apt:
            footer.append("Missing packages can be installed with:\n", style="yellow")
            footer.append(apt, style="bold")
        else:
            footer.append("Fix the items marked ✗, then check again.", style="yellow")
        self.query_one("#prereq-view", Static).update(Group(table, footer))
        self.query_one("#install-prereqs", Button).display = bool(apt)
        if not then_build or not report.ready:
            return
        if not release:
            self.query_one("#build-phase", Static).update(Text(note or "Release lookup failed.", style="red"))
            return
        self._confirm_build(report, release)

    def _confirm_build(self, report: gb.PrerequisiteReport, release: gb.Release) -> None:
        mode = report.mode
        plan = gb.BuildPlan(release=release, mode=mode, prefix=self._prefix(), cc=report.cc or "gcc",
                            cxx=report.cxx or "g++", nvcc=report.nvcc, jobs=report.jobs, scratch=self._scratch())
        lines = [
            f"Download GROMACS {release.version} from ftp.gromacs.org, check its MD5, and build it "
            f"{'with NVIDIA CUDA GPU support' if mode == 'gpu' else 'for CPU only'}.",
            "",
            f"Install folder:  {plan.prefix}",
            f"Build folder:    {plan.scratch} (deleted after success)",
            f"Compilers:       {Path(plan.cxx).name}" + (f" + {plan.nvcc}" if plan.nvcc else ""),
            f"Parallel jobs:   {plan.jobs}",
            "",
            "Runs as your user without sudo. Expect roughly "
            f"{'30–60' if mode == 'gpu' else '15–30'} minutes; you can keep using the other tabs. Continue?",
        ]

        def confirmed(ok: bool | None) -> None:
            if ok:
                self._start_build(plan)

        self.app.push_screen(ConfirmDialog("\n".join(lines)), confirmed)

    def _start_build(self, plan: gb.BuildPlan) -> None:
        log = self.query_one("#build-log", RichLog)
        log.clear()
        log.display = True
        self.query_one("#build-progress", ProgressBar).display = True
        self._set_build_controls(running=True)
        self.build_started = time.monotonic()
        self.compile_started = 0.0
        self.compile_samples = []
        self.builder = gb.GromacsBuilder(plan, self._queue_line, self._queue_progress)
        self._build_worker(self.builder)

    def _set_build_controls(self, running: bool) -> None:
        for widget_id in ("#start-build", "#check-prereqs", "#build-prefix", "#build-version", "#build-mode",
                          "#install-prereqs"):
            self.query_one(widget_id).disabled = running
        self.query_one("#start-build", Button).disabled = running or not self.can_build
        self.query_one("#cancel-build", Button).display = running

    def _queue_line(self, line: str) -> None:
        with self.lock:
            self.build_lines.append(line)

    def _queue_progress(self, phase: str, fraction: float | None) -> None:
        with self.lock:
            if phase == "Compile" and not self.compile_started:
                self.compile_started = time.monotonic()
            if phase == "Compile" and fraction is not None and (
                    not self.compile_samples or fraction > self.compile_samples[-1][1]):
                self.compile_samples.append((time.monotonic(), fraction))
            self.build_state = (phase, fraction)

    def _flush_build_output(self) -> None:
        if not self.builder:
            return
        with self.lock:
            lines = list(self.build_lines)
            self.build_lines.clear()
            phase, fraction = self.build_state
        if lines:
            self.query_one("#build-log", RichLog).write("\n".join(lines))
        if not phase:
            return
        bar = self.query_one("#build-progress", ProgressBar)
        if fraction is None:
            bar.update(total=None)
        else:
            bar.update(total=100, progress=fraction * 100)
        index = gb.PHASES.index(phase) + 1 if phase in gb.PHASES else 0
        text = Text(f"Step {index}/{len(gb.PHASES)} · {phase}", style="bold")
        if fraction is not None:
            text.append(f" · {fraction * 100:.0f}%")
        text.append(f" · elapsed {_duration(time.monotonic() - self.build_started)}", style="dim")
        if phase == "Compile":
            with self.lock:
                samples = list(self.compile_samples)
            remaining = estimate_remaining(samples, time.monotonic())
            if remaining is None:
                text.append(" · estimating time left…", style="dim")
            else:
                minutes = max(1, round(remaining / 60))
                text.append(f" · roughly {minutes} min left (GPU kernels near the end compile slower)", style="dim")
        self.query_one("#build-phase", Static).update(text)

    @work(thread=True, exclusive=True, group="gromacs-build")
    def _build_worker(self, builder: gb.GromacsBuilder) -> None:
        ok, message, gmx = builder.run()
        self.app.call_from_thread(self._finish_build, builder, ok, message, gmx)

    def _finish_build(self, builder: gb.GromacsBuilder, ok: bool, message: str, gmx: Path | None) -> None:
        self._flush_build_output()
        self.builder = None
        self._set_build_controls(running=False)
        self.query_one("#build-progress", ProgressBar).display = False
        phase = self.query_one("#build-phase", Static)
        if ok and gmx:
            save_gromacs_command((str(gmx),), builder.plan.release.version)
            self.query_one("#gromacs-command", Input).value = str(gmx)
            phase.update(Text(f"{message} Saved as the default GROMACS. "
                              f"Build log: {builder.plan.prefix / 'md-dashboard-build.log'}", style="green"))
            self.app.notify(f"GROMACS {builder.plan.release.version} is ready.")
            self.scan()
        else:
            phase.update(Text(message, style="red"))
            self.app.notify(message.splitlines()[0], severity="error")

    @work(exclusive=True, group="apt")
    async def _install_prereqs(self) -> None:
        command = self.prereqs.apt_command() if self.prereqs else None
        if not command:
            return
        script = (f"echo; echo '$ {command}'; {command}; status=$?; echo; "
                  "if [ $status -eq 0 ]; then echo 'Prerequisites installed.'; else echo \"Failed (exit $status).\"; fi; "
                  "read -r -p 'Press Enter to return to the dashboard… ' _")
        with self.app.suspend():
            subprocess.run(["bash", "-c", script], check=False)
        self._check_prereqs(then_build=False)

    # ----------------------------------------------------------------- events
    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        handlers = {
            "refresh-environment": self.scan,
            "install-all-packages": lambda: self._install(list(self.install_targets.values())),
            "create-venv": self._confirm_venv,
            "verify-gromacs": self._verify_command,
            "save-gromacs": self._save_command,
            "check-prereqs": lambda: self._check_prereqs(then_build=False),
            "start-build": lambda: self._check_prereqs(then_build=True),
            "cancel-build": self._cancel_build,
            "install-prereqs": self._confirm_prereq_install,
            "ff-install": self._confirm_ff_install,
        }
        if button_id in self.install_targets:
            self._install([self.install_targets[button_id]])
        elif button_id in handlers:
            handlers[button_id]()
        else:
            return
        event.stop()

    def _confirm_venv(self) -> None:
        def confirmed(ok: bool | None) -> None:
            if ok:
                self.query_one("#package-status", Static).update("Creating the project .venv…")
                self._venv_worker()
        self.app.push_screen(ConfirmDialog(
            "Create (or reuse) the project .venv and install requirements.txt into it? "
            "You then relaunch the dashboard with that Python."), confirmed)

    def _confirm_prereq_install(self) -> None:
        command = self.prereqs.apt_command() if self.prereqs else None
        if not command:
            return

        def confirmed(ok: bool | None) -> None:
            if ok:
                self._install_prereqs()
        self.app.push_screen(ConfirmDialog(
            f"Run this in the terminal? It needs your administrator (sudo) password:\n\n{command}\n\n"
            "The dashboard is hidden while it runs and returns when you press Enter."), confirmed)

    def _cancel_build(self) -> None:
        def confirmed(ok: bool | None) -> None:
            if ok and self.builder:
                self.builder.cancel()
                self.query_one("#build-phase", Static).update("Cancelling…")
        self.app.push_screen(ConfirmDialog("Stop the GROMACS build? Nothing is installed until it finishes."), confirmed)
