"""GROMACS-TUI tab: prepare and run a system one step at a time."""
from __future__ import annotations

import re
import time
from pathlib import Path

from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button, Checkbox, Input, OptionList, ProgressBar, RadioButton, RadioSet, RichLog, Select, Static, TextArea,
)
from textual.widgets.option_list import Option

import environment
import prep_pipeline as pp
from environment import gromacs_environment
from home_tab import parse_command
from ui_common import ConfirmDialog

STATUS_ICON = {
    "pending": ("○", "dim"), "running": ("▶", "bold yellow"), "done": ("✓", "bold green"),
    "failed": ("✗", "bold red"), "stopped": ("■", "yellow"), "stale": ("↺", "yellow"),
    "provided": ("⇢", "cyan"),
}
STATUS_WORD = {"stale": "re-run needed", "provided": "provided"}
CHECK_ICON = {"ok": ("✓", "green"), "warn": ("!", "yellow"), "fail": ("✗", "bold red"), "info": ("•", "cyan")}
START_LABELS = {"box": "Box (structure needs a box)", "solvate": "Solvate (structure has a box)",
                "ions": "Ions (already solvated)", "em": "Minimisation (complete system)"}
BUILD_NOTE = ("Edge = minimum protein–box distance · Max warns = grompp warnings allowed (keep 0) · "
              "Run on auto lets mdrun pick CPU/GPU")
READY_NOTE = ("The system's own MDP files set the protocol; edit them in the MDP panel. Max warns = grompp "
              "warnings allowed (keep 0) · Run on auto lets mdrun pick CPU/GPU")
SALT_OPTIONS = [(name, name) for name in pp.SALTS]
PROGRESS_LINE = re.compile(r"^\s*(imb F\s+\d+%\s+)?(pme/F[^s]*)?step \d+")


def _duration(seconds: float | None) -> str:
    from dashboard import format_duration
    return format_duration(seconds)


class GromacsPrepPane(Horizontal):
    """Box → solvate → ions → minimise → NVT → NPT → production, with checks after each step."""

    DEFAULT_CSS = """
    GromacsPrepPane { height: 1fr; }
    #prep-left { width: 2fr; padding-right: 1; }
    #prep-right { width: 3fr; min-width: 60; padding-left: 1; }
    .prep-card {
        height: auto;
        border: round ansi_blue;
        border-title-align: center;
        border-title-color: ansi_blue;
        padding: 0 1;
        margin-bottom: 1;
    }
    .prep-card Input, .prep-card Select { width: 100%; }
    .field-label { color: $text-muted; margin-top: 1; }
    .prep-actions { height: auto; margin-top: 1; }
    .prep-actions Button { margin-right: 1; }
    .status-line { height: auto; color: $text-muted; margin-top: 1; }
    .prep-grid {
        grid-size: 4;
        grid-columns: 11 1fr 13 1fr;
        grid-gutter: 0 1;
        height: auto;
        margin-top: 1;
    }
    .prep-grid > Static { padding-top: 1; color: $text-muted; }
    #prep-mode { width: 100%; height: auto; }
    #prep-prepared-fields, #prep-ready-fields { height: auto; display: none; }
    #prep-ready-structure-fields { height: auto; display: none; }
    #prep-fetch-fields, #prep-import-fields, #prep-get-fields { height: auto; display: none; }
    #prep-import-row { height: auto; }
    #prep-import-path { width: 1fr; }
    #prep-import-row Button { margin: 0 0 0 1; }
    #prep-import-status { height: auto; }
    #prep-found-fields { height: auto; display: none; }
    #prep-fetch-row { height: auto; }
    #prep-fetch-row Input { width: 1fr; }
    #prep-pdbid { max-width: 22; }
    #prep-fetch-row Button { margin: 0 0 0 1; }
    #prep-fetch-status { height: auto; }
    #prep-structure-fields, #prep-ff-fields, #prep-protocol-fields { height: auto; }
    #prep-detect { height: auto; margin-top: 1; }
    #prep-salts { height: auto; }
    .salt-row { height: auto; }
    #prep-salts Select { width: 1fr; }
    #prep-salts Input { width: 12; }
    .salt-row .unit { width: 3; padding: 1 0 0 1; color: $text-muted; }
    .salt-row Button { min-width: 5; width: 5; margin-left: 1; }
    .step-card:disabled { opacity: 60%; }
    #prep-ready { height: auto; }
    #prep-steps { height: auto; max-height: 16; }
    #prep-step-info, #prep-checks, #prep-progress-text { height: auto; margin-top: 1; }
    #prep-mdp-card { display: none; }
    #prep-mdp { height: 16; }
    #prep-bar { margin-top: 1; display: none; }
    #prep-log { height: 18; border: round $primary; margin-top: 1; }
    """

    def __init__(self) -> None:
        super().__init__(id="prep-pane")
        self.project: pp.Project | None = None
        self.selected = pp.STEP_KEYS[0]
        self.data_top: Path | None = None
        self.gmx: tuple[str, ...] = ()
        self.run_all = False
        self.log_offset = 0
        self.log_key = ""
        self.monitor = None
        self.monitor_key = ""
        self.step_signature = ""
        self.mdp_loaded_for = ""
        self.mdp_dirty = False
        self.checking: set[str] = set()
        self.ff_options: list[tuple[str, str]] = []
        self.water_options: list[tuple[str, str]] = []
        self.forcefield_dirs: dict[str, Path] = {}
        self.detected: pp.ReadyMade | None = None
        self.workdir: Path | None = None  # folder created/opened that has no project yet
        self.panel = ""  # "import" or "fetch": which way of adding files is open
        self.stop_requested: tuple[str, float] | None = None  # (step, time) of the last Stop press
        self.filling_structures = False

    # The project's steps: the fixed build steps, or a ready-made system's own stages.
    def _steps(self) -> tuple[pp.Step, ...]:
        if self.project:
            return self.project.steps
        if self.detected and self._mode() == "readymade":
            return pp.steps_from_stages(self.detected.stages)  # preview before the project exists
        return pp.STEPS

    def _keys(self) -> tuple[str, ...]:
        return tuple(step.key for step in self._steps())

    def _by_key(self) -> dict[str, pp.Step]:
        return {step.key: step for step in self._steps()}

    def _mode(self) -> str:
        if self.query_one("#prep-mode-ready", RadioButton).value:
            return "readymade"
        return "prepared" if self.query_one("#prep-mode-prepared", RadioButton).value else "pdb"

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with VerticalScroll(id="prep-left"):
            with Vertical(classes="prep-card", id="prep-card-folder") as card:
                card.border_title = "1 · Project folder"
                yield Static("Where everything for this simulation is kept: inputs, scripts, logs and outputs",
                             classes="field-label")
                yield Input(placeholder="/path/to/my_protein_md  or  D:\\md\\my_protein", id="prep-folder")
                with Horizontal(classes="prep-actions"):
                    yield Button("Create folder", id="prep-create", variant="success")
                    yield Button("Open", id="prep-open", variant="primary")
                    yield Button("Close", id="prep-close", disabled=True)
                    yield Button("Start over", id="prep-reset", variant="warning", disabled=True)
                yield Static("", id="prep-project-status", classes="status-line")
            with Vertical(classes="prep-card", id="prep-card-files") as card:
                card.border_title = "2 · Input files"
                with RadioSet(id="prep-mode"):
                    yield RadioButton("Protein structure (PDB → pdb2gmx)", id="prep-mode-pdb", value=True)
                    yield RadioButton("Prepared system (structure + topology)", id="prep-mode-prepared")
                    yield RadioButton("Ready-made system folder (CHARMM-GUI: CHARMM36 or Amber)", id="prep-mode-ready")
                yield Static("", id="prep-mode-hint", classes="status-line")
                with Vertical(id="prep-ready-fields"):
                    yield Static("Input folder: a CHARMM-GUI download (or its gromacs/ folder), or a folder with "
                                 "box_mixed.gro, system.top, em/npt_eq/npt_prod.mdp. It is copied into the project "
                                 "folder above (the output folder); the original is not changed.",
                                 classes="field-label")
                    yield Input(placeholder="/path/to/charmm-gui-1234567/gromacs", id="prep-source")
                    with Vertical(id="prep-ready-structure-fields"):
                        yield Static("Structure (the folder holds several)", classes="field-label")
                        yield Select([], id="prep-ready-structure", prompt="Choose the starting structure")
                    yield Static("", id="prep-detect")
                with Vertical(id="prep-structure-fields"):
                    yield Static("Structure file (.pdb or .gro)", classes="field-label")
                    yield Input(placeholder="/path/to/protein.pdb", id="prep-structure")
                    with Vertical(id="prep-found-fields"):
                        yield Static("Structures found in the project folder", classes="field-label")
                        yield Select([], id="prep-found", prompt="Choose a structure")
                    with Vertical(id="prep-get-fields"):
                        yield Static("Add files to the project folder", classes="field-label")
                        with Horizontal(classes="prep-actions"):
                            yield Button("Import", id="prep-import-show")
                            yield Button("Fetch PDB", id="prep-fetch-show")
                    with Vertical(id="prep-import-fields"):
                        yield Static("Import: path of a structure file, or of a folder (e.g. structure + topology "
                                     "+ .itp files). It is copied into the project folder.", classes="field-label")
                        with Horizontal(id="prep-import-row"):
                            yield Input(placeholder="/path/to/protein.pdb  or  D:\\data\\system", id="prep-import-path")
                            yield Button("Import", id="prep-import", variant="primary")
                        yield Static("", id="prep-import-status")
                    with Vertical(id="prep-fetch-fields"):
                        yield Static("Fetch from the Protein Data Bank (saved in <project folder>/downloads)",
                                     classes="field-label")
                        with Horizontal(id="prep-fetch-row"):
                            yield Input(placeholder="PDB ID, e.g. 1L2Y", id="prep-pdbid")
                            yield Input(placeholder="chains, e.g. A,B (optional)", id="prep-chains")
                            yield Button("Fetch", id="prep-fetch", variant="primary")
                        yield Checkbox("Protein only: model 1, altloc A, MSE→MET, drop waters/ligands/ions",
                                       value=True, id="prep-clean")
                        yield Checkbox("Rebuild missing atoms and internal loops (PDBFixer)", value=True,
                                       id="prep-fix")
                        yield Static("", id="prep-fetch-status")
                with Vertical(id="prep-prepared-fields"):
                    yield Static("Topology (.top); files it #includes beside it are copied too", classes="field-label")
                    yield Input(placeholder="/path/to/topol.top", id="prep-topology")
                    yield Static("Start at", classes="field-label")
                    yield Select([(label, key) for key, label in START_LABELS.items()], id="prep-start",
                                 value="box", allow_blank=False)
                with Horizontal(classes="prep-actions"):
                    yield Button("Create project", id="prep-setup", variant="success", disabled=True)
                yield Static("", id="prep-setup-status", classes="status-line")
            with Vertical(classes="prep-card step-card", id="prep-card-ff") as card:
                card.border_title = "3 · Force field"
                with Vertical(id="prep-ff-fields"):
                    yield Static("Force field", classes="field-label")
                    yield Select([], id="prep-ff", prompt="Looking for force fields…")
                    yield Static("Water model", classes="field-label")
                    yield Select([], id="prep-water", prompt="Choose a force field first")
                    yield Checkbox("Ignore hydrogens in the PDB and rebuild them (-ignh)", value=True,
                                   id="prep-ignh")
            with Vertical(classes="prep-card step-card", id="prep-card-solvent") as card:
                card.border_title = "4 · Box, solvent and ions"
                with Grid(classes="prep-grid"):
                    yield Static("Box")
                    yield Select([(b, b) for b in ("dodecahedron", "cubic", "octahedron", "triclinic")],
                                 value="dodecahedron", allow_blank=False, id="prep-boxtype")
                    yield Static("Edge (nm)")
                    yield Input("1.0", id="prep-boxd")
                    yield Static("Water name")
                    yield Input("SOL", id="prep-solgroup",
                                tooltip="Molecule name of the water in topol.top, which genion replaces with "
                                        "ions: SOL for most force fields, TIP3 for CHARMM36. Not the water "
                                        "model. If it is wrong, the name solvate wrote is used.")
                yield Static("Salts (the first one also neutralises the net charge)", classes="field-label")
                with Vertical(id="prep-salts"):
                    with Horizontal(classes="salt-row"):
                        yield Select(SALT_OPTIONS, value="NaCl", allow_blank=False, id="prep-salt")
                        yield Input("0.15", id="prep-conc")
                        yield Static("M", classes="unit")
                with Horizontal(classes="prep-actions"):
                    yield Button("+ Add salt", id="prep-add-salt")
                yield Checkbox("Neutralise the net charge with counter-ions", value=True, id="prep-neutral")
            with Vertical(classes="prep-card step-card", id="prep-card-params") as card:
                card.border_title = "5 · Simulation parameters"
                with Vertical(id="prep-protocol-fields"):
                    with Grid(classes="prep-grid"):
                        yield Static("Temp (K)")
                        yield Input("300", id="prep-temp")
                        yield Static("Pressure (bar)")
                        yield Input("1.0", id="prep-press")
                        yield Static("NVT (ps)")
                        yield Input("100", id="prep-nvt")
                        yield Static("NPT (ps)")
                        yield Input("100", id="prep-npt")
                        yield Static("Prod. (ns)")
                        yield Input("10", id="prep-md")
                        yield Static("dt (fs)")
                        yield Input("2", id="prep-dt")
                with Grid(classes="prep-grid", id="prep-run-grid"):
                    yield Static("Run on")
                    yield Select([("auto", "auto"), ("GPU", "gpu"), ("CPU", "cpu")],
                                 value="auto", allow_blank=False, id="prep-device")
                    yield Static("Max warns")
                    yield Input("0", id="prep-maxwarn")
                    yield Static("CPU threads")
                    yield Input("auto", id="prep-threads",
                                tooltip="auto: mdrun decides. 8: one rank with 8 threads. 2x8: 2 thread-MPI ranks "
                                        "with 8 threads each. The Home benchmark finds the best value.")
                yield Static("", id="prep-threads-hint", classes="status-line")
                yield Static(BUILD_NOTE, classes="status-line", id="prep-settings-note")
            with Vertical(classes="prep-card step-card", id="prep-card-save") as card:
                card.border_title = "6 · Save"
                yield Static("Saves the settings above and writes the MDP files; the steps on the right can "
                             "then run.", classes="status-line")
                with Horizontal(classes="prep-actions"):
                    yield Button("Save settings and write MDP files", id="prep-save", variant="success",
                                 disabled=True)
                yield Static("", id="prep-settings-status", classes="status-line")
        with VerticalScroll(id="prep-right"):
            with Vertical(classes="prep-card", id="prep-ready-card") as card:
                card.border_title = "Status"
                yield Static("", id="prep-ready")
            with Vertical(classes="prep-card") as card:
                card.border_title = "Steps"
                yield OptionList(id="prep-steps")
                with Horizontal(classes="prep-actions"):
                    yield Button("Run step", id="prep-run", variant="success", disabled=True)
                    yield Button("Run all to the end", id="prep-run-all", variant="primary", disabled=True)
                    yield Button("Stop", id="prep-stop", variant="error", disabled=True)
                    yield Button("Continue from checkpoint", id="prep-continue", disabled=True)
                yield Static("Create or open a project to begin.", id="prep-step-info")
                yield Static("", id="prep-progress-text")
                yield ProgressBar(total=100, id="prep-bar", show_eta=False)
                yield Static("", id="prep-checks")
            with Vertical(classes="prep-card", id="prep-mdp-card") as card:
                card.border_title = "MDP parameters"
                yield TextArea("", id="prep-mdp", language=None, show_line_numbers=True)
                with Horizontal(classes="prep-actions"):
                    yield Button("Save MDP", id="prep-mdp-save")
                yield Static("", id="prep-mdp-status", classes="status-line")
            with Vertical(classes="prep-card") as card:
                card.border_title = "Step log"
                yield RichLog(id="prep-log", max_lines=3000, wrap=False, markup=False)

    def on_mount(self) -> None:
        self._render_steps(force=True)  # every session starts blank: create or open a project folder
        self._set_stage()
        self.load_forcefields()
        self._check_pdbfixer()
        self.set_interval(1.0, self._poll)

    def _check_pdbfixer(self) -> None:
        fix = self.query_one("#prep-fix", Checkbox)
        import importlib
        importlib.invalidate_caches()  # notice an install done on the Home tab meanwhile
        if pp.pdbfixer_available():
            fix.disabled, fix.label = False, "Rebuild missing atoms and internal loops (PDBFixer)"
        else:
            fix.value, fix.disabled = False, True
            fix.label = "Rebuild missing atoms (needs PDBFixer: install it on the Home tab)"

    def _toggle_panel(self, name: str) -> None:
        self.panel = "" if self.panel == name else name
        self._mode_changed()
        focus = {"import": "#prep-import-path", "fetch": "#prep-pdbid"}.get(self.panel)
        if focus:
            self.query_one(focus, Input).focus()

    @on(Input.Submitted, "#prep-import-path")
    def _import(self) -> None:
        raw = self.query_one("#prep-import-path", Input).value.strip()
        if not self.workdir or not raw:
            self.app.notify("Enter the path of a file or folder to import.", severity="warning")
            return
        source = pp.user_path(raw)
        if not source.exists():
            self.query_one("#prep-import-status", Static).update(Text(f"{source} does not exist.", style="red"))
            return
        self.query_one("#prep-import", Button).disabled = True
        self.query_one("#prep-import-status", Static).update(Text(f"Copying {source.name}…", style="dim"))
        self._import_worker(source, self.workdir)

    @work(thread=True, exclusive=True, group="prep-import")
    def _import_worker(self, source: Path, folder: Path) -> None:
        try:
            outcome: tuple | str = pp.import_into(source, folder)
        except (OSError, ValueError) as error:
            outcome = str(error)
        self.app.call_from_thread(self._imported, outcome)

    def _imported(self, outcome) -> None:
        self.query_one("#prep-import", Button).disabled = False
        status = self.query_one("#prep-import-status", Static)
        if isinstance(outcome, str):
            status.update(Text(outcome, style="red"))
            return
        target, structures, topologies = outcome
        text = Text(f"✓ Copied to {target}", style="green")
        if topologies and self._mode() == "prepared":
            self.query_one("#prep-topology", Input).value = str(topologies[0])
            text.append(f"\nTopology set to {topologies[0].name}.", style="dim")
        if len(structures) == 1:
            self.query_one("#prep-structure", Input).value = str(structures[0])
            self.query_one("#prep-found-fields").display = False
            text.append(f"\nStructure set to {structures[0].name}. Check it, then press Create project (card 2).", style="dim")
        elif structures:
            self.query_one("#prep-found", Select).set_options(
                [(str(p.relative_to(self.workdir)), str(p)) for p in structures])
            self.query_one("#prep-found-fields").display = True
            text.append(f"\n{len(structures)} structures: choose one under Structure.", style="yellow")
        else:
            text.append("\nNo .pdb or .gro file in what was imported.", style="yellow")
        if topologies and len(topologies) > 1 and self._mode() == "prepared":
            text.append(f"\n{len(topologies)} .top files; check Topology.", style="yellow")
        status.update(text)

    def _fetch(self) -> None:
        folder = self.workdir or self._folder()
        if not folder:
            self.app.notify("Enter the project folder first; the download is saved in its downloads/ folder.",
                            severity="warning")
            return
        pdb_id = self.query_one("#prep-pdbid", Input).value.strip()
        if not pdb_id:
            self.app.notify("Enter a PDB ID, e.g. 1L2Y.", severity="warning")
            return
        self._check_pdbfixer()
        chains = [c for c in re.split(r"[,\s]+", self.query_one("#prep-chains", Input).value) if c]
        self.query_one("#prep-fetch", Button).disabled = True
        self.query_one("#prep-setup", Button).disabled = True  # until the download is in
        self.query_one("#prep-fetch-status", Static).update(Text(f"Downloading {pdb_id.upper()} from RCSB…",
                                                                  style="dim"))
        self._fetch_worker(pdb_id, folder / "downloads", self.query_one("#prep-clean", Checkbox).value,
                           chains, self.query_one("#prep-fix", Checkbox).value)

    @work(thread=True, exclusive=True, group="prep-fetch")
    def _fetch_worker(self, pdb_id: str, destination: Path, clean: bool, chains: list[str], fix: bool) -> None:
        try:
            result = pp.fetch_pdb(pdb_id, destination, protein_only=clean, chains=chains)
            notes = list(result.notes)
            path = result.path
            if fix:
                path, fixed = pp.repair_pdb(path)
                notes += fixed
            outcome: tuple | str = (result, path, notes)
        except Exception as error:  # network, parsing or PDBFixer problems are shown, not raised
            outcome = str(error)
        self.app.call_from_thread(self._fetched, outcome)

    def _fetched(self, outcome) -> None:
        self.query_one("#prep-fetch", Button).disabled = False
        self.query_one("#prep-setup", Button).disabled = not self.workdir or bool(self.project)
        status = self.query_one("#prep-fetch-status", Static)
        if isinstance(outcome, str):
            status.update(Text(outcome, style="red"))
            return
        result, path, notes = outcome
        self.query_one("#prep-structure", Input).value = str(path)
        text = Text()
        text.append(f"✓ {result.raw.stem}", style="bold green")
        if result.title:
            text.append(f" · {result.title}", style="green")
        details = [d for d in (result.method.title() if result.method else "",
                               f"{result.resolution:.2f} Å" if result.resolution else "",
                               "chains " + ", ".join(result.chains) if result.chains else "") if d]
        if details:
            text.append("\n" + " · ".join(details), style="dim")
        if result.removed:
            text.append("\nRemoved: " + ", ".join(f"{n} {name}" for name, n in sorted(result.removed.items())),
                        style="dim")
        for note in notes:
            text.append("\n" + note, style="yellow" if note.startswith("Contains") else "dim")
        text.append(f"\nStructure set to {path.name}. Check it, then press Create project.", style="dim")
        status.update(text)

    # ------------------------------------------------------------- gmx and FFs
    def _current_gmx(self) -> tuple[str, ...]:
        """The GROMACS chosen on the Home tab; until Home has loaded, the saved default."""
        try:
            text = self.app.query_one("#gromacs-command", Input).value
        except Exception:
            text = ""
        command = parse_command(text)
        if command and command != ("gmx",):
            return command
        saved = environment.load_settings().get("gromacs_command")
        if isinstance(saved, list) and saved and all(isinstance(part, str) for part in saved):
            return tuple(saved)
        return command or ("gmx",)

    @work(thread=True, exclusive=True, group="prep-ff")
    def load_forcefields(self) -> None:
        gmx = self._current_gmx()
        self.loading_gmx = gmx
        top = pp.gromacs_data_top(gmx, gromacs_environment(gmx))
        project_root = self.project.root if self.project else None
        forcefields = pp.list_forcefields(top, project_root)
        self.app.call_from_thread(self._apply_forcefields, gmx, top, forcefields)

    def _apply_forcefields(self, gmx, top, forcefields) -> None:
        self.gmx, self.data_top = gmx, top
        self.forcefield_dirs = dict(forcefields)
        select = self.query_one("#prep-ff", Select)
        if not forcefields:
            select.set_options([])
            self.query_one("#prep-project-status", Static).update(
                Text("No force fields found: check the GROMACS command on the Home tab.", style="red"))
            return
        current = self.project.settings.forcefield if self.project else ""
        options = [(f"{name}{'  (project folder)' if top is None or folder.parent != top else ''}", name)
                   for name, folder in forcefields]
        if current and current not in self.forcefield_dirs:
            options.append((f"{current} (from topology)", current))
        self.ff_options = options
        select.set_options(options)
        select.value = current or ("amber99sb-ildn" if "amber99sb-ildn" in self.forcefield_dirs else forcefields[0][0])
        self._refresh_info()

    @on(Select.Changed, "#prep-ff")
    def _ff_changed(self, event: Select.Changed) -> None:
        if not isinstance(event.value, str):
            return
        folder = self.forcefield_dirs.get(event.value)
        models = pp.water_models(folder) if folder else []
        select = self.query_one("#prep-water", Select)
        if models:
            options = [(f"{name} — {desc}", name) for name, desc, _ in models]
        else:
            options = [(name, name) for name in ("tip3p", "spc", "spce", "tip4p", "opc")]
        self.water_options = options
        select.set_options(options)
        wanted = self.project.settings.water if self.project and self.project.settings.forcefield == event.value \
            else getattr(self, "pending_water", "")
        recommended = next((name for name, _, rec in models if rec), options[0][1])
        names = [value for _, value in options]
        select.value = wanted if wanted in names else recommended

    @on(RadioSet.Changed, "#prep-mode")
    def _mode_changed(self) -> None:
        mode = self._mode()
        ready = mode == "readymade"
        self.query_one("#prep-prepared-fields").display = mode == "prepared"
        self.query_one("#prep-ignh").display = mode == "pdb"
        getting = bool(self.workdir) and not self.project and not ready
        self.query_one("#prep-get-fields").display = getting
        self.query_one("#prep-fetch-show").display = mode == "pdb"
        if not getting:
            self.panel = ""
        elif mode != "pdb" and self.panel == "fetch":
            self.panel = ""
        self.query_one("#prep-import-fields").display = self.panel == "import"
        self.query_one("#prep-fetch-fields").display = self.panel == "fetch"
        self.query_one("#prep-ready-fields").display = ready
        for widget_id in ("#prep-structure-fields", "#prep-card-ff", "#prep-card-solvent", "#prep-protocol-fields"):
            self.query_one(widget_id).display = not ready
        self.query_one("#prep-card-params").border_title = "3 · Run settings" if ready else "5 · Simulation parameters"
        self.query_one("#prep-card-save").border_title = "4 · Save" if ready else "6 · Save"
        self.query_one("#prep-save", Button).label = "Save run settings" if ready else \
            "Save settings and write MDP files"
        self.query_one("#prep-settings-note", Static).update(READY_NOTE if ready else BUILD_NOTE)
        self._set_stage()
        if not self.project:
            self._preview_steps()

    def _benchmark_threads(self) -> dict:
        saved = environment.load_settings().get("mdrun_threads")
        return saved if isinstance(saved, dict) else {}

    def _suggest_threads(self, fill: bool = False) -> None:
        """Show (and for a new set-up, fill in) the CPU threads the Home benchmark found best."""
        rec = self._benchmark_threads()
        hint = self.query_one("#prep-threads-hint", Static)
        if not rec:
            hint.update(Text("CPU threads: run the benchmark on the Home tab to find the best value.", style="dim"))
            return
        device = str(self.query_one("#prep-device", Select).value)
        choice = rec.get("cpu") if device == "cpu" else rec.get("gpu") or rec.get("cpu")
        parts = [f"{k.upper()} {v['setting']} ({v['ns_per_day']} ns/day)" for k, v in rec.items()]
        hint.update(Text("Benchmark suggests " + ", ".join(parts) + ".", style="dim"))
        threads = self.query_one("#prep-threads", Input)
        if fill and choice and not (self.project and self.project.settings.configured):
            threads.value = choice["setting"]

    @on(Select.Changed, "#prep-device")
    def _device_changed(self) -> None:
        # only fill in the benchmark's value where the user has not typed one
        self._suggest_threads(fill=self.query_one("#prep-threads", Input).value.strip() in ("", "auto"))

    def _set_stage(self) -> None:
        """Unlock the cards in order: folder → input files → settings (only once the project exists)."""
        project, folder_open = self.project, bool(self.workdir or self.project)
        # What to start from can be chosen at any time; the file fields wait for a project folder.
        card = self.query_one("#prep-card-files")
        card.disabled = False
        for child in card.children:
            if child.id not in ("prep-mode", "prep-mode-hint"):
                child.disabled = not folder_open
        hint = ("Fixed for this project. To start from something else, Close it or Start over (card 1)."
                if project else "" if folder_open else
                "Choose what you start from, then create or open a project folder (card 1) to add the files.")
        self.query_one("#prep-mode-hint", Static).update(Text(hint, style="dim"))
        self.query_one("#prep-setup", Button).disabled = not self.workdir or bool(project)
        for card in ("#prep-card-ff", "#prep-card-solvent", "#prep-card-params", "#prep-card-save"):
            self.query_one(card).disabled = not project
        self._suggest_threads(fill=bool(project) and not project.settings.configured
                              and self.query_one("#prep-threads", Input).value.strip() in ("", "auto"))
        self.query_one("#prep-save", Button).disabled = not project
        self._update_ready()

    def _update_ready(self) -> None:
        """Right-hand Status card: what is left to do, or that the simulation is ready to run."""
        project = self.project
        configured = bool(project and project.settings.configured)
        ready_made = bool(project and project.settings.mode == "readymade")
        text = Text()
        tick = lambda done, label: text.append(("  ✓ " if done else "  ○ ") + label + "\n",  # noqa: E731
                                               style="green" if done else "dim")
        tick(bool(self.workdir or project), "1 Project folder created or opened")
        tick(bool(project), "2 Input files added and project created")
        tick(configured, "3–6 Run settings saved" if ready_made else
             "3–6 Force field, solvent, ions and parameters saved (MDP files written)")
        if not configured:
            text.append("\n○ NOT READY YET", style="bold yellow")
            nxt = ("Create or open a project folder (card 1)." if not (self.workdir or project) else
                   "Import or fetch a structure, then press Create project (card 2)." if not project else
                   ("Check card 3 (Run settings), then press Save (card 4)." if ready_made else
                    "Check cards 3–5, then press Save (card 6)."))
            text.append(f" · next: {nxt}", style="yellow")
        else:
            running = project.running_step()
            failed = next((k for k in project.step_keys if project.display_status(k) == "failed"), None)
            remaining = [k for k in project.step_keys if project.display_status(k) not in ("done", "provided")]
            titles = project.step_by_key
            if running:
                text.append(f"\n▶ RUNNING: {titles[running].title}", style="bold yellow")
                if self.run_all:
                    text.append(" · Run all is on: the next steps follow automatically.", style="yellow")
            elif failed:
                text.append(f"\n✗ {titles[failed].title.upper()} FAILED", style="bold red")
                text.append(" · read its log and checks below, fix, then Re-run step.", style="red")
            elif not remaining:
                text.append("\n✓ ALL STEPS DONE", style="bold green")
            else:
                text.append("\n● READY TO RUN", style="bold green")
                text.append(f" · {len(remaining)} step(s) left, next: {titles[remaining[0]].title}. "
                            "Use Run step for one at a time, or Run all to the end.", style="green")
        self.query_one("#prep-ready", Static).update(text)
        card = self.query_one("#prep-ready-card")
        card.styles.border = ("round", "green" if configured and not (project and any(
            project.display_status(k) == "failed" for k in project.step_keys)) else "ansi_blue")

    def _preview_steps(self) -> None:
        self._render_steps(force=True)
        self._select(self._keys()[0])

    @on(Input.Changed, "#prep-source")
    def _source_changed(self, event: Input.Changed) -> None:
        if self.project:  # an open project shows what it was created from
            return
        raw = event.value.strip()
        if self.detected:
            self.detected = None
            self._preview_steps()
        self.query_one("#prep-ready-structure-fields").display = False
        if not raw:
            self.query_one("#prep-detect", Static).update("")
            return
        self._detect_worker(pp.user_path(raw))

    @on(Select.Changed, "#prep-ready-structure")
    def _ready_structure_changed(self, event: Select.Changed) -> None:
        if self.filling_structures or self.project or not isinstance(event.value, str):
            return
        if self.detected and event.value != self.detected.structure.name:
            self._detect_worker(self.detected.folder, event.value)

    @work(thread=True, exclusive=True, group="prep-detect")
    def _detect_worker(self, folder: Path, structure: str | None = None) -> None:
        try:
            result: pp.ReadyMade | str = pp.detect_ready_made(folder, structure)
        except (OSError, ValueError) as error:
            result = str(error)
        self.app.call_from_thread(self._show_detection, result)

    def _show_detection(self, result: "pp.ReadyMade | str") -> None:
        widget = self.query_one("#prep-detect", Static)
        source = self.query_one("#prep-source", Input).value.strip()
        if self.project or not source or self._mode() != "readymade":
            return  # the inputs changed (Start over, Close, another mode) while detecting
        if isinstance(result, str):
            self.detected = None
            widget.update(Text(result, style="yellow"))
            return
        self.detected = result
        self._preview_steps()
        fields = self.query_one("#prep-ready-structure-fields")
        fields.display = len(result.candidates) > 1
        if len(result.candidates) > 1:
            self.filling_structures = True
            try:
                select = self.query_one("#prep-ready-structure", Select)
                select.set_options([(f"{name}" + (f"  ({atoms:,} atoms)" if atoms else "")
                                     + ("  ✓ matches topol.top" if atoms and atoms == result.expected_atoms else ""),
                                     name) for name, atoms in result.candidates])
                select.value = result.structure.name
            finally:
                self.call_after_refresh(setattr, self, "filling_structures", False)
        widget.update(self._system_summary(result.layout, result.forcefield, result.structure.name, result.atoms,
                                           result.index is not None, result.stages, result.notes))

    @staticmethod
    def _system_summary(layout: str, forcefield: str, structure: str, atoms: int | None, index: bool,
                        stages: list[dict], notes: list[str]) -> Text:
        text = Text()
        text.append(f"✓ {layout} system", style="bold green")
        text.append(f" · {forcefield}\n", style="green")
        text.append(f"{structure}" + (f", {atoms:,} atoms" if atoms else "") + " · topol.top"
                    + (" · index.ndx" if index else "") + "\n", style="dim")
        for number, stage in enumerate(stages, 1):
            text.append(f"  {number}. {stage['title']:<18}", style="bold")
            text.append(f"{stage['tool']}\n", style="cyan")
        for note in notes:
            text.append(note + "\n", style="dim")
        return text

    @on(Input.Changed, "#prep-topology")
    def _topology_changed(self, event: Input.Changed) -> None:
        path = pp.user_path(event.value)
        if not path.is_file():
            return
        forcefield, water = pp.detect_from_topology(path)
        select = self.query_one("#prep-ff", Select)
        if forcefield:
            if forcefield not in [value for _, value in self.ff_options]:
                self.ff_options = [*self.ff_options, (f"{forcefield} (from topology)", forcefield)]
                select.set_options(self.ff_options)
            select.value = forcefield
        if water:
            self.pending_water = water
            if water in [value for _, value in self.water_options]:
                self.query_one("#prep-water", Select).value = water

    # --------------------------------------------------------------- settings
    def _number(self, widget_id: str, label: str, cast=float, minimum: float | None = None) -> float:
        raw = self.query_one(widget_id, Input).value.strip()
        try:
            value = cast(raw)
        except ValueError:
            raise ValueError(f"{label}: '{raw}' is not a number.") from None
        if minimum is not None and value < minimum:
            raise ValueError(f"{label} must be at least {minimum:g}.")
        return value

    def _form_settings(self, base: pp.Settings | None = None, require_forcefield: bool = True) -> pp.Settings:
        s = pp.Settings(**vars(base)) if base else pp.Settings()
        if base is None:
            s.mode = self._mode()
            for attr, widget_id in (("structure", "#prep-structure"), ("topology", "#prep-topology")):
                raw = self.query_one(widget_id, Input).value.strip()
                setattr(s, attr, str(pp.user_path(raw)) if raw else "")
            s.start_at = str(self.query_one("#prep-start", Select).value)
            s.source = str(pp.user_path(self.query_one("#prep-source", Input).value)) \
                if self.query_one("#prep-source", Input).value.strip() else ""
            if s.mode == "readymade" and self.detected:
                s.structure = str(self.detected.structure)
        s.device = str(self.query_one("#prep-device", Select).value)
        s.maxwarn = int(self._number("#prep-maxwarn", "Allowed warnings", cast=int, minimum=0))
        s.threads = self.query_one("#prep-threads", Input).value.strip() or "auto"
        pp.thread_flags(s.threads)  # raises ValueError with a readable message
        if s.mode == "readymade":
            return s  # the system's own MDPs and force field are used
        forcefield = self.query_one("#prep-ff", Select).value
        water = self.query_one("#prep-water", Select).value
        if require_forcefield and (not isinstance(forcefield, str) or not forcefield):
            raise ValueError("Choose a force field.")
        if require_forcefield and (not isinstance(water, str) or not water):
            raise ValueError("Choose a water model.")
        if isinstance(forcefield, str) and forcefield:
            s.forcefield, s.family = forcefield, pp.forcefield_family(forcefield)
        if isinstance(water, str) and water:
            s.water = water
        s.ignh = self.query_one("#prep-ignh", Checkbox).value
        s.box_type = str(self.query_one("#prep-boxtype", Select).value)
        s.box_distance = self._number("#prep-boxd", "Edge distance", minimum=0.5)
        s.salt = str(self.query_one("#prep-salt", Select).value)
        s.concentration = self._number("#prep-conc", "Concentration", minimum=0)
        s.extra_salts = self._extra_salts()
        names = [s.salt] + [name for name, _ in s.extra_salts]
        if len(set(names)) != len(names):
            raise ValueError("List each salt once.")
        s.neutralize = self.query_one("#prep-neutral", Checkbox).value
        s.temperature = self._number("#prep-temp", "Temperature", minimum=1)
        s.pressure = self._number("#prep-press", "Pressure", minimum=0)
        s.nvt_ps = self._number("#prep-nvt", "NVT length", minimum=0)
        s.npt_ps = self._number("#prep-npt", "NPT length", minimum=0)
        s.md_ns = self._number("#prep-md", "Production length", minimum=0)
        s.dt_fs = self._number("#prep-dt", "Time step", minimum=0.1)
        if s.dt_fs > 2.0:
            raise ValueError("Time steps above 2 fs need hydrogen mass repartitioning; edit the MDP by hand.")
        s.solvent_group = self.query_one("#prep-solgroup", Input).value.strip() or "SOL"
        return s

    def _fill_form(self, s: pp.Settings) -> None:
        button = {"prepared": "#prep-mode-prepared", "readymade": "#prep-mode-ready"}.get(s.mode, "#prep-mode-pdb")
        self.query_one(button, RadioButton).value = True
        self.query_one("#prep-source", Input).value = s.source
        if s.mode == "readymade":
            self.query_one("#prep-detect", Static).update(self._system_summary(
                s.layout, s.forcefield, Path(s.structure).name, None, bool(s.index), s.stages,
                [f"Copied from {s.source}"]))
        self.query_one("#prep-structure", Input).value = s.structure
        self.query_one("#prep-topology", Input).value = s.topology
        self.query_one("#prep-start", Select).value = s.start_at if s.start_at in START_LABELS else "box"
        self.query_one("#prep-ignh", Checkbox).value = s.ignh
        self.query_one("#prep-boxtype", Select).value = s.box_type
        self.query_one("#prep-salt", Select).value = s.salt
        for row in self.query(".extra-salt"):
            row.remove()
        for name, molar in s.extra_salts:
            self._add_salt_row(name, float(molar))
        self.query_one("#prep-neutral", Checkbox).value = s.neutralize
        self.query_one("#prep-device", Select).value = s.device
        self.query_one("#prep-threads", Input).value = s.threads
        for widget_id, value in (("#prep-boxd", s.box_distance), ("#prep-conc", s.concentration),
                                 ("#prep-temp", s.temperature), ("#prep-press", s.pressure),
                                 ("#prep-nvt", s.nvt_ps), ("#prep-npt", s.npt_ps), ("#prep-md", s.md_ns),
                                 ("#prep-dt", s.dt_fs), ("#prep-maxwarn", s.maxwarn)):
            self.query_one(widget_id, Input).value = f"{value:g}" if isinstance(value, float) else str(value)
        self.query_one("#prep-solgroup", Input).value = s.solvent_group
        self._lock_inputs(True)
        for widget_id in ("#prep-get-fields", "#prep-import-fields", "#prep-fetch-fields"):
            self.query_one(widget_id).display = False

    LOCKED_INPUTS = ("#prep-mode", "#prep-structure", "#prep-topology", "#prep-start", "#prep-source",
                     "#prep-ready-structure")

    def _lock_inputs(self, locked: bool) -> None:
        """While a project is open its starting point is fixed; Close or Start over unlocks it."""
        for widget_id in self.LOCKED_INPUTS:
            self.query_one(widget_id).disabled = locked

    # ---------------------------------------------------------------- project
    def _folder(self) -> Path | None:
        raw = self.query_one("#prep-folder", Input).value.strip()
        return pp.user_path(raw) if raw else None

    @on(Input.Submitted, "#prep-folder")
    def _folder_submitted(self) -> None:
        if folder := self._folder():
            self._open_project(folder)

    @on(Select.Changed, "#prep-found")
    def _found_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and not self.project:
            self.query_one("#prep-structure", Input).value = event.value

    def _show_found(self, folder: Path) -> str:
        """Look for structures in a folder without a project; fill in Structure or offer a choice.
        Returns a status line."""
        found = pp.find_structures(folder)
        fields = self.query_one("#prep-found-fields")
        fields.display = len(found) > 1
        if pp.looks_ready_made(folder):
            return (f"{folder.name} looks like a CHARMM-GUI system. To run it, choose 'Ready-made system "
                    "folder' and enter it as the source; the project itself needs a separate folder.")
        if not found:
            return "No .pdb or .gro file here yet: add one with Import or Fetch PDB (under Starting point)."
        if self._mode() == "readymade":
            self.query_one("#prep-mode-pdb", RadioButton).value = True
        if len(found) == 1:
            self.query_one("#prep-structure", Input).value = str(found[0])
            return f"Found {found[0].name}; it is set as the structure. Press Create project (card 2)."
        self.query_one("#prep-found", Select).set_options([(str(p.relative_to(folder)), str(p)) for p in found])
        return f"Found {len(found)} structures: choose one under Structure, then press Create project (card 2)."

    def _use_workdir(self, folder: Path, created: bool) -> None:
        """A folder is open but has no project yet: the form is unlocked and Create sets it up."""
        self.workdir = folder
        self._mode_changed()
        self.query_one("#prep-close", Button).disabled = False
        status = Text(("Created " if created else "Opened ") + str(folder), style="green")
        status.append("\n" + self._show_found(folder), style="yellow")
        self.query_one("#prep-project-status", Static).update(status)

    def _clear_inputs(self) -> None:
        """Blank every path and fetch field and return to the default starting point."""
        for widget_id in ("#prep-structure", "#prep-topology", "#prep-source", "#prep-pdbid", "#prep-chains",
                          "#prep-import-path"):
            self.query_one(widget_id, Input).value = ""
        self.panel = ""
        for widget_id in ("#prep-fetch-status", "#prep-detect", "#prep-import-status"):
            self.query_one(widget_id, Static).update("")
        self.query_one("#prep-found-fields").display = False
        self.query_one("#prep-ready-structure-fields").display = False
        self.detected = None
        self.query_one("#prep-mode-pdb", RadioButton).value = True
        for row in self.query(".extra-salt"):
            row.remove()
        self.query_one("#prep-salt", Select).value = "NaCl"
        self.query_one("#prep-conc", Input).value = "0.15"
        self.query_one("#prep-threads", Input).value = "auto"
        self.query_one("#prep-device", Select).value = "auto"

    def _close_project(self, message: str = "") -> None:
        """Leave the open project (its runs keep going) and unlock the form for a new set-up."""
        self.project = None
        self.workdir = None
        self.run_all = False
        self.stop_requested = None
        self.monitor, self.monitor_key = None, ""
        self.mdp_loaded_for, self.mdp_dirty = "", False
        self.log_key, self.log_offset = "", 0
        self._lock_inputs(False)
        self.query_one("#prep-create", Button).disabled = False
        self.query_one("#prep-save", Button).disabled = True
        self.query_one("#prep-close", Button).disabled = True
        self.query_one("#prep-reset", Button).disabled = True
        self.query_one("#prep-log", RichLog).clear()
        self.query_one("#prep-progress-text", Static).update("")
        self.query_one("#prep-bar", ProgressBar).display = False
        self.query_one("#prep-project-status", Static).update(Text(message, style="yellow") if message else "")
        self._mode_changed()
        source = self.query_one("#prep-source", Input).value.strip()
        if self._mode() == "readymade" and source:
            self._detect_worker(pp.user_path(source))
        self._preview_steps()

    def _start_over(self) -> None:
        project = self.project
        if not project:
            return
        if project.running_step():
            self.app.notify("A step is still running; stop it first.", severity="warning")
            return

        def go(ok: bool | None) -> None:
            if not ok or not self.project:
                return
            try:
                archive = self.project.start_over()
            except (OSError, ValueError) as error:
                self.app.notify(str(error), severity="error")
                return
            folder = self.project.root
            self._close_project()
            self._clear_inputs()
            self._preview_steps()
            self._use_workdir(folder, created=False)
            self.query_one("#prep-project-status", Static).update(Text(
                f"Started over in {folder}. Choose a starting point, add a structure (Import or Fetch PDB), then press "
                "Create project (card 2)." + (f"\nOld step states archived in {pp.META}/{archive.name}." if archive else ""),
                style="yellow"))

        self.app.push_screen(ConfirmDialog(
            f"Start over in {project.root}?\n\nThe step states and settings are reset so you can choose a "
            "new structure, force field or starting point. Files already in the folder are kept (and "
            "overwritten by the new run where names match); the old project.json is archived."), go)

    def _open_project(self, folder: Path, quiet: bool = False) -> None:
        project = pp.Project(folder)
        if self.project and project.root != self.project.root:
            self._close_project()  # switching folders: forget the previous project in the UI
        if not project.exists():
            if folder.is_dir():
                self._use_workdir(folder, created=False)
            else:
                self.query_one("#prep-project-status", Static).update(
                    Text(f"{folder} does not exist. Press Create folder to make it.", style="yellow"))
            return
        try:
            project.load()
        except (OSError, ValueError) as error:
            self.query_one("#prep-project-status", Static).update(Text(f"Could not open: {error}", style="red"))
            return
        self.project = project
        self.workdir = None
        self.query_one("#prep-found-fields").display = False
        project.refresh()
        self._fill_form(project.settings)
        self._mode_changed()
        opened = Text(f"Opened {project.root}", style="green")
        if project.settings.mode == "readymade":
            opened.append(f"\n{project.settings.layout} system · {project.settings.forcefield}", style="dim")
        self.query_one("#prep-project-status", Static).update(opened)
        self.query_one("#prep-create", Button).disabled = True
        self.query_one("#prep-close", Button).disabled = False
        self.query_one("#prep-reset", Button).disabled = False
        self.selected = project.running_step() or project.next_step() or project.step_keys[-1]
        self.load_forcefields()
        self._render_steps(force=True)
        self._select(self.selected)
        if not quiet:
            self.app.notify(f"Opened project {project.root.name}")

    def _create_folder(self) -> None:
        """Card 1: make the project folder (or open it if it already holds a project)."""
        folder = self._folder()
        if not folder:
            self.app.notify("Enter a project folder first.", severity="warning")
            return
        if pp.Project(folder).exists():
            self._open_project(folder)
            return
        try:
            created = not folder.exists()
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parent = next((p for p in folder.parents if p.exists()), None)
            hint = (f"\nYou cannot write in {parent}; choose a folder inside one you own "
                    "(your home folder or a drive under /mnt/<letter>/).") if isinstance(error, PermissionError) \
                and parent else ""
            self.query_one("#prep-project-status", Static).update(
                Text(f"Could not create {folder}: {error.strerror or error}{hint}", style="red"))
            return
        if self.project:
            self._close_project()
        self._use_workdir(folder, created=created)

    def _setup_project(self) -> None:
        """Card 2: create the project from the input files; the settings cards unlock afterwards."""
        folder, status = self.workdir, self.query_one("#prep-setup-status", Static)
        if not folder:
            status.update(Text("Create or open a project folder first (card 1).", style="red"))
            return
        try:
            settings = self._form_settings(require_forcefield=False)
        except ValueError as error:
            status.update(Text(str(error), style="red"))
            return
        if settings.mode == "readymade" and (not self.detected
                                             or not self.query_one("#prep-source", Input).value.strip()):
            status.update(Text("Enter a ready-made system folder that is recognised.", style="red"))
            return
        if settings.mode != "readymade" and not settings.structure:
            status.update(Text("Choose a structure: Import it, Fetch PDB, or type its path.", style="red"))
            return
        if settings.mode == "prepared" and not settings.topology:
            status.update(Text("Choose the topology (.top) of the prepared system.", style="red"))
            return

        def go(ok: bool | None = True) -> None:
            if not ok:
                return
            project = pp.Project(folder)
            try:
                done = project.create(settings)
            except (OSError, ValueError) as error:
                status.update(Text(f"Could not create the project: {error}", style="red"))
                return
            self.workdir = None
            self._open_project(folder, quiet=True)
            follow = ("Next: check Run settings, then Save." if settings.mode == "readymade" else
                      "Next: choose the force field, solvent, ions and parameters (cards 3–5), then Save (card 6).")
            status.update(Text("\n".join(done) + "\n" + follow, style="green"))

        if settings.mode == "readymade":
            system = self.detected
            if system.folder.resolve() == folder.resolve():
                status.update(Text("Choose a different project (output) folder; the input folder is left "
                                   "as it is.", style="red"))
                return
            self.app.push_screen(ConfirmDialog(
                f"Copy the {system.layout} system ({system.forcefield}) from\n{system.folder}\ninto {folder} "
                f"and run its {len(system.stages)} stages there with its own MDP files?\n\n"
                + " → ".join(stage["title"] for stage in system.stages)), go)
        else:
            go()

    # ------------------------------------------------------------------ salts
    def _add_salt_row(self, salt: str = "KCl", molar: float = 0.0) -> None:
        row = Horizontal(Select(SALT_OPTIONS, value=salt, allow_blank=False),
                         Input(f"{molar:g}"), Static("M", classes="unit"),
                         Button("✕", classes="remove-salt", tooltip="Remove this salt"),
                         classes="salt-row extra-salt")
        self.query_one("#prep-salts").mount(row)

    def _extra_salts(self) -> list[list]:
        salts = []
        for row in self.query(".extra-salt"):
            name = row.query_one(Select).value
            try:
                molar = float(row.query_one(Input).value)
            except ValueError:
                raise ValueError(f"{name}: enter the concentration in mol/L.") from None
            if molar < 0:
                raise ValueError(f"{name}: the concentration cannot be negative.")
            salts.append([str(name), molar])
        return salts

    def _save_settings(self) -> None:
        """Card 6: save the settings and write the MDP files; the steps may then run."""
        if not self.project:
            return
        status = self.query_one("#prep-settings-status", Static)
        try:
            settings = self._form_settings(self.project.settings)
        except ValueError as error:
            status.update(Text(str(error), style="red"))
            return
        first_time = not self.project.settings.configured

        def go(ok: bool | None = True) -> None:
            if not ok or not self.project:
                return
            settings.configured = True
            self.project.settings = settings
            written = self.project.write_mdps(overwrite=True)
            self.project.save()
            self.mdp_loaded_for = ""
            self._select(self.selected)
            self._set_stage()
            status.update(Text(f"Saved. {len(written)} MDP files written. " if written else "Saved. ",
                               style="green")
                          + Text("Ready to run: see Status on the right.", style="bold green"))

        if first_time or settings.mode == "readymade":
            go()
        else:
            self.app.push_screen(ConfirmDialog(
                "Save these settings and rewrite all MDP files from them? Hand edits in the MDP files will be "
                "replaced. Steps already run keep their results; re-run them to use the new settings."), go)

    # ------------------------------------------------------------------ steps
    def _status(self, key: str) -> str:
        return self.project.display_status(key) if self.project else "pending"

    def _render_steps(self, force: bool = False) -> None:
        keys = self._keys()
        statuses = [self._status(k) for k in keys]
        signature = "|".join(statuses) + "|" + ",".join(keys) + f"|{self.project.root if self.project else ''}"
        if not force and signature == self.step_signature:
            return
        self.step_signature = signature
        option_list = self.query_one("#prep-steps", OptionList)
        highlighted = option_list.highlighted
        option_list.clear_options()
        width = max(13, *(len(step.title) + 1 for step in self._steps()))
        tool_width = max(17, *(len(step.tool) + 2 for step in self._steps()))
        for index, (step, status) in enumerate(zip(self._steps(), statuses), 1):
            icon, style = STATUS_ICON.get(status, ("?", "white"))
            label = Text()
            label.append(f" {icon} ", style=style)
            label.append(f"{index}. {step.title:<{width}}", style="bold")
            label.append(f"{step.tool:<{tool_width}}", style="dim")
            label.append(STATUS_WORD.get(status, status), style=style)
            option_list.add_option(Option(label, id=step.key))
        if self.selected not in keys:
            self.selected = keys[0]
        option_list.highlighted = highlighted if highlighted is not None and highlighted < len(keys) \
            else keys.index(self.selected)

    @on(OptionList.OptionHighlighted, "#prep-steps")
    def _step_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        # the list may have been rebuilt (e.g. Start over) after this event was queued
        if event.option.id and event.option.id != self.selected and event.option.id in self._by_key():
            self._select(event.option.id)

    def _select(self, key: str) -> None:
        if self.mdp_dirty and self.mdp_loaded_for and self.mdp_loaded_for != key:
            self.app.notify(f"Unsaved changes to mdp/{self.mdp_loaded_for}.mdp were discarded.", severity="warning")
        steps = self._by_key()
        if key not in steps:
            key = next(iter(steps))
        self.selected = key
        step = steps[key]
        mdp_card = self.query_one("#prep-mdp-card")
        mdp_card.display = bool(step.mdp and self.project)
        if step.mdp and self.project and self.mdp_loaded_for != step.mdp:
            path = self.project.mdp_path(step.mdp)
            text = path.read_text(errors="replace") if path.exists() else ""
            self.query_one("#prep-mdp", TextArea).load_text(text)
            self.mdp_loaded_for, self.mdp_dirty = step.mdp, False
            mdp_card.border_title = f"MDP parameters — mdp/{step.mdp}.mdp"
            self.query_one("#prep-mdp-status", Static).update("")
        self.log_key, self.log_offset = "", 0
        self.query_one("#prep-log", RichLog).clear()
        self._refresh_info()

    def _refresh_info(self) -> None:
        key = self.selected
        step = self._by_key()[key]
        info = Text()
        info.append(f"{self._keys().index(key) + 1}. {step.title}", style="bold")
        info.append(f"  ({step.tool})\n", style="dim")
        info.append(step.summary + "\n")
        project = self.project
        if not project:
            info.append("\nCreate or open a project (top left) to run steps.", style="yellow")
        if project:
            record = project.records[key]
            status = self._status(key)
            icon, style = STATUS_ICON.get(status, ("?", "white"))
            info.append(f"\nStatus: {icon} {STATUS_WORD.get(status, status)}", style=style)
            if record.started:
                info.append(f"  · started {time.strftime('%H:%M:%S', time.localtime(record.started))}", style="dim")
            if record.finished and record.started:
                info.append(f"  · took {_duration(record.finished - record.started)}", style="dim")
            blocker = project.blocker(key) if status not in ("running",) else None
            if blocker and status not in ("provided",):
                info.append(f"\n{blocker}", style="yellow")
            try:
                commands = project.commands(key, self.gmx or self._current_gmx(), self.data_top,
                                            resume=project.can_continue(key))
                info.append("\n\nCommands (saved to .md-dashboard/run_" + key + ".sh when run):\n", style="dim")
                for command in commands:
                    info.append("  " + command.replace('"${GMX[@]}"', "gmx") + "\n", style="cyan")
            except ValueError as error:
                info.append(f"\n\n{error}", style="red")
        self.query_one("#prep-step-info", Static).update(info)
        self._render_checks()
        self._update_buttons()

    def _render_checks(self) -> None:
        widget = self.query_one("#prep-checks", Static)
        if not self.project:
            widget.update("")
            return
        record = self.project.records[self.selected]
        if not record.checks:
            widget.update(Text("Checks appear here when the step finishes.", style="dim")
                          if record.status in ("pending", "running") else "")
            return
        table = Table(box=box.SIMPLE, show_header=False, expand=True, padding=(0, 1))
        table.add_column(width=2)
        table.add_column(ratio=1)
        for check in record.checks:
            icon, style = CHECK_ICON.get(check["level"], ("•", "white"))
            table.add_row(Text(icon, style=style), check["message"])
        plots = sorted((self.project.root / "checks").glob(f"{self.selected}_*.png"))
        parts: list = [Text("Checks", style="bold"), table]
        if plots:
            parts.append(Text("Plots (CSV beside each): " + ", ".join(f"checks/{p.name}" for p in plots), style="dim"))
        widget.update(Group(*parts))

    def _update_buttons(self) -> None:
        project, key = self.project, self.selected
        running = project.running_step() if project else None
        blocked = project.blocker(key) if project else "no project"
        self.query_one("#prep-run", Button).disabled = bool(blocked)
        self.query_one("#prep-run", Button).label = "Re-run step" if project and \
            project.records[key].status in ("done", "failed", "stopped") else "Run step"
        self.query_one("#prep-run-all", Button).disabled = not project or bool(running) or project.next_step() is None
        stop = self.query_one("#prep-stop", Button)
        stop.disabled = not running
        forcing = bool(running and self.stop_requested and self.stop_requested[0] == running
                       and time.time() - self.stop_requested[1] > 15)
        stop.label = "Force stop" if forcing else "Stop"
        self.query_one("#prep-continue", Button).disabled = not (project and not running and project.can_continue(key))
        self.query_one("#prep-reset", Button).disabled = not project or bool(running)

    # -------------------------------------------------------------- run/stop
    def _launch(self, key: str, resume: bool = False) -> bool:
        project = self.project
        if not project:
            return False
        step = self._by_key()[key]
        if step.mdp and self.mdp_dirty and self.mdp_loaded_for == step.mdp:
            self._save_mdp()
        gmx = self._current_gmx()
        try:
            project.launch(key, gmx, gromacs_environment(gmx), self.data_top, resume=resume)
        except (OSError, ValueError) as error:
            self.app.notify(f"{step.title}: {error}", severity="error")
            self.run_all = False
            return False
        self.monitor, self.monitor_key = None, ""
        if self.selected != key:
            self.query_one("#prep-steps", OptionList).highlighted = self._keys().index(key)
        self._select(key)
        self._render_steps()
        return True

    def _run_selected(self) -> None:
        project, key = self.project, self.selected
        if not project:
            return
        if project.records[key].status in ("done", "failed", "stopped"):
            keys, by_key = self._keys(), self._by_key()
            later = [by_key[k].title for k in keys[keys.index(key) + 1:]
                     if project.records[k].status == "done"]
            message = f"Run {by_key[key].title} again? Its outputs are overwritten."
            if later:
                message += f"\n\nLater steps that already ran ({', '.join(later)}) will need re-running."
            self.app.push_screen(ConfirmDialog(message), lambda ok: ok and self._launch(key))
        else:
            self._launch(key)

    def _run_all(self) -> None:
        if not self.project or not self.project.next_step():
            return
        remaining = [self._by_key()[k].title for k in self._keys()
                     if self.project.display_status(k) not in ("done", "provided")]

        def go(ok: bool | None) -> None:
            if ok and self.project and (key := self.project.next_step()):
                self.run_all = True
                self._launch(key)

        self.app.push_screen(ConfirmDialog(
            "Run these steps one after another: " + " → ".join(remaining) + ".\n\n"
            "The chain stops if a step fails or one of its checks fails. Runs continue if you close the "
            "dashboard; reopen the project to follow them."), go)

    def _stop(self) -> None:
        if not self.project or not (key := self.project.running_step()):
            return
        if str(self.query_one("#prep-stop", Button).label) == "Force stop":
            def kill(ok: bool | None) -> None:
                if ok and self.project:
                    self.project.stop(key, force=True)
                    self.query_one("#prep-progress-text", Static).update("Killed.")
            self.app.push_screen(ConfirmDialog(
                "The step has not stopped after SIGTERM. Kill it now (SIGKILL)? No checkpoint is written, "
                "so it cannot be continued, only re-run."), kill)
            return

        def go(ok: bool | None) -> None:
            if ok and self.project:
                self.run_all = False
                self.stop_requested = (key, time.time())
                if self.project.stop(key):
                    self.query_one("#prep-progress-text", Static).update(
                        "Stopping… mdrun writes a checkpoint first. If it has not stopped in 15 s, "
                        "the button becomes Force stop.")
                else:
                    self.query_one("#prep-progress-text", Static).update("The step's process had already ended.")
                self._render_steps(force=True)
                self._refresh_info()

        step = self._by_key()[key]
        extra = " mdrun writes a checkpoint, so you can continue later." if step.mdrun else ""
        self.app.push_screen(ConfirmDialog(f"Stop {step.title}?{extra}"), go)

    def _save_mdp(self) -> None:
        if not self.project or not self.mdp_loaded_for:
            return
        path = self.project.mdp_path(self.mdp_loaded_for)
        path.write_text(self.query_one("#prep-mdp", TextArea).text)
        self.mdp_dirty = False
        self.query_one("#prep-mdp-status", Static).update(Text(f"Saved {path.relative_to(self.project.root)}",
                                                                style="green"))
        self._refresh_info()

    @on(TextArea.Changed, "#prep-mdp")
    def _mdp_changed(self) -> None:
        if self.mdp_loaded_for:
            path = self.project.mdp_path(self.mdp_loaded_for) if self.project else None
            on_disk = path.read_text(errors="replace") if path and path.exists() else ""
            self.mdp_dirty = self.query_one("#prep-mdp", TextArea).text != on_disk
            self.query_one("#prep-mdp-status", Static).update(
                Text("Unsaved changes (saved automatically when you run the step).", style="yellow")
                if self.mdp_dirty else "")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {
            "prep-open": lambda: self._folder() and self._open_project(self._folder()),
            "prep-create": self._create_folder,
            "prep-setup": self._setup_project,
            "prep-add-salt": lambda: self._add_salt_row(),
            "prep-fetch": self._fetch,
            "prep-import": self._import,
            "prep-import-show": lambda: self._toggle_panel("import"),
            "prep-fetch-show": lambda: self._toggle_panel("fetch"),
            "prep-close": lambda: self._close_project("Closed. Steps still running (if any) carry on."),
            "prep-reset": self._start_over,
            "prep-save": self._save_settings,
            "prep-run": self._run_selected,
            "prep-run-all": self._run_all,
            "prep-stop": self._stop,
            "prep-continue": lambda: self._launch(self.selected, resume=True),
            "prep-mdp-save": self._save_mdp,
        }
        if event.button.has_class("remove-salt"):
            event.stop()
            if event.button.parent:
                event.button.parent.remove()
            return
        handler = handlers.get(event.button.id or "")
        if handler:
            event.stop()
            handler()

    # ----------------------------------------------------------------- polling
    def _poll(self) -> None:
        gmx = self._current_gmx()
        if gmx != self.gmx and gmx != getattr(self, "loading_gmx", None):
            self.load_forcefields()  # the GROMACS chosen on Home changed
        if self.query_one("#prep-fix", Checkbox).disabled and int(time.time()) % 5 == 0:
            self._check_pdbfixer()
        project = self.project
        self._update_ready()
        if not project:
            return
        for key in project.refresh():
            self._on_finished(key)
        self._render_steps()
        self._tail_log()
        self._update_progress()
        self._update_buttons()  # also after a step ends while another step is selected

    def _on_finished(self, key: str) -> None:
        record = self.project.records[key]
        title = self._by_key()[key].title
        if record.status == "done":
            self.checking.add(key)
            self._check_worker(key)
        else:
            self.run_all = False
            record.checks = [{"level": c.level, "message": c.message} for c in pp.failure_checks(self.project, key)]
            self.project.save()
            self.app.notify(f"{title} {record.status} (exit {record.exit_code}). See the step log.",
                            severity="error" if record.status == "failed" else "warning")
            if key == self.selected:
                self._refresh_info()

    @work(thread=True, group="prep-check")
    def _check_worker(self, key: str) -> None:
        try:
            checks, metrics = pp.check_step(self.project, key)
        except Exception as error:  # a broken output file should not crash the tab
            checks, metrics = [pp.Check("warn", f"Could not read outputs: {error}")], {}
        self.app.call_from_thread(self._apply_checks, key, checks, metrics)

    def _apply_checks(self, key: str, checks: list[pp.Check], metrics: dict) -> None:
        self.checking.discard(key)
        if not self.project:
            return
        record = self.project.records[key]
        record.checks = [{"level": c.level, "message": c.message} for c in checks]
        record.metrics = metrics
        self.project.save()
        failed = any(c.level == "fail" for c in checks)
        title = self._by_key()[key].title
        self.app.notify(f"{title} finished" + (" — a check failed." if failed else "."),
                        severity="error" if failed else "information")
        if key == self.selected:
            self._refresh_info()
        if self.run_all:
            next_key = self.project.next_step()
            if failed or not next_key:
                self.run_all = False
            else:
                self._launch(next_key)

    def _tail_log(self) -> None:
        if not self.project:
            return
        path = self.project.log_file(self.selected)
        if self.log_key != self.selected:
            self.log_key, self.log_offset = self.selected, 0
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size < self.log_offset:
            self.log_offset = 0
            self.query_one("#prep-log", RichLog).clear()
        if size == self.log_offset:
            return
        start = max(self.log_offset, size - 400_000) if self.log_offset == 0 else self.log_offset
        with open(path, "rb") as handle:
            handle.seek(start)
            chunk = handle.read(size - start).decode(errors="replace")
        self.log_offset = size
        lines = [line for line in re.split(r"[\r\n]", chunk) if line.strip() and not PROGRESS_LINE.match(line)]
        if lines:
            self.query_one("#prep-log", RichLog).write("\n".join(lines))

    def _update_progress(self) -> None:
        project = self.project
        text_widget = self.query_one("#prep-progress-text", Static)
        bar = self.query_one("#prep-bar", ProgressBar)
        key = project.running_step() if project else None
        if not key or key != self.selected:
            if key and key != self.selected:
                text_widget.update(Text(f"▶ {self._by_key()[key].title} is running.", style="yellow"))
            elif self.selected in self.checking:
                text_widget.update(Text("Reading outputs and checking the results…", style="dim"))
            else:
                text_widget.update("")
            bar.display = False
            return
        step = self._by_key()[key]
        record = project.records[key]
        elapsed = time.time() - (record.started or time.time())
        if self.stop_requested and self.stop_requested[0] == key:
            waited = time.time() - self.stop_requested[1]
            text_widget.update(Text(f"■ Stopping {step.title} ({_duration(waited)})" +
                                    (" — not responding: press Force stop." if waited > 15 else
                                     "… mdrun writes a checkpoint first."), style="yellow"))
            bar.display = False
            return
        if not step.mdrun or step.kind == "em":
            text_widget.update(Text(f"▶ Running · {_duration(elapsed)}", style="yellow"))
            bar.display = False
            return
        if self.monitor_key != key:
            from monitor import SimulationMonitor
            self.monitor = SimulationMonitor(project.root / f"{key}.log", project.mdp_path(step.mdp))
            self.monitor_key = key
        snapshot = self.monitor.snapshot()
        state = snapshot.state
        line = Text(f"▶ {step.title} · ", style="bold yellow")
        if state.current_step is not None and state.total_steps:
            line.append(f"step {state.current_step:,} / {state.total_steps:,}")
            if state.simulated_time_ns is not None:
                line.append(f" · {state.simulated_time_ns:.3f} ns")
            if snapshot.speed_ns_day:
                line.append(f" · {snapshot.speed_ns_day:.1f} ns/day")
            line.append(f" · {_duration(snapshot.eta_seconds)} left", style="dim")
            if state.temperature_k:
                line.append(f" · {state.temperature_k:.1f} K", style="dim")
            bar.update(total=100, progress=state.progress_percent or 0)
        else:
            line.append(f"preparing ({_duration(elapsed)})")
            bar.update(total=None)
        bar.display = True
        text_widget.update(line)
