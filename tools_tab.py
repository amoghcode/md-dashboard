"""Tools tab: force-field converter, MDP writer and cluster job-script writer."""
from __future__ import annotations

import re
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Select, Static, TabbedContent, TabPane, TextArea

import ff_convert as fc
import job_scripts as js
import prep_pipeline as pp

MDP_KINDS = [("Energy minimisation", "em"), ("NVT equilibration", "nvt"), ("NPT equilibration", "npt"),
             ("Production (NPT)", "md"), ("Ions (.tpr for genion)", "ions")]
FAMILIES = [("CHARMM", "charmm"), ("AMBER", "amber"), ("OPLS-AA", "opls"), ("GROMOS", "gromos"),
            ("Other", "generic")]


def mdp_for(kind: str, family: str, temperature: float, pressure: float, dt_fs: float, length: float,
            restraints: bool) -> str:
    """An MDP from the same generator the GROMACS-TUI tab uses; `length` is ps (NVT/NPT) or ns (production)."""
    s = pp.Settings(family=family, temperature=temperature, pressure=pressure, dt_fs=dt_fs)
    if kind == "nvt":
        s.nvt_ps = length
    elif kind == "npt":
        s.npt_ps = length
    elif kind == "md":
        s.md_ns = length
    text = pp.mdp_text(kind, s)
    has_define = re.search(r"^define\s*=\s*-DPOSRES\s*$", text, flags=re.M)
    if has_define and not restraints:
        text = re.sub(r"^define\s*=\s*-DPOSRES\s*\n", "", text, flags=re.M)
    elif restraints and not has_define and kind in ("nvt", "npt", "md"):
        text = re.sub(r"^(integrator\s*=)", r"define = -DPOSRES\n\1", text, count=1, flags=re.M)
    coupled = re.search(r"^pcoupl\s*=\s*(?!no\b)\S+", text, flags=re.M | re.I)
    if restraints and coupled and not re.search(r"^refcoord[-_]scaling", text, flags=re.M | re.I):
        # grompp refuses absolute position restraints with pressure coupling
        text = text.rstrip("\n") + "\nrefcoord-scaling        = com\n"
    return text


class ToolsPane(VerticalScroll):
    DEFAULT_CSS = """
    ToolsPane { height: 1fr; }
    ToolsPane .tool-card {
        height: auto; border: round ansi_blue; border-title-align: center; border-title-color: ansi_blue;
        padding: 0 1; margin-bottom: 1;
    }
    ToolsPane .field-label { color: $text-muted; margin-top: 1; }
    ToolsPane .tool-grid { grid-size: 4; grid-columns: 18 1fr 18 1fr; grid-gutter: 0 1; height: auto; margin-top: 1; }
    ToolsPane .tool-grid > Static { padding-top: 1; color: $text-muted; }
    ToolsPane .actions { height: auto; margin-top: 1; }
    ToolsPane .actions Button { margin-right: 1; }
    ToolsPane .status { height: auto; margin-top: 1; }
    ToolsPane TextArea { height: 22; margin-top: 1; }
    #ffc-params-fields { height: auto; }
    #tools-tabs { height: auto; }
    ToolsPane #job-setup { height: 5; }
    """

    def compose(self) -> ComposeResult:
        with TabbedContent(id="tools-tabs"):
            with TabPane("Force-field converter", id="tool-ffc"):
                with Vertical(classes="tool-card") as card:
                    card.border_title = "Convert a system between AMBER, CHARMM and GROMACS (ParmEd)"
                    yield Static("", id="ffc-parmed", classes="status")
                    yield Static("Conversion", classes="field-label")
                    yield Select([(label, key) for key, (label, _, _) in fc.CONVERSIONS.items()],
                                 value="amber-gromacs", allow_blank=False, id="ffc-kind")
                    yield Static("", id="ffc-in1-label", classes="field-label")
                    yield Input(id="ffc-in1")
                    yield Static("", id="ffc-in2-label", classes="field-label")
                    yield Input(id="ffc-in2")
                    with Vertical(id="ffc-params-fields"):
                        yield Static("CHARMM parameter files or a toppar folder (comma-separated): .rtf, .prm, .str",
                                     classes="field-label")
                        yield Input(placeholder="/path/to/toppar  or  top_all36_prot.rtf, par_all36m_prot.prm",
                                    id="ffc-params")
                    with Grid(classes="tool-grid"):
                        yield Static("Output folder")
                        yield Input(placeholder="/path/to/converted", id="ffc-out")
                        yield Static("File name")
                        yield Input("system", id="ffc-name")
                    with Horizontal(classes="actions"):
                        yield Button("Convert", id="ffc-run", variant="success")
                    yield Static("", id="ffc-status", classes="status")
            with TabPane("MDP writer", id="tool-mdp"):
                with Vertical(classes="tool-card") as card:
                    card.border_title = "Write an MDP file"
                    with Grid(classes="tool-grid"):
                        yield Static("Stage")
                        yield Select(MDP_KINDS, value="nvt", allow_blank=False, id="mdp-kind")
                        yield Static("Force field family")
                        yield Select(FAMILIES, value="charmm", allow_blank=False, id="mdp-family")
                        yield Static("Temperature (K)")
                        yield Input("300", id="mdp-temp")
                        yield Static("Pressure (bar)")
                        yield Input("1.0", id="mdp-press")
                        yield Static("Time step (fs)")
                        yield Input("2", id="mdp-dt")
                        yield Static("Length", id="mdp-length-label")
                        yield Input("100", id="mdp-length")
                    yield Checkbox("Position restraints (define = -DPOSRES)", value=True, id="mdp-posres")
                    with Horizontal(classes="actions"):
                        yield Button("Generate", id="mdp-generate", variant="primary")
                    yield TextArea("", id="mdp-text", show_line_numbers=True)
                    yield Static("Save as", classes="field-label")
                    yield Input(placeholder="/path/to/nvt.mdp", id="mdp-path")
                    with Horizontal(classes="actions"):
                        yield Button("Save MDP", id="mdp-save", variant="success")
                    yield Static("", id="mdp-status", classes="status")
            with TabPane("Job script writer", id="tool-job"):
                with Vertical(classes="tool-card") as card:
                    card.border_title = "Cluster job script for mdrun"
                    yield Static("Scheduler", classes="field-label")
                    yield Select([(label, key) for key, (label, _) in js.SCHEDULERS.items()],
                                 value="slurm", allow_blank=False, id="job-scheduler")
                    with Grid(classes="tool-grid"):
                        yield Static("Job name")
                        yield Input("gromacs", id="job-name")
                        yield Static("Walltime")
                        yield Input("24:00:00", id="job-walltime")
                        yield Static("Partition / queue")
                        yield Input(id="job-queue")
                        yield Static("Account / project")
                        yield Input(id="job-account")
                        yield Static("Nodes")
                        yield Input("1", id="job-nodes")
                        yield Static("MPI ranks / node")
                        yield Input("1", id="job-ranks")
                        yield Static("Threads / rank")
                        yield Input("8", id="job-threads")
                        yield Static("GPUs / node")
                        yield Input("1", id="job-gpus")
                        yield Static("Memory")
                        yield Input(placeholder="e.g. 32G", id="job-mem")
                        yield Static("Email (optional)")
                        yield Input(id="job-email")
                        yield Static("GROMACS command")
                        yield Input("gmx", id="job-gmx", tooltip="gmx for thread-MPI builds; gmx_mpi for MPI "
                                                                  "builds (needed across several nodes)")
                        yield Static("Output name")
                        yield Input("md", id="job-deffnm", tooltip="mdrun -deffnm: md.tpr in, md.* out")
                        yield Static("SGE parallel env.")
                        yield Input("smp", id="job-pe")
                    yield Static("Environment set-up (run before GROMACS)", classes="field-label")
                    yield TextArea("module load gromacs", id="job-setup", show_line_numbers=False)
                    yield Checkbox("Build the .tpr in the job with grompp (skipped when it exists)", value=False,
                                   id="job-grompp")
                    with Grid(classes="tool-grid", id="job-grompp-grid"):
                        yield Static("MDP")
                        yield Input("md.mdp", id="job-mdp")
                        yield Static("Coordinates")
                        yield Input("npt.gro", id="job-gro")
                        yield Static("Topology")
                        yield Input("topol.top", id="job-top")
                        yield Static("Checkpoint in (-t)")
                        yield Input("npt.cpt", id="job-cpt")
                        yield Static("Index (optional)")
                        yield Input(id="job-ndx")
                        yield Static("Max warnings")
                        yield Input("0", id="job-maxwarn")
                    yield Checkbox("Position restraints (-r coordinates)", value=False, id="job-posres")
                    with Horizontal(classes="actions"):
                        yield Button("Generate", id="job-generate", variant="primary")
                    yield TextArea("", id="job-text", show_line_numbers=True)
                    yield Static("Save as", classes="field-label")
                    yield Input(placeholder="/path/to/run/gromacs.sh", id="job-path")
                    with Horizontal(classes="actions"):
                        yield Button("Save script", id="job-save", variant="success")
                    yield Static("", id="job-status", classes="status")

    def on_mount(self) -> None:
        self._ffc_kind_changed()
        self._mdp_kind_changed()
        self._grompp_toggled()
        self._check_parmed()

    # ------------------------------------------------------------ converter
    def _check_parmed(self) -> bool:
        import importlib
        importlib.invalidate_caches()
        ok = fc.parmed_available()
        self.query_one("#ffc-parmed", Static).update(
            Text("ParmEd found.", style="green") if ok else
            Text("Needs ParmEd: install it on the Home tab (optional packages), then come back.", style="yellow"))
        return ok

    @on(TabbedContent.TabActivated)
    def _tab_activated(self) -> None:
        self._check_parmed()  # notice an install done on the Home tab meanwhile

    @on(Select.Changed, "#ffc-kind")
    def _ffc_kind_changed(self) -> None:
        kind = str(self.query_one("#ffc-kind", Select).value)
        _, first, second = fc.CONVERSIONS[kind]
        self.query_one("#ffc-in1-label", Static).update(f"Topology: {first}")
        self.query_one("#ffc-in2-label", Static).update(f"Coordinates: {second}")
        self.query_one("#ffc-params-fields").display = kind == "charmm-gromacs"

    def _convert(self) -> None:
        if not self._check_parmed():
            self.query_one("#ffc-status", Static).update(
                Text("Install ParmEd on the Home tab first (optional packages).", style="red"))
            return
        values = {w: self.query_one(f"#{w}", Input).value.strip() for w in ("ffc-in1", "ffc-in2", "ffc-out",
                                                                             "ffc-name", "ffc-params")}
        status = self.query_one("#ffc-status", Static)
        if not values["ffc-in1"] or not values["ffc-in2"] or not values["ffc-out"]:
            status.update(Text("Fill in the topology, coordinates and output folder.", style="red"))
            return
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", values["ffc-name"] or ""):
            status.update(Text("File name: letters, digits, '_', '.' and '-' only.", style="red"))
            return
        params = [str(pp.user_path(p)) for p in values["ffc-params"].split(",") if p.strip()]
        self.query_one("#ffc-run", Button).disabled = True
        status.update(Text("Converting…", style="dim"))
        self._convert_worker(str(self.query_one("#ffc-kind", Select).value), pp.user_path(values["ffc-in1"]),
                             pp.user_path(values["ffc-in2"]), pp.user_path(values["ffc-out"]),
                             values["ffc-name"], params)

    @work(thread=True, exclusive=True, group="ffc")
    def _convert_worker(self, kind, topology, coordinates, out_dir, name, params) -> None:
        top = None
        try:
            gromacs = self.app.query_one("#prep-pane")
            top = getattr(gromacs, "data_top", None)
        except Exception:
            pass
        try:
            outcome: list[str] | str = fc.convert(kind, topology, coordinates, out_dir, name, params, top)
        except Exception as error:  # ParmEd raises many kinds of errors for bad input files
            outcome = f"Conversion failed: {error}"
        self.app.call_from_thread(self._converted, outcome)

    def _converted(self, outcome) -> None:
        self.query_one("#ffc-run", Button).disabled = False
        status = self.query_one("#ffc-status", Static)
        if isinstance(outcome, str):
            status.update(Text(outcome, style="red"))
        else:
            status.update(Text("\n".join(outcome), style="green"))

    # ------------------------------------------------------------ MDP writer
    @on(Select.Changed, "#mdp-kind")
    def _mdp_kind_changed(self) -> None:
        kind = str(self.query_one("#mdp-kind", Select).value)
        label = {"nvt": "Length (ps)", "npt": "Length (ps)", "md": "Length (ns)"}.get(kind, "Length")
        self.query_one("#mdp-length-label", Static).update(label)
        length = self.query_one("#mdp-length", Input)
        length.disabled = kind not in ("nvt", "npt", "md")
        length.value = {"nvt": "100", "npt": "100", "md": "10"}.get(kind, length.value)
        self.query_one("#mdp-posres", Checkbox).value = kind in ("nvt", "npt")
        self.query_one("#mdp-posres", Checkbox).disabled = kind not in ("nvt", "npt", "md")

    def _number(self, widget_id: str, label: str, minimum: float = 0.0) -> float:
        raw = self.query_one(widget_id, Input).value.strip()
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{label}: enter a number.") from None
        if value < minimum:
            raise ValueError(f"{label} must be at least {minimum:g}.")
        return value

    def _generate_mdp(self) -> None:
        status = self.query_one("#mdp-status", Static)
        try:
            dt = self._number("#mdp-dt", "Time step", 0.1)
            if dt > 2.0:
                raise ValueError("Time steps above 2 fs need hydrogen mass repartitioning; edit by hand.")
            kind = str(self.query_one("#mdp-kind", Select).value)
            length = self._number("#mdp-length", "Length", 0.001) if kind in ("nvt", "npt", "md") else 0.0
            text = mdp_for(kind, str(self.query_one("#mdp-family", Select).value),
                           self._number("#mdp-temp", "Temperature", 1), self._number("#mdp-press", "Pressure", 0.001),
                           dt, length, self.query_one("#mdp-posres", Checkbox).value)
        except ValueError as error:
            status.update(Text(str(error), style="red"))
            return
        self.query_one("#mdp-text", TextArea).load_text(text)
        status.update(Text("Generated. Edit it if needed, then Save.", style="dim"))

    def _save_text(self, area: str, path_input: str, status_id: str, executable: bool = False,
                   confirmed: bool = False) -> None:
        status = self.query_one(status_id, Static)
        text = self.query_one(area, TextArea).text
        raw = self.query_one(path_input, Input).value.strip()
        if not text.strip():
            status.update(Text("Generate it first.", style="red"))
            return
        if not raw:
            status.update(Text("Enter where to save it.", style="red"))
            return
        path = pp.user_path(raw).expanduser().resolve()
        if path.exists() and not confirmed:
            from ui_common import ConfirmDialog
            self.app.push_screen(ConfirmDialog(f"{path} already exists. Replace it?"),
                                 lambda ok: ok and self._save_text(area, path_input, status_id, executable, True))
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            if executable:
                path.chmod(0o755)
        except OSError as error:
            status.update(Text(f"Could not save: {error}", style="red"))
            return
        status.update(Text(f"Saved {path}", style="green"))

    # ------------------------------------------------------------ job scripts
    @on(Checkbox.Changed, "#job-grompp")
    def _grompp_toggled(self) -> None:
        on_ = self.query_one("#job-grompp", Checkbox).value
        self.query_one("#job-grompp-grid").display = on_
        self.query_one("#job-posres").display = on_

    def _job_spec(self) -> js.JobSpec:
        value = lambda w: self.query_one(f"#{w}", Input).value.strip()  # noqa: E731

        def integer(widget_id: str, label: str) -> int:
            try:
                return int(value(widget_id))
            except ValueError:
                raise ValueError(f"{label}: enter a whole number.") from None

        return js.JobSpec(
            scheduler=str(self.query_one("#job-scheduler", Select).value), job_name=value("job-name"),
            queue=value("job-queue"), account=value("job-account"), nodes=integer("job-nodes", "Nodes"),
            ranks_per_node=integer("job-ranks", "MPI ranks per node"),
            threads_per_rank=integer("job-threads", "Threads per rank"),
            gpus_per_node=integer("job-gpus", "GPUs per node"), memory=value("job-mem"),
            walltime=value("job-walltime"), email=value("job-email"), sge_pe=value("job-pe") or "smp",
            setup=self.query_one("#job-setup", TextArea).text, gmx=value("job-gmx") or "gmx",
            deffnm=value("job-deffnm"), grompp=self.query_one("#job-grompp", Checkbox).value,
            mdp=value("job-mdp"), coordinates=value("job-gro"), topology=value("job-top"),
            checkpoint_in=value("job-cpt"), index=value("job-ndx"),
            restraints=self.query_one("#job-posres", Checkbox).value,
            maxwarn=integer("job-maxwarn", "Max warnings") if self.query_one("#job-grompp", Checkbox).value else 0)

    def _generate_job(self) -> None:
        status = self.query_one("#job-status", Static)
        try:
            spec = self._job_spec()
            text = js.render(spec)
        except ValueError as error:
            status.update(Text(str(error), style="red"))
            return
        self.query_one("#job-text", TextArea).load_text(text)
        path = self.query_one("#job-path", Input)
        if not path.value.strip():
            path.value = f"{spec.job_name}.sh"
        note = Text("Generated. Check the queue/partition names and modules for your cluster, then Save.",
                    style="dim")
        if spec.scheduler == "sge" and spec.memory:
            note.append("\nSGE: the memory is divided per slot (h_vmem is per slot).", style="dim")
        status.update(note)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {
            "ffc-run": self._convert,
            "mdp-generate": self._generate_mdp,
            "mdp-save": lambda: self._save_text("#mdp-text", "#mdp-path", "#mdp-status"),
            "job-generate": self._generate_job,
            "job-save": lambda: self._save_text("#job-text", "#job-path", "#job-status", executable=True),
        }
        handler = handlers.get(event.button.id or "")
        if handler:
            event.stop()
            handler()
