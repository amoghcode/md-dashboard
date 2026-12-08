"""Analysis screen: run one structural analysis at a time (RMSD, RMSF or radius of gyration) with live
progress, then read the result in a terminal plot with a cursor and a plain-language guide.

The calculation runs in workflow_worker.py (a separate process, so Stop can end it cleanly). Each run
writes its own folder <results>/<type>-<id>/ with result.csv, result.xvg, metadata.json, plot.png and
plot.html; the newest folder of each type is shown in that type's results tab."""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import (Button, Checkbox, Input, Label, ProgressBar, RadioButton, RadioSet, RichLog,
                             Static, TabbedContent, TabPane)

from environment import gromacs_environment

# type -> (folder prefix, tab title, default group, y-axis name)
KINDS = {
    "RMSD": ("rmsd", "RMSD", "Backbone", "RMSD (nm)"),
    "RMSF": ("rmsf", "RMSF", "C-alpha", "RMSF (nm)"),
    "RoG": ("rog", "Radius of gyration", "Protein", "Rg (nm)"),
}
FRAME = re.compile(r"^\s*(Reading|Last) frame\s+(\d+)\s+time\s+([-+0-9.eE]+)")


# ----------------------------------------------------------------------------------------- plotting

_DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))  # braille bit per (row, column) dot


def running_mean(values: list[float], window: int) -> list[float]:
    """Centred running mean (shorter at the ends)."""
    if window <= 1 or len(values) < 3:
        return list(values)
    half = window // 2
    sums = [0.0]
    for value in values:
        sums.append(sums[-1] + value)
    out = []
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out.append((sums[hi] - sums[lo]) / (hi - lo))
    return out


def _ticks(lo: float, hi: float, count: int) -> list[float]:
    """About `count` round tick values covering lo..hi."""
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(1, count)
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first = math.ceil(lo / step) * step
    ticks, value = [], first
    while value <= hi + step * 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _fmt(value: float, step: float) -> str:
    decimals = max(0, min(4, -math.floor(math.log10(step)) + 1)) if step > 0 else 2
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{value:.0f}"


def braille_chart(xs: list[float], ys: list[float], width: int, height: int, *, smooth: list[float] | None = None,
                  cursor: int | None = None, color: str = "#5aa9e6", smooth_color: str = "#f4a259") -> Text:
    """A line chart drawn with braille dots (2x4 per character): y labels, x ticks, an optional running
    mean on top and a cursor column."""
    text = Text()
    if not xs or width < 20 or height < 6:
        return text
    label_w = 9
    plot_w, plot_h = width - label_w, height - 2
    px_w, px_h = plot_w * 2, plot_h * 4
    values = list(ys) + (list(smooth) if smooth else [])
    ymin, ymax = min(values), max(values)
    if ymax - ymin < 1e-12:
        ymin, ymax = ymin - 0.05, ymax + 0.05
    pad = (ymax - ymin) * 0.06
    ymin, ymax = ymin - pad, ymax + pad
    xmin, xmax = xs[0], xs[-1]
    xspan = (xmax - xmin) or 1.0

    def col(x: float) -> int:
        return min(px_w - 1, max(0, int((x - xmin) / xspan * (px_w - 1) + 0.5)))

    def row(y: float) -> int:
        return min(px_h - 1, max(0, px_h - 1 - int((y - ymin) / (ymax - ymin) * (px_h - 1) + 0.5)))

    def draw(series: list[float]) -> list[list[int]]:
        cells = [[0] * plot_w for _ in range(plot_h)]

        def dot(c: int, r: int) -> None:
            cells[r // 4][c // 2] |= _DOTS[r % 4][c % 2]

        # per pixel column: lowest/highest point and the first/last (to join neighbours)
        columns: dict[int, list[int]] = {}
        for x, y in zip(xs, series):
            c, r = col(x), row(y)
            entry = columns.get(c)
            if entry is None:
                columns[c] = [r, r, r, r]
            else:
                entry[0], entry[1], entry[3] = min(entry[0], r), max(entry[1], r), r
        previous = None
        for c in sorted(columns):
            top, bottom, first, last = columns[c]
            for r in range(top, bottom + 1):
                dot(c, r)
            if previous is not None:  # straight line from the previous column's last point
                pc, pr = previous
                steps = c - pc
                for k in range(1, steps + 1):
                    r_from = pr + (first - pr) * (k - 1) / steps
                    r_to = pr + (first - pr) * k / steps
                    for r in range(int(round(min(r_from, r_to))), int(round(max(r_from, r_to))) + 1):
                        dot(pc + k, r)
            previous = (c, last)
        return cells

    raw = draw(list(ys))
    raw_color = "#3f6f96" if smooth else color  # raw data steps back when the running mean is shown
    mean = draw(list(smooth)) if smooth else None
    cursor_cell = col(xs[cursor]) // 2 if cursor is not None and 0 <= cursor < len(xs) else None

    yticks = _ticks(ymin, ymax, max(2, plot_h // 3))
    ystep = yticks[1] - yticks[0] if len(yticks) > 1 else (ymax - ymin)
    tick_rows = {min(plot_h - 1, row(v) // 4): _fmt(v, ystep) for v in yticks}
    for r in range(plot_h):
        label = tick_rows.get(r, "")
        text.append(f"{label:>{label_w - 2}} ", style="dim")
        text.append("┤" if label else "│", style="dim")
        for c in range(plot_w):
            bits_raw, bits_mean = raw[r][c], (mean[r][c] if mean else 0)
            # one colour per character: where the running mean passes, draw only its dots so it stays a line
            bits, style = (bits_mean, f"bold {smooth_color}") if bits_mean else (bits_raw, raw_color)
            if c == cursor_cell:
                style += " on #3a3a52"
            text.append(chr(0x2800 + bits) if bits else ("│" if c == cursor_cell else " "),
                        style=style if bits else "#55557a")
        text.append("\n")
    # x axis
    xticks = _ticks(xmin, xmax, max(2, plot_w // 12))
    xstep = xticks[1] - xticks[0] if len(xticks) > 1 else xspan
    axis, labels = ["─"] * plot_w, [" "] * (plot_w + 12)
    for value in xticks:
        c = col(value) // 2
        axis[c] = "┬"
        label = _fmt(value, xstep)
        start = max(0, min(plot_w - len(label), c - len(label) // 2))
        if all(ch == " " for ch in labels[max(0, start - 1):start + len(label) + 1]):
            labels[start:start + len(label)] = list(label)
    text.append(" " * (label_w - 1) + "└" + "".join(axis) + "\n", style="dim")
    text.append(" " * label_w + "".join(labels[:plot_w]).rstrip(), style="dim")
    return text


class PlotView(Widget, can_focus=True):
    """Terminal plot with a cursor: ←/→ step, PgUp/PgDn jump, Home/End, S running mean, click to place."""

    DEFAULT_CSS = "PlotView { height: 20; border: round $panel; } PlotView:focus { border: round $accent; }"
    BINDINGS = [
        Binding("left", "move(-1)", "←", show=False), Binding("right", "move(1)", "→", show=False),
        Binding("pageup", "move(-10)", show=False), Binding("pagedown", "move(10)", show=False),
        Binding("home", "jump(0)", show=False), Binding("end", "jump(-1)", show=False),
        Binding("s", "toggle_smooth", "running mean"),
    ]

    class Moved(Message):
        def __init__(self, plot: "PlotView") -> None:
            super().__init__()
            self.plot = plot

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.xs: list[float] = []
        self.ys: list[float] = []
        self.smooth_values: list[float] = []
        self.show_smooth = True
        self.cursor = 0
        self.window = 1

    def set_data(self, xs: list[float], ys: list[float], smooth: bool) -> None:
        self.xs, self.ys = xs, ys
        self.window = max(3, len(ys) // 25) if smooth and len(ys) >= 20 else 1
        self.smooth_values = running_mean(ys, self.window) if self.window > 1 else []
        self.show_smooth = bool(self.smooth_values)
        self.cursor = max(range(len(ys)), key=ys.__getitem__) if ys else 0  # start at the highest point
        self.refresh()
        self.post_message(self.Moved(self))

    def render(self) -> Text:
        if not self.xs:
            return Text("No result yet: run this analysis, or pick a results folder that has one.", style="dim")
        size = self.content_region.size if self.is_mounted else self.size
        return braille_chart(self.xs, self.ys, size.width, size.height,
                             smooth=self.smooth_values if self.show_smooth else None, cursor=self.cursor)

    def _step(self) -> int:
        columns = max(1, (self.content_region.width - 9) * 2)
        return max(1, len(self.xs) // columns)

    def action_move(self, columns: int) -> None:
        if self.xs:
            amount = columns * self._step() if abs(columns) == 1 else int(columns / 100 * len(self.xs)) or columns
            self.cursor = max(0, min(len(self.xs) - 1, self.cursor + amount))
            self.refresh()
            self.post_message(self.Moved(self))

    def action_jump(self, index: int) -> None:
        if self.xs:
            self.cursor = index % len(self.xs)
            self.refresh()
            self.post_message(self.Moved(self))

    def action_toggle_smooth(self) -> None:
        if self.smooth_values:
            self.show_smooth = not self.show_smooth
            self.refresh()
            self.post_message(self.Moved(self))

    def on_click(self, event) -> None:
        if not self.xs:
            return
        plot_w = self.content_region.width - 9
        offset = event.x - self.gutter.left - 9
        if 0 <= offset < plot_w:
            target = self.xs[0] + (offset + 0.5) / plot_w * (self.xs[-1] - self.xs[0])
            self.cursor = min(range(len(self.xs)), key=lambda i: abs(self.xs[i] - target))
            self.refresh()
            self.post_message(self.Moved(self))
        self.focus()


# ----------------------------------------------------------------------------------- reading results

def load_result(folder: Path) -> dict:
    """x, y and labels of a finished run (from result.csv), with its metadata."""
    import csv
    with open(folder / "result.csv", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], [r for r in rows[1:] if len(r) >= 2]
    xs = [float(r[0]) for r in body]
    ys = [float(r[1]) for r in body]
    xlabel = header[0]
    if "ps" in xlabel.lower() and "ns" not in xlabel.lower():  # gyrate writes ps
        xs, xlabel = [x / 1000 for x in xs], "Time (ns)"
    try:
        metadata = json.loads((folder / "metadata.json").read_text())
    except (OSError, ValueError):
        metadata = {}
    try:
        request = json.loads((folder / "request.json").read_text())
    except (OSError, ValueError):
        request = {}
    gmx_warnings = []
    try:  # gmx's own warnings (e.g. topology and trajectory atom counts differ) belong next to the result
        log = (folder / "execution.log").read_text(errors="replace")
        gmx_warnings = sorted(set(re.findall(r"^WARNING:?\s*(.+)$", log, re.M)))
    except OSError:
        pass
    return {"folder": folder, "xs": xs, "ys": ys, "xlabel": xlabel, "metadata": metadata, "request": request,
            "gmx_warnings": gmx_warnings}


def _stats(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))


def explain(kind: str, result: dict) -> Text:
    """What the plot shows and what this run's numbers say, in plain words. Facts are stated with their
    numbers; no fixed thresholds are applied."""
    xs, ys = result["xs"], result["ys"]
    text = Text()
    n = len(ys)
    if n < 2:
        return Text("Too few points to describe (one frame?). Use a longer time window.", style="yellow")
    mean, sd = _stats(ys)
    if kind == "RMSF":
        unit = "residue" if "res" in result["xlabel"].lower() else "atom"
        text.append("What it shows  ", style="bold")
        text.append(f"How much each {unit} moves around its own average position over the analysed window. "
                    "Peaks are mobile parts, most often loops and chain ends; low, flat stretches are the rigid "
                    "core (helices, sheets, membrane-spanning segments).\n\n")
        text.append("This run  ", style="bold")
        text.append(f"{n} {unit}s, mean {mean:.3f} nm (SD {sd:.3f}).\n")
        order = sorted(range(n), key=lambda i: ys[i], reverse=True)
        top = ", ".join(f"{xs[i]:g} ({ys[i]:.3f})" for i in order[:8])
        text.append(f"Most mobile {unit}s: {top} nm.\n")
        ends = [i for i in order[:8] if i < 5 or i >= n - 5]
        if ends:
            text.append(f"{len(ends)} of these are within 5 {unit}s of an end of the list; ends are usually "
                        "flexible, so the peaks inside the chain are the more telling ones.\n")
        low = ", ".join(f"{xs[i]:g}" for i in sorted(order[-5:]))
        text.append(f"Least mobile: {low}.\n")
        text.append(f"\nNumbering is as in the topology. Compare profiles between runs (e.g. wild type vs mutant) "
                    "rather than against a fixed cut-off.", style="dim")
        return text

    quarter = max(1, n // 4)
    q1, q3, q4 = ys[:quarter], ys[2 * quarter:3 * quarter] or ys[:quarter], ys[-quarter:]
    m1, m3, m4 = _stats(q1)[0], _stats(q3)[0], _stats(q4)
    peak = max(range(n), key=ys.__getitem__)
    span = f"{xs[0]:g}-{xs[-1]:g} ns"
    if kind == "RMSD":
        text.append("What it shows  ", style="bold")
        text.append("How far the selected atoms are from the reference structure (the .tpr) after the best "
                    "overlay. A curve that rises and then flattens: the structure relaxed, then kept its shape. A "
                    "curve still rising at the end: it is still changing. A sudden step: something moved as a "
                    "block (a domain, a loop), or a molecule crossed the periodic box.\n\n")
        text.append("This run  ", style="bold")
        text.append(f"{n} frames over {span}. Starts at {ys[0]:.3f} nm, highest {ys[peak]:.3f} nm at "
                    f"{xs[peak]:g} ns. Last quarter: {m4[0]:.3f} ± {m4[1]:.3f} nm.\n")
        target = 0.9 * m4[0]
        if m4[0] > ys[0]:
            smooth = running_mean(ys, max(3, n // 25))
            reach = next((xs[i] for i, v in enumerate(smooth) if v >= target), None)
            if reach is not None:
                text.append(f"The running mean first reaches 90% of the last-quarter level at about {reach:g} ns; "
                            "frames before that are the settling-in period.\n")
    else:
        text.append("What it shows  ", style="bold")
        text.append("The size of the group: how far its atoms sit, on average (mass-weighted), from their centre. "
                    "Flat: the molecule stays as compact as it is. A steady rise: it opens up or unfolds. A drop: "
                    "it packs more tightly.\n\n")
        text.append("This run  ", style="bold")
        text.append(f"{n} frames over {span}. Mean {mean:.3f} ± {sd:.3f} nm. First quarter {m1:.3f} nm, "
                    f"last quarter {m4[0]:.3f} nm ({(m4[0] - m1) / m1 * 100:+.1f}%).\n")
    drift = m4[0] - m3
    word = "higher" if drift > 0 else "lower"
    compare = "smaller" if abs(drift) <= max(m4[1], 1e-4) else "larger"  # 1e-4 nm: below gmx's output precision
    text.append(f"Third to last quarter: {abs(drift):.3f} nm {word}, {compare} than the frame-to-frame scatter "
                f"(SD {m4[1]:.3f} nm)")
    text.append(" - it has levelled off over this window.\n" if compare == "smaller" else
                " - it is still changing at the end of this window.\n", style="bold")
    text.append("\nCompare with a reference run (e.g. wild type vs mutant) rather than with a fixed cut-off.",
                style="dim")
    return text


# ------------------------------------------------------------------------------------------- screen

class WorkflowScreen(Screen):
    """One analysis at a time: choose the type, run it, watch it, then read the plot."""

    BINDINGS = [Binding("escape", "back", "Back")]
    DEFAULT_CSS = """
    WorkflowScreen #an-body { padding: 0 1; }
    WorkflowScreen .an-card { border: round $panel; padding: 0 1; height: auto; margin-bottom: 1; }
    WorkflowScreen .an-row { height: auto; }
    WorkflowScreen .an-field { width: 1fr; height: auto; margin-right: 1; }
    WorkflowScreen .an-field Label { color: $text-muted; }
    WorkflowScreen .an-narrow { width: 14; }
    WorkflowScreen #an-kind { height: auto; layout: horizontal; border: none; padding: 0; }
    WorkflowScreen #an-buttons { height: auto; margin-top: 1; }
    WorkflowScreen #an-buttons Button { margin-right: 1; }
    WorkflowScreen #an-bar { width: 1fr; }
    WorkflowScreen #an-log { height: 12; border: round $panel; }
    WorkflowScreen TabbedContent { height: auto; }
    WorkflowScreen .an-readout { height: auto; margin: 0 1; }
    WorkflowScreen .an-guide { height: auto; margin: 1 1 0 1; }
    WorkflowScreen .an-files { height: auto; margin: 1 1 0 1; color: $text-muted; }
    """

    def __init__(self, mode: str, command: str) -> None:
        super().__init__()
        self.mode = mode if mode in KINDS else "RMSD"
        self.command = command
        self.process: subprocess.Popen | None = None
        self.stop_requested = False
        self.results: dict[str, dict] = {}

    # -- layout
    def compose(self):
        with VerticalScroll(id="an-body"):
            with Vertical(classes="an-card") as card:
                card.border_title = "Analysis · one at a time"
                with RadioSet(id="an-kind"):
                    for kind, (_, title, _, _) in KINDS.items():
                        yield RadioButton(title, id=f"an-pick-{kind}", value=kind == self.mode)
                with Horizontal(classes="an-row"):
                    with Vertical(classes="an-field"):
                        yield Label("Topology (.tpr)")
                        yield Input(id="topology", placeholder="md.tpr")
                    with Vertical(classes="an-field"):
                        yield Label("Trajectory (.xtc/.trr) from the same run")
                        yield Input(id="trajectory", placeholder="md.xtc")
                with Horizontal(classes="an-row"):
                    with Vertical(classes="an-field"):
                        yield Label("Index (.ndx, optional)")
                        yield Input(id="index")
                    with Vertical(classes="an-field an-narrow"):
                        yield Label("Group")
                        yield Input(value=KINDS[self.mode][2], id="group")
                    with Vertical(classes="an-field an-narrow"):
                        yield Label("Start (ns)")
                        yield Input(value="0", id="begin")
                    with Vertical(classes="an-field an-narrow"):
                        yield Label("End (ns, -1 all)")
                        yield Input(value="-1", id="end")
                with Horizontal(classes="an-row"):
                    with Vertical(classes="an-field"):
                        yield Label("Results folder (each run gets its own subfolder)")
                        yield Input(value=str(Path("results").resolve()), id="destination")
                yield Checkbox("Make molecules whole first (RMSD -pbc, RoG -rmpbc). Untick if gmx reports "
                               "'inconsistent shifts', e.g. when the trajectory holds fewer atoms than the .tpr",
                               value=True, id="an-pbc")
                with Horizontal(id="an-buttons"):
                    yield Button("Run", id="execute", variant="primary")
                    yield Button("Stop", id="stop", variant="error", disabled=True)
                    yield Button("Back", id="back")
            with Vertical(classes="an-card") as card:
                card.border_title = "Progress"
                yield Static("Not running. Choose an analysis and press Run.", id="an-phase", markup=False)
                with Horizontal(classes="an-row"):
                    yield ProgressBar(id="an-bar", total=100, show_eta=False)
                yield Static("", id="an-detail", markup=False)
                yield RichLog(id="an-log", wrap=True, max_lines=2000, markup=False)
            with Vertical(classes="an-card") as card:
                card.border_title = "Results · one plot per analysis (click a plot, then ←/→, PgUp/PgDn, S)"
                with TabbedContent(id="an-tabs", initial=f"an-tab-{self.mode}"):
                    for kind, (_, title, _, _) in KINDS.items():
                        with TabPane(title, id=f"an-tab-{kind}"):
                            yield Static("", id=f"an-head-{kind}", classes="an-files", markup=False)
                            yield PlotView(id=f"an-plot-{kind}")
                            yield Static("", id=f"an-readout-{kind}", classes="an-readout", markup=False)
                            yield Static("", id=f"an-guide-{kind}", classes="an-guide")
                            yield Static("", id=f"an-files-{kind}", classes="an-files", markup=False)
            yield Static("", id="state", markup=False)  # kept for scripts/tests that read the final state

    def on_mount(self) -> None:
        self.query_one("#an-pbc", Checkbox).disabled = self.mode == "RMSF"
        self._prefill_from_project()
        self._load_saved_results()

    def _prefill_from_project(self) -> None:
        """Start from the project open in GROMACS-TUI: its last run's .tpr/.xtc and an analysis folder."""
        try:
            project = self.app.query_one("GromacsPrepPane").project
        except Exception:  # noqa: BLE001 - no GROMACS-TUI pane (tests) or nothing open
            project = None
        if not project:
            return
        root = Path(project.root)
        for key in reversed(list(project.step_keys)):
            tpr, xtc = root / f"{key}.tpr", root / f"{key}.xtc"
            if tpr.is_file() and xtc.is_file():
                self.query_one("#topology", Input).value = str(tpr)
                self.query_one("#trajectory", Input).value = str(xtc)
                break
        self.query_one("#destination", Input).value = str(root / "analysis")

    def _load_saved_results(self) -> None:
        folder = Path(self.query_one("#destination", Input).value.strip() or ".").expanduser()
        for kind, (prefix, *_rest) in KINDS.items():
            runs = sorted(folder.glob(f"{prefix}-*/result.csv"), key=lambda p: p.stat().st_mtime) \
                if folder.is_dir() else []
            if runs:
                try:
                    self._show_result(kind, load_result(runs[-1].parent))
                except (OSError, ValueError, IndexError) as error:
                    self.query_one(f"#an-head-{kind}", Static).update(f"Could not read {runs[-1].parent}: {error}")

    # -- results
    def _show_result(self, kind: str, result: dict) -> None:
        self.results[kind] = result
        folder = result["folder"]
        request = result["request"]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime((folder / "result.csv").stat().st_mtime))
        window = f"{request.get('begin', '0')} to {request.get('end', '-1')} ns".replace("to -1 ns", "to end")
        self.query_one(f"#an-head-{kind}", Static).update(
            f"{when} · group {request.get('group', '?')} · {window} · {Path(request.get('trajectory', '?')).name}")
        self.query_one(f"#an-plot-{kind}", PlotView).set_data(result["xs"], result["ys"], smooth=kind != "RMSF")
        guide = explain(kind, result)
        warnings = [f"gmx: {w}" for w in result.get("gmx_warnings", [])] + (result["metadata"].get("warnings") or [])
        if warnings:
            guide.append("\n\nChecks\n", style="bold")
            for warning in warnings[:6]:
                guide.append(f"• {warning}\n", style="yellow")
        self.query_one(f"#an-guide-{kind}", Static).update(guide)
        files = [name for name in ("result.csv", "plot.png", "plot.html", "result.xvg", "metadata.json")
                 if (folder / name).exists()]
        self.query_one(f"#an-files-{kind}", Static).update(f"Files in {folder}: {', '.join(files)}")

    @on(PlotView.Moved)
    def _cursor_moved(self, event: PlotView.Moved) -> None:
        plot = event.plot
        kind = (plot.id or "").removeprefix("an-plot-")
        result = self.results.get(kind)
        if not result or not plot.xs:
            return
        i = plot.cursor
        what = KINDS[kind][3].split(" ")[0]
        line = Text()
        line.append(f"{result['xlabel']} {plot.xs[i]:g}", style="bold")
        line.append(f"   {what} {plot.ys[i]:.4f} nm", style="bold #5aa9e6")
        if plot.show_smooth and plot.smooth_values:
            line.append(f"   running mean ({plot.window} points) {plot.smooth_values[i]:.4f} nm", style="#f4a259")
        line.append(f"   · point {i + 1:,} of {len(plot.xs):,}", style="dim")
        self.query_one(f"#an-readout-{kind}", Static).update(line)

    # -- choosing the analysis
    @on(RadioSet.Changed, "#an-kind")
    def _kind_changed(self, event: RadioSet.Changed) -> None:
        new = (event.pressed.id or "").removeprefix("an-pick-")
        if new not in KINDS:
            return
        group = self.query_one("#group", Input)
        if group.value.strip() in ("", KINDS[self.mode][2]):  # not edited: use the new type's usual group
            group.value = KINDS[new][2]
        self.mode = new
        self.query_one("#an-pbc", Checkbox).disabled = new == "RMSF"  # gmx rmsf has no such option
        self.query_one("#an-tabs", TabbedContent).active = f"an-tab-{new}"

    @on(Input.Submitted, "#destination")
    def _destination_set(self) -> None:
        self._load_saved_results()

    # -- buttons
    def action_back(self) -> None:
        if self.process and self.process.poll() is None:
            self.app.notify("Stop the running analysis before leaving.", severity="warning")
        else:
            self.app.pop_screen()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back":
            self.action_back()
        elif event.button.id == "stop":
            self._stop()
        elif event.button.id == "execute":
            values = {w.id: w.value.strip() for w in self.query(Input) if w.id}
            values["pbc"] = self.query_one("#an-pbc", Checkbox).value
            problem = self._check(values)
            if problem:
                self.query_one("#an-phase", Static).update(Text(problem, style="bold red"))
                return
            self.stop_requested = False
            self.set_running(True)
            self.query_one("#an-log", RichLog).clear()
            self.run_job(self.mode, values)

    def _check(self, values: dict) -> str | None:
        """Problems that need no GROMACS to find, before a results folder is made."""
        try:
            tokens = shlex.split(self.command)
        except ValueError:
            tokens = []
        if not tokens:
            return "Choose a GROMACS command on the Home tab first."
        for key, label in (("topology", "Topology"), ("trajectory", "Trajectory")):
            if not values[key]:
                return f"{label}: give a file."
            if not Path(values[key]).expanduser().is_file():
                return f"{label}: {values[key]} does not exist."
        if values["index"] and not Path(values["index"]).expanduser().is_file():
            return f"Index: {values['index']} does not exist."
        if not values["group"]:
            return "Group: give a group name (e.g. Backbone, C-alpha, Protein)."
        try:
            begin, end = float(values["begin"]), float(values["end"])
        except ValueError:
            return "Start and end must be numbers (ns)."
        if begin < 0 or (end != -1 and end <= begin):
            return "Time window: start ≥ 0 and end after start (or -1 for the end of the trajectory)."
        if not values["destination"]:
            return "Results folder: give a folder."
        return None

    def _stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.stop_requested = True
            self._kill()
            self.query_one("#an-phase", Static).update("Stopping…")

    def _kill(self) -> None:
        if not self.process or self.process.poll() is not None:
            return
        if os.name == "posix":
            import signal
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True)

    def on_unmount(self) -> None:
        self._kill()  # quitting the app must not leave gmx running on its own

    def set_running(self, running: bool) -> None:
        self.query_one("#stop", Button).disabled = not running
        self.query_one("#execute", Button).disabled = running
        self.query_one("#back", Button).disabled = running
        self.query_one("#an-kind", RadioSet).disabled = running

    # -- the run
    def _phase(self, text: str, style: str = "bold") -> None:
        self.query_one("#an-phase", Static).update(Text(text, style=style))

    def _progress(self, fraction: float | None, detail: str) -> None:
        bar = self.query_one("#an-bar", ProgressBar)
        if fraction is None:
            bar.update(total=None)
        else:
            bar.update(total=100, progress=round(fraction * 100, 1))
        self.query_one("#an-detail", Static).update(detail)

    def _log(self, lines: list[str]) -> None:
        log = self.query_one("#an-log", RichLog)
        for line in lines:
            log.write(line)

    def _finished(self, kind: str, folder: Path | None, ok: bool, message: str) -> None:
        self.set_running(False)
        self.query_one("#state", Static).update(message)
        if ok and folder:
            self._phase(message, "bold green")
            self.query_one("#an-bar", ProgressBar).update(total=100, progress=100)
            try:
                self._show_result(kind, load_result(folder))
                self.query_one("#an-tabs", TabbedContent).active = f"an-tab-{kind}"
                self.query_one(f"#an-plot-{kind}", PlotView).scroll_visible()
            except (OSError, ValueError, IndexError) as error:
                self._phase(f"Finished, but the result could not be read: {error}", "bold yellow")
        else:
            self._phase(message, "bold yellow" if self.stop_requested else "bold red")

    @work(thread=True, exit_on_error=False)
    def run_job(self, kind: str, values: dict) -> None:
        call = self.app.call_from_thread
        folder = None
        try:
            tokens = shlex.split(self.command)
            env = dict(gromacs_environment(tokens), MD_GMX_COMMAND=self.command)
            for key in ("topology", "trajectory", "index"):
                if values.get(key):
                    values[key] = str(Path(values[key]).expanduser().resolve())
            folder = Path(values["destination"]).expanduser().resolve() / f"{KINDS[kind][0]}-{uuid.uuid4().hex[:10]}"
            folder.mkdir(parents=True)
            request = dict(values, mode=kind, command=tokens)
            request_path = folder / "request.json"
            request_path.write_text(json.dumps(request, indent=2))
            worker = [sys.executable, str(Path(__file__).with_name("workflow_worker.py")), str(request_path)]
            if "wsl" in Path(tokens[0]).name.lower():
                from wsl_execution import worker_command as wsl_worker_command
                worker = wsl_worker_command(tokens, request_path, env)
            call(self._phase, f"Starting {KINDS[kind][1]} in {folder}")
            tracker = RunProgress(kind, float(values["begin"]), float(values["end"]))
            log_path = folder / "execution.log"
            with log_path.open("wb") as log:
                self.process = subprocess.Popen(worker, stdout=log, stderr=subprocess.STDOUT, env=env,
                                                start_new_session=(os.name == "posix"))
            with log_path.open("rb") as reader:
                while True:
                    done = self.process.poll() is not None
                    lines = tracker.feed(reader.read().decode(errors="replace"))
                    if lines:
                        call(self._log, lines)
                    if tracker.phase_changed:
                        call(self._phase, tracker.phase)
                    call(self._progress, *tracker.display())
                    if done:
                        break
                    time.sleep(0.5)
            if self.process.returncode == 0:
                analysed = re.search(r"Analyzed (\d+) frames", "\n".join(tracker.tail))
                call(self._progress, 1.0, (f"{int(analysed.group(1)):,} frames analysed" if analysed else "Finished")
                     + f" in {tracker.elapsed()}")
                call(self._finished, kind, folder, True,
                     f"Done in {tracker.elapsed()}. Results: {folder}")
            elif self.stop_requested:
                call(self._finished, kind, folder, False, f"Stopped. Partial files: {folder}")
            else:
                call(self._finished, kind, folder, False, tracker.failure(self.process.returncode))
        except Exception as error:  # noqa: BLE001 - every failure is shown on the screen
            call(self._finished, kind, folder, False, f"Failed: {error}")


class RunProgress:
    """Turns the worker's log into a phase, a progress fraction and an estimate of the time left.

    gmx prints "Reading frame N time T" sparsely on long runs (every frame to 20, then every 10, 100, ...),
    so between prints the frame count is projected from the measured rate. The window of each gmx pass
    comes from its command line (-b/-e, -tu) and the trajectory's span from its frame headers."""

    def __init__(self, kind: str, begin_ns: float, end_ns: float) -> None:
        self.kind = kind
        self.begin_ps, self.end_ps = begin_ns * 1000, (end_ns * 1000 if end_ns >= 0 else None)
        self.started = time.monotonic()
        self.phase, self.phase_changed = "Starting…", False
        self.span: dict | None = None
        self.pass_label = ""
        self.pass_window: tuple[float, float | None] = (self.begin_ps, self.end_ps)
        self.unit_ps = 1.0
        self.frame: int | None = None
        self.time_ps: float | None = None
        self.seen_at: float | None = None
        self.rate: float | None = None      # frames per second
        self.zero_at: float | None = None   # when gmx reported frame 0 of this pass
        self.pass_started: float | None = None
        self.partial = ""
        self.tail: list[str] = []

    def elapsed(self) -> str:
        return _clock(time.monotonic() - self.started)

    def feed(self, chunk: str) -> list[str]:
        """Lines to add to the log (frame-progress lines are shown in the progress bar instead)."""
        self.phase_changed = False
        out = []
        parts = re.split(r"[\r\n]", self.partial + chunk)
        self.partial = parts.pop()
        for line in parts:
            line = line.rstrip()
            match = FRAME.match(line)
            if match:
                self._frame(int(match.group(2)), float(match.group(3)))
                if match.group(1) == "Last":
                    out.append(line.strip())
                continue
            if not line:
                continue
            if line.startswith("[span] "):
                try:
                    self.span = json.loads(line[7:])
                except ValueError:
                    pass
                continue
            if line.startswith("[phase] "):
                self.phase, self.phase_changed = line[8:], True
                continue
            if line.startswith("[pass] "):
                self.pass_label = line[7:]
                self.phase, self.phase_changed = f"Running gmx · {self.pass_label}", True
            if "Executing:" in line:
                self._new_pass(line)
            self.tail = (self.tail + [line])[-200:]
            out.append(line)
        # gmx writes "\rReading frame N time T   " with the carriage return first, so the newest update has no
        # line end yet: count it now (it is counted again, harmlessly, once the next one arrives)
        match = FRAME.match(self.partial)
        if match and self.partial.endswith(" "):
            self._frame(int(match.group(2)), float(match.group(3)))
        return out

    def _new_pass(self, line: str) -> None:
        args = line.split("Executing:", 1)[1].split()
        self.unit_ps = 1000.0 if "-tu" in args and args[args.index("-tu") + 1:][:1] == ["ns"] else 1.0

        def option(name: str) -> float | None:
            if name in args and args.index(name) + 1 < len(args):
                try:
                    return float(args[args.index(name) + 1]) * self.unit_ps
                except ValueError:
                    return None
            return None

        self.pass_window = (option("-b") or 0.0, option("-e"))
        self.frame = self.time_ps = self.seen_at = self.rate = self.zero_at = None
        self.pass_started = time.monotonic()

    def _frame(self, frame: int, time_value: float) -> None:
        now = time.monotonic()
        if frame == 0 or self.zero_at is None:  # gmx restarts its count at the first frame it analyses
            self.zero_at = now
        elif now - self.zero_at >= 2.0:  # average since frame 0: the first frames come in a burst
            self.rate = frame / (now - self.zero_at)
        self.frame, self.time_ps, self.seen_at = frame, time_value * self.unit_ps, now

    def _bounds(self) -> tuple[float, float, float] | None:
        if not self.span:
            return None
        dt = self.span["dt_ps"] or 0.0
        start = max(self.span["first_ps"], self.pass_window[0])
        end = self.span["last_ps"] if self.pass_window[1] is None else min(self.span["last_ps"], self.pass_window[1])
        return (start, end, dt) if end > start and dt > 0 else None

    def display(self) -> tuple[float | None, str]:
        elapsed = self.elapsed()
        if self.time_ps is None:
            return None, f"elapsed {elapsed}" + (f" · {self.pass_label}" if self.pass_label else "")
        bounds = self._bounds()
        if not bounds:  # unknown length: show what is known
            return None, (f"frame {self.frame:,} · t = {self.time_ps / 1000:g} ns · elapsed {elapsed}"
                          + (f" · {self.rate:,.0f} frames/s" if self.rate else ""))
        start, end, dt = bounds
        total = int(round((end - start) / dt)) + 1
        done = (self.time_ps - start) / dt + 1
        estimated = False
        if self.rate and self.seen_at is not None:
            projected = done + self.rate * (time.monotonic() - self.seen_at)
            ceiling = _next_print(self.frame or 0) - (self.frame or 0) + done  # gmx would have printed by then
            if projected > done:
                done, estimated = min(projected, ceiling, total), True
        done = max(0.0, min(done, total))
        fraction = done / total
        detail = (f"{'~' if estimated else ''}{int(done):,} of {total:,} frames ({fraction * 100:.0f}%) · "
                  f"t ≈ {(start + (done - 1) * dt) / 1000:,.3f} ns of {end / 1000:,.3f} · elapsed {elapsed}")
        if self.rate:
            left = (total - done) / self.rate
            detail += f" · about {_clock(left)} left · {self.rate:,.0f} frames/s"
        else:
            detail += " · estimating time left…"
        if self.pass_label:
            detail += f" · {self.pass_label}"
        return fraction, detail

    def failure(self, code: int) -> str:
        """The useful part of a failure: gmx's Fatal error block if there is one, with a hint."""
        text = "\n".join(self.tail)
        fatal = re.search(r"Fatal error:\n(.+?)(?:\n\n|\nFor more information|$)", text, re.S)
        reason = " ".join(fatal.group(1).split()) if fatal else (self.tail[-1] if self.tail else f"exit code {code}")
        hint = ""
        if "inconsistent shifts" in text:
            hint = " Hint: untick 'Make molecules whole first (-pbc)' and run again."
        elif "Group" in text and ("not found" in text or "No such group" in text):
            hint = " Hint: check the group name, or give an index file that defines it."
        return f"Failed: {reason}{hint} (full log: execution.log in the run folder)"


def _next_print(frame: int) -> int:
    """The next frame number gmx prints a progress line for (every frame to 20, then every 10, 100, ...)."""
    step = 1
    while frame >= 20 * step:
        step *= 10
    return (frame // step + 1) * step


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds + 0.5))
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"
