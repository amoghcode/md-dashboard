"""Analysis tab: point it at a simulation folder, it finds the files; choose one or more analyses, the
trajectories, the data and plot formats and an output folder; the runs go one after another with live
progress, and each analysis type gets a terminal plot (all analysed trajectories overlaid) with a cursor
and a plain-language guide.

Each run is done by workflow_worker.py in its own process (so Stop ends it cleanly) and writes
<output>/<rmsd|rmsf|rog>_<trajectory>/ with the chosen data (.csv/.tsv/.xvg) and plot (.png/.svg/.pdf/
.html) files, metadata.json (settings and the exact gmx command), request.json and execution.log."""
from __future__ import annotations

import bisect
import json
import math
import os
import re
import shlex
import shutil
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
from textual.widget import Widget
from textual.widgets import (Button, Checkbox, Input, Label, ProgressBar, RichLog, Select, SelectionList, Static,
                             TabbedContent, TabPane)

from environment import gromacs_environment

# type -> (folder/file prefix, title, default group, question, gmx tool)
KINDS = {
    "RMSD": ("rmsd", "RMSD", "Backbone", "has the structure changed?", "gmx rms"),
    "RMSF": ("rmsf", "RMSF", "C-alpha", "which parts move most?", "gmx rmsf"),
    "RoG": ("rog", "Radius of gyration", "Protein", "does it stay compact?", "gmx gyrate"),
}
DATA_FORMATS = (("csv", ".csv  table, opens in Excel/LibreOffice", True), ("tsv", ".tsv  tab-separated table", False),
                ("xvg", ".xvg  gmx's own file (xmgrace)", False))
PLOT_FORMATS = (("png", ".png  image, 300 dpi", True), ("svg", ".svg  vector, editable", False),
                ("pdf", ".pdf  vector, for papers", False), ("html", ".html  interactive (browser)", False))
PALETTE = ("#5aa9e6", "#f4a259", "#7bd389", "#e05d75", "#b39ddb", "#ffd166")
MAX_SERIES = 6
FRAME = re.compile(r"^\s*(Reading|Last) frame\s+(\d+)\s+time\s+([-+0-9.eE]+)")


# ------------------------------------------------------------------------------------- finding files

def detect_files(folder: Path, depth: int = 3) -> dict[str, list[Path]]:
    """Topologies, trajectories, index and energy files in a simulation folder (and up to `depth` levels
    below it; hidden folders and gmx backups (#name#) skipped)."""
    found: dict[str, list[Path]] = {"tpr": [], "traj": [], "ndx": [], "edr": []}
    kinds = {".tpr": "tpr", ".xtc": "traj", ".trr": "traj", ".ndx": "ndx", ".edr": "edr"}
    base = len(folder.parts)
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "#")))
        if len(Path(root).parts) - base >= depth:
            dirs[:] = []
        for name in sorted(files):
            kind = kinds.get(Path(name).suffix.lower())
            if kind and not name.startswith("#"):
                found[kind].append(Path(root) / name)
    return found


def topology_for(trajectory: Path, topologies: list[Path]) -> Path | None:
    """The .tpr of a trajectory: same name (prod1.part0017.xtc -> prod1.tpr), same folder first."""
    stem = re.sub(r"\.part\d+$", "", trajectory.stem)
    same = [t for t in topologies if t.stem == stem]
    for tpr in same:
        if tpr.parent == trajectory.parent:
            return tpr
    return same[0] if same else None


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "run"


def run_labels(trajectories: list[Path]) -> dict[Path, str]:
    """Short unique names for result folders: the file name, with its folder when names repeat."""
    stems = [t.stem for t in trajectories]
    return {t: _safe(t.stem if stems.count(t.stem) == 1 else f"{t.parent.name}_{t.stem}") for t in trajectories}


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
    ticks, value = [], math.ceil(lo / step) * step
    while value <= hi + step * 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _fmt(value: float, step: float) -> str:
    decimals = max(0, min(4, -math.floor(math.log10(step)) + 1)) if step > 0 else 2
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{value:.0f}"


def braille_chart(layers: list[tuple[list[float], list[float], str]], width: int, height: int,
                  cursor_x: float | None = None) -> Text:
    """Line chart drawn with braille dots (2x4 per character). `layers` are (xs, ys, colour); a later
    layer is drawn over earlier ones (one colour per character, so only the top layer's dots show there)."""
    text = Text()
    layers = [layer for layer in layers if layer[0]]
    if not layers or width < 20 or height < 6:
        return text
    label_w = 9
    plot_w, plot_h = width - label_w, height - 2
    px_w, px_h = plot_w * 2, plot_h * 4
    values = [y for _, ys, _ in layers for y in ys]
    ymin, ymax = min(values), max(values)
    if ymax - ymin < 1e-12:
        ymin, ymax = ymin - 0.05, ymax + 0.05
    pad = (ymax - ymin) * 0.06
    ymin, ymax = ymin - pad, ymax + pad
    xmin, xmax = min(xs[0] for xs, _, _ in layers), max(xs[-1] for xs, _, _ in layers)
    xspan = (xmax - xmin) or 1.0

    def col(x: float) -> int:
        return min(px_w - 1, max(0, int((x - xmin) / xspan * (px_w - 1) + 0.5)))

    def row(y: float) -> int:
        return min(px_h - 1, max(0, px_h - 1 - int((y - ymin) / (ymax - ymin) * (px_h - 1) + 0.5)))

    def draw(xs: list[float], ys: list[float]) -> list[list[int]]:
        cells = [[0] * plot_w for _ in range(plot_h)]

        def dot(c: int, r: int) -> None:
            cells[r // 4][c // 2] |= _DOTS[r % 4][c % 2]

        columns: dict[int, list[int]] = {}  # per pixel column: lowest, highest, first, last point
        for x, y in zip(xs, ys):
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
                    r_from, r_to = pr + (first - pr) * (k - 1) / steps, pr + (first - pr) * k / steps
                    for r in range(int(round(min(r_from, r_to))), int(round(max(r_from, r_to))) + 1):
                        dot(pc + k, r)
            previous = (c, last)
        return cells

    grids = [(draw(xs, ys), colour) for xs, ys, colour in layers]
    cursor_cell = col(cursor_x) // 2 if cursor_x is not None else None
    yticks = _ticks(ymin, ymax, max(2, plot_h // 3))
    ystep = yticks[1] - yticks[0] if len(yticks) > 1 else (ymax - ymin)
    tick_rows = {min(plot_h - 1, row(v) // 4): _fmt(v, ystep) for v in yticks}
    for r in range(plot_h):
        label = tick_rows.get(r, "")
        text.append(f"{label:>{label_w - 2}} ", style="dim")
        text.append("┤" if label else "│", style="dim")
        for c in range(plot_w):
            bits, style = 0, ""
            for grid, colour in reversed(grids):
                if grid[r][c]:
                    bits, style = grid[r][c], colour
                    break
            if c == cursor_cell:
                style += " on #3a3a52"
            text.append(chr(0x2800 + bits) if bits else ("│" if c == cursor_cell else " "),
                        style=style if bits else "#55557a")
        text.append("\n")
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
    """Terminal plot of one or more series with a cursor: ←/→ step, PgUp/PgDn jump, Home/End, S running
    mean, click to place."""

    DEFAULT_CSS = "PlotView { height: 20; border: round $panel; } PlotView:focus { border: round $accent; }"
    BINDINGS = [
        Binding("left", "move(-1)", show=False), Binding("right", "move(1)", show=False),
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
        self.series: list[dict] = []   # each: label, xs, ys, mean, window, colour
        self.show_smooth = True
        self.cursor = 0                # index into the reference (longest) series
        self.smoothable = True

    @property
    def reference(self) -> dict | None:
        return max(self.series, key=lambda s: len(s["xs"])) if self.series else None

    def set_series(self, series: list[dict], smooth: bool) -> None:
        self.smoothable = smooth
        for i, item in enumerate(series):
            n = len(item["ys"])
            item["window"] = max(3, n // 25) if smooth and n >= 20 else 1
            item["mean"] = running_mean(item["ys"], item["window"]) if item["window"] > 1 else []
            item["colour"] = PALETTE[i % len(PALETTE)]
        self.series = series
        self.show_smooth = smooth and any(s["mean"] for s in series)
        ref = self.reference
        self.cursor = max(range(len(ref["ys"])), key=ref["ys"].__getitem__) if ref and ref["ys"] else 0
        self.refresh()
        self.post_message(self.Moved(self))

    def layers(self) -> list[tuple[list[float], list[float], str]]:
        if len(self.series) == 1:
            s = self.series[0]
            if self.show_smooth and s["mean"]:  # raw data steps back, the trend is drawn on top
                return [(s["xs"], s["ys"], "#3f6f96"), (s["xs"], s["mean"], "bold #f4a259")]
            return [(s["xs"], s["ys"], s["colour"])]
        return [(s["xs"], s["mean"] if self.show_smooth and s["mean"] else s["ys"], s["colour"]) for s in self.series]

    def cursor_x(self) -> float | None:
        ref = self.reference
        return ref["xs"][self.cursor] if ref and ref["xs"] else None

    def value_at(self, item: dict, x: float, mean: bool = False) -> float | None:
        xs = item["xs"]
        if not xs or x < xs[0] - 1e-9 or x > xs[-1] + 1e-9:
            return None
        i = min(len(xs) - 1, bisect.bisect_left(xs, x))
        if i > 0 and abs(xs[i - 1] - x) < abs(xs[i] - x):
            i -= 1
        values = item["mean"] if mean and item["mean"] else item["ys"]
        return values[i]

    def render(self) -> Text:
        if not self.series:
            return Text("No result yet. Run this analysis, or give an output folder that has results.", style="dim")
        size = self.content_region.size
        return braille_chart(self.layers(), size.width, size.height, self.cursor_x())

    def _changed(self) -> None:
        self.refresh()
        self.post_message(self.Moved(self))

    def action_move(self, amount: int) -> None:
        ref = self.reference
        if ref:
            n = len(ref["xs"])
            columns = max(1, (self.content_region.width - 9) * 2)
            step = amount * max(1, n // columns) if abs(amount) == 1 else int(amount / 100 * n) or amount
            self.cursor = max(0, min(n - 1, self.cursor + step))
            self._changed()

    def action_jump(self, index: int) -> None:
        ref = self.reference
        if ref:
            self.cursor = index % len(ref["xs"])
            self._changed()

    def action_toggle_smooth(self) -> None:
        if any(s["mean"] for s in self.series):
            self.show_smooth = not self.show_smooth
            self._changed()

    def on_click(self, event) -> None:
        ref = self.reference
        if ref:
            plot_w = self.content_region.width - 9
            offset = event.x - self.gutter.left - 9
            if 0 <= offset < plot_w:
                xs = [x for s in self.series for x in (s["xs"][0], s["xs"][-1])]
                target = min(xs) + (offset + 0.5) / plot_w * (max(xs) - min(xs))
                self.cursor = min(range(len(ref["xs"])), key=lambda i: abs(ref["xs"][i] - target))
                self._changed()
        self.focus()


# ----------------------------------------------------------------------------------- reading results

def _read_table(path: Path) -> tuple[str, list[float], list[float]]:
    """x label, x and y from a result's .csv/.tsv (header row) or gmx .xvg (# and @ lines)."""
    xs, ys, xlabel = [], [], "x"
    if path.suffix == ".xvg":
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("@") and "xaxis" in line and '"' in line:
                xlabel = line.split('"')[1]
            elif line and not line.startswith(("#", "@")):
                parts = line.split()
                if len(parts) >= 2:
                    xs.append(float(parts[0]))
                    ys.append(float(parts[1]))
        return xlabel, xs, ys
    import csv
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t" if path.suffix == ".tsv" else ","))
    body = [r for r in rows[1:] if len(r) >= 2]
    return rows[0][0], [float(r[0]) for r in body], [float(r[1]) for r in body]


def load_result(folder: Path) -> dict:
    """One finished run: its data (from whichever data file was written), labels, metadata and warnings."""
    request = json.loads((folder / "request.json").read_text())
    prefix = KINDS.get(request.get("mode", ""), ("rmsd",))[0]
    for ext in ("csv", "tsv", "xvg"):
        if (folder / f"{prefix}.{ext}").is_file():
            xlabel, xs, ys = _read_table(folder / f"{prefix}.{ext}")
            break
    else:
        raise ValueError("no data file (.csv, .tsv or .xvg)")
    if "ps" in xlabel.lower() and "ns" not in xlabel.lower():  # gyrate writes ps
        xs, xlabel = [x / 1000 for x in xs], "Time (ns)"
    try:
        metadata = json.loads((folder / "metadata.json").read_text())
    except (OSError, ValueError):
        metadata = {}
    try:  # gmx's own warnings (e.g. topology and trajectory atom counts differ) belong next to the result
        log = (folder / "execution.log").read_text(errors="replace")
        gmx_warnings = sorted(set(re.findall(r"^WARNING:?\s*(.+)$", log, re.M)))
    except OSError:
        gmx_warnings = []
    label = folder.name.split("_", 1)[1] if "_" in folder.name else folder.name
    return {"folder": folder, "label": label, "xs": xs, "ys": ys, "xlabel": xlabel, "metadata": metadata,
            "request": request, "gmx_warnings": gmx_warnings}


def results_in(output: Path, kind: str) -> list[dict]:
    """The newest results of one analysis type in an output folder (at most MAX_SERIES)."""
    prefix = KINDS[kind][0]
    folders = sorted((p.parent for p in output.glob(f"{prefix}_*/request.json")), key=lambda p: p.stat().st_mtime,
                     reverse=True) if output.is_dir() else []
    results = []
    for folder in folders:
        try:
            results.append(load_result(folder))
        except (OSError, ValueError, IndexError, KeyError):
            continue
        if len(results) == MAX_SERIES:
            break
    return list(reversed(results))


def _stats(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))


WHAT_IT_SHOWS = {
    "RMSD": "How far the selected atoms are from the reference structure (the .tpr) after the best overlay. A "
            "curve that rises and then flattens: the structure relaxed, then kept its shape. A curve still rising "
            "at the end: it is still changing. A sudden step: something moved as a block (a domain, a loop), or a "
            "molecule crossed the periodic box.",
    "RMSF": "How much each residue (or atom) moves around its own average position over the analysed window. "
            "Peaks are mobile parts, most often loops and chain ends; low, flat stretches are the rigid core "
            "(helices, sheets, membrane-spanning segments).",
    "RoG": "The size of the group: how far its atoms sit, on average (mass-weighted), from their centre. Flat: the "
           "molecule stays as compact as it is. A steady rise: it opens up or unfolds. A drop: it packs more "
           "tightly.",
}


def describe_run(kind: str, result: dict) -> Text:
    """This run's numbers in plain words. Facts with their numbers; no fixed thresholds."""
    xs, ys = result["xs"], result["ys"]
    text = Text()
    n = len(ys)
    if n < 2:
        return Text("Too few points to describe (one frame?). Use a longer time window.\n", style="yellow")
    mean, sd = _stats(ys)
    if kind == "RMSF":
        unit = "residue" if "res" in result["xlabel"].lower() else "atom"
        text.append(f"{n} {unit}s, mean {mean:.3f} nm (SD {sd:.3f}).\n")
        order = sorted(range(n), key=lambda i: ys[i], reverse=True)
        text.append(f"Most mobile {unit}s: " + ", ".join(f"{xs[i]:g} ({ys[i]:.3f})" for i in order[:8]) + " nm.\n")
        ends = [i for i in order[:8] if i < 5 or i >= n - 5]
        if ends:
            text.append(f"{len(ends)} of these are within 5 {unit}s of an end of the list; ends are usually "
                        "flexible, so the peaks inside the chain are the more telling ones.\n")
        text.append("Least mobile: " + ", ".join(f"{xs[i]:g}" for i in sorted(order[-5:])) + ".\n")
        return text
    quarter = max(1, n // 4)
    q1, q3, q4 = ys[:quarter], ys[2 * quarter:3 * quarter] or ys[:quarter], ys[-quarter:]
    m1, m3, m4 = _stats(q1)[0], _stats(q3)[0], _stats(q4)
    peak = max(range(n), key=ys.__getitem__)
    span = f"{xs[0]:g}-{xs[-1]:g} ns"
    if kind == "RMSD":
        text.append(f"{n} frames over {span}. Starts at {ys[0]:.3f} nm, highest {ys[peak]:.3f} nm at "
                    f"{xs[peak]:g} ns. Last quarter: {m4[0]:.3f} ± {m4[1]:.3f} nm.\n")
        if m4[0] > ys[0]:
            smooth = running_mean(ys, max(3, n // 25))
            reach = next((xs[i] for i, v in enumerate(smooth) if v >= 0.9 * m4[0]), None)
            if reach is not None:
                text.append(f"The running mean first reaches 90% of the last-quarter level at about {reach:g} ns; "
                            "frames before that are the settling-in period.\n")
    else:
        text.append(f"{n} frames over {span}. Mean {mean:.3f} ± {sd:.3f} nm. First quarter {m1:.3f} nm, "
                    f"last quarter {m4[0]:.3f} nm ({(m4[0] - m1) / m1 * 100:+.1f}%).\n")
    drift = m4[0] - m3
    compare = "smaller" if abs(drift) <= max(m4[1], 1e-4) else "larger"  # 1e-4 nm: below gmx's output precision
    text.append(f"Third to last quarter: {abs(drift):.3f} nm {'higher' if drift > 0 else 'lower'}, {compare} than "
                f"the frame-to-frame scatter (SD {m4[1]:.3f} nm)")
    text.append(" - it has levelled off over this window.\n" if compare == "smaller" else
                " - it is still changing at the end of this window.\n", style="bold")
    return text


def explain(kind: str, results: list[dict]) -> Text:
    """The guide under a plot: what the quantity is, then each trajectory's numbers, then a comparison."""
    text = Text()
    text.append("What it shows  ", style="bold")
    text.append(WHAT_IT_SHOWS[kind] + "\n")
    for i, result in enumerate(results):
        text.append("\n")
        text.append("■ " if len(results) > 1 else "", style=PALETTE[i % len(PALETTE)])
        text.append(f"{result.get('label', 'This run')}  ", style="bold")
        text.append(describe_run(kind, result))
    if len(results) > 1 and all(len(r["ys"]) >= 4 for r in results):
        if kind == "RMSF":
            ranked = sorted(results, key=lambda r: _stats(r["ys"])[0])
            text.append("\nMean RMSF, lowest first: " + ", ".join(f"{r['label']} {_stats(r['ys'])[0]:.3f}"
                                                                   for r in ranked) + " nm.\n")
        else:
            last = lambda r: _stats(r["ys"][-max(1, len(r["ys"]) // 4):])  # noqa: E731
            ranked = sorted(results, key=lambda r: last(r)[0])
            text.append("\nLast-quarter means, lowest first: " + ", ".join(
                f"{r['label']} {last(r)[0]:.3f} ± {last(r)[1]:.3f}" for r in ranked) + " nm. Differences smaller "
                "than the ± values are within normal fluctuation.\n")
    text.append("\nCompare runs with the same group and time window (e.g. wild type vs mutant) rather than "
                "against a fixed cut-off.", style="dim")
    return text


def default_index(tpr: Path, target: Path, tokens: list[str]) -> Path:
    """The run's default groups (gmx make_ndx on its .tpr) written to `target`."""
    result = subprocess.run(tokens + ["make_ndx", "-f", str(tpr), "-o", str(target)], input="q\n",
                            capture_output=True, text=True, timeout=120, env=gromacs_environment(tokens))
    if result.returncode or not target.is_file():
        raise RuntimeError((result.stderr.strip().splitlines() or ["gmx make_ndx failed"])[-1])
    return target


# --------------------------------------------------------------------------------------------- pane

class AnalysisPane(Horizontal):
    """Left: the inputs, card by card. Right: checklist, progress and the plots."""

    DEFAULT_CSS = """
    AnalysisPane { height: 1fr; }
    #an-left { width: 2fr; padding-right: 1; }
    #an-right { width: 3fr; min-width: 60; padding-left: 1; }
    AnalysisPane .an-card { border: round $panel; padding: 0 1; height: auto; margin-bottom: 1; }
    AnalysisPane .an-card:disabled { opacity: 60%; }
    AnalysisPane .an-card Input, AnalysisPane .an-card Select { width: 100%; }
    AnalysisPane .an-label { color: $text-muted; margin-top: 1; }
    AnalysisPane .an-hint { color: $text-muted; height: auto; }
    AnalysisPane .an-row { height: auto; }
    AnalysisPane .an-row Button { margin-right: 1; }
    AnalysisPane .an-grid { layout: grid; grid-size: 2; grid-columns: 22 1fr; grid-gutter: 0 1; height: auto; }
    AnalysisPane .an-grid > Static { padding-top: 1; color: $text-muted; }
    AnalysisPane SelectionList { height: auto; max-height: 12; }
    AnalysisPane #an-log { height: 10; border: round $panel; }
    AnalysisPane .an-bar-row { height: 1; }
    AnalysisPane .an-bar-row Static { width: 12; color: $text-muted; }
    AnalysisPane TabbedContent { height: auto; }
    AnalysisPane .an-readout, AnalysisPane .an-guide, AnalysisPane .an-files { height: auto; margin: 0 1; }
    AnalysisPane .an-guide { margin-top: 1; }
    AnalysisPane .an-files { margin-top: 1; color: $text-muted; }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.found: dict[str, list[Path]] = {"tpr": [], "traj": [], "ndx": [], "edr": []}
        self.spans: dict[Path, dict | None] = {}
        self.folder: Path | None = None
        self.process: subprocess.Popen | None = None
        self.running = False
        self.stop_requested = False
        self.queue: list[dict] = []
        self.results: dict[str, list[dict]] = {}
        self.group_cache: dict[str, tuple[list[str], Path | None, str]] = {}  # source -> (names, index made, note)
        self.groups_source: str | None = None

    # -- layout
    def compose(self):
        with VerticalScroll(id="an-left"):
            with Vertical(classes="an-card", id="an-card-folder") as card:
                card.border_title = "1 · Simulation folder"
                yield Static("The folder of a finished (or running) simulation. Everything in it is found: "
                             "topologies (.tpr), trajectories (.xtc/.trr), index files (.ndx).", classes="an-hint")
                yield Input(id="an-folder", placeholder="/home/me/md/run1 or D:\\md\\run1")
                with Horizontal(classes="an-row"):
                    yield Button("Find files", id="an-detect", variant="primary")
                yield Static("", id="an-found", classes="an-hint")
            with Vertical(classes="an-card", id="an-card-kinds") as card:
                card.border_title = "2 · Analyses (one or more)"
                for kind, (_, title, group, question, tool) in KINDS.items():
                    yield Checkbox(f"{title}: {question}  ({tool})", value=kind == "RMSD", id=f"an-kind-{kind}")
                yield Static("Groups are read from the run (its .tpr, or the index file chosen in card 3).",
                             classes="an-hint", id="an-groups-hint")
                with Vertical(classes="an-grid"):
                    for kind, (_, title, group, _, _) in KINDS.items():
                        yield Static(f"{title} group")
                        yield Select([], prompt="find files first", id=f"an-group-{kind}")
                    yield Static("Start (ns)")
                    yield Input(value="0", id="an-begin")
                    yield Static("End (ns, -1 = all)")
                    yield Input(value="-1", id="an-end")
                yield Checkbox("Make molecules whole first (RMSD, radius of gyration)", value=True, id="an-pbc")
                yield Static("Untick if gmx stops with 'inconsistent shifts', e.g. when the trajectory holds "
                             "fewer atoms than the .tpr (water removed when it was saved).", classes="an-hint")
            with Vertical(classes="an-card", id="an-card-files") as card:
                card.border_title = "3 · Files"
                yield Static("Trajectories to analyse (each with each analysis):", classes="an-label")
                yield SelectionList(id="an-trajs")
                yield Static("Topology (.tpr)", classes="an-label")
                yield Select([("Same name as each trajectory", "auto")], value="auto", allow_blank=False,
                             id="an-topology")
                yield Static("Index file", classes="an-label")
                yield Select([("None (standard groups)", "")], value="", allow_blank=False, id="an-index")
            with Vertical(classes="an-card", id="an-card-data") as card:
                card.border_title = "4 · Data output"
                for ext, label, on_ in DATA_FORMATS:
                    yield Checkbox(label, value=on_, id=f"an-data-{ext}")
            with Vertical(classes="an-card", id="an-card-plots") as card:
                card.border_title = "5 · Plot output"
                for ext, label, on_ in PLOT_FORMATS:
                    yield Checkbox(label, value=on_, id=f"an-plotfmt-{ext}")
            with Vertical(classes="an-card", id="an-card-out") as card:
                card.border_title = "6 · Output folder"
                yield Input(id="an-out", placeholder="<simulation folder>/analysis")
                yield Static("Each run gets a folder named after the analysis and trajectory, e.g. rmsd_md/. "
                             "Existing results with the same name are replaced (you are asked first).",
                             classes="an-hint")
                with Horizontal(classes="an-row"):
                    yield Button("Run", id="an-run", variant="success", disabled=True)
                    yield Button("Stop", id="an-stop", variant="error", disabled=True)
            yield Static("Thermodynamic analysis (energy, temperature, pressure, density) is planned.",
                         classes="an-hint")
        with VerticalScroll(id="an-right"):
            with Vertical(classes="an-card", id="an-card-status") as card:
                card.border_title = "Checklist"
                yield Static("", id="an-check")
            with Vertical(classes="an-card", id="an-card-progress") as card:
                card.border_title = "Progress"
                yield Static("Not running.", id="an-phase", markup=False)
                with Horizontal(classes="an-bar-row"):
                    yield Static("All runs")
                    yield ProgressBar(id="an-overall", total=100, show_eta=False)
                with Horizontal(classes="an-bar-row"):
                    yield Static("This run")
                    yield ProgressBar(id="an-bar", total=100, show_eta=False)
                yield Static("", id="an-detail", markup=False)
                yield RichLog(id="an-log", wrap=True, max_lines=3000, markup=False)
            with Vertical(classes="an-card", id="an-card-results") as card:
                card.border_title = "Plots · one per analysis (click a plot, then ←/→, PgUp/PgDn, Home/End, S)"
                with TabbedContent(id="an-tabs"):
                    for kind, (_, title, _, _, _) in KINDS.items():
                        with TabPane(title, id=f"an-tab-{kind}"):
                            yield Static("", id=f"an-head-{kind}", classes="an-files")
                            yield PlotView(id=f"an-plot-{kind}")
                            yield Static("", id=f"an-readout-{kind}", classes="an-readout")
                            yield Static("", id=f"an-guide-{kind}", classes="an-guide")
                            yield Static("", id=f"an-files-{kind}", classes="an-files", markup=False)

    def on_mount(self) -> None:
        self._update()

    def on_show(self) -> None:
        """Opening the tab with a GROMACS-TUI project open starts from that project's folder."""
        folder = self.query_one("#an-folder", Input)
        if folder.value.strip() or self.running:
            return
        try:
            project = self.app.query_one("GromacsPrepPane").project
        except Exception:  # noqa: BLE001 - no GROMACS-TUI pane (tests) or nothing open
            project = None
        if project:
            folder.value = str(project.root)
            self._detect()

    # -- helpers
    def _q(self, selector, kind=None):
        return self.query_one(selector, kind) if kind else self.query_one(selector)

    def _path(self, text: str) -> Path:
        from prep_pipeline import user_path  # Windows/WSL path forms, as in GROMACS-TUI
        return user_path(text)

    def chosen_kinds(self) -> list[str]:
        return [k for k in KINDS if self._q(f"#an-kind-{k}", Checkbox).value]

    def chosen_trajs(self) -> list[Path]:
        return [Path(v) for v in self._q("#an-trajs", SelectionList).selected]

    def chosen(self, prefix: str, formats) -> list[str]:
        return [ext for ext, *_ in formats if self._q(f"#{prefix}-{ext}", Checkbox).value]

    def topology(self, trajectory: Path) -> Path | None:
        value = self._q("#an-topology", Select).value
        return topology_for(trajectory, self.found["tpr"]) if value == "auto" else Path(value)

    def output(self) -> Path | None:
        text = self._q("#an-out", Input).value.strip()
        return self._path(text) if text else None

    # -- finding files
    @on(Button.Pressed, "#an-detect")
    @on(Input.Submitted, "#an-folder")
    def _detect(self) -> None:
        text = self._q("#an-folder", Input).value.strip()
        if not text:
            self._q("#an-found", Static).update(Text("Give the simulation folder first.", style="yellow"))
            return
        folder = self._path(text)
        self._q("#an-found", Static).update("Looking…")
        self._detect_worker(folder)

    @work(thread=True, exclusive=True, group="an-detect", exit_on_error=False)
    def _detect_worker(self, folder: Path) -> None:
        from analysis_backend.analysis_utils import trajectory_span
        if not folder.is_dir():
            self.app.call_from_thread(self._show_found, folder, None, {}, f"{folder} is not a folder.")
            return
        found = detect_files(folder)
        spans = {t: trajectory_span(str(t)) for t in found["traj"]}
        self.app.call_from_thread(self._show_found, folder, found, spans, "")

    def _show_found(self, folder: Path, found: dict | None, spans: dict, error: str) -> None:
        widget = self._q("#an-found", Static)
        trajs = self._q("#an-trajs", SelectionList)
        trajs.clear_options()
        if error or not found:
            self.found, self.spans, self.folder = {"tpr": [], "traj": [], "ndx": [], "edr": []}, {}, None
            widget.update(Text(error or "Nothing found.", style="red"))
            self._update()
            return
        self.found, self.spans, self.folder = found, spans, folder
        rel = lambda p: str(p.relative_to(folder)) if p.is_relative_to(folder) else str(p)  # noqa: E731
        summary = Text()
        summary.append(f"{len(found['tpr'])} topolog{'y' if len(found['tpr']) == 1 else 'ies'} (.tpr), "
                       f"{len(found['traj'])} trajector{'y' if len(found['traj']) == 1 else 'ies'}, "
                       f"{len(found['ndx'])} index file(s)", style="bold")
        if found["edr"]:
            summary.append(f", {len(found['edr'])} energy file(s) (.edr, for thermodynamic analysis later)")
        if not found["traj"]:
            summary.append("\nNo .xtc/.trr here: run the simulation first, or choose the folder that has them.",
                           style="yellow")
        elif not found["tpr"]:
            summary.append("\nNo .tpr here: analyses need the run's .tpr.", style="yellow")
        widget.update(summary)
        # trajectories, longest first; preselect the longest that has a matching topology (production)
        order = sorted(found["traj"], key=lambda t: -(spans.get(t) or {}).get("frames", 0))
        best = next((t for t in order if topology_for(t, found["tpr"])), None)
        for t in order:
            span, tpr = spans.get(t), topology_for(t, found["tpr"])
            label = Text(rel(t), style="bold")
            if span:
                label.append(f"  {span['first_ps'] / 1000:g}-{span['last_ps'] / 1000:g} ns · {span['frames']:,} frames")
            label.append(f"  · {rel(tpr)}" if tpr else "  · no .tpr of the same name", style="dim" if tpr else "yellow")
            trajs.add_option((label, str(t), t == best))
        topology = self._q("#an-topology", Select)
        topology.set_options([("Same name as each trajectory", "auto")] + [(rel(p), str(p)) for p in found["tpr"]])
        topology.value = "auto"
        index = self._q("#an-index", Select)
        index.set_options([("None (standard groups)", "")] + [(rel(p), str(p)) for p in found["ndx"]])
        index.value = ""
        out = self._q("#an-out", Input)
        if not out.value.strip() or out.value.strip().endswith("/analysis"):
            out.value = str(folder / "analysis")
        self._load_all_results()
        self._load_groups()
        self._update()

    # -- the checklist and which cards are open
    @on(SelectionList.SelectedChanged, "#an-trajs")
    @on(Select.Changed, "#an-topology")
    @on(Select.Changed, "#an-index")
    def _group_source_changed(self) -> None:
        self._load_groups()

    def _group_source(self) -> tuple[str, str] | None:
        """Where the group list comes from: ("ndx", file) or ("tpr", file) of the first selected trajectory."""
        index = self._q("#an-index", Select).value
        if index:
            return "ndx", str(index)
        trajs = self.chosen_trajs()
        tpr = self.topology(trajs[0]) if trajs else (self.found["tpr"][0] if self.found["tpr"] else None)
        return ("tpr", str(tpr)) if tpr else None

    def _load_groups(self) -> None:
        source = self._group_source()
        if not source:
            return
        if source[1] in self.group_cache:
            self._show_groups(source[1])
        else:
            self._q("#an-groups-hint", Static).update(f"Reading groups from {Path(source[1]).name}…")
            self._groups_worker(source, self.app.gromacs_command_text())

    @work(thread=True, exclusive=True, group="an-groups", exit_on_error=False)
    def _groups_worker(self, source: tuple[str, str], command: str) -> None:
        kind, path = source
        names, made, note = [], None, ""
        try:
            if kind == "ndx":
                from analysis_backend.gmx_options import read_index_groups
                names = list(read_index_groups(path))
            else:  # gmx make_ndx lists the default groups of the run
                import tempfile
                made = Path(tempfile.mkdtemp(prefix="md-dashboard-groups-")) / f"{Path(path).stem}.ndx"
                default_index(Path(path), made, shlex.split(command))
                from analysis_backend.gmx_options import read_index_groups
                names = list(read_index_groups(str(made)))
        except Exception as error:  # noqa: BLE001 - fall back to the standard names
            names, made = ["System", "Protein", "Protein-H", "C-alpha", "Backbone", "MainChain", "SideChain"], None
            note = f"Could not read the groups ({error}); standard groups listed."
        self.group_cache[path] = (names, made, note)
        self.app.call_from_thread(self._show_groups, path)

    def _show_groups(self, path: str) -> None:
        names, made, note = self.group_cache[path]
        self.groups_source = path
        for kind, (_, _, default, _, _) in KINDS.items():
            select = self._q(f"#an-group-{kind}", Select)
            current = select.value
            select.set_options([(name, name) for name in names])
            if current in names:
                select.value = current
            elif default in names:
                select.value = default
        where = "index file" if not made and not note else ".tpr"
        self._q("#an-groups-hint", Static).update(
            Text(note, style="yellow") if note else
            f"{len(names)} groups from the {where} {Path(path).name}.")
        self._update()

    @on(Checkbox.Changed)
    @on(SelectionList.SelectedChanged)
    @on(Select.Changed)
    @on(Input.Changed)
    def _inputs_changed(self, event) -> None:
        if getattr(event, "input", None) is not None and event.input.id == "an-out":
            self._load_all_results()
        self._update()

    def plan(self) -> tuple[list[dict], list[str]]:
        """The runs the current choices make, and what is still missing (in card order)."""
        missing: list[str] = []
        if not self.folder:
            missing.append("1 · give the simulation folder and press Find files")
        kinds, trajs = self.chosen_kinds(), self.chosen_trajs()
        if not kinds:
            missing.append("2 · tick at least one analysis")
        else:
            for kind in kinds:
                if self._q(f"#an-group-{kind}", Select).value in (Select.BLANK, None):
                    missing.append(f"2 · choose the {KINDS[kind][1]} group")
            try:
                begin, end = float(self._q("#an-begin", Input).value), float(self._q("#an-end", Input).value)
                if begin < 0 or (end != -1 and end <= begin):
                    missing.append("2 · time window: start ≥ 0 and end after start (or -1)")
            except ValueError:
                missing.append("2 · start and end must be numbers (ns)")
        if not trajs:
            missing.append("3 · select at least one trajectory")
        for t in trajs:
            if not self.topology(t):
                missing.append(f"3 · no .tpr for {t.name}: choose the topology")
        if not self.chosen("an-data", DATA_FORMATS):
            missing.append("4 · tick at least one data format")
        if not self.output():
            missing.append("6 · give the output folder")
        jobs = []
        if not missing:
            labels = run_labels(trajs)
            for t in trajs:
                for kind in kinds:
                    jobs.append({"kind": kind, "traj": t, "tpr": self.topology(t),
                                 "folder": self.output() / f"{KINDS[kind][0]}_{labels[t]}", "state": "waiting"})
        return jobs, missing

    def _update(self) -> None:
        jobs, missing = self.plan()
        found = bool(self.folder and self.found["traj"] and self.found["tpr"])
        kinds, trajs = bool(self.chosen_kinds()), bool(self.chosen_trajs())
        data = bool(self.chosen("an-data", DATA_FORMATS))
        editable = not self.running
        self._q("#an-card-folder").disabled = not editable
        self._q("#an-card-kinds").disabled = not (editable and found)
        self._q("#an-card-files").disabled = not (editable and found and kinds)
        self._q("#an-card-data").disabled = not (editable and found and kinds and trajs)
        self._q("#an-card-plots").disabled = not (editable and found and kinds and trajs and data)
        self._q("#an-card-out").disabled = not (found and kinds and trajs and data)
        self._q("#an-out", Input).disabled = not editable
        self._q("#an-pbc", Checkbox).disabled = not (editable and found) or self.chosen_kinds() == ["RMSF"]
        self._q("#an-run", Button).disabled = self.running or bool(missing)
        self._q("#an-stop", Button).disabled = not self.running
        self._render_checklist(jobs, missing)

    def _render_checklist(self, jobs: list[dict], missing: list[str]) -> None:
        text = Text()
        steps = [
            ("Simulation folder", bool(self.folder and self.found["traj"])),
            ("Analyses", bool(self.chosen_kinds())),
            ("Files", bool(self.chosen_trajs()) and all(self.topology(t) for t in self.chosen_trajs())),
            ("Data output", bool(self.chosen("an-data", DATA_FORMATS))),
            ("Plot output", True),
            ("Output folder", bool(self.output())),
        ]
        for i, (name, ok) in enumerate(steps, 1):
            text.append("  ✓ " if ok else "  ○ ", style="green" if ok else "yellow")
            detail = ""
            if name == "Analyses" and ok:
                detail = ", ".join(KINDS[k][1] for k in self.chosen_kinds())
            elif name == "Files" and self.chosen_trajs():
                detail = ", ".join(t.name for t in self.chosen_trajs())
            elif name == "Data output":
                detail = ", ".join("." + e for e in self.chosen("an-data", DATA_FORMATS))
            elif name == "Plot output":
                plots = self.chosen("an-plotfmt", PLOT_FORMATS)
                detail = ", ".join("." + e for e in plots) if plots else "none (data only)"
            elif name == "Output folder" and self.output():
                detail = str(self.output())
            text.append(f"{i} {name}", style="bold" if ok else "")
            text.append(f"  {detail}\n" if detail else "\n", style="dim")
        if self.queue:  # the current or last batch, with each run's outcome
            jobs_shown = self.queue
            text.append("\nRuns\n" if self.running else "\nLast runs\n", style="bold")
            marks = {"waiting": ("·", "dim"), "running": ("▶", "bold cyan"), "done": ("✓", "green"),
                     "failed": ("✗", "red"), "stopped": ("■", "yellow"), "skipped": ("–", "dim")}
            for job in jobs_shown:
                mark, style = marks[job["state"]]
                text.append(f"  {mark} {KINDS[job['kind']][1]} · {job['traj'].name}", style=style)
                if job.get("note"):
                    text.append(f"  {job['note']}", style="dim")
                text.append("\n")
        if self.running:
            pass
        elif missing:
            text.append("\n○ NOT READY", style="bold yellow")
            text.append(f" · next: {missing[0]}", style="yellow")
        else:
            n_k, n_t = len({j['kind'] for j in jobs}), len({j['traj'] for j in jobs})
            text.append(f"\n● READY: {len(jobs)} run(s) = {n_k} analys{'is' if n_k == 1 else 'es'} × "
                        f"{n_t} trajector{'y' if n_t == 1 else 'ies'}, one after another. Press Run.",
                        style="bold green")
        self._q("#an-check", Static).update(text)

    # -- results
    def _load_all_results(self) -> None:
        out = self.output()
        for kind in KINDS:
            self._show_results(kind, results_in(out, kind) if out else [])

    def _show_results(self, kind: str, results: list[dict]) -> None:
        self.results[kind] = results
        head = self._q(f"#an-head-{kind}", Static)
        plot = self._q(f"#an-plot-{kind}", PlotView)
        if not results:
            head.update("")
            plot.set_series([], smooth=False)
            for part in ("readout", "guide", "files"):
                self._q(f"#an-{part}-{kind}", Static).update("")
            return
        first = results[-1]["request"]
        window = f"{first.get('begin', '0')} to {first.get('end', '-1')} ns".replace("to -1 ns", "to end")
        heading = Text(f"{len(results)} result(s) in {results[-1]['folder'].parent} · group {first.get('group', '?')} "
                       f"· {window}" + (f" (showing the newest {MAX_SERIES})" if len(results) == MAX_SERIES else ""))
        if len(results) > 1:  # colour key for the overlaid trajectories
            heading.append("\n")
            for i, r in enumerate(results):
                heading.append("■ ", style=PALETTE[i % len(PALETTE)])
                heading.append(f"{r['label']}   ", style="bold")
        head.update(heading)
        plot.set_series([dict(label=r["label"], xs=r["xs"], ys=r["ys"]) for r in results], smooth=kind != "RMSF")
        guide = explain(kind, results)
        warnings = sorted({f"{r['label']}: gmx: {w}" if len(results) > 1 else f"gmx: {w}"
                           for r in results for w in r["gmx_warnings"]})
        warnings += [w for r in results for w in (r["metadata"].get("warnings") or [])][:6]
        if warnings:
            guide.append("\n\nChecks\n", style="bold")
            for warning in dict.fromkeys(warnings):
                guide.append(f"• {warning}\n", style="yellow")
        self._q(f"#an-guide-{kind}", Static).update(guide)
        files = []
        for r in results:
            names = sorted(p.name for p in r["folder"].iterdir() if p.suffix in
                           (".csv", ".tsv", ".xvg", ".png", ".svg", ".pdf", ".html"))
            files.append(f"{r['folder'].name}/: {', '.join(names)}")
        self._q(f"#an-files-{kind}", Static).update("Files\n" + "\n".join(files))

    @on(PlotView.Moved)
    def _cursor_moved(self, event: PlotView.Moved) -> None:
        plot = event.plot
        kind = (plot.id or "").removeprefix("an-plot-")
        results = self.results.get(kind) or []
        x = plot.cursor_x()
        if not results or x is None:
            return
        line = Text()
        line.append(f"{results[0]['xlabel']} {x:g}", style="bold")
        for i, item in enumerate(plot.series):
            value = plot.value_at(item, x)
            if value is None:
                continue
            colour = "#5aa9e6" if len(plot.series) == 1 else item["colour"]
            name = KINDS[kind][1].split(" ")[0] if len(plot.series) == 1 else item["label"]
            line.append(f"   {name} {value:.4f} nm", style=f"bold {colour}")
            mean = plot.value_at(item, x, mean=True)
            if plot.show_smooth and item["mean"] and len(plot.series) == 1 and mean is not None:
                line.append(f"   running mean ({item['window']} points) {mean:.4f} nm", style="#f4a259")
        if len(plot.series) > 1 and plot.show_smooth:
            line.append("   (lines: running means; S shows the raw data)", style="dim")
        self._q(f"#an-readout-{kind}", Static).update(line)

    # -- running
    @on(Button.Pressed, "#an-run")
    def _run(self) -> None:
        jobs, missing = self.plan()
        if missing or not jobs:
            return
        try:
            if not shlex.split(self.app.gromacs_command_text()):
                raise ValueError
        except (ValueError, AttributeError):
            self._q("#an-phase", Static).update(Text("Choose a GROMACS command on the Home tab first.", style="red"))
            return
        existing = [j["folder"] for j in jobs if j["folder"].exists()]
        foreign = [f for f in existing if not (f / "request.json").is_file()]
        if foreign:
            self._q("#an-phase", Static).update(Text(
                f"{foreign[0]} exists and was not made by this tool; choose another output folder.", style="red"))
            return
        if existing:
            from ui_common import ConfirmDialog
            names = "\n".join(f"  {f.name}" for f in existing[:12]) + ("\n  …" if len(existing) > 12 else "")
            self.app.push_screen(ConfirmDialog(f"Replace these earlier results in {existing[0].parent}?\n\n{names}"),
                                 lambda ok: self._start(jobs, existing) if ok else None)
        else:
            self._start(jobs, [])

    def _start(self, jobs: list[dict], replace: list[Path]) -> None:
        for folder in replace:
            shutil.rmtree(folder, ignore_errors=True)
        self.queue, self.running, self.stop_requested = jobs, True, False
        self._q("#an-log", RichLog).clear()
        self._q("#an-overall", ProgressBar).update(total=100, progress=0)
        self._update()
        settings = {
            "index": self._q("#an-index", Select).value or "",
            "begin": self._q("#an-begin", Input).value.strip(), "end": self._q("#an-end", Input).value.strip(),
            "pbc": self._q("#an-pbc", Checkbox).value,
            "formats": self.chosen("an-data", DATA_FORMATS), "plots": self.chosen("an-plotfmt", PLOT_FORMATS),
            "groups": {k: str(self._q(f"#an-group-{k}", Select).value) for k in KINDS},
            "group_index": {src: str(ndx) for src, (_, ndx, _) in self.group_cache.items() if ndx},
            "batch": uuid.uuid4().hex[:10],
        }
        self._run_queue(jobs, settings, self.app.gromacs_command_text())

    @on(Button.Pressed, "#an-stop")
    def _stop(self) -> None:
        if self.running:
            self.stop_requested = True
            self._kill()
            self._q("#an-phase", Static).update("Stopping…")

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

    def _phase(self, text: str, style: str = "bold") -> None:
        self._q("#an-phase", Static).update(Text(text, style=style))

    def _progress(self, overall: float, fraction: float | None, detail: str) -> None:
        self._q("#an-overall", ProgressBar).update(total=100, progress=round(overall * 100, 1))
        bar = self._q("#an-bar", ProgressBar)
        if fraction is None:
            bar.update(total=None)
        else:
            bar.update(total=100, progress=round(fraction * 100, 1))
        self._q("#an-detail", Static).update(detail)

    def _log(self, lines: list[str]) -> None:
        log = self._q("#an-log", RichLog)
        for line in lines:
            log.write(line)

    def _job_changed(self, job: dict) -> None:
        self._render_checklist(self.queue, [])
        if job["state"] == "done":
            out = job["folder"].parent
            self._show_results(job["kind"], results_in(out, job["kind"]))
            self._q("#an-tabs", TabbedContent).active = f"an-tab-{job['kind']}"

    def _finished(self, summary: str, style: str) -> None:
        self.running = False
        self._phase(summary, style)
        self._update()

    @work(thread=True, exit_on_error=False, group="an-run")
    def _run_queue(self, jobs: list[dict], settings: dict, command: str) -> None:
        call = self.app.call_from_thread
        started = time.monotonic()
        try:
            tokens = shlex.split(command)
            env = dict(gromacs_environment(tokens), MD_GMX_COMMAND=command)
            for n, job in enumerate(jobs):
                if self.stop_requested:
                    job["state"] = "skipped"
                    call(self._job_changed, job)
                    continue
                job["state"] = "running"
                call(self._job_changed, job)
                title = f"Run {n + 1} of {len(jobs)}: {KINDS[job['kind']][1]} · {job['traj'].name}"
                call(self._phase, title)
                call(self._log, [f"===== {title} ====="])
                ok, note = self._run_one(job, settings, tokens, env, n, len(jobs), title)
                job["state"] = "done" if ok else ("stopped" if self.stop_requested else "failed")
                job["note"] = note
                call(self._job_changed, job)
            done = sum(j["state"] == "done" for j in jobs)
            failed = [j for j in jobs if j["state"] == "failed"]
            elapsed = _clock(time.monotonic() - started)
            if self.stop_requested:
                call(self._finished, f"Stopped after {done} of {len(jobs)} run(s) ({elapsed}).", "bold yellow")
            elif failed:
                call(self._finished, f"{done} of {len(jobs)} run(s) done, {len(failed)} failed ({elapsed}). "
                                     f"First failure: {failed[0]['note']}", "bold red")
            else:
                call(self._finished, f"All {len(jobs)} run(s) done in {elapsed}. Results: {jobs[0]['folder'].parent}",
                     "bold green")
            call(self._progress, 1.0 if not self.stop_requested else done / len(jobs), 1.0 if done else 0.0,
                 f"{done} of {len(jobs)} run(s) done in {elapsed}")
        except Exception as error:  # noqa: BLE001 - every failure is shown on the screen
            call(self._finished, f"Failed: {error}", "bold red")

    def _run_one(self, job: dict, settings: dict, tokens: list[str], env: dict, n: int, total: int,
                 title: str) -> tuple[bool, str]:
        call = self.app.call_from_thread
        folder: Path = job["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        index = settings["index"]
        if not index:  # the run's own default groups, so any listed group works
            made = settings["group_index"].get(str(job["tpr"]))
            try:
                if made and Path(made).is_file():
                    shutil.copy2(made, folder / "groups.ndx")
                else:
                    default_index(job["tpr"], folder / "groups.ndx", tokens)
                index = str(folder / "groups.ndx")
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                call(self._log, [f"Could not make the default index ({error}); using standard group names."])
        request = {"mode": job["kind"], "command": tokens, "topology": str(job["tpr"]),
                   "trajectory": str(job["traj"]), "index": index,
                   "group": settings["groups"][job["kind"]], "begin": settings["begin"], "end": settings["end"],
                   "pbc": settings["pbc"], "formats": settings["formats"], "plots": settings["plots"],
                   "batch": settings["batch"], "destination": str(folder.parent)}
        request_path = folder / "request.json"
        request_path.write_text(json.dumps(request, indent=2))
        worker = [sys.executable, str(Path(__file__).with_name("workflow_worker.py")), str(request_path)]
        if "wsl" in Path(tokens[0]).name.lower():
            from wsl_execution import worker_command as wsl_worker_command
            worker = wsl_worker_command(tokens, request_path, env)
        tracker = RunProgress(job["kind"], float(settings["begin"]), float(settings["end"]))
        log_path = folder / "execution.log"
        with log_path.open("wb") as log:
            self.process = subprocess.Popen(worker, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=folder,
                                            start_new_session=(os.name == "posix"))
        with log_path.open("rb") as reader:
            while True:
                done = self.process.poll() is not None
                lines = tracker.feed(reader.read().decode(errors="replace"))
                if lines:
                    call(self._log, lines)
                if tracker.phase_changed:
                    call(self._phase, f"{title} · {tracker.phase}")
                fraction, detail = tracker.display()
                call(self._progress, (n + (fraction or 0.0)) / total, fraction, detail)
                if done:
                    break
                time.sleep(0.5)
        if self.process.returncode == 0:
            return True, f"{tracker.elapsed()}"
        if self.stop_requested:
            return False, "stopped"
        return False, tracker.failure(self.process.returncode).removeprefix("Failed: ")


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
