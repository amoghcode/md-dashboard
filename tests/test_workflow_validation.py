"""Analysis input checks, progress parsing and the terminal plot."""
import struct
import sys
import time
from types import SimpleNamespace

import pytest

from workflow_validation import validate_analysis


def _xtc(path, times, natoms=3):
    """Frame headers good enough for trajectory_span (magic, natoms, step, time, then padding)."""
    with open(path, "wb") as handle:
        for i, t in enumerate(times):
            handle.write(struct.pack(">iiif", 1995, natoms, i * 100, t) + b"\0" * 60)


@pytest.mark.parametrize("empty_group", [False, True])
def test_validation_reads_only_the_topology(tmp_path, monkeypatch, empty_group):
    opened = []
    universe = SimpleNamespace(atoms=[1, 2, 3], select_atoms=lambda selection: [] if empty_group else [1, 2, 3])

    def make(*args):
        opened.append(args)
        return universe

    monkeypatch.setitem(sys.modules, "MDAnalysis", SimpleNamespace(Universe=make))
    topology, trajectory = tmp_path / "run.tpr", tmp_path / "run.xtc"
    topology.touch()
    _xtc(trajectory, [0.0, 10.0, 20.0, 100.0])
    request = dict(topology=str(topology), trajectory=str(trajectory), group="System", begin="0", end="-1")
    if empty_group:
        with pytest.raises(ValueError, match="empty"):
            validate_analysis(request)
    else:
        result = validate_analysis(request)
        assert result["last_ns"] == pytest.approx(0.1) and result["frames"] == 11
    assert opened == [(str(topology),)]  # never the (possibly huge) trajectory


def test_validation_survives_an_unreadable_topology(tmp_path, monkeypatch):
    def broken(*args):
        raise ValueError("unsupported tpx version")

    monkeypatch.setitem(sys.modules, "MDAnalysis", SimpleNamespace(Universe=broken))
    (tmp_path / "a.tpr").touch()
    _xtc(tmp_path / "a.xtc", [0.0, 1.0])
    result = validate_analysis(dict(topology=str(tmp_path / "a.tpr"), trajectory=str(tmp_path / "a.xtc"),
                                    group="Backbone", begin="0", end="-1"))
    assert any("pre-check skipped" in w for w in result["warnings"])


def test_window_outside_the_trajectory_is_rejected(tmp_path):
    (tmp_path / "a.tpr").touch()
    _xtc(tmp_path / "a.xtc", [0.0, 1000.0])
    with pytest.raises(ValueError, match="no overlap"):
        validate_analysis(dict(topology=str(tmp_path / "a.tpr"), trajectory=str(tmp_path / "a.xtc"),
                               group="Backbone", begin="5", end="-1"))


def test_progress_follows_gmx_frames_and_window():
    from workflow_ui import RunProgress, _next_print
    tracker = RunProgress("RMSD", 470, 490)
    tracker.feed('[span] {"first_ps": 467469.0, "last_ps": 500000.0, "dt_ps": 1.0, "frames": 32532}\n'
                 "[phase] Running gmx\n[RMSD] Executing: gmx rms -s a.tpr -f a.xtc -tu ns -b 470 -e 490\n")
    assert tracker.phase == "Running gmx" and tracker.unit_ps == 1000.0
    lines = tracker.feed("\rReading frame       0 time  470.000   \rReading frame    5000 time  475.000   ")
    assert lines == []  # frame lines feed the bar, not the log
    fraction, detail = tracker.display()
    assert fraction == pytest.approx(5001 / 20001, rel=1e-3) and "of 20,001 frames" in detail
    assert [_next_print(f) for f in (5, 20, 150, 200, 5000)] == [6, 30, 160, 300, 6000]


def test_failure_message_names_the_gmx_error_and_a_hint():
    from workflow_ui import RunProgress
    tracker = RunProgress("RMSD", 0, -1)
    tracker.feed("Fatal error:\nThere are inconsistent shifts over periodic boundaries in a molecule type\n\n")
    message = tracker.failure(1)
    assert "inconsistent shifts" in message and "untick" in message


def test_chart_and_guide_render():
    from workflow_ui import braille_chart, explain, running_mean
    xs = [i / 10 for i in range(200)]
    ys = [0.1 + 0.1 * (1 - 0.9 ** i) for i in range(200)]
    chart = braille_chart([(xs, ys, "blue"), (xs, running_mean(ys, 9), "orange")], 80, 15, cursor_x=5.0)
    assert len(chart.plain.splitlines()) == 15 and any("\u2800" < ch <= "\u28ff" for ch in chart.plain)
    guide = explain("RMSD", [{"label": "md", "xs": xs, "ys": ys, "xlabel": "Time (ns)"}]).plain
    assert "levelled off" in guide and "Last quarter" in guide
    two = explain("RMSD", [{"label": "wt", "xs": xs, "ys": ys, "xlabel": "Time (ns)"},
                           {"label": "mut", "xs": xs, "ys": [y + 0.1 for y in ys], "xlabel": "Time (ns)"}]).plain
    assert "Last-quarter means, lowest first: wt" in two
    rmsf = explain("RMSF", [{"label": "md", "xs": list(range(1, 31)), "ys": [0.1] * 29 + [0.5],
                             "xlabel": "Residue"}]).plain
    assert "Most mobile residues: 30 (0.500)" in rmsf


def test_detection_pairs_trajectories_with_their_topology(tmp_path):
    from workflow_ui import detect_files, run_labels, topology_for
    for name in ("md.tpr", "md.xtc", "nvt.tpr", "nvt.xtc", "prod1.tpr", "prod1.part0017.xtc", "index.ndx",
                 "#md.xtc.1#", ".hidden/x.xtc", "a/md.xtc"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    found = detect_files(tmp_path)
    names = sorted(p.relative_to(tmp_path).as_posix() for p in found["traj"])
    assert names == ["a/md.xtc", "md.xtc", "nvt.xtc", "prod1.part0017.xtc"]
    assert [p.name for p in found["ndx"]] == ["index.ndx"]
    assert topology_for(tmp_path / "prod1.part0017.xtc", found["tpr"]).name == "prod1.tpr"
    assert topology_for(tmp_path / "a" / "md.xtc", found["tpr"]) == tmp_path / "md.tpr"
    labels = run_labels(found["traj"])
    assert labels[tmp_path / "a" / "md.xtc"] == "a_md" and labels[tmp_path / "nvt.xtc"] == "nvt"


def test_installed_optional_package_is_ready_and_missing_one_not_installed():
    from environment import _package_check
    installed = _package_check("pytest", optional=True)
    assert installed.status == "ready"
    missing = _package_check("surely-not-a-real-package-xyz", optional=True)
    assert missing.status == "not installed" and missing.install_spec


def test_pymbar_is_listed_as_optional():
    from environment import OPTIONAL_PACKAGES, OPTIONAL_PURPOSE
    assert "pymbar" in OPTIONAL_PACKAGES and "pymbar" in OPTIONAL_PURPOSE


def test_default_index_reports_gmx_failure(tmp_path):
    import pytest
    from workflow_ui import default_index
    with pytest.raises(RuntimeError):
        default_index(tmp_path / "missing.tpr", tmp_path / "out.ndx", ["false"])
