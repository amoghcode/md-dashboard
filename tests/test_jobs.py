import json
import os
from datetime import datetime
from pathlib import Path

import pytest

import jobs
from models import RunStatus

START = datetime(2026, 12, 7, 19, 40, 0)


def header(nsteps=10000, dt=0.002):
    return (f"                      :-) GROMACS - gmx mdrun, 2026.4 (-:\n\nInput Parameters:\n"
            f"   dt                             = {dt}\n   nsteps                         = {nsteps}\n\n")


def started(when=START):
    return f"Started mdrun on rank 0 {when.strftime('%a %b %d %H:%M:%S %Y').replace(' 0', '  ')}\n\n"


def block(step, dt=0.002, temperature=300.0):
    return (f"           Step           Time\n{step:>15d}{step * dt:>15.5f}\n\n   Energies (kJ/mol)\n"
            f"      Potential    Kinetic En.   Total Energy  Conserved En.    Temperature\n"
            f"   -8.09927e+04    1.47132e+04   -6.62795e+04   -6.62970e+04    {temperature:.5e}\n\n")


def touch(path: Path, when: datetime):
    os.utime(path, (when.timestamp(), when.timestamp()))


def test_tracker_reads_incrementally_and_measures_speed_from_the_log(tmp_path):
    log = tmp_path / "md.log"
    log.write_text(header() + started() + block(0))
    touch(log, START)
    tracker = jobs.LogTracker(log)
    assert tracker.update()
    state = tracker.state()
    assert (state.status, state.current_step, state.total_steps, state.dt_ps) == (RunStatus.RUNNING, 0, 10000, 0.002)
    assert tracker.speed_ns_day(state) is None  # no time has passed yet

    with open(log, "a") as handle:
        handle.write(block(5000, temperature=301.5) + "WARNING: LINCS rotated\n")
    touch(log, START.replace(minute=50))     # 10 ps in 10 minutes
    assert tracker.update()
    state = tracker.state()
    assert state.current_step == 5000 and state.temperature_k == pytest.approx(301.5)
    assert tracker.speed_ns_day(state) == pytest.approx(10 / 1000 * 86400 / 600)
    assert state.warning_count == 1
    assert not tracker.update()               # nothing new: no work
    assert tracker.state().warning_count == 1  # counted once


def test_tracker_handles_blocks_split_across_reads(tmp_path):
    log = tmp_path / "md.log"
    text = header() + "WARNING one\n" + started() + "".join(block(s) for s in range(0, 10001, 500)) \
        + "WARNING two\nFinished mdrun on rank 0\nPerformance:      123.4        0.2\n"
    log.write_text(text)
    tracker = jobs.LogTracker(log)
    rounds = 0
    while tracker.update(budget=97) or tracker.catching_up:
        rounds += 1
        if tracker.catching_up:
            assert tracker.state().status is RunStatus.COMPLETE  # preview of the file's end
            assert tracker.speed_ns_day(tracker.state()) == pytest.approx(123.4)
    assert rounds > 20
    state = tracker.state()
    assert state.status is RunStatus.COMPLETE and state.current_step == 10000
    assert state.warning_count == 2 and tracker.start_ps == 0.0


def test_appended_continuation_updates_target_and_restarts_speed_clock(tmp_path):
    log = tmp_path / "md.log"
    log.write_text(header(nsteps=10000) + started() + block(0) + block(5000))
    tracker = jobs.LogTracker(log)
    tracker.update()
    later = START.replace(hour=21)
    with open(log, "a") as handle:
        handle.write(header(nsteps=-1) + started(later) + block(5000) + block(6000))
    touch(log, later.replace(minute=50))   # START is 19:40, so later is 21:40
    tracker.update()
    state = tracker.state()
    assert state.total_steps is None                        # nsteps = -1: runs until stopped
    assert tracker.start_ps == pytest.approx(10.0) and tracker.start_wall == later.timestamp()
    assert tracker.speed_ns_day(state) == pytest.approx(2 / 1000 * 86400 / 600)


def test_truncated_log_is_read_again(tmp_path):
    log = tmp_path / "md.log"
    log.write_text(header() + started() + block(0) + block(500) + "WARNING x\n")
    tracker = jobs.LogTracker(log)
    tracker.update()
    log.write_text(header() + started() + block(0))
    tracker.update()
    assert tracker.state().current_step == 0 and tracker.state().warning_count == 0


def test_log_from_args(tmp_path):
    assert jobs.log_from_args(["gmx", "mdrun", "-deffnm", "npt"], tmp_path) == tmp_path / "npt.log"
    assert jobs.log_from_args(["gmx", "mdrun", "-g", "/x/run.log"], tmp_path) == Path("/x/run.log")
    assert jobs.log_from_args(["gmx_mpi", "mdrun"], tmp_path) == tmp_path / "md.log"
    (tmp_path / "md.part0001.log").write_text("")
    (tmp_path / "md.part0002.log").write_text("")
    assert jobs.log_from_args(["gmx", "mdrun", "-deffnm", "md", "-noappend"], tmp_path) == \
        tmp_path / "md.part0002.log"


def fake_process(proc: Path, pid: int, args: list[str], cwd: Path, start_ticks: int = 500):
    folder = proc / str(pid)
    folder.mkdir(parents=True)
    (folder / "cmdline").write_bytes("\0".join(args).encode() + b"\0")
    (folder / "cwd").symlink_to(cwd)
    (folder / "stat").write_text(f"{pid} (gmx) S " + " ".join(["0"] * 16) + f" {start_ticks} 0 0\n")


def test_finds_mdrun_processes_and_collapses_mpi_ranks(tmp_path):
    proc, run = tmp_path / "proc", tmp_path / "run"
    run.mkdir()
    proc.mkdir()
    (proc / "stat").write_text("cpu 1 2 3\nbtime 1700000000\n")
    fake_process(proc, 101, ["gmx", "mdrun", "-deffnm", "md", "-nsteps", "5000"], run)
    fake_process(proc, 102, ["gmx", "mdrun", "-deffnm", "md", "-nsteps", "5000"], run)  # second rank
    fake_process(proc, 103, ["python", "mdrun.py"], run)
    fake_process(proc, 104, ["/opt/gromacs/bin/gmx", "grompp", "-f", "md.mdp"], run)
    fake_process(proc, 105, ["/opt/gromacs/bin/gmx", "-quiet", "mdrun", "-deffnm", "eq"], run)
    found = sorted(jobs.find_mdrun_processes(proc), key=lambda p: p.pid)
    assert [(p.pid, p.log.name, p.nsteps) for p in found] == [(101, "md.log", 5000), (105, "eq.log", None)]
    ticks = os.sysconf("SC_CLK_TCK")
    assert found[0].started == pytest.approx(1700000000 + 500 / ticks)


def test_board_names_project_steps_and_tracks_finished_processes(tmp_path):
    proc, project = tmp_path / "proc", tmp_path / "protein_run"
    (project / ".md-dashboard").mkdir(parents=True)
    proc.mkdir()
    (project / ".md-dashboard" / "project.json").write_text(json.dumps({
        "settings": {"mode": "readymade", "stages": [{"key": "step7_production", "title": "Production"}]},
        "steps": {"step7_production": {"status": "running"}}}))
    log = project / "step7_production.log"
    log.write_text(header(nsteps=500000) + started() + block(0) + block(1000))
    fake_process(proc, 200, ["gmx", "mdrun", "-deffnm", "step7_production"], project)
    board = jobs.JobBoard(proc=proc)
    (view,) = board.refresh()
    assert view.name == "protein_run · Production" and view.status == "running"
    assert view.project_root == project and view.step_key == "step7_production" and view.process.pid == 200
    assert view.state.progress_percent == pytest.approx(0.2)

    (proc / "200" / "cmdline").write_bytes(b"")     # the process has gone
    (view,) = board.refresh()
    assert view.status == "stopped" and view.process is None


def test_board_watches_folders_and_reports_unfinished_logs_honestly(tmp_path):
    runs = tmp_path / "runs"
    (runs / "a").mkdir(parents=True)
    (runs / "b" / ".hidden").mkdir(parents=True)
    (runs / "a" / "md.log").write_text(header() + started() + block(0) + "Finished mdrun on rank 0\n")
    (runs / "b" / "md.log").write_text(header() + started() + block(0) + block(500))
    (runs / "b" / "analysis.log").write_text("rmsd run\n")
    (runs / "b" / ".hidden" / "md.log").write_text(header())
    board = jobs.JobBoard(watch=[str(runs)], find_processes=False)
    views = board.refresh()
    assert [(v.name, v.status) for v in views] == [("b/md", "not running here"), ("a/md", "complete")]
    assert all(v.watched for v in views)


def test_stopped_by_signal_is_not_complete_and_nsteps_override_is_kept(tmp_path):
    log = tmp_path / "prod.log"
    log.write_text(header(nsteps=10000) + "Overriding nsteps with value passed on the command line: 250000 steps, "
                   "500 ps\n" + started() + block(0) + "Received the TERM signal, stopping within 100 steps\n\n"
                   + block(10500) + "Finished mdrun on rank 0 Mon Dec  7 19:52:14 2026\n")
    board = jobs.JobBoard(watch=[str(log)], find_processes=False)
    (view,) = board.refresh()
    assert view.status == "stopped" and view.state.total_steps == 250000
    assert "TERM signal" in view.state.error_message
    with open(log, "a") as handle:                   # continued with -cpi and run to the end
        handle.write(started() + block(10500) + block(250000) + "Finished mdrun on rank 0\n")
    (view,) = board.refresh()
    assert view.status == "complete"


def test_only_real_mdrun_logs_are_picked_up(tmp_path):
    real = tmp_path / "md.log"
    real.write_text(header())
    capture = tmp_path / "terminal.log"
    capture.write_text("### Running Production\n+ gmx mdrun -deffnm md\n" + header())
    old = tmp_path / "old.log"
    old.write_text("Log file opened on Mon Jan  1 10:00:00 2018\nHost: node1\n")
    assert jobs.is_mdrun_log(real) and jobs.is_mdrun_log(old) and not jobs.is_mdrun_log(capture)


def test_minimisation_reports_steps_not_time(tmp_path):
    log = tmp_path / "em.log"
    log.write_text(header(nsteps=50000).replace("   dt", "   integrator                     = steep\n   dt")
                   + started() + block(382, dt=1.0) + "Finished mdrun on rank 0\n")
    (view,) = jobs.JobBoard(watch=[str(log)], find_processes=False).refresh()
    assert view.minimisation and view.status == "complete" and view.speed_ns_day is None
    import monitor_tab
    assert monitor_tab.row_cells(view)["time"] == "382 EM steps"
    assert monitor_tab.row_cells(view)["progress"].plain.endswith("100.0%")


def test_maxh_and_remote_signals_count_as_stopped(tmp_path):
    for i, line in enumerate(("Received the remote INT/TERM signal, stopping within 200 steps\n",
                              "Step 200: Run time exceeded 0.990 hours, will terminate the run within 200 steps\n")):
        folder = tmp_path / f"r{i}"
        folder.mkdir()
        (folder / "md.log").write_text(header(nsteps=10000) + started() + block(0) + line + block(200)
                                       + "Finished mdrun on rank 0\n")
    views = jobs.JobBoard(watch=[str(tmp_path)], find_processes=False).refresh()
    assert sorted(v.status for v in views) == ["stopped", "stopped"]


def test_mdrun_found_after_global_options():
    assert jobs.is_mdrun_command(["gmx", "-quiet", "-nobackup", "mdrun", "-deffnm", "md"])
    assert not jobs.is_mdrun_command(["gmx", "grompp", "-f", "mdrun.mdp"])
