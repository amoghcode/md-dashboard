import csv
import json
import textwrap

import benchmark as bm

FAKE_GMX = textwrap.dedent("""\
    #!/bin/bash
    # Stand-in for gmx: answers instantly with the output benchmark.py parses.
    case "$1" in
      --version)
        echo "GROMACS version:    2026.2"; echo "Precision:          mixed"
        echo "GPU support:        CUDA"; echo "SIMD instructions:  AVX2_256"
        echo "Data prefix:  PREFIX"; exit 0 ;;
      solvate) echo "SOL 2700" >> topol.top; touch water.gro; exit 0 ;;
      grompp) for ((i=1;i<=$#;i++)); do [ "${!i}" = "-o" ] && j=$((i+1)) && touch "${!j}"; done; exit 0 ;;
      mdrun)
        name=bench; for ((i=1;i<=$#;i++)); do [ "${!i}" = "-deffnm" ] && j=$((i+1)) && name="${!j}"; done
        [ "$name" = em ] && touch em.gro && exit 0
        args="$*"
        { echo "   dt                             = 0.002"; echo "There are: 8100 Atoms"
          [[ "$args" == *"-update auto"* ]] && echo "PP task will update and constrain coordinates on the GPU"
          echo "                 (ns/day)    (hour/ns)"
          t=0; r=1
          for ((i=1;i<=$#;i++)); do j=$((i+1)); [ "${!i}" = "-ntomp" ] && t="${!j}"; [ "${!i}" = "-ntmpi" ] && r="${!j}"; done
          if [ "$t" = 0 ]; then speed=50; [[ "$args" == *"-nb cpu"* ]] || speed=400
          elif [[ "$args" == *"-nb cpu"* ]]; then n=$((t*r)); [ $n -gt 8 ] && n=8; extra=0; [ $r -gt 1 ] && extra=2; speed=$((n*10 + extra))
          else n=$t; [ $n -gt 4 ] && n=4; speed=$((300 + n*20)); [ $t -ge 16 ] && speed=$((speed + 2)); fi
          if [[ "$args" == *"-nb cpu"* ]]; then echo "Performance:       $speed.000        0.480"
          else echo "Performance:      $speed.000        0.060        1.000       8.100"; fi
        } > "$name.log"; exit 0 ;;
    esac
    exit 1
""")


def fake_gmx(tmp_path):
    top = tmp_path / "prefix" / "share" / "gromacs" / "top" / "oplsaa.ff"
    top.mkdir(parents=True)
    gmx = tmp_path / "gmx"
    gmx.write_text(FAKE_GMX.replace("PREFIX", str(tmp_path / "prefix")))
    gmx.chmod(0o755)
    return gmx


def test_parse_log_new_and_old_formats():
    new = "There are: 81743 Atoms\nPerformance:       83.621        0.287        2.066           39.557\n"
    found = bm.parse_log(new)
    assert found["ns_per_day"] == 83.621 and found["ms_per_step"] == 2.066 and found["atoms"] == 81743
    old = "   dt  = 0.002\nThere are: 1000 Atoms\nPerformance:       172.8        0.139\n"
    found = bm.parse_log(old)
    assert abs(found["ms_per_step"] - 1.0) < 0.01          # 0.139 h/ns at 2 fs ≈ 1 ms/step


def test_mdrun_command_and_gpu_detection():
    gpu = bm.mdrun_command(["gmx"], "x.tpr", "bench", "gpu-all", "8", 10000)
    assert "-update" in gpu and gpu[gpu.index("-update") + 1] == "auto" and "-ntomp" in gpu and "-resethway" in gpu
    cpu = bm.mdrun_command(["gmx"], "x.tpr", "bench", "cpu", "auto", 10000, tune_pme=False)
    assert "-ntmpi" not in cpu and "-notunepme" in cpu
    assert bm.gpu_available({"gpu": "CUDA"}, {"gpus": "RTX"}) and not bm.gpu_available({"gpu": "CUDA"}, {})
    assert not bm.gpu_available({"gpu": "disabled"}, {"gpus": "RTX"})


def test_full_run_with_a_stand_in_gmx(tmp_path, monkeypatch):
    gmx = fake_gmx(tmp_path)
    monkeypatch.setattr(bm, "machine_info", lambda: {"cpu": "Test CPU", "logical_cpus": "8", "gpus": "Test GPU"})
    monkeypatch.setattr(bm, "running_mdruns", lambda exclude=frozenset(): [])
    out = tmp_path / "out"
    code = bm.main(["--gmx", str(gmx), "--out", str(out), "--systems", "water-24k", "--threads", "4,8",
                    "--steps", "2000"])
    assert code == 0
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert len(rows) == 6 and all(r["status"] == "ok" for r in rows)       # 3 modes x 2 thread counts
    cpu = next(r for r in rows if r["mode"] == "cpu" and r["threads"] == "4")
    gpu = next(r for r in rows if r["mode"] == "gpu-all" and r["threads"] == "8")
    assert float(cpu["ns_per_day"]) == 40.0 and float(gpu["ns_per_day"]) == 380.0
    assert "update on GPU" in gpu["note"] and cpu["atoms"] == "8100"
    summary = (out / "summary.md").read_text()
    assert "Fastest set-up per system" in summary and "380.0 ns/day" in summary


def test_refuses_while_another_mdrun_runs(tmp_path, monkeypatch):
    gmx = fake_gmx(tmp_path)
    monkeypatch.setattr(bm, "running_mdruns", lambda exclude=frozenset(): [(123, "gmx mdrun -deffnm md")])
    assert bm.main(["--gmx", str(gmx), "--out", str(tmp_path / "o"), "--systems", "water-24k"]) == 2


def test_thread_scan_finds_fastest_and_efficient(tmp_path, monkeypatch):
    gmx = fake_gmx(tmp_path)
    monkeypatch.setattr(bm, "machine_info", lambda: {"cpu": "Test", "logical_cpus": "16", "physical_cores": "8",
                                                     "gpus": "Test GPU"})
    monkeypatch.setattr(bm, "running_mdruns", lambda exclude=frozenset(): [])
    monkeypatch.setattr(bm.os, "cpu_count", lambda: 16)
    out = tmp_path / "out"
    assert bm.main(["--gmx", str(gmx), "--out", str(out), "--systems", "water-24k", "--modes", "cpu,gpu-all",
                    "--threads", "scan", "--rank-scan", "--steps", "2000"]) == 0
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert len(rows) == 4 + 4 + 5                           # cpu 2..16 + 4 rank splits + gpu 1..16
    rec = json.loads((out / "recommended.json").read_text())
    # CPU: speed grows to 8 threads then flat; splitting into ranks adds 2 ns/day -> fastest 2x8,
    # but 8 threads on one rank is within 5 % with fewer threads
    assert rec["cpu"]["fastest"] == "2x8" and rec["cpu"]["setting"] == "8"
    # GPU: flat beyond 4 threads (16 is 2 ns/day faster) -> 4 threads is within 5 %
    assert rec["gpu"]["setting"] == "4" and rec["gpu"]["fastest"] == "16"
    assert (out / "threads.csv").exists() and "## CPU threads" in (out / "summary.md").read_text()
    if (out / "results.png").exists():
        assert (out / "threads.png").exists()


def test_gromacs_tui_thread_flags():
    import pytest
    import prep_pipeline as pp
    assert pp.thread_flags("auto") == ""
    assert pp.thread_flags("8") == " -ntmpi 1 -ntomp 8 -pin on"
    assert pp.thread_flags("2x8") == " -ntmpi 2 -ntomp 8 -pin on" == pp.thread_flags("2×8")
    with pytest.raises(ValueError):
        pp.thread_flags("lots")
    project = pp.Project.__new__(pp.Project)
    project.settings = pp.Settings(threads="2x4", device="gpu")
    project.root = project.meta = None
    assert "-ntmpi 2 -ntomp 4 -npme 1 -pin on" in pp.Project.commands(project, "md", ("gmx",), None)[1]
    assert pp.thread_flags("8", mpi=True) == " -ntomp 8 -pin on"


def test_repeats_own_tpr_and_sustained(tmp_path, monkeypatch):
    gmx = fake_gmx(tmp_path)
    monkeypatch.setattr(bm, "machine_info", lambda: {"cpu": "Test", "logical_cpus": "16", "physical_cores": "8", "gpus": "Test GPU"})
    monkeypatch.setattr(bm, "running_mdruns", lambda exclude=frozenset(): [])
    monkeypatch.setattr(bm, "gpu_sample", lambda: {"gpu_temp_c": 70.0, "gpu_sm_clock_mhz": 1500.0,
                                                   "gpu_power_w": 80.0})
    monkeypatch.setattr(bm.os, "cpu_count", lambda: 16)
    own = tmp_path / "membrane.tpr"
    own.write_bytes(b"tpr")
    out = tmp_path / "out"
    assert bm.main(["--gmx", str(gmx), "--out", str(out), "--tpr", f"mine={own}", "--modes", "gpu-all",
                    "--threads", "4,8", "--repeats", "3", "--sustained", "0.02", "--steps", "2000"]) == 0
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert {r["system"] for r in rows} == {"mine"}          # own .tpr only: no preset systems
    assert all(r["repeats"] == "3" and r["sd"] == "0.0" and r["samples"].count(";") == 2 for r in rows)
    assert len(list((out / "runs").glob("mine_gpu-all_r1_t4_rep*"))) == 3
    assert (out / "sustained.json").exists() and (out / "sustained.csv").exists()
    assert "± SD" in (out / "summary.md").read_text()
    bm.SYSTEMS.pop("mine", None)


def test_sustained_handles_delayed_progress_reports(tmp_path, monkeypatch):
    """mdrun's progress lines can arrive late; the speed must be averaged over the gap, not spike."""
    fake = tmp_path / "gmx"
    fake.write_text("""#!/usr/bin/env python3
import sys, time
for step, pause in ((1000, 1.2), (2000, 1.2), (3000, 3.6), (6000, 1.2), (7000, 1.2)):
    sys.stderr.write(f"\\\\rstep {step}, will finish soon"); sys.stderr.flush(); time.sleep(pause)
open("sustained.log", "w").write("Performance:       57.000        0.42\\\\n")
""")
    fake.chmod(0o755)
    monkeypatch.setattr(bm, "gpu_sample", lambda: {})
    result = bm.Result("sys", "t", "gpu-all", "GPU", "4", ns_per_day=60.0, ms_per_step=2.88, status="ok")
    info = bm.sustained(result, tmp_path / "x.tpr", tmp_path, [str(fake)], dict(bm.os.environ), 0.2, interval=1.2)
    speeds = [float(r["ns_per_day"]) for r in csv.DictReader(open(tmp_path / "sustained.csv")) if r["ns_per_day"]]
    assert speeds and max(speeds) < 3 * min(speeds)        # no burst after the late report
    assert info["whole_run_ns_per_day"] == 57.0


def test_silent_mdrun_failure_does_not_crash(tmp_path):
    fake = tmp_path / "gmx"
    fake.write_text("#!/bin/sh\nexit 9\n")
    fake.chmod(0o755)
    result = bm.Result("s", "t", "gpu-all", "GPU", "4")
    bm.run_one(result, tmp_path / "x.tpr", tmp_path / "runs", [str(fake)], {}, 2000, 60)
    assert result.status == "failed" and "code 9" in result.note


def test_own_tpr_names_never_collide_or_replace_standard_systems(tmp_path, monkeypatch):
    gmx = fake_gmx(tmp_path)
    monkeypatch.setattr(bm, "machine_info", lambda: {"cpu": "Test", "logical_cpus": "16", "gpus": "Test GPU"})
    monkeypatch.setattr(bm, "running_mdruns", lambda exclude=frozenset(): [])
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir(); (tmp_path / "run=1").mkdir()
    for f in (tmp_path / "a" / "bench.tpr", tmp_path / "b" / "bench.tpr", tmp_path / "run=1" / "benchMEM.tpr"):
        f.write_bytes(b"tpr")
    out = tmp_path / "out"
    before = dict(bm.SYSTEMS)
    try:
        assert bm.main(["--gmx", str(gmx), "--out", str(out), "--modes", "gpu-all", "--threads", "4,8",
                        "--steps", "2000", "--tpr", str(tmp_path / "a" / "bench.tpr"),
                        "--tpr", str(tmp_path / "b" / "bench.tpr"),
                        "--tpr", str(tmp_path / "run=1" / "benchMEM.tpr")]) == 0
        systems = {r["system"] for r in csv.DictReader(open(out / "results.csv"))}
        assert systems == {"bench", "bench_2", "own-benchMEM"}
        assert bm.SYSTEMS["benchMEM"].kind == "download"
        # the advice comes from an own system, not the largest standard one
        assert json.loads((out / "recommended.json").read_text())["gpu"]["system"] in systems
    finally:
        bm.SYSTEMS.clear(); bm.SYSTEMS.update(before)
