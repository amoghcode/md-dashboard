import csv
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
          if [[ "$args" == *"-nb cpu"* ]]; then echo "Performance:       50.000        0.480"
          else echo "Performance:      400.000        0.060        1.000       8.100"; fi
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
    cpu = next(r for r in rows if r["mode"] == "cpu")
    gpu = next(r for r in rows if r["mode"] == "gpu-all")
    assert float(cpu["ns_per_day"]) == 50.0 and float(gpu["ns_per_day"]) == 400.0
    assert "update on GPU" in gpu["note"] and cpu["atoms"] == "8100"
    summary = (out / "summary.md").read_text()
    assert "Fastest set-up per system" in summary and "400.0 ns/day" in summary


def test_refuses_while_another_mdrun_runs(tmp_path, monkeypatch):
    gmx = fake_gmx(tmp_path)
    monkeypatch.setattr(bm, "running_mdruns", lambda exclude=frozenset(): [(123, "gmx mdrun -deffnm md")])
    assert bm.main(["--gmx", str(gmx), "--out", str(tmp_path / "o"), "--systems", "water-24k"]) == 2
