import json
import os
import subprocess
import time
from pathlib import Path

import pytest

import prep_pipeline as pp

PDB = """\
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA AGLY A   1       1.000   0.000   0.000  0.50  0.00           C
ATOM      3  CA BGLY A   1       1.100   0.000   0.000  0.50  0.00           C
HETATM    4  N   MSE A   2       2.000   0.000   0.000  1.00  0.00           N
HETATM    5 SE   MSE A   2       3.000   0.000   0.000  1.00  0.00          SE
ATOM      6  N   ALA B   1       5.000   0.000   0.000  1.00  0.00           N
HETATM    7  O   HOH A 101       9.000   0.000   0.000  1.00  0.00           O
HETATM    8 ZN    ZN A 102       8.000   0.000   0.000  1.00  0.00          ZN
END
"""


def fake_get(url, timeout=30):
    if url.endswith(".pdb"):
        return PDB.encode()
    return json.dumps({"struct": {"title": "Test"}, "exptl": [{"method": "X-RAY DIFFRACTION"}],
                       "rcsb_entry_info": {"resolution_combined": [1.5]}}).encode()


def test_user_path_accepts_windows_and_quotes():
    assert pp.user_path(r"D:\test-md\2QV8.pdb") == Path("/mnt/d/test-md/2QV8.pdb")
    assert pp.user_path('"/tmp/a b"') == Path("/tmp/a b")


def test_fetch_cleans_and_keeps_modified_residues(tmp_path):
    result = pp.fetch_pdb("1abc", tmp_path, chains=["A"], get=fake_get)
    lines = result.path.read_text().splitlines()
    atoms = [l for l in lines if l.startswith("ATOM")]
    assert result.path.name == "1ABC_clean.pdb" and (tmp_path / "1ABC.pdb").exists()
    assert not any(l.startswith("HETATM") for l in lines)
    assert any(" SD  MET A   2" in l for l in atoms)          # MSE -> MET, SE -> SD
    assert sum(" CA " in l for l in atoms) == 1               # altloc B dropped
    assert not any(l[21] == "B" for l in atoms)               # chain filter
    assert result.removed == {"HOH": 1, "ZN": 1} and result.chains == ["A", "B"]
    assert result.title == "Test" and result.resolution == 1.5


def test_fetch_rejects_bad_ids_and_missing_chains(tmp_path):
    with pytest.raises(ValueError, match="not a PDB ID"):
        pp.fetch_pdb("XYZ", tmp_path, get=fake_get)
    with pytest.raises(ValueError, match="no chain"):
        pp.fetch_pdb("1abc", tmp_path, chains=["Q"], get=fake_get)


def _gro(path, n):
    lines = ["t", str(n)] + [f"    1SOL     OW{i + 1:>5}   0.000   0.000   0.000" for i in range(n)] + ["   1.0   1.0   1.0"]
    path.write_text("\n".join(lines) + "\n")


def _charmm_folder(tmp_path):
    base = tmp_path / "cg"
    base.mkdir()
    (base / "topol.top").write_text("[ moleculetype ]\nSOL 2\n[ atoms ]\n1 OW 1 SOL OW 1 0 16\n"
                                    "[ system ]\nx\n[ molecules ]\nSOL 3\n")
    (base / "step6.0_minimization.mdp").write_text("integrator = steep\n")
    (base / "step7_production.mdp").write_text("integrator = md\n")
    _gro(base / "step5_input.gro", 3)
    _gro(base / "step5_input_other.gro", 5)
    return base


def test_ready_made_lists_structures_and_prefers_topology_match(tmp_path):
    base = _charmm_folder(tmp_path)
    system = pp.detect_ready_made(base)
    assert system.expected_atoms == 3
    assert [name for name, _ in system.candidates] == ["step5_input.gro", "step5_input_other.gro"]
    assert system.structure.name == "step5_input.gro"
    chosen = pp.detect_ready_made(base, "step5_input_other.gro")
    assert chosen.structure.name == "step5_input_other.gro"
    assert chosen.stages[0]["coords"] == "step5_input_other.gro"
    assert any("WARNING" in note for note in chosen.notes)


def test_stop_marks_dead_step_and_start_over_archives(tmp_path):
    project = pp.Project(tmp_path)
    project.settings = pp.Settings(mode="pdb", structure="x.pdb")
    project._reset_records()
    project.records["topology"].status = "running"
    project.save()
    assert project.stop("topology") is False                 # no process: just marked stopped
    assert project.records["topology"].status == "stopped"
    archive = project.start_over()
    assert archive and archive.exists() and not project.exists()


def test_force_stop_kills_a_step_that_ignores_sigterm(tmp_path):
    fake = tmp_path / "gmx"
    fake.write_text("#!/bin/bash\ntrap '' TERM\nsleep 60\n")
    fake.chmod(0o755)
    (tmp_path / "in.pdb").write_text(PDB)
    project = pp.Project(tmp_path / "p")
    project.create(pp.Settings(mode="pdb", structure=str(tmp_path / "in.pdb"), forcefield="charmm27",
                               water="tip3p", family="charmm", configured=True))
    project.launch("topology", (str(fake),), dict(os.environ), None)
    time.sleep(1)
    assert project.stop("topology") is True
    time.sleep(1)
    assert project._alive("topology")                       # SIGTERM ignored
    project.stop("topology", force=True)
    time.sleep(1)
    project.refresh()
    assert not project._alive("topology") and project.records["topology"].status != "running"


def test_genion_uses_the_water_name_solvate_wrote(tmp_path):
    top = tmp_path / "topol.top"
    top.write_text("[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 3000\n")
    assert pp.water_group(top, "TIP3P") == "SOL"      # water model typed instead of the molecule name
    assert pp.water_group(top, "SOL") == "SOL"
    top.write_text("[ system ]\nx\n[ molecules ]\nPROA 1\nTIP3 3000\nSOD 5\n")
    assert pp.water_group(top, "SOL") == "TIP3"       # CHARMM36 names its water TIP3
    assert pp.water_group(tmp_path / "missing.top", "SOL") == "SOL"


def test_find_structures_and_ready_made_folders(tmp_path):
    (tmp_path / "downloads").mkdir()
    (tmp_path / "a.pdb").write_text("END\n")
    (tmp_path / "downloads" / "b.gro").write_text("x\n")
    (tmp_path / "notes.txt").write_text("x\n")
    assert sorted(p.name for p in pp.find_structures(tmp_path)) == ["a.pdb", "b.gro"]
    assert not pp.looks_ready_made(tmp_path)
    assert pp.looks_ready_made(_charmm_folder(tmp_path))


def test_import_copies_files_and_folders(tmp_path):
    project, src = tmp_path / "proj", tmp_path / "src"
    (src / "sys" / "toppar").mkdir(parents=True)
    project.mkdir()
    (src / "p.pdb").write_text("END\n")
    (src / "sys" / "conf.gro").write_text("x\n")
    (src / "sys" / "topol.top").write_text("\n")
    (src / "sys" / "toppar" / "a.itp").write_text("\n")
    target, structures, tops = pp.import_into(src / "p.pdb", project)
    assert target == project / "p.pdb" and structures == [target] and not tops
    target, structures, tops = pp.import_into(src / "sys", project)
    assert (project / "sys" / "toppar" / "a.itp").exists()
    assert [p.name for p in structures] == ["conf.gro"] and [p.name for p in tops] == ["topol.top"]
    assert pp.import_into(project / "p.pdb", project)[0] == (project / "p.pdb").resolve()  # already inside
    with pytest.raises(ValueError):
        pp.import_into(tmp_path, project)                 # a folder that contains the project


@pytest.mark.skipif(not Path("/mnt/c").is_dir(), reason="needs a WSL drive mount")
def test_user_path_fixes_upper_case_drive_mounts():
    assert pp.user_path("/mnt/C/Users") == Path("/mnt/c/Users")
    assert pp.user_path("C:") == Path("/mnt/c")


def test_chain_gaps_and_seqres_kept(tmp_path):
    pdb = ("SEQRES   1 A    4  GLY MSE ALA GLY\n" + PDB.replace("ATOM      6  N   ALA B   1",
           "ATOM      6  N   ALA A   7"))
    result = pp.fetch_pdb("1abc", tmp_path, get=lambda url, timeout=30: pdb.encode() if url.endswith(".pdb")
                          else fake_get(url))
    text = result.path.read_text()
    assert "SEQRES   1 A    4  GLY MET ALA GLY" in text           # sequence kept, MSE -> MET to match
    assert pp.chain_gaps(result.path) == ["chain A: residues 3-6 missing"]
    assert any("residues 3-6 missing" in note for note in result.notes)


def test_several_salts_run_genion_in_turn(tmp_path):
    ff = tmp_path / "ff.ff"
    ff.mkdir()
    (ff / "ions.itp").write_text("".join(f"[ moleculetype ]\n{n} 1\n" for n in ("NA", "CL", "MG", "K")))
    project = pp.Project(tmp_path / "p")
    project.settings = pp.Settings(salt="NaCl", concentration=0.15, extra_salts=[["MgCl2", 0.01], ["KCl", 0]])
    project._reset_records()
    project.forcefield_folders = lambda top: [ff]
    commands = project.commands("ions", ("gmx",), None)
    genion = [c for c in commands if "genion" in c]
    assert len(genion) == 2                                         # KCl at 0 M is skipped
    assert "-pname MG -nname CL -pq 2 -conc 0.01" in genion[0] and "-neutral" not in genion[0]
    assert "-o ions_1.gro" in genion[0] and "-c ions_1.gro" in commands[3]
    assert "-pname NA -nname CL -conc 0.15 -neutral" in genion[1] and "-o solv_ions.gro" in genion[1]
