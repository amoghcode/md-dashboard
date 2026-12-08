import time
from pathlib import Path

import pytest

import prep_pipeline as pp


def mdp_dict(text):
    values = {}
    for line in text.splitlines():
        line = line.split(";")[0]
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def test_charmm_uses_force_switch_and_no_dispersion_correction():
    mdp = mdp_dict(pp.mdp_text("md", pp.Settings(family="charmm")))
    assert mdp["vdw-modifier"] == "Force-switch"
    assert (mdp["rvdw-switch"], mdp["rvdw"], mdp["rcoulomb"]) == ("1.0", "1.2", "1.2")
    assert mdp["DispCorr"] == "no"


def test_amber_uses_1nm_cutoffs_with_dispersion_correction():
    mdp = mdp_dict(pp.mdp_text("nvt", pp.Settings(family="amber")))
    assert (mdp["rvdw"], mdp["rcoulomb"], mdp["DispCorr"]) == ("1.0", "1.0", "EnerPres")


def test_equilibration_and_production_parameters():
    s = pp.Settings(family="amber", temperature=310, pressure=1.0, nvt_ps=100, npt_ps=200, md_ns=50, dt_fs=2, seed=42)
    nvt, npt, md = (mdp_dict(pp.mdp_text(k, s)) for k in ("nvt", "npt", "md"))
    assert nvt["define"] == "-DPOSRES" and npt["define"] == "-DPOSRES" and "define" not in md
    assert (nvt["nsteps"], npt["nsteps"], md["nsteps"]) == ("50000", "100000", "25000000")
    assert nvt["gen-vel"] == "yes" and nvt["gen-seed"] == "42" and nvt["continuation"] == "no"
    assert npt["continuation"] == md["continuation"] == "yes" and npt["gen-vel"] == "no"
    assert nvt["pcoupl"] == "no" and npt["pcoupl"] == md["pcoupl"] == "C-rescale"
    assert npt["refcoord-scaling"] == "com"
    assert nvt["ref-t"] == md["ref-t"] == "310" and md["tcoupl"] == "V-rescale"
    assert md["constraints"] == "h-bonds"


def test_ions_mdp_avoids_pme_on_a_charged_system():
    mdp = mdp_dict(pp.mdp_text("ions", pp.Settings(family="amber")))
    assert mdp["coulombtype"] == "Cut-off" and mdp["integrator"] == "steep"
    assert mdp_dict(pp.mdp_text("em", pp.Settings(family="amber")))["coulombtype"] == "PME"


@pytest.mark.parametrize("name,family", [("charmm36-jul2022", "charmm"), ("amber99sb-ildn", "amber"),
                                         ("oplsaa", "opls"), ("gromos54a7", "gromos"), ("martini", "generic")])
def test_forcefield_family(name, family):
    assert pp.forcefield_family(name) == family


@pytest.mark.parametrize("water,box", [("tip3p", "spc216.gro"), ("spce", "spc216.gro"), ("opc3", "spc216.gro"),
                                       ("tip4p", "tip4p.gro"), ("tip4pew", "tip4p.gro"), ("opc", "tip4p.gro"),
                                       ("tip5p", "tip5p.gro")])
def test_solvent_box_matches_water_sites(water, box):
    assert pp.solvent_box(water) == box


def write_itp(path: Path, *names):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"[ moleculetype ]\n; molname nrexcl\n{n}  1\n\n[ atoms ]\n" for n in names))


def test_ion_names_follow_the_force_field(tmp_path):
    write_itp(tmp_path / "amber.ff" / "ions_tip3p.itp", "NA", "K", "CL")
    write_itp(tmp_path / "charmm.ff" / "ions.itp", "SOD", "POT", "CLA")
    assert pp.ion_names("NaCl", [tmp_path / "amber.ff"]) == ("NA", "CL")
    assert pp.ion_names("KCl", [tmp_path / "amber.ff"]) == ("K", "CL")
    assert pp.ion_names("NaCl", [tmp_path / "charmm.ff"]) == ("SOD", "CLA")
    assert pp.ion_names("NaCl", [tmp_path / "empty"]) == (None, None)


def test_water_models_mark_recommended(tmp_path):
    (tmp_path / "watermodels.dat").write_text("tip3p TIP3P  TIP 3-point, recommended\nspce SPC/E  extended\n")
    assert pp.water_models(tmp_path) == [("tip3p", "TIP 3-point, recommended", True), ("spce", "extended", False)]


def make_prepared(tmp_path):
    src = tmp_path / "src"
    (src / "toppar").mkdir(parents=True)
    (src / "topol.top").write_text('#include "amber99sb-ildn.ff/forcefield.itp"\n#include "toppar/LIG.itp"\n'
                                   '#include "amber99sb-ildn.ff/tip3p.itp"\n[ system ]\nx\n[ molecules ]\n'
                                   "Protein 1\nLIG 1\nSOL 100\nNA 2\n")
    (src / "toppar" / "LIG.itp").write_text('[ moleculetype ]\nLIG 3\n#ifdef POSRES\n#include "posre_LIG.itp"\n#endif\n')
    (src / "toppar" / "posre_LIG.itp").write_text("[ position_restraints ]\n")
    (src / "unrelated.itp").write_text("not included\n")
    (src / "system.gro").write_text("x\n0\n   5.0   5.0   5.0\n")
    return src


def test_prepared_system_copies_included_files_and_detects_forcefield(tmp_path):
    src = make_prepared(tmp_path)
    assert pp.detect_from_topology(src / "topol.top") == ("amber99sb-ildn", "tip3p")
    assert pp.topology_molecules(src / "topol.top") == [("Protein", 1), ("LIG", 1), ("SOL", 100), ("NA", 2)]
    project = pp.Project(tmp_path / "proj")
    s = pp.Settings(mode="prepared", structure=str(src / "system.gro"), topology=str(src / "topol.top"),
                    start_at="em", forcefield="amber99sb-ildn", water="tip3p", family="amber")
    project.create(s)
    root = project.root
    assert (root / "solv_ions.gro").exists() and (root / "topol.top").exists()
    assert (root / "toppar" / "LIG.itp").exists() and (root / "toppar" / "posre_LIG.itp").exists()
    assert not (root / "unrelated.itp").exists()
    assert [project.display_status(k) for k in pp.STEP_KEYS] == ["provided"] * 4 + ["pending"] * 4
    assert "Save the simulation settings" in project.blocker("em")  # settings not saved yet
    project.settings.configured = True
    assert project.next_step() == "em" and project.blocker("em") is None
    assert project.blocker("nvt") == "Run Minimisation first (pending)."
    assert all(project.mdp_path(k).exists() for k in ("ions", "em", "nvt", "npt", "md"))


def test_prepared_system_after_box_needs_gro(tmp_path):
    src = make_prepared(tmp_path)
    pdb = src / "system.pdb"
    pdb.write_text("ATOM\n")
    s = pp.Settings(mode="prepared", structure=str(pdb), topology=str(src / "topol.top"), start_at="solvate")
    with pytest.raises(ValueError, match=r"\.gro"):
        pp.Project(tmp_path / "proj").create(s)


def test_commands_use_the_standard_file_chain(tmp_path):
    src = make_prepared(tmp_path)
    project = pp.Project(tmp_path / "proj")
    project.create(pp.Settings(mode="prepared", structure=str(src / "system.gro"), topology=str(src / "topol.top"),
                               start_at="em", device="gpu", family="amber"))
    gmx = ("/opt/gromacs/bin/gmx",)
    em = project.commands("em", gmx, None)
    assert "grompp -f mdp/em.mdp -c solv_ions.gro -p topol.top -o em.tpr" in em[0]
    assert em[1].endswith("mdrun -deffnm em")  # no GPU flags for minimisation
    npt = project.commands("npt", gmx, None)
    assert "-c nvt.gro" in npt[0] and "-r nvt.gro" in npt[0] and "-t nvt.cpt" in npt[0]
    assert "-nb gpu -pme gpu -bonded gpu" in npt[1]
    md = project.commands("md", gmx, None)
    assert "-t npt.cpt" in md[0] and "-r " not in md[0]
    resume = project.commands("md", gmx, None, resume=True)
    assert resume[0].endswith("mdrun -deffnm md -cpi md.cpt -nb gpu -pme gpu -bonded gpu")
    assert any("energy -f md.edr" in line for line in resume)
    script = project.write_script("md", gmx, None).read_text()
    assert "GMX=(/opt/gromacs/bin/gmx)" in script and "trap 'echo $? > .md-dashboard/md.exit' EXIT" in script


def test_rerunning_an_earlier_step_marks_later_steps_stale(tmp_path):
    project = pp.Project(tmp_path)
    now = time.time()
    for offset, key in enumerate(pp.STEP_KEYS[:6]):
        project.records[key] = pp.StepRecord(status="done", started=now + offset, finished=now + offset + 0.5)
    assert project.display_status("nvt") == "done" and project.next_step() == "npt"
    project.records["em"].finished = now + 100
    assert [project.display_status(k) for k in ("em", "nvt")] == ["done", "stale"]
    assert project.next_step() == "nvt"


IONS_LOG = """NOTE 1 [file topol.top, line 3015]:
  System has non-zero total charge: 1.000000
Will try to add 5 NA ions and 6 CL ions.
"""
EM_LOG = """Steepest Descents converged to Fmax < 1000 in 368 steps
Potential Energy  = -8.9514391e+04
Maximum force     =  9.0383136e+02 on atom 233
"""
EM_FAILED = """Steepest Descents converged to machine precision in 51 steps,
but did not reach the requested Fmax < 1000.
Potential Energy  =  1.2004521e+05
Maximum force     =  5.4423457e+04 on atom 17
"""


def project_with_log(tmp_path, key, text, **settings):
    project = pp.Project(tmp_path)
    project.settings = pp.Settings(**settings)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "mdp").mkdir(exist_ok=True)
    project.log_file(key).write_text(text)
    return project


def test_ion_check_reports_counts_and_neutral_result(tmp_path):
    checks, metrics = pp.check_step(project_with_log(tmp_path, "ions", IONS_LOG), "ions")
    assert metrics["cations"] == 5 and metrics["anions"] == 6 and metrics["net_charge"] == 0
    assert all(c.level == "ok" for c in checks)


def test_minimisation_check_passes_and_fails(tmp_path):
    good, metrics = pp.check_step(project_with_log(tmp_path / "a", "em", EM_LOG), "em")
    assert metrics["fmax"] == pytest.approx(903.83, abs=0.01) and all(c.level == "ok" for c in good)
    bad, _ = pp.check_step(project_with_log(tmp_path / "b", "em", EM_FAILED), "em")
    assert sum(c.level == "fail" for c in bad) == 2  # Fmax not reached, positive energy


def test_temperature_check_writes_csv_and_compares_to_target(tmp_path):
    project = project_with_log(tmp_path, "nvt", "", temperature=300.0)
    project.mdp_path("nvt").write_text("ref-t = 300\n")
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks" / "nvt_temperature.xvg").write_text(
        "# gmx energy\n@ title \"x\"\n" + "".join(f"{t} {290 + (t % 3)}\n" for t in range(10)))
    checks, metrics = pp.check_step(project, "nvt")
    assert metrics["temperature_mean"] == pytest.approx(290.9, abs=0.1)
    assert any(c.level == "warn" and "rule of thumb" in c.message for c in checks)
    assert (tmp_path / "checks" / "nvt_temperature.csv").read_text().startswith("Time (ps),Temperature (K)\n")
