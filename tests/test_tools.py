import pytest

import ff_convert as fc
import job_scripts as js
from tools_tab import mdp_for


def test_slurm_script_with_gpu_and_grompp():
    text = js.render(js.JobSpec(scheduler="slurm", queue="gpu", gpus_per_node=1, memory="32G",
                                walltime="10:00:00", grompp=True, restraints=True, index="index.ndx"))
    assert "#SBATCH --partition=gpu" in text and "#SBATCH --gres=gpu:1" in text and "#SBATCH --mem=32G" in text
    assert "-maxh 9.45" in text and "-cpi md.cpt" in text and "-nb gpu -pme gpu" in text
    assert "if [ ! -f md.tpr ]" in text and "-r npt.gro" in text and "-n index.ndx" in text
    assert text.startswith("#!/bin/bash\n#SBATCH --job-name=gromacs")


def test_multi_node_uses_mpi_launchers():
    spec = js.JobSpec(scheduler="slurm", nodes=2, ranks_per_node=4, threads_per_rank=4, gmx="gmx_mpi")
    assert "srun \"$GMX\" mdrun" in js.render(spec)
    spec.scheduler = "pbspro"
    text = js.render(spec)
    assert "#PBS -l select=2:ncpus=16:mpiprocs=4:ompthreads=4" in text and "mpirun -np $NRANKS" in text
    spec.scheduler, spec.memory = "lsf", "4000"
    text = js.render(spec)
    assert "#BSUB -n 8" in text and "span[ptile=4]" in text and "#BSUB -W 24:00" in text
    spec.scheduler = "sge"
    assert "#$ -pe smp 32" in js.render(spec)
    spec.scheduler = "torque"
    assert "#PBS -l nodes=2:ppn=16" in js.render(spec)


def test_single_node_thread_mpi_and_validation():
    text = js.render(js.JobSpec(scheduler="bash", ranks_per_node=2, gpus_per_node=0))
    assert '"$GMX" mdrun -ntmpi 2' in text and "nohup bash" in text
    with pytest.raises(ValueError):
        js.render(js.JobSpec(walltime="tomorrow"))
    with pytest.raises(ValueError):
        js.render(js.JobSpec(job_name="bad name"))
    assert js.walltime_hours("1-12:30:00") == pytest.approx(36.5)


def test_mdp_writer_lengths_and_restraints():
    md = mdp_for("md", "amber", 310, 1.0, 2, 50, restraints=False)
    assert "nsteps" in md and "25000000" in md and "-DPOSRES" not in md and "ref-t" in md and "310" in md
    nvt = mdp_for("nvt", "charmm", 300, 1.0, 2, 100, restraints=True)
    assert "define" in nvt and "50000" in nvt and "Force-switch" in nvt
    assert "-DPOSRES" not in mdp_for("nvt", "charmm", 300, 1.0, 2, 100, restraints=False)
    assert "-DPOSRES" in mdp_for("md", "charmm", 300, 1.0, 2, 1, restraints=True)


def test_charmm_parameter_files_are_ordered(tmp_path):
    (tmp_path / "toppar").mkdir()
    for name in ("toppar_water_ions.str", "par_all36m_prot.prm", "top_all36_prot.rtf", "notes.txt"):
        (tmp_path / "toppar" / name).write_text("*\n")
    files = fc.charmm_parameter_files([str(tmp_path / "toppar")])
    assert [p.suffix for p in files] == [".rtf", ".prm", ".str"]
    with pytest.raises(ValueError):
        fc.charmm_parameter_files([str(tmp_path / "missing")])


def test_walltime_formats_per_scheduler_and_validation():
    import job_scripts as js
    with pytest.raises(ValueError, match="HH:MM:SS"):
        js.walltime_seconds("1:00")                 # schedulers read this as 1 minute
    with pytest.raises(ValueError):
        js.walltime_seconds("24:99:00")
    with pytest.raises(ValueError, match="10:00"):
        js.walltime_seconds("0:05:00")
    spec = js.JobSpec(scheduler="pbspro", walltime="2-00:00:00")
    assert "#PBS -l walltime=48:00:00" in js.render(spec)
    assert "#$ -l h_rt=48:00:00" in js.render(js.JobSpec(scheduler="sge", walltime="2-00:00:00"))
    assert "--time=2-00:00:00" in js.render(js.JobSpec(scheduler="slurm", walltime="48:00:00"))
    assert "#BSUB -W 1:59" in js.render(js.JobSpec(scheduler="lsf", walltime="1:59:59"))
    sge = js.render(js.JobSpec(scheduler="sge", memory="32G", threads_per_rank=32))
    assert "h_vmem=1024M" in sge
    with pytest.raises(ValueError, match="MPI build"):
        js.render(js.JobSpec(nodes=2, gmx="gmx"))
    with pytest.raises(ValueError, match="Topology"):
        js.render(js.JobSpec(grompp=True, topology=""))


def test_production_mdp_with_restraints_sets_refcoord_scaling():
    from tools_tab import mdp_for
    text = mdp_for("md", "charmm", 300, 1.0, 2, 10, True)
    assert "-DPOSRES" in text and "refcoord-scaling" in text
    assert "refcoord-scaling" not in mdp_for("md", "charmm", 300, 1.0, 2, 10, False)
