"""Batch job scripts for running GROMACS on a cluster: SLURM, PBS Pro, Torque, SGE and LSF."""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

SCHEDULERS = {
    "slurm": ("SLURM", "sbatch {file}"),
    "pbspro": ("PBS Pro", "qsub {file}"),
    "torque": ("Torque / OpenPBS (nodes=…:ppn=…)", "qsub {file}"),
    "sge": ("SGE / Univa Grid Engine", "qsub {file}"),
    "lsf": ("IBM LSF", "bsub < {file}"),
    "bash": ("No scheduler (plain bash, e.g. with nohup)", "nohup bash {file} > {stem}.out 2>&1 &"),
}


@dataclass
class JobSpec:
    scheduler: str = "slurm"
    job_name: str = "gromacs"
    queue: str = ""              # SLURM partition / PBS, SGE, LSF queue
    account: str = ""            # SLURM account / PBS -A / SGE -P / LSF -P
    nodes: int = 1
    ranks_per_node: int = 1      # MPI ranks per node
    threads_per_rank: int = 8    # OpenMP threads per rank
    gpus_per_node: int = 0
    memory: str = ""             # e.g. 32G (LSF: as your site expects, often MB)
    walltime: str = "24:00:00"   # HH:MM:SS
    email: str = ""
    sge_pe: str = "smp"          # SGE parallel environment
    setup: str = ""              # lines run before GROMACS, e.g. module load gromacs
    gmx: str = "gmx"             # gmx (thread-MPI) or gmx_mpi
    deffnm: str = "md"
    grompp: bool = False         # build the .tpr in the job (skipped if it already exists)
    mdp: str = "md.mdp"
    coordinates: str = "npt.gro"
    topology: str = "topol.top"
    index: str = ""
    checkpoint_in: str = ""      # -t for grompp, e.g. npt.cpt
    restraints: bool = False     # -r <coordinates> (position restraints)
    maxwarn: int = 0
    extra: str = ""              # commands after mdrun

    @property
    def ranks(self) -> int:
        return self.nodes * self.ranks_per_node


MIN_WALLTIME_S = 10 * 60  # mdrun needs a few minutes to stop and write its checkpoint before the limit


def walltime_seconds(walltime: str) -> int:
    """HH:MM:SS or D-HH:MM:SS -> seconds. HH:MM is refused: schedulers read two fields as MM:SS."""
    text = walltime.strip()
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", text)
    if not match:
        hint = " (two fields mean minutes:seconds to the schedulers)" if re.fullmatch(r"\d+:\d{2}", text) else ""
        raise ValueError(f"Walltime '{walltime}' should be HH:MM:SS, e.g. 24:00:00 or 2-00:00:00{hint}.")
    days, hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    if minutes > 59 or seconds > 59:
        raise ValueError(f"Walltime '{walltime}': minutes and seconds must be below 60.")
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    if total < MIN_WALLTIME_S:
        raise ValueError("Walltime must be at least 0:10:00, so mdrun can checkpoint before the limit.")
    return total


def walltime_hours(walltime: str) -> float:
    return walltime_seconds(walltime) / 3600


def _hms(walltime: str) -> str:
    """HH:MM:SS with hours above 24 when needed (PBS, SGE)."""
    total = walltime_seconds(walltime)
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _slurm_walltime(walltime: str) -> str:
    total = walltime_seconds(walltime)
    days, rest = divmod(total, 86400)
    hms = f"{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}"
    return f"{days}-{hms}" if days else hms


def _lsf_walltime(walltime: str) -> str:
    total = walltime_seconds(walltime) // 60  # whole minutes, rounded down
    return f"{total // 60}:{total % 60:02d}"


def _sge_memory_per_slot(memory: str, slots: int) -> str:
    """SGE's h_vmem is per slot; the field is the total for the job."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([GgMm])", memory)
    if not match or slots <= 1:
        return memory
    megabytes = float(match.group(1)) * (1024 if match.group(2).lower() == "g" else 1)
    return f"{max(1, int(megabytes // slots))}M"


def _validate(spec: JobSpec) -> None:
    if spec.scheduler not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler {spec.scheduler}.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", spec.job_name):
        raise ValueError("Job name: letters, digits, '_', '.' and '-' only.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", spec.deffnm):
        raise ValueError("Output name (-deffnm): letters, digits, '_', '.' and '-' only.")
    for label, value in (("Nodes", spec.nodes), ("MPI ranks per node", spec.ranks_per_node),
                         ("Threads per rank", spec.threads_per_rank)):
        if value < 1:
            raise ValueError(f"{label} must be at least 1.")
    if spec.gpus_per_node < 0:
        raise ValueError("GPUs per node cannot be negative.")
    walltime_seconds(spec.walltime)
    for label, value in (("Queue / partition", spec.queue), ("Account / project", spec.account),
                         ("Email", spec.email), ("Memory", spec.memory)):
        if value and re.search(r"\s", value):
            raise ValueError(f"{label}: no spaces.")
    if spec.nodes > 1 and not spec.gmx.endswith("_mpi"):
        raise ValueError("Several nodes need an MPI build of GROMACS (usually gmx_mpi); thread-MPI gmx runs on "
                         "one node only.")
    if spec.grompp:
        for label, value in (("MDP file", spec.mdp), ("Coordinates", spec.coordinates), ("Topology", spec.topology)):
            if not value.strip():
                raise ValueError(f"Build the .tpr: {label} is empty.")
        if spec.maxwarn < 0:
            raise ValueError("Max warnings cannot be negative.")


def directives(spec: JobSpec) -> list[str]:
    s = spec
    cores = s.ranks_per_node * s.threads_per_rank
    lines: list[str] = []
    if s.scheduler == "slurm":
        add = lambda text: lines.append(f"#SBATCH {text}")  # noqa: E731
        add(f"--job-name={s.job_name}")
        if s.queue:
            add(f"--partition={s.queue}")
        if s.account:
            add(f"--account={s.account}")
        add(f"--nodes={s.nodes}")
        add(f"--ntasks-per-node={s.ranks_per_node}")
        add(f"--cpus-per-task={s.threads_per_rank}")
        if s.gpus_per_node:
            add(f"--gres=gpu:{s.gpus_per_node}")
        if s.memory:
            add(f"--mem={s.memory}")
        add(f"--time={_slurm_walltime(s.walltime)}")
        add("--output=%x-%j.out")
        if s.email:
            add(f"--mail-user={s.email}")
            add("--mail-type=END,FAIL")
    elif s.scheduler in ("pbspro", "torque"):
        add = lambda text: lines.append(f"#PBS {text}")  # noqa: E731
        add(f"-N {s.job_name}")
        if s.queue:
            add(f"-q {s.queue}")
        if s.account:
            add(f"-A {s.account}")
        if s.scheduler == "pbspro":
            select = f"select={s.nodes}:ncpus={cores}:mpiprocs={s.ranks_per_node}:ompthreads={s.threads_per_rank}"
            if s.gpus_per_node:
                select += f":ngpus={s.gpus_per_node}"
            if s.memory:  # PBS Pro writes sizes as 32gb / 500mb
                select += ":mem=" + (s.memory.lower() + "b" if re.fullmatch(r"\d+[GgMm]", s.memory)
                                     else s.memory)
            add(f"-l {select}")
        else:
            add(f"-l nodes={s.nodes}:ppn={cores}" + (f":gpus={s.gpus_per_node}" if s.gpus_per_node else ""))
            if s.memory:
                add(f"-l mem={s.memory}")
        add(f"-l walltime={_hms(s.walltime)}")
        add("-j oe")
        if s.email:
            add(f"-M {s.email}")
            add("-m ae")
    elif s.scheduler == "sge":
        add = lambda text: lines.append(f"#$ {text}")  # noqa: E731
        add(f"-N {s.job_name}")
        add("-S /bin/bash")
        add("-cwd")
        add("-j y")
        if s.queue:
            add(f"-q {s.queue}")
        if s.account:
            add(f"-P {s.account}")
        add(f"-pe {s.sge_pe} {s.nodes * cores}")
        add(f"-l h_rt={_hms(s.walltime)}")
        if s.gpus_per_node:
            add(f"-l gpu={s.gpus_per_node}")
        if s.memory:
            add(f"-l h_vmem={_sge_memory_per_slot(s.memory, s.nodes * cores)}")  # per slot
        if s.email:
            add(f"-M {s.email}")
            add("-m ea")
    elif s.scheduler == "lsf":
        add = lambda text: lines.append(f"#BSUB {text}")  # noqa: E731
        add(f"-J {s.job_name}")
        if s.queue:
            add(f"-q {s.queue}")
        if s.account:
            add(f"-P {s.account}")
        add(f"-n {s.ranks}")
        add(f'-R "span[ptile={s.ranks_per_node}] affinity[core({s.threads_per_rank})]"')
        if s.gpus_per_node:
            add(f'-gpu "num={s.gpus_per_node}"')
        if s.memory:
            add(f'-R "rusage[mem={s.memory}]"')
        add(f"-W {_lsf_walltime(s.walltime)}")
        add("-o %J.out")
        add("-e %J.err")
        if s.email:
            add(f"-u {s.email}")
            add("-N")
    return lines


def mdrun_command(spec: JobSpec) -> str:
    """mdrun with checkpoint restart (-cpi) and -maxh so it checkpoints before the walltime ends."""
    s = spec
    maxh = walltime_hours(s.walltime) * 0.95 - 0.05  # at least 0.1 h: walltime is at least 10 min
    gmx = '"$GMX"'
    mpi_build = s.gmx.endswith("_mpi") or s.nodes > 1
    launcher = {"slurm": "srun ", "pbspro": "mpirun -np $NRANKS ", "torque": "mpirun -np $NRANKS ",
                "sge": "mpirun -np $NRANKS ", "lsf": "mpirun ", "bash": "mpirun -np $NRANKS "}[s.scheduler]
    if mpi_build and s.ranks > 1:
        command = f"{launcher}{gmx} mdrun"
    else:
        command = f"{gmx} mdrun" + (f" -ntmpi {s.ranks}" if s.ranks > 1 else "")
    command += f" -ntomp $OMP_NUM_THREADS -deffnm {s.deffnm} -cpi {s.deffnm}.cpt -maxh {maxh:.2f}"
    if s.gpus_per_node:
        command += " -nb gpu -pme gpu" + (" -npme 1" if s.ranks > 1 else " -bonded gpu")
    return command


def render(spec: JobSpec) -> str:
    _validate(spec)
    s = spec
    q = shlex.quote
    workdir = {"slurm": '"$SLURM_SUBMIT_DIR"', "pbspro": '"$PBS_O_WORKDIR"', "torque": '"$PBS_O_WORKDIR"',
               "sge": '"${SGE_O_WORKDIR:-$PWD}"', "lsf": '"${LS_SUBCWD:-$PWD}"', "bash": '"$(dirname "$0")"'}
    out = ["#!/bin/bash", *directives(s), "",
           f"# {SCHEDULERS[s.scheduler][0]} job written by md-dashboard. Submit with: "
           + SCHEDULERS[s.scheduler][1].format(file=f"{s.job_name}.sh", stem=s.job_name),
           "set -euo pipefail", f"cd {workdir[s.scheduler]}", ""]
    if s.setup.strip():
        out += ["# Environment", *s.setup.strip().splitlines(), ""]
    out += [f"GMX={q(s.gmx)}", f"export OMP_NUM_THREADS={s.threads_per_rank}", f"NRANKS={s.ranks}"]
    if s.scheduler == "slurm":  # newer SLURM does not pass --cpus-per-task to srun steps by itself
        out.append("export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-$OMP_NUM_THREADS}")
    out.append("")
    if s.grompp:
        grompp = (f'"$GMX" grompp -f {q(s.mdp)} -c {q(s.coordinates)} -p {q(s.topology)} '
                  f"-o {s.deffnm}.tpr")
        if s.restraints:
            grompp += f" -r {q(s.coordinates)}"
        if s.checkpoint_in:
            grompp += f" -t {q(s.checkpoint_in)}"
        if s.index:
            grompp += f" -n {q(s.index)}"
        if s.maxwarn:
            grompp += f" -maxwarn {int(s.maxwarn)}"
        out += ["# Build the run input once; a resubmitted job continues from the checkpoint.",
                f"if [ ! -f {s.deffnm}.tpr ]; then", f"    {grompp}", "fi", ""]
    out += ["# Continues from the checkpoint if there is one; stops cleanly before the walltime.",
            mdrun_command(s), ""]
    out += ["# Finished? (mdrun writes the final .gro only when all steps are done)",
            f'if [ -f {s.deffnm}.gro ]; then echo "{s.deffnm}: finished"; '
            f'else echo "{s.deffnm}: not finished; submit this script again to continue"; fi']
    if s.extra.strip():
        out += ["", *s.extra.strip().splitlines()]
    return "\n".join(out) + "\n"
