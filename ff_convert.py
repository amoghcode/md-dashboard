"""Convert simulation systems between AMBER, CHARMM and GROMACS formats with ParmEd."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

CONVERSIONS = {
    "amber-gromacs": ("AMBER → GROMACS", "prmtop / parm7", "inpcrd / rst7 (coordinates + box)"),
    "charmm-gromacs": ("CHARMM → GROMACS", "PSF", "CRD or PDB (coordinates; PDB CRYST1 gives the box)"),
    "gromacs-amber": ("GROMACS → AMBER", "topol.top", ".gro (coordinates + box)"),
    "gromacs-charmm": ("GROMACS → CHARMM", "topol.top", ".gro (coordinates + box)"),
}
CHARMM_PARAMETER_SUFFIXES = (".prm", ".par", ".rtf", ".top", ".str", ".inp")


def parmed_available() -> bool:
    return importlib.util.find_spec("parmed") is not None


def charmm_parameter_files(entries: Sequence[str]) -> list[Path]:
    """Parameter files from a list of files and/or folders (a CHARMM toppar folder)."""
    files: list[Path] = []
    for entry in entries:
        path = Path(entry).expanduser()
        if path.is_dir():
            # the folder itself only (CHARMM's toppar has test and example subfolders), and .inp files only
            # when their name says par or top, as ParmEd requires
            files += sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in CHARMM_PARAMETER_SUFFIXES
                            and (p.suffix.lower() != ".inp" or any(k in p.name.lower() for k in ("par", "top"))))
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"Parameter file or folder not found: {path}")
    if not files:
        raise ValueError("CHARMM → GROMACS needs the parameter files (.rtf/.prm/.str or the toppar folder).")
    # topologies (.rtf/.top) first, then parameters, then streams: the order CHARMM reads them in
    order = {".rtf": 0, ".top": 0, ".prm": 1, ".par": 1, ".inp": 1, ".str": 2}
    return sorted(files, key=lambda p: order.get(p.suffix.lower(), 3))


def convert(kind: str, topology: Path, coordinates: Path, out_dir: Path, name: str = "system",
            parameters: Sequence[str] = (), gromacs_top: Path | None = None) -> list[str]:
    """Run one conversion; returns notes, the first lines naming the files written."""
    if kind not in CONVERSIONS:
        raise ValueError(f"Unknown conversion {kind}.")
    if not parmed_available():
        raise ValueError("The converter needs ParmEd: install it on the Home tab (optional packages).")
    for label, path in (("Topology", topology), ("Coordinates", coordinates)):
        if not path.is_file():
            raise ValueError(f"{label} file not found: {path}")
    import parmed
    from parmed import gromacs as pmd_gromacs

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"amber-gromacs": (".top", ".gro"), "charmm-gromacs": (".top", ".gro"),
               "gromacs-amber": (".prmtop", ".rst7"), "gromacs-charmm": (".psf", ".crd", ".prm", ".rtf")}[kind]
    inputs = {topology.resolve(), coordinates.resolve()}
    clash = [out_dir / f"{name}{suffix}" for suffix in outputs if (out_dir / f"{name}{suffix}").resolve() in inputs]
    if clash:
        raise ValueError(f"The output would overwrite the input {clash[0]}: choose another name or folder.")
    notes: list[str] = []
    if kind == "amber-gromacs":
        structure = parmed.load_file(str(topology), xyz=str(coordinates))
        written = _save_gromacs(structure, out_dir, name)
    elif kind == "charmm-gromacs":
        from parmed.charmm import CharmmCrdFile, CharmmParameterSet, CharmmPsfFile
        psf = CharmmPsfFile(str(topology))
        files = charmm_parameter_files(parameters)
        params = CharmmParameterSet()
        for path in files:  # by type, so upper-case names (TOP.RTF, PAR.PRM) work too
            suffix = path.suffix.lower()
            if suffix in (".rtf", ".top"):
                params.read_topology_file(str(path))
            elif suffix == ".str":
                params.read_stream_file(str(path))
            else:
                params.read_parameter_file(str(path))
        psf.load_parameters(params)
        if coordinates.suffix.lower() == ".crd":
            psf.coordinates = CharmmCrdFile(str(coordinates)).coordinates
        else:
            coords = parmed.load_file(str(coordinates))
            psf.coordinates = coords.coordinates
            if coords.box is not None:
                psf.box = coords.box
        if psf.box is None:
            notes.append("No box in the coordinates: set one with gmx editconf -box before solvating/running.")
        notes.append(f"Read {len(files)} CHARMM parameter file(s).")
        written = _save_gromacs(psf, out_dir, name)
    else:
        if gromacs_top and gromacs_top.is_dir():
            pmd_gromacs.GROMACS_TOPDIR = str(gromacs_top)  # where #include <ff>.ff/... is found
        structure = parmed.load_file(str(topology), xyz=str(coordinates))
        if kind == "gromacs-amber":
            prmtop, rst7 = out_dir / f"{name}.prmtop", out_dir / f"{name}.rst7"
            structure.save(str(prmtop), format="amber", overwrite=True)
            structure.save(str(rst7), format="rst7", overwrite=True)
            written = [prmtop, rst7]
        else:
            from parmed.charmm import CharmmParameterSet
            psf, crd = out_dir / f"{name}.psf", out_dir / f"{name}.crd"
            structure.save(str(psf), format="psf", overwrite=True)
            structure.save(str(crd), format="charmmcrd", overwrite=True)
            params = CharmmParameterSet.from_structure(structure)
            prm, rtf = out_dir / f"{name}.prm", out_dir / f"{name}.rtf"
            params.write(par=str(prm), top=str(rtf))
            written = [psf, crd, prm, rtf]
            notes.append("CHARMM files from a GROMACS topology use generated atom-type names; check them "
                         "before running in CHARMM.")
    return [f"Wrote {path}" for path in written] + notes + [
        "Check the result: compare total charge and atom count, and run a short minimisation."]


def _save_gromacs(structure, out_dir: Path, name: str) -> list[Path]:
    top, gro = out_dir / f"{name}.top", out_dir / f"{name}.gro"
    structure.save(str(top), format="gromacs", overwrite=True)
    structure.save(str(gro), format="gro", overwrite=True)
    return [top, gro]
