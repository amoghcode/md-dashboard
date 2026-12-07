import os
from pathlib import Path

from environment import gromacs_environment, gromacs_prefix


def make_install(root: Path, name: str) -> Path:
    prefix = root / name
    (prefix / "bin").mkdir(parents=True)
    (prefix / "lib").mkdir()
    (prefix / "share" / "gromacs").mkdir(parents=True)
    gmx = prefix / "bin" / "gmx"
    gmx.write_text("#!/bin/sh\n")
    gmx.chmod(0o755)
    (prefix / "lib" / "libgromacs.so.11").write_text("")
    return prefix


def test_other_installs_gmxrc_is_removed_but_unrelated_paths_stay(tmp_path):
    old = make_install(tmp_path, "gromacs-2026.2-cuda")
    new = make_install(tmp_path, "gromacs-2026.4-cuda")
    cuda = tmp_path / "cuda" / "lib64"
    cuda.mkdir(parents=True)
    base = {
        "LD_LIBRARY_PATH": os.pathsep.join([str(old / "lib"), str(cuda), str(new / "lib")]),
        "GMXDATA": str(old / "share" / "gromacs"),
        "GMXBIN": str(old / "bin"),
        "GMXLDLIB": str(old / "lib"),
        "GMXMAN": str(old / "share" / "man"),
        "GMXLIB": "/my/forcefields",
        "PATH": "/usr/bin",
    }
    env = gromacs_environment((str(new / "bin" / "gmx"),), base)
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(cuda), str(new / "lib")]
    for variable in ("GMXDATA", "GMXBIN", "GMXLDLIB", "GMXMAN"):
        assert variable not in env
    assert env["GMXLIB"] == "/my/forcefields"  # user force-field path is not install-specific
    assert base["GMXDATA"] == str(old / "share" / "gromacs"), "input mapping is not modified"


def test_matching_gmxrc_is_left_alone(tmp_path):
    old = make_install(tmp_path, "gromacs-2026.2-cuda")
    base = {"LD_LIBRARY_PATH": str(old / "lib"), "GMXDATA": str(old / "share" / "gromacs")}
    assert gromacs_environment((str(old / "bin" / "gmx"),), base) == base


def test_wsl_and_unknown_commands_are_unchanged(tmp_path):
    base = {"LD_LIBRARY_PATH": "/x/lib", "GMXDATA": "/x/share/gromacs"}
    assert gromacs_prefix(("wsl.exe", "--exec", "gmx")) is None
    assert gromacs_environment(("wsl.exe", "--exec", "gmx"), base) == base
    assert gromacs_environment((), base) == base
