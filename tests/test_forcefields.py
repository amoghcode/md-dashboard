import io
import tarfile
from pathlib import Path

import pytest

import forcefields as ffs


def make_archive(path: Path, members: dict[str, bytes], symlink: str | None = None) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(info)
    return path


def port_for(archive: Path, name: str = "charmm36-test") -> ffs.ForceFieldPort:
    return ffs.ForceFieldPort(name, archive.as_uri(), "test port")


def test_installs_into_the_gromacs_top_folder_with_provenance(tmp_path):
    top = tmp_path / "share" / "gromacs" / "top"
    top.mkdir(parents=True)
    archive = make_archive(tmp_path / "ff.tgz", {"charmm36-test.ff/forcefield.itp": b"[ defaults ]\n",
                                                  "charmm36-test.ff/ions.itp": b"[ moleculetype ]\nSOD 3\n"})
    lines: list[str] = []
    folder = ffs.install_forcefield(port_for(archive), top, log=lines.append)
    assert folder == top / "charmm36-test.ff" and (folder / "ions.itp").exists()
    provenance = (folder / ffs.PROVENANCE).read_text()
    assert archive.as_uri() in provenance and "Archive MD5:" in provenance
    assert ffs.installed(top, "charmm36-test")
    assert sorted(p.name for p in top.iterdir()) == ["charmm36-test.ff"]  # scratch folder removed
    with pytest.raises(FileExistsError):
        ffs.install_forcefield(port_for(archive), top)


@pytest.mark.parametrize("members,symlink", [
    ({"charmm36-test.ff/forcefield.itp": b"", "../evil.itp": b""}, None),
    ({"charmm36-test.ff/forcefield.itp": b"", "other.ff/forcefield.itp": b""}, None),
    ({"charmm36-test.ff/forcefield.itp": b""}, "charmm36-test.ff/link"),
    ({"charmm36-test.ff/ions.itp": b""}, None),  # no forcefield.itp
])
def test_rejects_unexpected_archives_and_leaves_nothing_behind(tmp_path, members, symlink):
    top = tmp_path / "top"
    top.mkdir()
    archive = make_archive(tmp_path / "ff.tgz", members, symlink)
    with pytest.raises(ValueError):
        ffs.install_forcefield(port_for(archive), top)
    assert list(top.iterdir()) == []


def test_not_an_archive(tmp_path):
    top = tmp_path / "top"
    top.mkdir()
    page = tmp_path / "error.html"
    page.write_text("<html>Service unavailable</html>")
    with pytest.raises(ValueError, match="not a valid archive"):
        ffs.install_forcefield(port_for(page), top)


def test_default_port_is_the_labs_default():
    assert ffs.CHARMM36_PORTS[0].name == "charmm36-feb2026_cgenff-5.0"
    assert ffs.CHARMM36_PORTS[0].url.endswith("CHARMM_ff_params_files/charmm36-feb2026_cgenff-5.0.ff.tgz")
