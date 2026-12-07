import hashlib
import shutil
import tarfile
from pathlib import Path

import pytest

import gromacs_build as gb

DOWNLOAD_PAGE = """
<li><p>As https <a href="https://ftp.gromacs.org/gromacs/gromacs-2026.4.tar.gz">gromacs-2026.4.tar.gz</a></p></li>
<li><p>(md5sum fbe7d5071dee17e3f448502b1fd30d55)</p></li>
<li><a href="https://ftp.gromacs.org/regressiontests/regressiontests-2026.4.tar.gz">tests</a></li>
<li><p>(md5sum 7098c9e520c3ba3654a7bb5cc4e8adf5)</p></li>
"""


def test_download_page_gives_source_archive_and_its_md5():
    release = gb.parse_download_page(DOWNLOAD_PAGE, "page")
    assert release == gb.Release(
        "2026.4", "https://ftp.gromacs.org/gromacs/gromacs-2026.4.tar.gz", "fbe7d5071dee17e3f448502b1fd30d55", "page"
    )


def test_download_page_without_checksum_is_rejected():
    assert gb.parse_download_page("gromacs-2026.4.tar.gz but no checksum", "page") is None


def test_release_listing_sorts_numerically_and_skips_betas():
    html = " ".join(f'href="gromacs-{v}.tar.gz"' for v in ("2025.10", "2025.9", "2026-beta1", "2026.0", "2024"))
    assert gb.parse_release_listing(html) == ["2026.0", "2025.10", "2025.9", "2024"]


def test_offline_lookup_falls_back_to_built_in_release(monkeypatch):
    def offline(url, timeout):
        raise OSError("no network")
    monkeypatch.setattr(gb, "_fetch", offline)
    release, note = gb.fetch_release("current")
    assert release and release.version == gb.PINNED_RELEASE[0] and release.md5 == gb.PINNED_RELEASE[1]
    assert "no network" in note
    assert gb.fetch_release("2025.4")[0] is None


def test_apt_command_lists_each_missing_package_once():
    report = gb.PrerequisiteReport("gpu", [
        gb.Prerequisite("CMake", False, "", ("cmake",)),
        gb.Prerequisite("Build tool", False, "", ("build-essential",)),
        gb.Prerequisite("C/C++ compiler", False, "", ("build-essential",)),
        gb.Prerequisite("Disk space", True, ""),
    ])
    assert report.apt_command() == "sudo apt-get update && sudo apt-get install -y cmake build-essential"
    assert not report.ready


def test_cuda_build_passes_nvcc_and_matching_host_compiler():
    release = gb.Release("2026.4", "u", "m", "s")
    plan = gb.BuildPlan(release, "gpu", Path("/opt/g"), "/usr/bin/gcc-13", "/usr/bin/g++-13", "/usr/bin/nvcc", 4, Path("/tmp/s"))
    args = plan.cmake_arguments(Path("src"), Path("build"))
    assert "-DGMX_GPU=CUDA" in args
    assert "-DCMAKE_CUDA_COMPILER=/usr/bin/nvcc" in args
    assert "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13" in args
    assert "-DCMAKE_CXX_COMPILER=/usr/bin/g++-13" in args
    cpu = gb.BuildPlan(release, "cpu", Path("/opt/g"), "gcc", "g++", None, 4, Path("/tmp/s"))
    assert "-DGMX_GPU=OFF" in cpu.cmake_arguments(Path("src"), Path("build"))


def test_existing_non_empty_install_folder_is_refused(tmp_path):
    prefix = tmp_path / "gromacs"
    prefix.mkdir()
    (prefix / "bin").mkdir()
    report = gb.check_prerequisites("cpu", prefix, tmp_path / "scratch")
    folder = next(c for c in report.checks if c.name == "Install folder")
    assert not folder.ok


FAKE_CMAKE = """cmake_minimum_required(VERSION 3.16)
project(fakegromacs C)
add_executable(gmx main.c)
install(TARGETS gmx DESTINATION bin)
"""
FAKE_MAIN = r"""#include <stdio.h>
int main(void){ printf("GROMACS version:    9999.1\nGPU support:        disabled\n"); return 0; }
"""


@pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("cc") and shutil.which("make")),
                    reason="needs cmake, a C compiler and make")
def test_builder_downloads_verifies_compiles_installs_and_checks(tmp_path):
    source = tmp_path / "src" / "gromacs-9999.1"
    source.mkdir(parents=True)
    (source / "CMakeLists.txt").write_text(FAKE_CMAKE)
    (source / "main.c").write_text(FAKE_MAIN)
    archive = tmp_path / "gromacs-9999.1.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="gromacs-9999.1")
    md5 = hashlib.md5(archive.read_bytes()).hexdigest()

    release = gb.Release("9999.1", archive.as_uri(), md5, "test")
    plan = gb.BuildPlan(release, "cpu", tmp_path / "install", shutil.which("cc"), shutil.which("cc"),
                        None, 2, tmp_path / "scratch")
    lines, phases = [], []
    ok, message, gmx = gb.GromacsBuilder(plan, lines.append, lambda p, f: phases.append(p)).run()

    assert ok, message + "\n" + "\n".join(lines[-20:])
    assert gmx == plan.prefix / "bin" / "gmx" and gmx.exists()
    assert "9999.1" in (plan.prefix / "build-info.txt").read_text()
    assert (plan.prefix / "md-dashboard-build.log").exists()
    assert not (plan.scratch / "gromacs-9999.1-cpu").exists(), "build folder is cleaned after success"
    assert [p for p in gb.PHASES if p in phases] == list(gb.PHASES)


def test_builder_rejects_archive_with_wrong_checksum(tmp_path):
    archive = tmp_path / "gromacs-9999.1.tar.gz"
    with tarfile.open(archive, "w:gz"):
        pass
    release = gb.Release("9999.1", archive.as_uri(), "0" * 32, "test")
    plan = gb.BuildPlan(release, "cpu", tmp_path / "install", "cc", "cc", None, 1, tmp_path / "scratch")
    ok, message, gmx = gb.GromacsBuilder(plan, lambda line: None, lambda p, f: None).run()
    assert not ok and gmx is None
    assert "MD5 mismatch" in message
    assert not (tmp_path / "install").exists()


@pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("cc") and shutil.which("make")),
                    reason="needs cmake, a C compiler and make")
def test_builder_fails_when_installed_gmx_reports_another_version(tmp_path):
    source = tmp_path / "src" / "gromacs-9999.2"
    source.mkdir(parents=True)
    (source / "CMakeLists.txt").write_text(FAKE_CMAKE)
    (source / "main.c").write_text(FAKE_MAIN)  # prints 9999.1, as if another libgromacs were loaded
    archive = tmp_path / "gromacs-9999.2.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="gromacs-9999.2")
    release = gb.Release("9999.2", archive.as_uri(), hashlib.md5(archive.read_bytes()).hexdigest(), "test")
    plan = gb.BuildPlan(release, "cpu", tmp_path / "install", shutil.which("cc"), shutil.which("cc"),
                        None, 2, tmp_path / "scratch")
    ok, message, gmx = gb.GromacsBuilder(plan, lambda line: None, lambda p, f: None).run()
    assert not ok and gmx is None
    assert "reports version 9999.1, expected 9999.2" in message
