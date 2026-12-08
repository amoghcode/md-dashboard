"""Download, verify and compile official GROMACS releases in user space.

Used by the Home tab. Everything here runs as the normal user: the only step that
needs administrator rights (installing missing build prerequisites with apt) is
returned as a command for the UI to run in the foreground terminal.

Release discovery reads the official download page, which publishes the source
archive name and its MD5 checksum; every download is verified against it.
Minimum requirements follow the GROMACS install guide: CMake 3.28, GCC 11,
CUDA 12.1 and compute capability 5.0.
"""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DOWNLOAD_PAGE = "https://manual.gromacs.org/{version}/download.html"
RELEASE_LISTING = "https://ftp.gromacs.org/gromacs/"
ARCHIVE_URL = "https://ftp.gromacs.org/gromacs/gromacs-{version}.tar.gz"
# Last-resort fallback when the download page cannot be reached (offline machines).
PINNED_RELEASE = ("2026.2", "74c859cb7f53919f9c7760c287b43323")

MIN_CMAKE = (3, 28)
MIN_GCC = 11
MIN_CUDA = (12, 1)
MIN_COMPUTE_CAPABILITY = 5.0
MIN_FREE_BYTES = 6 * 1024**3
MIN_AVAILABLE_RAM = 2 * 1024**3
RAM_PER_JOB = int(1.5 * 1024**3)

_VERSION_RE = re.compile(r"gromacs-(\d{4}(?:\.\d+)?)\.tar\.gz")
_MD5_RE = re.compile(r"md5sum\W*([0-9a-f]{32})", re.IGNORECASE)
_PROGRESS_RE = re.compile(r"^\[\s*(\d{1,3})%\]")


@dataclass(frozen=True)
class Release:
    version: str
    url: str
    md5: str
    source: str


@dataclass(frozen=True)
class Prerequisite:
    name: str
    ok: bool
    detail: str
    apt_packages: tuple[str, ...] = ()


@dataclass
class PrerequisiteReport:
    mode: str
    checks: list[Prerequisite] = field(default_factory=list)
    cc: str | None = None
    cxx: str | None = None
    nvcc: str | None = None
    jobs: int = 1

    @property
    def ready(self) -> bool:
        return all(check.ok for check in self.checks)

    def apt_command(self) -> str | None:
        packages: list[str] = []
        for check in self.checks:
            if not check.ok:
                packages.extend(p for p in check.apt_packages if p not in packages)
        if not packages:
            return None
        return "sudo apt-get update && sudo apt-get install -y " + " ".join(shlex.quote(p) for p in packages)


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


# --------------------------------------------------------------------------- releases

def _fetch(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "md-dashboard"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_download_page(html: str, source: str) -> Release | None:
    """Return the first source archive and the MD5 printed after it on a GROMACS download page."""
    match = _VERSION_RE.search(html)
    if not match:
        return None
    md5 = _MD5_RE.search(html, match.end())
    if not md5:
        return None
    version = match.group(1)
    return Release(version, ARCHIVE_URL.format(version=version), md5.group(1).lower(), source)


def parse_release_listing(html: str) -> list[str]:
    """Versions on the release server, newest first, excluding betas and release candidates."""
    versions = set(_VERSION_RE.findall(html))
    return sorted(versions, key=version_tuple, reverse=True)


def fetch_release(version: str = "current", timeout: float = 15) -> tuple[Release | None, str]:
    """Look up a release ("current" = latest) and its published checksum."""
    url = DOWNLOAD_PAGE.format(version=version)
    try:
        release = parse_download_page(_fetch(url, timeout), url)
    except Exception as error:  # noqa: BLE001 - any network failure (incl. http.client errors) has a fallback
        if version in ("current", PINNED_RELEASE[0]):
            pinned = Release(PINNED_RELEASE[0], ARCHIVE_URL.format(version=PINNED_RELEASE[0]),
                             PINNED_RELEASE[1], "built-in checksum (offline fallback)")
            return pinned, f"Could not reach manual.gromacs.org ({error}); offering the built-in {pinned.version}."
        return None, f"Could not reach {url}: {error}"
    if not release:
        return None, f"No source archive with an MD5 checksum was found on {url}."
    if version != "current" and release.version != version:
        return None, f"{url} describes {release.version}, not {version}."
    return release, ""


def fetch_release_versions(timeout: float = 15) -> list[str]:
    """Newest patch release of each recent series, e.g. ['2026.4', '2025.5', '2024.6']."""
    try:
        versions = parse_release_listing(_fetch(RELEASE_LISTING, timeout))
    except Exception:  # noqa: BLE001 - offline or a broken page: just no list
        return []
    newest_per_series: dict[str, str] = {}
    for version in versions:
        newest_per_series.setdefault(version.split(".")[0], version)
    return list(newest_per_series.values())[:4]


# ---------------------------------------------------------------------- prerequisites

def _run(command: list[str], timeout: float = 30, cwd: Path | None = None) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                              check=False, cwd=cwd, errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None


def find_compilers() -> list[tuple[str, str, int]]:
    """GNU C/C++ compiler pairs on PATH as (cc, cxx, major), newest first, de-duplicated."""
    candidates: dict[str, tuple[str, str, int]] = {}
    names = {"g++"}
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        try:
            names.update(p.name for p in Path(directory).glob("g++-[0-9]*"))
        except OSError:
            continue
    for cxx_name in names:
        cxx = shutil.which(cxx_name)
        cc = shutil.which(cxx_name.replace("g++", "gcc", 1))
        if not cxx or not cc:
            continue
        result = _run([cxx, "-dumpfullversion", "-dumpversion"], timeout=10)
        if not result or result.returncode != 0:
            continue
        major = version_tuple(result.stdout)[:1]
        if not major:
            continue
        real = os.path.realpath(cxx)
        if real not in candidates:
            candidates[real] = (cc, cxx, major[0])
    return sorted(candidates.values(), key=lambda item: item[2], reverse=True)


def find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    cuda_dirs = sorted(Path("/usr/local").glob("cuda*/bin/nvcc"), key=lambda p: version_tuple(str(p)), reverse=True)
    return str(cuda_dirs[0]) if cuda_dirs else None


def nvcc_version(nvcc: str) -> tuple[int, ...]:
    result = _run([nvcc, "--version"], timeout=15)
    if not result:
        return ()
    match = re.search(r"release\s+(\d+\.\d+)", result.stdout)
    return version_tuple(match.group(1)) if match else ()


def pick_cuda_host_compiler(nvcc: str, compilers: list[tuple[str, str, int]], workdir: Path) -> tuple[str, str] | None:
    """Newest g++ that nvcc accepts, found by compiling a tiny kernel (as the GROMACS guide advises)."""
    workdir.mkdir(parents=True, exist_ok=True)
    source = workdir / "host_check.cu"
    source.write_text("__global__ void k(){}\nint main(){k<<<1,1>>>();return 0;}\n", encoding="utf-8")
    for cc, cxx, _major in compilers:
        result = _run([nvcc, "-ccbin", cxx, str(source), "-o", str(workdir / "host_check")], timeout=120)
        if result and result.returncode == 0:
            return cc, cxx
    return None


def _query_gpu() -> tuple[str, float, str] | None:
    nvidia_smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else None)
    if not nvidia_smi:
        return None
    result = _run([nvidia_smi, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"], timeout=15)
    if not result or result.returncode != 0:
        return None
    best: tuple[str, float, str] | None = None
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                capability = float(parts[1])
            except ValueError:
                continue
            # Build for the oldest card so every GPU in a mixed machine is supported.
            if best is None or capability < best[1]:
                best = (parts[0], capability, parts[2])
    return best


def detect_gpu() -> tuple[str, float, str] | None:
    """(name, compute capability, driver) of the NVIDIA GPU, or None."""
    return _query_gpu()


def _existing_parent(path: Path) -> Path:
    path = path.expanduser()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _available_ram() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def default_prefix(version: str, mode: str) -> Path:
    return Path.home() / "software" / f"gromacs-{version}-{'cuda' if mode == 'gpu' else 'cpu'}"


def check_prerequisites(mode: str, prefix: Path, scratch: Path) -> PrerequisiteReport:
    """Read-only checks for a CPU ("cpu") or CUDA ("gpu") build into prefix."""
    report = PrerequisiteReport(mode)
    add = report.checks.append

    cmake = shutil.which("cmake")
    cmake_version = ()
    if cmake and (result := _run([cmake, "--version"])):
        cmake_version = version_tuple(result.stdout.splitlines()[0] if result.stdout else "")
    shown = ".".join(map(str, cmake_version[:3]))
    if not cmake_version:
        add(Prerequisite("CMake", False, "not found (3.28+ needed)", ("cmake",)))
    elif cmake_version < MIN_CMAKE:
        add(Prerequisite("CMake", False, f"cmake {shown} is older than 3.28", ("cmake",)))
    else:
        add(Prerequisite("CMake", True, f"cmake {shown}"))

    make = shutil.which("make") or shutil.which("ninja")
    add(Prerequisite("Build tool", bool(make), make or "make/ninja not found", ("build-essential",)))

    compilers = [c for c in find_compilers() if c[2] >= MIN_GCC]
    if compilers:
        report.cc, report.cxx = compilers[0][0], compilers[0][1]
        add(Prerequisite("C/C++ compiler", True, f"{Path(report.cxx).name} (GCC {compilers[0][2]})"))
    else:
        add(Prerequisite("C/C++ compiler", False, f"GCC {MIN_GCC}+ not found", ("build-essential",)))

    prefix = prefix.expanduser()
    if prefix.exists() and any(prefix.iterdir()):
        add(Prerequisite("Install folder", False, f"{prefix} already exists and is not empty; choose another folder."))
    else:
        add(Prerequisite("Install folder", True, str(prefix)))

    free = shutil.disk_usage(_existing_parent(scratch)).free
    add(Prerequisite("Disk space", free >= MIN_FREE_BYTES,
                     f"{free / 1024**3:.1f} GiB free near {_existing_parent(scratch)} (6 GiB needed for the build)"))

    ram = _available_ram()
    cores = os.cpu_count() or 1
    if ram is not None:
        report.jobs = max(1, min(cores, ram // RAM_PER_JOB))
        add(Prerequisite("Memory", ram >= MIN_AVAILABLE_RAM,
                         f"{ram / 1024**3:.1f} GiB available → {report.jobs} parallel compile jobs on {cores} cores"))
    else:
        report.jobs = max(1, cores // 2)

    if mode == "gpu":
        gpu = detect_gpu()
        if gpu and gpu[1] >= MIN_COMPUTE_CAPABILITY:
            add(Prerequisite("NVIDIA GPU", True, f"{gpu[0]} (compute {gpu[1]}, driver {gpu[2]})"))
        elif gpu:
            add(Prerequisite("NVIDIA GPU", False, f"{gpu[0]} has compute capability {gpu[1]}; GROMACS needs 5.0+"))
        else:
            add(Prerequisite("NVIDIA GPU", False, "No NVIDIA GPU visible to nvidia-smi; update the GPU driver (on the Windows host for WSL)."))

        nvcc = find_nvcc()
        cuda = nvcc_version(nvcc) if nvcc else ()
        if nvcc and cuda >= MIN_CUDA:
            report.nvcc = nvcc
            add(Prerequisite("CUDA toolkit", True, f"nvcc {'.'.join(map(str, cuda))} at {nvcc}"))
            host = pick_cuda_host_compiler(nvcc, compilers, scratch / "cuda-host-check")
            shutil.rmtree(scratch / "cuda-host-check", ignore_errors=True)
            if host:
                report.cc, report.cxx = host
                add(Prerequisite("CUDA host compiler", True, f"nvcc accepts {Path(host[1]).name}"))
            else:
                tried = ", ".join(Path(c[1]).name for c in compilers) or "none"
                add(Prerequisite("CUDA host compiler", False,
                                 f"nvcc {'.'.join(map(str, cuda))} rejected every installed g++ ({tried}). Install an "
                                 "older g++ supported by this CUDA release, or a newer CUDA toolkit."))
        elif nvcc:
            add(Prerequisite("CUDA toolkit", False,
                             f"nvcc {'.'.join(map(str, cuda)) or '?'} is older than 12.1", ("nvidia-cuda-toolkit",)))
        else:
            add(Prerequisite("CUDA toolkit", False, "nvcc not found (CUDA 12.1+ needed)", ("nvidia-cuda-toolkit",)))
    return report


# ----------------------------------------------------------------------------- build

PHASES = ("Download", "Verify", "Extract", "Configure", "Compile", "Install", "Check")


@dataclass(frozen=True)
class BuildPlan:
    release: Release
    mode: str
    prefix: Path
    cc: str
    cxx: str
    nvcc: str | None
    jobs: int
    scratch: Path

    def cmake_arguments(self, source: Path, build: Path) -> list[str]:
        arguments = [
            "cmake", "-S", str(source), "-B", str(build),
            f"-DCMAKE_INSTALL_PREFIX={self.prefix}",
            f"-DCMAKE_C_COMPILER={self.cc}",
            f"-DCMAKE_CXX_COMPILER={self.cxx}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGMX_BUILD_OWN_FFTW=ON",
            "-DREGRESSIONTEST_DOWNLOAD=OFF",
        ]
        if self.mode == "gpu":
            arguments += [
                "-DGMX_GPU=CUDA",
                f"-DCMAKE_CUDA_COMPILER={self.nvcc}",
                f"-DCMAKE_CUDA_HOST_COMPILER={self.cxx}",
            ]
        else:
            arguments.append("-DGMX_GPU=OFF")
        return arguments


class BuildCancelled(Exception):
    pass


class GromacsBuilder:
    """Runs one build. `log` receives output lines; `progress` receives (phase, fraction or None)."""

    def __init__(self, plan: BuildPlan, log: Callable[[str], None], progress: Callable[[str, float | None], None]):
        self.plan = plan
        self.log = log
        self.progress = progress
        self._cancel = threading.Event()
        self._process: subprocess.Popen[str] | None = None
        self.workdir = plan.scratch / f"gromacs-{plan.release.version}-{plan.mode}"
        self.log_path = self.workdir / "build.log"
        self._log_file = None

    def cancel(self) -> None:
        self._cancel.set()
        process = self._process
        if process and process.poll() is None:
            try:  # the whole group: make and the compilers it started, not only cmake
                os.killpg(process.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                process.terminate()

    def _emit(self, line: str) -> None:
        if self._log_file:
            self._log_file.write(line + "\n")
        self.log(line)

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise BuildCancelled

    def run(self) -> tuple[bool, str, Path | None]:
        self.workdir.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.log_path, "a", encoding="utf-8") as self._log_file:
                self._emit(f"=== GROMACS {self.plan.release.version} ({self.plan.mode}) build started "
                           f"{time.strftime('%Y-%m-%d %H:%M:%S')} ===")
                gmx = self._build()
        except BuildCancelled:
            return False, f"Build cancelled. Partial files are in {self.workdir}.", None
        except Exception as error:  # report every failure in the UI rather than crashing the app
            return False, f"Build failed: {error} Full log: {self.log_path}", None
        finally:
            self._log_file = None
        try:
            shutil.copy2(self.log_path, self.plan.prefix / "md-dashboard-build.log")
        except OSError:
            pass  # the install itself succeeded; the log stays in the build folder
        shutil.rmtree(self.workdir, ignore_errors=True)
        return True, f"GROMACS {self.plan.release.version} installed at {self.plan.prefix}.", gmx

    def _build(self) -> Path:
        release, plan = self.plan.release, self.plan
        archive = self.workdir / f"gromacs-{release.version}.tar.gz"

        self.progress("Download", 0.0)
        if archive.exists() and self._md5(archive) == release.md5:
            self._emit(f"Re-using verified archive {archive}")
        else:
            self._download(release.url, archive)
        self._check_cancel()

        self.progress("Verify", None)
        digest = self._md5(archive)
        if digest != release.md5:
            archive.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 mismatch for {archive.name}: got {digest}, expected {release.md5}.")
        self._emit(f"MD5 verified: {digest} (published by {release.source})")

        self.progress("Extract", None)
        source = self.workdir / f"gromacs-{release.version}"
        if source.exists():
            shutil.rmtree(source)
        with tarfile.open(archive) as tar:
            if hasattr(tarfile, "data_filter"):  # refuses absolute paths, links out of the tree, devices
                tar.extractall(self.workdir, filter="data")
            else:
                root = self.workdir.resolve()
                for member in tar.getmembers():
                    target = (self.workdir / member.name).resolve()
                    if root not in target.parents and target != root:
                        raise RuntimeError(f"unsafe path in archive: {member.name}")
                tar.extractall(self.workdir)
        self._check_cancel()

        build = self.workdir / "build"
        shutil.rmtree(build, ignore_errors=True)
        self.progress("Configure", None)
        self._stream(plan.cmake_arguments(source, build), phase="Configure")
        self.progress("Compile", 0.0)
        self._stream(["cmake", "--build", str(build), "--parallel", str(plan.jobs)], phase="Compile")
        self.progress("Install", None)
        self._stream(["cmake", "--install", str(build)], phase="Install")

        self.progress("Check", None)
        gmx = plan.prefix / "bin" / "gmx"
        from environment import gromacs_environment
        try:
            result = subprocess.run([str(gmx), "--version"], capture_output=True, text=True, timeout=60,
                                    check=False, errors="replace", env=gromacs_environment((str(gmx),)))
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"{gmx} --version did not run after installation ({error}).") from None
        if result.returncode != 0:
            raise RuntimeError(f"{gmx} --version did not run after installation.")
        version_text = result.stdout + result.stderr
        (plan.prefix / "build-info.txt").write_text(version_text, encoding="utf-8")
        for line in version_text.splitlines():
            if re.match(r"\s*(GROMACS version|GPU support|SIMD instructions|C\+\+ compiler|CUDA compiler):", line):
                self._emit(line.strip())
        reported = re.search(r"GROMACS version:\s*(\S+)", version_text)
        if not reported or reported.group(1) != release.version:
            raise RuntimeError(
                f"the installed gmx reports version {reported.group(1) if reported else 'unknown'}, "
                f"expected {release.version}; it may be loading another install's libgromacs.")
        if plan.mode == "gpu" and not re.search(r"GPU support:\s*CUDA", version_text):
            raise RuntimeError("the installed gmx does not report CUDA GPU support.")
        return gmx

    def _download(self, url: str, archive: Path) -> None:
        self._emit(f"Downloading {url}")
        partial = archive.with_suffix(".part")
        request = urllib.request.Request(url, headers={"User-Agent": "md-dashboard"})
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(1 << 20):
                self._check_cancel()
                handle.write(chunk)
                done += len(chunk)
                self.progress("Download", done / total if total else None)
        partial.replace(archive)
        self._emit(f"Downloaded {done / 1024**2:.1f} MiB")

    @staticmethod
    def _md5(path: Path) -> str:
        digest = hashlib.md5()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _stream(self, command: list[str], phase: str) -> None:
        self._check_cancel()
        self._emit("$ " + shlex.join(command))
        env = {**os.environ, "LC_ALL": "C"}
        self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, errors="replace", bufsize=1, env=env,
                                         start_new_session=True)
        assert self._process.stdout is not None
        for line in self._process.stdout:
            line = line.rstrip()
            self._emit(line)
            if phase == "Compile" and (match := _PROGRESS_RE.match(line)):
                self.progress("Compile", int(match.group(1)) / 100)
        code = self._process.wait()
        self._process = None
        self._check_cancel()
        if code != 0:
            raise RuntimeError(f"{phase} step failed (exit {code}).")
