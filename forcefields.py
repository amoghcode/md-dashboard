"""Add force fields that GROMACS does not ship (the CHARMM36 port) to a GROMACS installation.

The CHARMM36 port for GROMACS is maintained by the MacKerell lab and the Lemkul lab and
published at https://mackerell.umaryland.edu/charmm_ff.shtml#gromacs. The lab does not
publish checksums, so the MD5 of the downloaded archive is recorded in the installed
folder (md-dashboard-source.txt) for reproducibility.
"""
from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PORTS_PAGE = "https://mackerell.umaryland.edu/charmm_ff.shtml#gromacs"
_MACKERELL = "https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/"
PROVENANCE = "md-dashboard-source.txt"


@dataclass(frozen=True)
class ForceFieldPort:
    name: str            # folder name without .ff, as pdb2gmx -ff expects
    url: str
    description: str


def _port(name: str, description: str) -> ForceFieldPort:
    return ForceFieldPort(name, f"{_MACKERELL}{name}.ff.tgz", description)


# First entry is the lab's stated default (February 2026 release, CGenFF 5.0, standard LJ).
CHARMM36_PORTS: tuple[ForceFieldPort, ...] = (
    _port("charmm36-feb2026_cgenff-5.0",
          "CHARMM36/36m, Feb 2026, CGenFF 5.0 — the lab's default; standard cut-offs as CHARMM-GUI uses"),
    _port("charmm36-feb2026_cgenff-4.6",
          "Same, CGenFF 4.6 — use if your ligand files came from CGenFF program 4.x"),
    _port("charmm36-feb2026_ljpme_cgenff-5.0",
          "LJ-PME variant, CGenFF 5.0 — only with LJ-PME and a 0.9 nm cut-off"),
    _port("charmm36-jul2022", "Previous release (July 2022), for matching older projects"),
)


def installed(top: Path | None, name: str) -> bool:
    return bool(top) and (top / f"{name}.ff" / "forcefield.itp").is_file()


def install_forcefield(port: ForceFieldPort, top: Path, log: Callable[[str], None] = print,
                       opener: Callable = urllib.request.urlopen) -> Path:
    """Download `port` and add it as top/<name>.ff. Returns the folder."""
    if not top.is_dir():
        raise ValueError(f"GROMACS force-field folder not found: {top}")
    target = top / f"{port.name}.ff"
    if (target / "forcefield.itp").is_file():
        raise FileExistsError(f"{port.name} is already installed in {top}.")
    if not os.access(top, os.W_OK):
        raise PermissionError(f"{top} is not writable by you. Install it into a GROMACS you built yourself, "
                              "or copy the .ff folder into your project folder instead.")
    with tempfile.TemporaryDirectory(prefix=".md-dashboard-ff-", dir=top) as scratch:
        scratch_path = Path(scratch)
        archive = scratch_path / "port.tgz"
        log(f"Downloading {port.url}")
        request = urllib.request.Request(port.url, headers={"User-Agent": "md-dashboard"})
        digest = hashlib.md5()
        with opener(request, timeout=120) as response, open(archive, "wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
                digest.update(chunk)
        size = archive.stat().st_size
        log(f"Downloaded {size / 1024**2:.1f} MiB, MD5 {digest.hexdigest()}")

        expected_root = f"{port.name}.ff"
        extract_to = scratch_path / "x"
        extract_to.mkdir()
        try:
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                for member in members:
                    parts = Path(member.name).parts
                    if not parts or parts[0] != expected_root or ".." in parts or member.name.startswith("/"):
                        raise ValueError(f"unexpected path in archive: {member.name}")
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(f"archive contains a link or special file: {member.name}")
                tar.extractall(extract_to, filter="data")
        except tarfile.TarError as error:
            raise ValueError(f"The download is not a valid archive ({error}). The site may be down; "
                             f"try again or download it from {PORTS_PAGE}.") from None
        extracted = extract_to / expected_root
        if not (extracted / "forcefield.itp").is_file():
            raise ValueError("The archive has no forcefield.itp; not a GROMACS force field.")
        (extracted / PROVENANCE).write_text(
            f"Installed by md-dashboard on {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Source: {port.url}\nArchive MD5: {digest.hexdigest()}\nFiles: {sum(m.isfile() for m in members)}\n"
            f"See {PORTS_PAGE} for the release notes and citation.\n")
        extracted.rename(target)  # same filesystem: appears complete or not at all
    log(f"Installed {target}")
    return target
