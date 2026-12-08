import os
import subprocess
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import re

@dataclass
class AnalysisResult:
    analysis_name: str
    output_xvg: str
    output_csv: str
    data: pd.DataFrame
    metadata: Dict[str, Any] = field(default_factory=dict)
    statistics: Dict[str, Any] = field(default_factory=dict)
    status: str = "SUCCESS"

# Release version token of the year-based scheme (2016 onwards): YYYY.N[.P] plus an optional build
# suffix, e.g. 2026.2, 2024.1-rc1, 2023.3-Ubuntu_20230812, 2023.3-beta-20230812-abcdef.
_VERSION_TOKEN = re.compile(r"^(?P<year>\d{4})\.(?P<minor>\d+)(?:\.\d+)?(?P<suffix>[-+_~].*)?$")
_VERSION_LINE = re.compile(r"^\s*GROMACS version\s*:\s*(?P<token>\S+)", re.IGNORECASE)
_BANNER_LINE = re.compile(r":-\)\s*GROMACS\s*-\s*[^,]+,\s*(?P<token>\S+)\s*\(-:", re.IGNORECASE)
_MIN_YEAR = 2016  # first year-based release; older releases (4.x, 5.x) are reported as unknown


def _parse_gromacs_version(text: str) -> Optional[Dict[str, Any]]:
    """Extract the release from `gmx --version` text, or None if it cannot be identified.

    Only the version token of the 'GROMACS version:' line (or the '-:) GROMACS - gmx, X (-:' banner)
    is read, and it must start with YYYY.N. Dates in build suffixes, install paths or other lines are
    never interpreted as a version.
    """
    for pattern in (_VERSION_LINE, _BANNER_LINE):
        for line in text.splitlines():
            m = pattern.search(line)
            if not m:
                continue
            tok = _VERSION_TOKEN.match(m.group("token"))
            if tok and int(tok.group("year")) >= _MIN_YEAR:
                return {
                    "version_string": line.strip(),
                    "major_year": int(tok.group("year")),
                    "release": f"{tok.group('year')}.{tok.group('minor')}",
                    "build_suffix": (tok.group("suffix") or "").lstrip("-+_~") or None,
                }
    return None


def get_gromacs_version_info() -> Dict[str, Any]:
    """
    Detects the installed GROMACS release via `gmx --version`.

    Returns {"version_string", "major_year", "available", "release", "build_suffix"}:
      * gmx runs and the release is parsed -> available=True, major_year=<release year>
        (e.g. '2023.3-Ubuntu_20230812' -> 2023, '2024.1-rc1' -> 2024, '2026.2' -> 2026).
      * gmx runs but the output has no recognisable release -> available=True,
        version_string='Unknown', major_year=None. A version is never inferred from a build date
        and an unknown version is never assumed to be 2024.
      * gmx is missing, fails, or times out -> available=False, major_year=None.
    """
    try:
        result = subprocess.run(
            __import__("execution").gmx_command() + [ "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=5
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return {"version_string": "GROMACS Not Available", "major_year": None, "available": False,
                "release": None, "build_suffix": None}
    text = "\n".join(s for s in (result.stdout, result.stderr) if isinstance(s, str))
    parsed = _parse_gromacs_version(text)
    if parsed is None:
        return {"version_string": "Unknown", "major_year": None, "available": True,
                "release": None, "build_suffix": None}
    parsed["available"] = True
    return parsed


def validate_inputs(tpr_file: str, traj_file: str, index_file: Optional[str] = None) -> None:
    """Validates required files, existence, readability, non-emptiness, and format compatibility."""
    for fpath, name in [(tpr_file, "Topology (.tpr)"), (traj_file, "Trajectory (.xtc/.trr/.gro)")]:
        if not fpath or not os.path.exists(fpath):
            raise FileNotFoundError(f"Required {name} file not found: {fpath}")
        if not os.access(fpath, os.R_OK):
            raise PermissionError(f"{name} file is not readable: {fpath}")
        if os.path.getsize(fpath) == 0:
            raise ValueError(f"{name} file is empty: {fpath}")
            
    if index_file:
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"Index file not found: {index_file}")
        if os.path.getsize(index_file) == 0:
            raise ValueError(f"Index file is empty: {index_file}")

    if not tpr_file.endswith('.tpr'):
        raise ValueError(f"Topology file must be a .tpr file, got: {tpr_file}")
    if not any(traj_file.endswith(ext) for ext in ['.xtc', '.trr', '.gro']):
        raise ValueError(f"Trajectory file must be .xtc, .trr, or .gro, got: {traj_file}")

def validate_group_selection(group_name: str, index_file: Optional[str] = None) -> str:
    """Validates and normalizes group selections against index file or default GROMACS groups."""
    if not group_name or not group_name.strip():
        raise ValueError("Group selection cannot be empty.")
    
    clean_name = group_name.strip()
    standard_groups = [
        "System", "Protein", "Protein-H", "C-alpha", "Backbone",
        "MainChain", "MainChain+Cb", "MainChain+H", "SideChain", "SideChain-H",
        "Prot-Masses", "Non-Protein", "Water", "SOL", "OW", "CL", "NA", "Ions"
    ]
    
    if index_file and os.path.exists(index_file):
        found_groups = []
        with open(index_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('[') and line.endswith(']'):
                    found_groups.append(line[1:-1].strip())
        if clean_name not in found_groups and not any(clean_name.lower() == g.lower() for g in standard_groups):
            raise ValueError(
                f"Group '{clean_name}' was not found in index file {index_file} (available groups: {found_groups}) "
                f"nor in standard GROMACS groups ({standard_groups})."
            )
    else:
        if not any(clean_name.lower() == g.lower() for g in standard_groups):
            raise ValueError(
                f"Custom group '{clean_name}' requires an index file (-n). "
                f"Without an index file, selection must be one of standard GROMACS groups: {standard_groups}."
            )
            
    return clean_name

def remove_stale_outputs(xvg_path: str, csv_path: str) -> None:
    """Removes previous output files before execution to prevent reading stale or corrupted results."""
    for p in [xvg_path, csv_path]:
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

def run_gromacs_command(cmd: List[str], log_prefix: str = "gmx", stdin_input: Optional[str] = None) -> str:
    """Run a GROMACS tool and return its stdout. Never returns fake results.

    gmx's stderr (group prompts, notes and its "Reading frame N time T" progress) is not captured: it goes
    straight to this process's stderr, which the Analysis screen shows live as the run's log. No time
    limit: long trajectories take as long as they take, and the screen's Stop button ends the run."""
    cmd_str = " ".join(cmd)
    print(f"[{log_prefix.upper()}] Executing: {cmd_str}", flush=True)
    sys.stderr.flush()
    try:
        result = subprocess.run(cmd, input=stdin_input, stdout=subprocess.PIPE, stderr=None, text=True, check=True)
        return result.stdout
    except FileNotFoundError:
        error_msg = f"GROMACS binary not found: {cmd[0]}. Execution FAILED for: {cmd_str}"
        print(f"[{log_prefix.upper()}] ERROR: {error_msg}", flush=True)
        raise FileNotFoundError(error_msg)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"GROMACS execution FAILED ({cmd_str}), exit code {e.returncode}; gmx's own message "
                           f"is in the log above.\nSTDOUT:\n{e.stdout}")


def trajectory_span(path: str) -> Optional[Dict[str, float]]:
    """First and last frame time (ps), the frame interval and an estimated frame count of an .xtc or .trr,
    read from frame headers only (fast for any size). None when the format is not recognised."""
    import struct
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as handle:
            head = handle.read(1 << 20)
            if path.lower().endswith(".xtc"):
                magic, natoms = struct.unpack(">ii", head[:8])
                if magic != 1995 or natoms <= 0:
                    return None
                marker = struct.pack(">ii", 1995, natoms)

                def frames_in(block: bytes) -> List[float]:
                    times, at = [], block.find(marker)
                    while at >= 0:
                        if at + 16 <= len(block):
                            step, time = struct.unpack(">if", block[at + 8:at + 16])
                            if step >= 0 and time == time:  # skip NaN look-alikes
                                times.append(float(time))
                        at = block.find(marker, at + 4)
                    return times

                first_times = frames_in(head)
                handle.seek(max(0, size - (4 << 20)))
                last_times = frames_in(handle.read())
                if not first_times or not last_times:
                    return None
                first, last = first_times[0], max(last_times)
                dt = first_times[1] - first_times[0] if len(first_times) > 1 else 0.0
            elif path.lower().endswith(".trr"):
                (magic,) = struct.unpack(">i", head[:4])
                if magic != 1993:
                    return None
                sizes = struct.unpack(">13i", head[24:76])
                box, vir, pres, x, v, f, natoms = sizes[2], sizes[3], sizes[4], sizes[7], sizes[8], sizes[9], sizes[10]
                precision = 8 if (box and box == 72) or (x and natoms and x == natoms * 24) else 4
                fmt = ">d" if precision == 8 else ">f"
                header = 76 + 2 * precision
                frame = header + sum(sizes[:10])
                if frame <= header:
                    return None
                count = size // frame

                def time_at(index: int) -> float:
                    handle.seek(index * frame + 76)
                    return struct.unpack(fmt, handle.read(precision))[0]

                first, last = time_at(0), time_at(count - 1)
                dt = time_at(1) - first if count > 1 else 0.0
            else:
                return None
    except (OSError, struct.error, ValueError):
        return None
    frames = int(round((last - first) / dt)) + 1 if dt > 0 else 1
    return {"first_ps": first, "last_ps": last, "dt_ps": dt, "frames": frames}


def parse_xvg(xvg_path: str) -> pd.DataFrame:
    """Parses GROMACS .xvg file into DataFrame. Raises ValueError if missing, empty, or malformed."""
    if not os.path.exists(xvg_path):
        raise FileNotFoundError(f"XVG output file not found: {xvg_path}")
    if os.path.getsize(xvg_path) == 0:
        raise ValueError(f"XVG output file is empty: {xvg_path}")
        
    data_rows = []
    x_label = "Time (ns)"
    y_labels = []
    
    with open(xvg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('@'):
                if 'xaxis  label' in line:
                    parts = line.split('"')
                    if len(parts) >= 2:
                        x_label = parts[1]
                elif 'yaxis  label' in line:
                    parts = line.split('"')
                    if len(parts) >= 2:
                        y_labels.append(parts[1])
                continue
            try:
                parts = [float(val) for val in line.split() if val]
                if parts:
                    data_rows.append(parts)
            except ValueError:
                continue
                
    if not data_rows:
        raise ValueError(f"No valid numerical data parsed from XVG file: {xvg_path}")
        
    df = pd.DataFrame(data_rows)
    if len(y_labels) >= df.shape[1] - 1:
        cols = [x_label] + y_labels[:df.shape[1]-1]
    else:
        cols = [x_label] + [f"Value_{i}" for i in range(1, df.shape[1])]
    
    if len(cols) == df.shape[1]:
        df.columns = cols
        
    return df
