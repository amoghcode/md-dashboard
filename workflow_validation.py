"""Check analysis inputs before launching the calculation: fast, read-only, and never blocking on a
pre-check that only an optional package can do (gmx itself checks everything again)."""
from pathlib import Path
import math


def validate_analysis(request):
    begin, end = float(request["begin"]), float(request["end"])
    if not math.isfinite(begin) or not math.isfinite(end) or begin < 0 or (end != -1 and end < begin):
        raise ValueError("Choose a finite, ordered time window in ns.")
    for key in ("topology", "trajectory"):
        if not Path(request[key]).is_file():
            raise ValueError("Missing " + key + " file")
    warnings = ["Equal atom counts do not prove atom ordering. Verify that these files originate from the same run."]
    result = {"warnings": warnings}

    # Time coverage from the frame headers only: no full read, nothing written next to the trajectory.
    from analysis_backend.analysis_utils import trajectory_span
    span = trajectory_span(request["trajectory"])
    if span:
        first, last = span["first_ps"] / 1000, span["last_ps"] / 1000
        if begin > last or (end != -1 and end < first):
            raise ValueError(f"Requested interval has no overlap with trajectory coverage ({first:g}-{last:g} ns).")
        if begin < first or (end != -1 and end > last):
            warnings.append(f"Requested interval exceeds available trajectory coverage ({first:g}-{last:g} ns).")
        result.update(frames=span["frames"], first_ns=first, last_ns=last)

    if request.get("index"):
        from analysis_backend.gmx_options import read_index_groups
        groups = read_index_groups(request["index"])
        if request["group"] not in groups:
            raise ValueError("Selected group is absent from the index.")
        if not groups[request["group"]] or min(groups[request["group"]]) < 1:
            raise ValueError("Index group contains invalid atom numbers.")

    # Group pre-check from the topology alone (optional: MDAnalysis may be missing or not read a new .tpr).
    try:
        import MDAnalysis as mda
        universe = mda.Universe(request["topology"])
    except Exception as error:  # noqa: BLE001 - gmx checks the groups itself
        warnings.append(f"Group pre-check skipped ({type(error).__name__}); gmx checks the group when it runs.")
        return result
    result["atoms"] = len(universe.atoms)
    if request.get("index"):
        atoms = read_index_groups(request["index"])[request["group"]]
        if max(atoms) > len(universe.atoms):
            raise ValueError("Index group contains atom numbers beyond the topology.")
    else:
        mapping = {"Backbone": "backbone", "Protein": "protein", "C-alpha": "protein and name CA", "System": "all"}
        selection = mapping.get(request["group"])
        if selection is None:
            raise ValueError("Use an index file for this group.")
        if not len(universe.select_atoms(selection)):
            raise ValueError("Selected group is empty for this system.")
    return result
