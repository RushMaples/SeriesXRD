"""Read-only accounting for one completed 1D screening run."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from ..core.provenance import check_screening_lineage, file_fingerprint, screening_exclusions

_STEPS = ("peaks", "identify", "residual", "unknowns")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _vector(h5, name, n=None):
    if name not in h5:
        raise ValueError(f"Missing /{name}. Complete the 1D analysis first.")
    dataset = h5[name]
    _check(isinstance(dataset, h5py.Dataset) and dataset.ndim == 1,
           f"Expected a vector at /{name}")
    data = dataset[:]
    _check(data.ndim == 1 and (n is None or len(data) == n),
           f"Unexpected length or shape of /{name}")
    return data


def _indices(h5, name, upper, n=None):
    values = _vector(h5, name, n)
    _check(values.dtype.kind in "iu" and np.all((values >= 0) & (values < upper)),
           f"Invalid index in /{name}")
    return values.astype(np.int64)


def _fits(h5, group, n):
    counts = _vector(h5, group + "/counts", n)
    frames = _indices(h5, group + "/frame", n)
    _check(np.array_equal(np.bincount(frames, minlength=n), counts),
           f"Frame counts disagree in /{group}")
    return frames


def _tracks(h5, residual_frames, frame_counts):
    n = len(h5["peaks/counts"])
    ids = _vector(h5, "unknowns/tracks/id")
    groups = _vector(h5, "unknowns/clusters/n_tracks")
    _check(np.array_equal(ids, np.arange(len(ids))), "Unexpected track IDs")
    membership = _indices(h5, "unknowns/tracks/cluster", len(groups), len(ids))
    _check(np.array_equal(np.bincount(membership, minlength=len(groups)), groups),
           "Cluster membership disagrees with track counts")
    frames = _indices(h5, "unknowns/obs/frame", n)
    tracks = _indices(h5, "unknowns/obs/track", len(ids), len(frames))
    sizes = _vector(h5, "unknowns/tracks/n_frames", len(ids))
    _check(np.array_equal(np.bincount(tracks, minlength=len(ids)), sizes),
           "Track counts disagree with observations")
    _check(len(set(zip(tracks, frames))) == len(frames),
           "One track has multiple observations in a frame")
    # The tracker copies centres directly from the refit. Compare multisets
    # because two component records may share the same centre.
    centres = _vector(h5, "unknowns/obs/center", len(frames))
    source = _vector(h5, "residual/peaks/center", len(residual_frames))
    extra = Counter(zip(frames, centres)) - Counter(zip(residual_frames, source))
    _check(not extra, "Tracked observations missing from the residual refit")
    large = groups[membership[tracks]] >= 3
    frame_counts["observations"] = np.bincount(frames, minlength=n)
    frame_counts["observations_in_clusters_ge_3"] = np.bincount(frames[large], minlength=n)
    return {
        "observations": len(frames),
        "tracks": len(ids),
        "clusters": len(groups),
        "singletons": int(np.sum(groups == 1)),
        "pairs": int(np.sum(groups == 2)),
        "clusters_ge_3": int(np.sum(groups >= 3)),
        "frames_with_track": int(np.unique(frames).size),
        "frames_in_clusters_ge_3": int(np.unique(frames[large]).size),
    }


def _summary(h5, strict, frame_counts):
    linked = check_screening_lineage(h5, "unknowns")
    if strict and not linked:
        raise ValueError("Incomplete run IDs. Check the exclusion record as well. Rebuild the four 1D stages for a linked audit.")
    n = len(_vector(h5, "peaks/counts"))
    first = _fits(h5, "peaks", n)
    refit = _fits(h5, "residual/peaks", n)
    excluded = screening_exclusions(h5, n)
    _check(not (excluded[first].any() or excluded[refit].any()),
           "Excluded frames contain fitted peaks. Rerun peak fitting and downstream steps.")
    frame_counts["excluded"] = excluded
    good = _vector(h5, "peaks/flag", len(first)) == 0
    _vector(h5, "peaks/phase", len(first))
    labels = h5["peaks/phase"].asstr()[:]
    assigned = labels != ""
    _check(len(labels) == len(first), "Malformed phase labels")
    _check(not np.any(assigned & ~good), "A flagged component has a phase credit")
    for mask, key in ((assigned, "explained_counts"), (good & ~assigned, "unexplained_counts")):
        _check(np.array_equal(np.bincount(first[mask], minlength=n),
                              _vector(h5, "residual/" + key, n)),
               f"Assignment labels disagree with /residual/{key}")
    res = h5["residual"].attrs
    threshold = float(res["seen_conf"])
    _check(np.isfinite(threshold), "Invalid confidence threshold")
    fit_source = h5["peaks"].attrs.get("source")
    residual_source = res.get("source")
    if fit_source is not None and residual_source is not None:
        _check(fit_source == residual_source, "Fit and subtraction sources differ")
    missing = set(labels[assigned])
    phases = {}
    for key, group in h5["identify"].items():
        name = str(group.attrs.get("name", key))
        missing.discard(name)
        conf = _vector(h5, group.name.lstrip("/") + "/confidence", n)
        above = np.isfinite(conf) & (conf > threshold)
        _check(not above[excluded].any(), "Excluded frame has a positive identification")
        credited = first[labels == name]
        _check(np.all(above[credited]), f"{name}: credit below or at the confidence threshold")
        if not res.get("allow_sparse", False) and "min_matched" in res and "n_matched" in group:
            pairs = _vector(h5, group.name.lstrip("/") + "/n_matched", n)
            _check(np.all(pairs[credited] >= res["min_matched"]),
                   f"{name}: credit below the minimum reflection count")
        phases[name] = {
            "frames_above_threshold": int(above.sum()),
            "credited_frames": int(np.unique(credited).size),
            "credited_components": len(credited),
            "model_recorded": "phase_snapshot_json" in group,
        }
    _check(not missing, "Credited phase missing from identification")
    frame_counts["refits"] = np.bincount(refit, minlength=n)
    summary = {
        "lineage": "linked" if linked else "legacy_or_incomplete",
        "versions": {s: str(h5[s].attrs.get("seriesxrd_version", "unknown"))
                     for s in _STEPS},
        "frames": n,
        "exclusions_recorded": "frames/excluded" in h5,
        "excluded_frames": int(excluded.sum()),
        "included_frames": int((~excluded).sum()),
        "robust_estimator": str(h5.attrs.get("robust_estimator", "unknown")),
        "fitted_source": str(fit_source) if fit_source is not None else "unknown",
        "subtraction_source": str(residual_source) if residual_source is not None else "unknown",
        "confidence_threshold": threshold,
        "first_pass": {"fits": len(first), "accepted": int(good.sum()),
                       "credited": int(assigned.sum()),
                       "unassigned": int((good & ~assigned).sum())},
        "references": phases,
        "residual": {"refitted": len(refit),
                     "frames_with_refit": int(np.unique(refit).size)},
        "tracking": _tracks(h5, refit, frame_counts),
    }
    if "frames/pressure" in h5:
        p = _vector(h5, "frames/pressure", n)
        values, counts = np.unique(p[np.isfinite(p)], return_counts=True)
        summary["pressure_histogram_gpa"] = [
            {"pressure": float(x), "frames": int(count)}
            for x, count in zip(values, counts)]
        values, counts = np.unique(p[~excluded & np.isfinite(p)], return_counts=True)
        summary["included_pressure_histogram_gpa"] = [
            {"pressure": float(x), "frames": int(count)}
            for x, count in zip(values, counts)]
        summary["missing_pressures"] = int((~np.isfinite(p)).sum())
    return summary


def _review_rows(h5, n, excluded):
    """Manual reviewers get identities and metadata only, never model decisions."""
    names = [""] * n
    if "frames/filename" in h5:
        _vector(h5, "frames/filename", n)
        names = h5["frames/filename"].asstr()[:]
    metadata = {}
    for key in ("pressure", "pos_x", "pos_y"):
        if "frames/" + key in h5:
            metadata[key] = _vector(h5, "frames/" + key, n)
    for i, name in enumerate(names):
        if excluded[i]:
            continue
        label = name.replace("\\", "/").split("/")[-1]
        if label.lstrip().startswith(("=", "+", "-", "@")):
            label = "'" + label
        row = {"frame_0based": i, "filename": label}
        for key, values in metadata.items():
            row[key] = float(values[i]) if np.isfinite(values[i]) else ""
        row.update(manual_status="unreviewed", manual_notes="")
        yield row


def _write_rows(path, digest, rows):
    if not rows:
        raise ValueError("No frames to export.")
    # Exclusive creation prevents a second run from erasing reviewer labels.
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["analysis_sha256", *rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, analysis_sha256=digest))


def audit_analysis(path, *, require_lineage=False, manual_csv=None, screening_csv=None):
    """Check a completed snapshot and identify its exact bytes without editing it."""
    src = Path(path)
    before = src.stat()
    if manual_csv and screening_csv and Path(manual_csv).resolve() == Path(screening_csv).resolve():
        raise ValueError("Use separate files for the two exports.")
    for target in (manual_csv, screening_csv):
        if target and Path(target).exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
    counts = {}
    with h5py.File(src, "r") as h5:
        out = _summary(h5, require_lineage, counts)
        if manual_csv:
            manual = list(_review_rows(h5, out["frames"], counts["excluded"]))
    rec = file_fingerprint(src, full=True)
    after = src.stat()
    if (not rec["sha256"] or rec["hash_kind"] != "sha256"
            or before.st_ino != after.st_ino
            or before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size):
        raise ValueError("Analysis changed or could not be hashed. Audit a stable copy.")
    out["sha256"] = rec["sha256"]
    if manual_csv:
        _write_rows(manual_csv, out["sha256"], manual)
    if screening_csv:
        rows = [{"frame_0based": i, **{k: int(v[i]) for k, v in counts.items()}}
                for i in range(out["frames"])]
        _write_rows(screening_csv, out["sha256"], rows)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--require-lineage", action="store_true",
                        help="Reject legacy files without 1D stage links.")
    parser.add_argument("--manual-csv", type=Path, help="New annotation sheet for included frames only, without model decisions.")
    parser.add_argument("--screening-csv", type=Path, help="New per-frame screening counts for later comparison.")
    args = parser.parse_args(argv)
    try:
        report = audit_analysis(args.analysis, require_lineage=args.require_lineage,
                                manual_csv=args.manual_csv, screening_csv=args.screening_csv)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
