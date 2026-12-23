"""Synthetic tests for 1D provenance, accounting and stale-result protection."""
import csv
import hashlib
import json

import h5py
import numpy as np
import pytest

from seriesxrd.analysis.audit import audit_analysis, main
from seriesxrd.analysis.phases import Phase, phase_snapshot
from seriesxrd.analysis.residual import run_residual
from seriesxrd.core import provenance


def _mark(f, name):
    provenance.write_step_provenance(f, name, tool="test", schema_version="1")


def _fixture(path, *, legacy=False):
    with h5py.File(path, "w") as h:
        h.attrs["unit"] = "q_A^-1"
        h["frames/pressure"] = [3.5, 3.5, 4.0, np.nan]
        h["background/clean"] = np.zeros((4, 20))
        h["radial"] = np.linspace(1, 3, 20)
        h["peaks/counts"] = [2, 1, 1, 0]
        h["peaks/frame"] = [0, 0, 1, 2]
        h["peaks/flag"] = [0, 0, 0, 1]
        h["peaks/phase"] = np.array([b"X", b"", b"", b""])
        h["peaks/center"] = [1.5, 1.9, 2.0, 2.1]
        h["peaks"].attrs["source"] = "clean"
        h["identify/X/confidence"] = [0.7, 0.5, 0.6, 0.0]
        h["identify/X/pressure"] = [3.5, 3.5, 4.0, 0.0]
        h["identify/X/refl_d"] = [2.1]
        if not legacy:
            h["identify/X/phase_snapshot_json"] = phase_snapshot(Phase("X"))
        h["residual/explained_counts"] = [1, 0, 0, 0]
        h["residual/unexplained_counts"] = [1, 1, 0, 0]
        h["residual"].attrs.update({"seen_conf": 0.5, "source": "clean"})
        h["residual/peaks/counts"] = [1, 1, 1, 0]
        h["residual/peaks/frame"] = [0, 1, 2]
        h["residual/peaks/center"] = [1.9, 2.0, 2.1]
        h["unknowns/obs/frame"] = [0, 1, 2]
        h["unknowns/obs/center"] = [1.9, 2.0, 2.1]
        h["unknowns/obs/track"] = [0, 0, 0]
        h["unknowns/tracks/id"] = [0]
        h["unknowns/tracks/cluster"] = [0]
        h["unknowns/tracks/n_frames"] = [3]
        h["unknowns/clusters/n_tracks"] = [1]
        if not legacy:
            for step in ("peaks", "identify", "residual", "unknowns"):
                _mark(h, step)


def test_archival_summary_is_read_only(tmp_path, monkeypatch, capsys):
    path = tmp_path / "analysis file.h5"
    _fixture(path)
    data = path.read_bytes()
    monkeypatch.setattr(provenance, "FULL_HASH_MAX_BYTES", 10)
    main([str(path), "--require-lineage"])
    report = json.loads(capsys.readouterr().out)
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["first_pass"] == dict(fits=4, accepted=3, credited=1, unassigned=2)
    assert report["references"]["X"]["frames_above_threshold"] == 2
    assert report["references"]["X"]["credited_frames"] == 1
    assert report["residual"]["refitted"] == 3
    assert report["tracking"]["frames_with_track"] == 3
    assert report["tracking"]["frames_in_clusters_ge_3"] == 0
    assert report["pressure_histogram_gpa"][0] == dict(pressure=3.5, frames=2)
    assert report["missing_pressures"] == 1
    assert path.read_bytes() == data


def test_legacy_summary_never_asserts_linkage(tmp_path):
    path = tmp_path / "old.h5"
    _fixture(path, legacy=True)
    assert audit_analysis(path)["lineage"] == "legacy_or_incomplete"
    with pytest.raises(ValueError, match="Incomplete run IDs"):
        audit_analysis(path, require_lineage=True)
    with h5py.File(path, "r+") as h:
        _mark(h, "identify")
    with pytest.raises(ValueError, match="Stale /residual"):
        audit_analysis(path)


@pytest.mark.parametrize("step, child", [
    ("peaks", "identify"), ("identify", "residual"), ("residual", "unknowns")])
def test_rerun_invalidates_downstream_export(tmp_path, step, child):
    path = tmp_path / "rerun.h5"
    _fixture(path)
    with h5py.File(path, "r+") as h:
        _mark(h, step)
    with pytest.raises(ValueError, match=f"Stale /{child}"):
        audit_analysis(path)


@pytest.mark.parametrize("key, value, message", [
    ("unknowns/obs/center", 2.5, "missing from the residual"),
    ("unknowns/obs/track", -1, "Invalid index"),
    ("residual/explained_counts", 2, "Assignment labels"),
    ("identify/X/confidence", 0.5, "credit below"),
])
def test_mismatched_counts_rejected(tmp_path, key, value, message):
    path = tmp_path / "mismatch.h5"
    _fixture(path)
    with h5py.File(path, "r+") as h:
        h[key][0] = value
    with pytest.raises(ValueError, match=message):
        audit_analysis(path)


def test_cif_snapshot_follows_content_not_path(tmp_path):
    a, b = tmp_path / "a.cif", tmp_path / "b.cif"
    a.write_bytes(b"data_sample")
    b.write_bytes(a.read_bytes())
    first = phase_snapshot(Phase("X", cif_path=str(a)))
    assert str(tmp_path) not in first
    assert first == phase_snapshot(Phase("X", cif_path=str(b)))
    b.write_bytes(b"data_new")
    assert first != phase_snapshot(Phase("X", cif_path=str(b)))


@pytest.mark.parametrize("change", ["source", "eos"])
def test_refuse_wrong_subtraction_without_overwriting(tmp_path, change):
    path = tmp_path / "source.h5"
    _fixture(path)
    phase = Phase("X")
    if change == "source":
        with h5py.File(path, "r+") as h:
            h["peaks"].attrs["source"] = "sigmaclip"
        error = "Cannot reconstruct"
    else:
        phase.eos = {"type": "Vinet", "K0": 50.0}
        error = "differs from"
    original = path.read_bytes()
    with pytest.raises(ValueError, match=error):
        run_residual(path, [phase])
    assert path.read_bytes() == original


def test_review_exports_are_separate_and_non_destructive(tmp_path):
    path = tmp_path / "analysis.h5"
    _fixture(path)
    with h5py.File(path, "r+") as h:
        h["frames/filename"] = [b"dir/image.tif", b"=1+1", b"b", b"c"]
    manual, screening = tmp_path / "manual.csv", tmp_path / "screening.csv"
    report = audit_analysis(path, manual_csv=manual, screening_csv=screening)
    with manual.open(newline="", encoding="utf-8") as stream:
        labels = list(csv.DictReader(stream))
    with screening.open(newline="", encoding="utf-8") as stream:
        counts = list(csv.DictReader(stream))
    assert len(labels) == len(counts) == 4
    assert labels[0]["filename"] == "image.tif"
    assert labels[1]["filename"] == "'=1+1"
    assert labels[3]["pressure"] == ""
    assert all(row["manual_status"] == "unreviewed" for row in labels)
    assert "observations" not in labels[0] and "refits" not in labels[0]
    assert "manual_status" not in counts[0]
    for i, (a, b) in enumerate(zip(labels, counts)):
        assert a["analysis_sha256"] == b["analysis_sha256"] == report["sha256"]
        assert a["frame_0based"] == b["frame_0based"] == str(i)
    assert sum(int(row["observations"]) for row in counts) == 3
    assert counts[3]["refits"] == "0"
    manual.write_text("existing review", encoding="utf-8")
    with pytest.raises(FileExistsError):
        audit_analysis(path, manual_csv=manual)
    assert manual.read_text(encoding="utf-8") == "existing review"


def test_exclusion_audit_and_manual_review(tmp_path):
    path = tmp_path / "masked.h5"
    _fixture(path)
    with h5py.File(path, "r+") as h:
        h["frames/excluded"] = [False, False, False, True]
        h["frames/pressure"][3] = 9.0
        for step in ("peaks", "identify", "residual", "unknowns"):
            _mark(h, step)
    manual, screen = tmp_path / "review.csv", tmp_path / "counts.csv"
    r = audit_analysis(path, require_lineage=True, manual_csv=manual, screening_csv=screen)
    assert (r["frames"], r["included_frames"], r["excluded_frames"]) == (4, 3, 1)
    assert r["exclusions_recorded"]
    assert len(r["included_pressure_histogram_gpa"]) == 2
    with manual.open(newline="") as stream:
        assert [row["frame_0based"] for row in csv.DictReader(stream)] == ["0", "1", "2"]
    with screen.open(newline="") as stream:
        assert [row["excluded"] for row in csv.DictReader(stream)] == ["0", "0", "0", "1"]
    with h5py.File(path, "r+") as h:
        h["frames/excluded"][3] = False
    with pytest.raises(ValueError, match="exclusions changed"):
        audit_analysis(path)


@pytest.mark.parametrize("bad", [[0, 0], [0, 0, 0, 2], [[0, 0], [0, 0]], [0.0] * 4])
def test_bad_exclusion_mask(tmp_path, bad):
    path = tmp_path / "bad.h5"
    _fixture(path, legacy=True)
    with h5py.File(path, "r+") as h:
        h["frames/excluded"] = bad
    with pytest.raises(ValueError, match="exclusion"):
        audit_analysis(path)


def test_legacy_fit_on_excluded_frame_is_rejected(tmp_path):
    path = tmp_path / "legacy.h5"
    _fixture(path, legacy=True)
    with h5py.File(path, "r+") as h:
        h["frames/excluded"] = [0, 1, 0, 0]
    with pytest.raises(ValueError, match="Excluded frames"):
        audit_analysis(path)
