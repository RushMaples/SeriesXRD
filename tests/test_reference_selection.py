"""Keep the fitted definition consistent from preflight through export."""
from dataclasses import replace
from types import SimpleNamespace

import h5py
import pytest

from seriesxrd.analysis import batch, phases, worker


@pytest.fixture
def library(tmp_path):
    ne = phases.load_bundled()["Ne"]
    phases.save_user_phases(tmp_path, [replace(ne, eos={"K0": 3.5}), phases.Phase("Metadata")])
    return phases.load_library(tmp_path)


@pytest.mark.parametrize("names", [["W", "W"], ["A/B", "A_B"]])
def test_reject_duplicate_storage_keys(names):
    with pytest.raises(ValueError, match="same HDF5 group"):
        phases.select_references({}, names)


def test_choose_reference_per_run(library):
    resolve = phases.select_references
    with pytest.raises(ValueError, match="Ne=bundled"):
        resolve(library, ["Ne"])
    with pytest.raises(ValueError, match="Ne=workspace"):
        resolve(library, None)
    assert resolve(library, ["W"])["W"].builtin
    assert resolve(library, ["Ne"], ["Ne=bundled"])["Ne"].builtin
    assert resolve(library, ["Ne"], ["Ne=workspace"])["Ne"].eos == {"K0": 3.5}
    assert "Metadata" not in resolve(library, None, ["Ne=bundled"])
    with pytest.raises(ValueError, match="atomic sites"):
        resolve(library, ["Metadata"])
    with pytest.raises(ValueError, match="Unknown phase"):
        resolve(library, ["Typo"])
    with pytest.raises(ValueError, match="Invalid reference choice"):
        resolve(library, ["Ne"], ["Ne=bundled", "Ne=workspace"])
    same = replace(phases.load_bundled()["Ne"], builtin=False, notes="local")
    assert resolve({"Ne": same}, ["Ne"])["Ne"] is same


@pytest.mark.parametrize("source", ["bundled", "workspace", "external"])
def test_reopen_uses_fit_snapshot(tmp_path, library, source):
    ne = phases.load_bundled()["Ne"] if source == "bundled" else library["Ne"]
    if source == "external":
        cif = tmp_path / "local.cif"
        cif.write_text("saved data")
        ne = replace(ne, cif_path=str(cif))
    with h5py.File(tmp_path / "analysis.h5", "w") as f:
        group = f.create_group("identify/Ne")
        assert phases.fitted_references(f, library)["Ne"] is library["Ne"]
        group.create_dataset("phase_snapshot_json", data=phases.phase_snapshot(ne))
        library["Ne"] = replace(ne, eos={"K0": 8.0})
        if source == "external":
            cif.write_text("changed data")
            assert "Ne" not in phases.fitted_references(f, library)
        else:
            restored = phases.fitted_references(f, library)["Ne"]
            assert phases.phase_snapshot(restored) == phases.phase_snapshot(ne)


def test_cli_stops_before_background(tmp_path, library, monkeypatch, capsys):
    reduced = tmp_path / "reduced.h5"
    reduced.touch()
    monkeypatch.setattr(phases, "pymatgen_available", lambda: True)
    monkeypatch.setattr("seriesxrd.analysis.background.run_background_separation", lambda *a, **k: pytest.fail("late check"))
    assert batch.main([str(reduced), "--steps", "123", "--phases", "Ne",
                       "--workspace", str(tmp_path)]) == 1
    assert "Ne=bundled" in capsys.readouterr().out


def test_legacy_mask_shape_cannot_silently_enable_every_frame(tmp_path, monkeypatch):
    from seriesxrd.analysis import identify, residual
    from test_residual import _build_residual_h5

    path = tmp_path / "legacy.h5"
    _build_residual_h5(path, n_matched=3)
    with h5py.File(path, "r+") as h5:
        h5.create_dataset("frames/excluded", data=[0, 1])
    original = path.read_bytes()
    monkeypatch.setattr(identify, "pymatgen_available", lambda: True)
    for step in (identify.run_identification, residual.run_residual):
        with pytest.raises(ValueError, match="exclusion flag per frame"):
            step(path, [replace(phases.load_bundled()["W"], name="KnownX")])
        assert path.read_bytes() == original


def test_worker_reports_missing_backend_before_processing(monkeypatch):
    monkeypatch.setattr(worker, "pymatgen_available", lambda: False)
    monkeypatch.setattr(worker, "run_background_separation", lambda *a, **k: pytest.fail("late check"))
    with pytest.raises(ValueError, match="seriesxrd.*phases"):
        worker.run_analysis({"run_step3": True})


def test_gui_passes_choice_to_worker(tmp_path, library):
    from seriesxrd.analysis.gui import AnalysisApp
    app = SimpleNamespace(_phases_workspace=lambda: tmp_path, config={"candidate_phases": ["Ne"]},
                          messagebox=SimpleNamespace(askyesnocancel=lambda *a, **kw: True))
    assert AnalysisApp._reference_arguments(app) == [
        "--workspace", str(tmp_path), "--reference", "Ne=bundled"]
    app.messagebox.askyesnocancel = lambda *a, **kw: None
    with pytest.raises(InterruptedError):
        AnalysisApp._reference_arguments(app)


def test_preview_failure_shows_cause_and_environment():
    from seriesxrd.calib.gui import CalibrationApp
    errors = []
    app = SimpleNamespace(_update_status_bar=lambda: None,
                          messagebox=SimpleNamespace(showerror=lambda title, body: errors.append(body)))
    CalibrationApp._preview_done(app, 1, "", "ImportError: h5py", "/test/python")
    assert not app._qa_running
    assert "ImportError: h5py" in errors[0] and "/test/python" in errors[0]
