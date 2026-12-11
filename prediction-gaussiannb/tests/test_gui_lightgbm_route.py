"""GUI5.BrainwavesBackend's LightGBM route, exercised with the stubbed Qt and BrainFlow of test_gui_gaussiannb_routes.

Checks: the model button selects the route, a chosen Data_clean recording replayed as the data source feeds readMyMind one
4 s capture per press, decoded the notebook's way (the model's window screen and vote, no capture-level quality gate)
and marked as replayed, Synthetic Data mode decodes the (stubbed) synthetic board and marks it synthetic, and the
features of lightgbm_inference.py equal those of the notebook's Feature Extraction cell. Skipped when Data_clean, the notebook's saved model or the GaussianNB artifacts are not present.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

GNB_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = GNB_DIR.parent
LGBM_DIR = REPO_ROOT / "prediction-gradient-boosting"
if not (LGBM_DIR / "output" / "lightgbm_trained.txt").exists():
    pytest.skip("prediction-gradient-boosting/output/lightgbm_trained.txt not present (run lightgbm_train.ipynb)", allow_module_level=True)
pytest.importorskip("lightgbm")
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gui_gaussiannb_routes import CHOSEN, _log, backend, files, gui  # noqa: E402,F401  (fixtures and stubs)


def test_replay_recording_is_decoded_the_notebook_way_one_capture_per_press(gui, backend, files):
    from eeg_quality import COMMANDS, read_openbci
    b = backend
    b.selectModel("LightGBM")
    assert b.current_model == "LightGBM" and _log(gui, "Model selected: LightGBM")
    # the capture-level gate must not be consulted on this route: the notebook has none
    def no_gate(*args, **kwargs):
        raise AssertionError("the LightGBM route consulted the quality gate")
    b.quality_gate.predict = no_gate
    b.quality_gate.assessor.assess = no_gate
    n = 500                                                     # the decoder's capture: 3 windows of 2 s, 1 s apart
    left = next(p for p in files if p.parent.name.lower().startswith("left"))
    CHOSEN["path"] = str(left)
    b.chooseReplayRecording()
    cap = read_openbci(str(left))
    fs, total, start = cap["sfreq"], cap["raw"].shape[1], int(round(2 * cap["sfreq"]))
    assert b.current_data_mode == "replay" and b.replay_path == str(left) and b.replay_pos == start
    results = []
    while b.replay_pos + n <= total:                            # no pause between presses: nothing checks the clock
        b.readMyMind()
        results.append(b.current_prediction_result)
    assert len(results) == (total - start) // n and b.replay_pos == start + len(results) * n
    decoder = b.lightgbm_decoder
    assert decoder is not None and decoder.capture_samples == n and decoder.n_features == 352
    assert _log(gui, "LightGBM decoder loaded: 352 features")
    accepted = [r for r in results if r["status"] == "accepted"]
    withheld = [r for r in results if r["status"] == "withheld"]
    assert len(accepted) + len(withheld) == len(results)
    # a capture is withheld only when none of its windows passes the model's own screen, never by the gate
    assert all(r["withholding_reason"].startswith("inference_failed: none of the") for r in withheld)
    assert accepted, "no capture had a usable window"
    for r in accepted:
        assert r["prediction_label"] in COMMANDS and 0 < r["confidence"] <= 1 and r["source_kind"] == "real"
        q = r["quality"]
        assert q["screened"] == "window" and q["capture_gate"] is False and 1 <= q["windows_used"] <= q["windows_total"] == 3
    assert sum(e["server"] == "Replay" for e in b.predictions_log if e["count"] != "manual") == len(accepted)
    assert sum(m.endswith(f", replay of {left.name})") and "Model: LightGBM" in m for m in b.flight_log) == len(accepted)
    assert not b.quality_gate._good                             # the gate kept no stream statistics: it never ran
    assert any(m.startswith("LightGBM: ") and "windows usable" in m for m in gui.BrainwavesBackend.logMessage.calls)
    assert any(m.startswith("Decoded as in the notebook:") and "no capture gate" in m
               for m in gui.BrainwavesBackend.signalQualityChanged.calls)
    # the end of the file: withheld once with the reason, then the replay restarts
    b.readMyMind()
    assert b.current_prediction_result["status"] == "withheld" and "reached its end" in b.current_prediction_result["withholding_reason"]
    assert b.replay_pos == start


def test_replay_capture_without_a_usable_window_is_withheld_by_the_model_screen(gui, backend, files, monkeypatch):
    """The notebook skips a window that fails its screen; the GUI press on a capture with no usable window withholds."""
    b = backend
    b.selectModel("LightGBM")
    left = next(p for p in files if p.parent.name.lower().startswith("left"))
    CHOSEN["path"] = str(left)
    b.chooseReplayRecording()
    b.replay_capture["raw"] = b.replay_capture["raw"] * 50          # every window now exceeds the 300 uV rule
    b.readMyMind()
    r = b.current_prediction_result
    assert r["status"] == "withheld" and r["withholding_reason"].startswith("inference_failed: none of the 3 windows")
    assert b.predictions_log[-1] == {"count": str(len(b.predictions_log)), "server": "Model screen", "label": "WITHHELD"}


def test_synthetic_board_is_decoded_unscreened_and_marked_synthetic(gui, backend):
    b = backend
    b.selectModel("LightGBM")
    b.setDataMode("synthetic")
    try:
        b.readMyMind()
        r = b.current_prediction_result
        assert r["status"] == "accepted" and r.get("source_kind") == "synthetic", r
        assert r["quality"]["screened"] == "window" and r["quality"]["capture_gate"] is False
        assert b.predictions_log[-1]["server"] == "Synthetic"
    finally:
        b.setDataMode("live")


def test_module_features_equal_the_notebook_cell():
    """The GUI's lightgbm_inference.py repeats the notebook's Feature Extraction cell; both must give the same numbers."""
    import nbformat
    from scipy.signal import butter, sosfiltfilt, welch
    if str(LGBM_DIR) not in sys.path:
        sys.path.insert(0, str(LGBM_DIR))
    import lightgbm_inference as li
    nb = nbformat.read(LGBM_DIR / "lightgbm_train.ipynb", as_version=4)
    cell = next(c.source for c in nb.cells if c.cell_type == "code" and "def extract_features" in c.source)
    cell = cell.split('print("Extracting features...")')[0]           # the definitions only, not the run over W
    ns = dict(np=np, butter=butter, sosfiltfilt=sosfiltfilt, welch=welch, FS=li.FS)
    exec(cell, ns)
    assert ns["feature_cols"] == li.FEATURE_COLS
    rng = np.random.default_rng(0)
    w = rng.normal(0, 10, (16, 250))
    w[3] += 40 * np.sin(2 * np.pi * 10 * np.arange(250) / li.FS)
    w[15] = np.nan                                                      # a dead channel
    a, m = ns["extract_features"](w), li.extract_features(w)
    assert a.shape == m.shape == (352,)
    assert np.array_equal(np.isnan(a), np.isnan(m)) and np.allclose(a[~np.isnan(a)], m[~np.isnan(m)])
