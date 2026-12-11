"""The web demo's calibration (app/static/site-calibration.js) must match `pneumo calibrate`.

The JavaScript runs in Node.js; the tests are skipped where Node is not installed.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, roc_curve

from pneumonia_cxr.metrics import expected_calibration_error, sigmoid, threshold_for_sensitivity, youden_threshold
from pneumonia_cxr.site_calibration import (
    _shift_threshold,
    _weighted_ece,
    calibrate_site,
    fit_platt,
    predictive_values,
    prior_shift,
    required_positives,
    wilson_ci,
)
from pneumonia_cxr.site_profile import SiteProfile

MODULE = Path(__file__).resolve().parents[1] / "app" / "static" / "site-calibration.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js runs the browser code")

HARNESS = """
const cal = require(process.argv[2]);
const calls = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const results = calls.map(([fn, ...args]) => {
  const out = cal[fn](...args);
  return ArrayBuffer.isView(out) ? Array.from(out) : out;
});
process.stdout.write(JSON.stringify(results));
"""


def run_js(tmp_path: Path, calls: list) -> list:
    """Call SiteCalibration functions in Node; returns their JSON results (NaN / inf -> None)."""
    (tmp_path / "harness.js").write_text(HARNESS)
    (tmp_path / "calls.json").write_text(json.dumps(calls))
    result = subprocess.run(
        [NODE, str(tmp_path / "harness.js"), str(MODULE), str(tmp_path / "calls.json")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _site(n: int, seed: int, prevalence: float = 0.2, shift: float = 1.6, decimals: int | None = None):
    """A hospital where the model ranks reasonably but is badly calibrated, optionally with ties."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    z = rng.normal(0, 1, n) + shift * y
    p = sigmoid(rng.uniform(0.4, 1.5) * z + rng.uniform(-3.5, 0.5))
    return (np.round(p, decimals) if decimals else p), y


def _folds(y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for cls in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == cls))
        fold[idx] = np.arange(len(idx)) % 2
    return fold


def _same(js, py, tol: float = 0.0) -> bool:
    """Equal within ``tol``; NaN / None on the Python side must be null in the JSON. Lists too."""
    if isinstance(py, tuple | list):
        return (
            isinstance(js, list) and len(js) == len(py) and all(_same(j, p, tol) for j, p in zip(js, py, strict=True))
        )
    if py is None or (isinstance(py, float) and math.isnan(py)):
        return js is None
    return js is not None and abs(js - py) <= tol


CASES = [  # n, seed, prevalence, shift, decimals
    (1200, 0, 0.15, 1.6, None),
    (400, 1, 0.4, 1.0, 2),  # many tied scores
    (150, 2, 0.3, 2.5, None),
    (800, 3, 0.1, 0.6, 3),  # weak model, rare disease
    (60, 4, 0.5, 1.2, 1),  # tiny sample, heavy ties
]


def test_roc_thresholds_and_metrics_match_sklearn(tmp_path):
    data = [_site(n, seed, prev, shift, dec) for n, seed, prev, shift, dec in CASES]
    calls = []
    for p, y in data:
        args = [y.tolist(), p.tolist()]
        calls += [
            ["rocCurve", *args],
            ["youdenThreshold", *args],
            ["thresholdForSensitivity", *args, 0.9],
            ["thresholdForSensitivity", *args, 0.97],
            ["auroc", *args],
            ["ece", *args],
        ]
    out = iter(run_js(tmp_path, calls))
    for p, y in data:
        roc = next(out)
        fpr, tpr, thr = roc_curve(y, p)
        assert roc["fpr"] == fpr.tolist() and roc["tpr"] == tpr.tolist()
        assert roc["thresholds"][0] is None and roc["thresholds"][1:] == thr[1:].tolist()  # thr[0] = inf
        assert next(out) == youden_threshold(y, p)
        assert next(out) == threshold_for_sensitivity(y, p, 0.9)
        assert next(out) == threshold_for_sensitivity(y, p, 0.97)
        assert next(out) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
        assert next(out) == pytest.approx(expected_calibration_error(y, p), abs=1e-12)


def test_fit_platt_matches_scipy(tmp_path):
    data = [_site(n, seed, prev, shift, dec) for n, seed, prev, shift, dec in CASES]
    logits = [np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) for p, _ in data]
    out = run_js(tmp_path, [["fitPlatt", z.tolist(), y.tolist()] for z, (_, y) in zip(logits, data, strict=True)])
    for res, z, (_, y) in zip(out, logits, data, strict=True):
        a, b = fit_platt(z, y)
        assert res["a"] == pytest.approx(a, abs=2e-4) and res["b"] == pytest.approx(b, abs=2e-4)


@pytest.mark.parametrize(("target", "site_prevalence"), [(0.9, None), (None, None), (0.9, 0.05), (None, 0.3)])
def test_calibrate_site_matches_python(tmp_path, target, site_prevalence):
    model = {"name": "multi_convnext_tiny", "version": "2.0.0", "threshold": 0.576}
    data = [_site(n, seed, prev, shift, dec) for n, seed, prev, shift, dec in CASES]
    folds = [_folds(y, seed) for seed, (_, y) in enumerate(data)]
    opts = {"site": "test-site", "modelThreshold": 0.576, "targetSensitivity": target, "model": model,
            "sitePrevalence": site_prevalence}  # fmt: skip
    calls = [
        ["calibrateSite", p.tolist(), y.tolist(), {**opts, "folds": f.tolist()}]
        for (p, y), f in zip(data, folds, strict=True)
    ]
    for js, (p, y), f in zip(run_js(tmp_path, calls), data, folds, strict=True):
        py = calibrate_site(p, y, "test-site", 0.576, target, folds=f, model=model, site_prevalence=site_prevalence)
        assert (js["site"], js["n"], js["n_positive"], js["target_sensitivity"]) == (
            py.site, py.n, py.n_positive, py.target_sensitivity,
        )  # fmt: skip
        assert js["platt_a"] == pytest.approx(py.platt_a, abs=2e-4)
        assert js["platt_b"] == pytest.approx(py.platt_b, abs=2e-4)
        assert js["threshold"] == pytest.approx(py.threshold, rel=1e-3, abs=1e-4)
        r, q = js["report"], py.report
        assert r["auroc"] == pytest.approx(q["auroc"], abs=1e-12) and r["prevalence"] == q["prevalence"]
        assert _same(r["site_prevalence"], q["site_prevalence"]) and _same(r["prior_shift"], q["prior_shift"], 1e-12)
        assert r["required_positives"] == q["required_positives"]
        for key, value in q["before"].items():
            assert _same(r["before"][key], value, 1e-12), key
        # The saved threshold makes the same decisions in both (Platt is monotone): same counts, same CIs.
        for block in ("local", "after_held_out_estimate"):  # same folds -> same held-out decisions
            assert r[block].keys() == q[block].keys(), block
            for key, value in q[block].items():
                assert _same(r[block][key], value, 1e-3 if key == "ece" else 1e-12), (block, key)
        assert all(abs(lo - hi) < 0.03 for lo, hi in zip(r["auroc_ci95"], q["auroc_ci95"], strict=True))
        assert r["warnings"] == q["warnings"] and r["model"] == model


def test_sample_size_and_prevalence_helpers_match_python(tmp_path):
    counts = [(0, 1), (1, 1), (0, 7), (3, 7), (7, 7), (6, 6), (32, 35), (81, 263), (999, 1000), (0, 0)]
    targets = [0.95, 0.9, 0.85, 0.8, 0.5, None]
    pairs = [(0.5, 0.03), (0.2, 0.2), (0.03, 0.5), (0.9, 0.001)]
    rates = [(0.9, 0.4, 0.03), (1.0, 0.0, 0.5), (0.0, 1.0, 0.2), (0.7, 0.95, 0.999)]
    thresholds = [(0.0, -2.0), (1.0, 3.0), (0.4, -3.4), (0.02, 1.5), (1e-9, 0.5)]
    p, y = _site(500, 7, 0.4, 1.0, 2)
    w = np.where(y == 1, 0.05 / y.mean(), 0.95 / (1 - y.mean()))
    calls = [["wilsonCI", k, n] for k, n in counts] + [["requiredPositives", t] for t in targets]
    calls += [["priorShift", a, b] for a, b in pairs] + [["predictiveValues", *r] for r in rates]
    calls += [["shiftThreshold", t, d] for t, d in thresholds] + [["ece", y.tolist(), p.tolist(), 15, w.tolist()]]
    out = iter(run_js(tmp_path, calls))
    for k, n in counts:
        assert _same(next(out), wilson_ci(k, n), 1e-15), (k, n)
    assert [next(out) for _ in targets] == [required_positives(t) for t in targets]
    for a, b in pairs:
        assert next(out) == pytest.approx(prior_shift(a, b), abs=1e-12)
    for r in rates:
        assert _same(next(out), predictive_values(*r), 1e-15), r
    for t, d in thresholds:
        assert next(out) == pytest.approx(_shift_threshold(t, d), rel=1e-12, abs=1e-15)
    assert next(out) == pytest.approx(_weighted_ece(y, p, w), abs=1e-12)


def test_own_folds_and_bootstrap_are_reproducible(tmp_path):
    p, y = _site(1200, 0, 0.15, 1.6)
    call = ["calibrateSite", p.tolist(), y.tolist(), {"site": "s", "modelThreshold": 0.576}]
    first, second, folds = run_js(tmp_path, [call, call, ["stratifiedFolds", y.tolist(), 42]])
    first.pop("created"), second.pop("created")
    assert first == second
    folds = np.array(folds)
    for cls in (0, 1):  # stratified: each class split in two near-equal halves
        assert abs(int((folds[y == cls] == 0).sum()) - int((folds[y == cls] == 1).sum())) <= 1
    py = calibrate_site(p, y, "s", 0.576, 0.9)  # Python draws other halves: estimates agree loosely
    for key in ("sensitivity", "specificity"):
        assert abs(first["report"]["after_held_out_estimate"][key] - py.report["after_held_out_estimate"][key]) < 0.08


def test_profiles_move_between_browser_and_python(tmp_path):
    p, y = _site(300, 5)
    model = {"name": "m", "version": "2.0.0", "threshold": 0.5}
    grid = [0.0, 1e-9, 0.01, 0.2, 0.5, 0.77, 0.999, 1.0]
    py_profile = calibrate_site(p, y, "py-site", 0.5, 0.9, n_boot=0, model=model)  # CI = NaN in the JSON
    py_text = py_profile.save(tmp_path / "py.json").read_text()
    assert "NaN" in py_text
    js_profile, parsed, *checks = run_js(
        tmp_path,
        [
            ["calibrateSite", p.tolist(), y.tolist(), {"site": "js-site", "modelThreshold": 0.5, "model": model}],
            ["parseProfile", py_text],
            ["fitsModel", {"report": {"model": model}}, {"name": "m", "threshold": 0.5}],
            ["fitsModel", {"report": {"model": model}}, {"name": "other", "threshold": 0.5}],
            ["fitsModel", {"report": {"model": model}}, {"name": "m", "threshold": 0.4}],
            ["fitsModel", {"report": {}}, {"name": "other", "threshold": 0.4}],
        ],
    )
    assert checks == [True, False, False, True]
    # A profile saved by the browser loads in Python (same fields) and recalibrates the same way.
    (tmp_path / "js.json").write_text(json.dumps(js_profile))
    loaded = SiteProfile.load(tmp_path / "js.json")
    loaded.check_model({"name": "m", "threshold": 0.5})
    with pytest.raises(ValueError):
        loaded.check_model({"name": "other", "threshold": 0.5})
    # ... and a profile saved by Python (with NaN) loads in the browser.
    assert parsed["platt_a"] == py_profile.platt_a and parsed["threshold"] == py_profile.threshold
    assert parsed["report"]["auroc_ci95"] == [None, None]
    applied = run_js(tmp_path, [["applyProfile", js_profile, q] for q in grid])
    assert applied == pytest.approx(loaded.apply(np.array(grid)).tolist(), abs=1e-12)


def test_rejects_unusable_input(tmp_path):
    script = """
const cal = require(process.argv[2]);
const tries = [
  () => cal.calibrateSite([0.1, 0.2, 0.3], [0, 0, 1], {modelThreshold: 0.5}),
  () => cal.calibrateSite([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1], {modelThreshold: 0.5, folds: [0, 0, 0, 0]}),
  () => cal.calibrateSite([0.1, NaN, 0.3, 0.4], [0, 1, 0, 1], {modelThreshold: 0.5}),
  () => cal.parseProfile("{}"),
  () => cal.parseProfile("not json"),
];
process.stdout.write(JSON.stringify(tries.map((f) => { try { f(); return null; } catch (e) { return e.message; } })));
"""
    (tmp_path / "rejects.js").write_text(script)
    result = subprocess.run([NODE, str(tmp_path / "rejects.js"), str(MODULE)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert all(json.loads(result.stdout)), result.stdout
    with pytest.raises(ValueError):  # Python agrees on the folds rule
        calibrate_site(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0, 1, 0, 1]), "x", 0.5, folds=np.zeros(4))
