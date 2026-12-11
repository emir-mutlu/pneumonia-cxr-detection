"""Local validation kit: Platt recalibration, local threshold, Wilson CIs, sample size, enriched
samples, CLI."""

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pneumonia_cxr.metrics import binary_metrics, expected_calibration_error, sigmoid
from pneumonia_cxr.site_calibration import (
    SiteProfile,
    calibrate_site,
    fit_platt,
    format_report,
    predictive_values,
    prior_shift,
    required_positives,
    wilson_ci,
)


def _shifted_site(n: int = 1200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A hospital where the model still ranks well but is far too unconfident (like VinDr-PCXR)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    z = rng.normal(0, 1, n) + 1.6 * y  # separable scores
    return sigmoid(0.5 * z - 3.5), y  # squashed and shifted towards 0


def test_fit_platt_recovers_parameters():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(z.size) < sigmoid(1.7 * z - 0.8)).astype(int)
    a, b = fit_platt(z, y, l2=0.0)
    assert a == pytest.approx(1.7, abs=0.08) and b == pytest.approx(-0.8, abs=0.08)


def test_calibrate_site_fixes_a_threshold_that_does_not_transfer():
    probs, y = _shifted_site()
    profile = calibrate_site(probs, y, "test-site", model_threshold=0.576, target_sensitivity=0.9, n_boot=200)
    r = profile.report
    assert r["before"]["sensitivity"] < 0.1  # the released threshold misses almost everything
    assert r["local"]["sensitivity"] >= 0.9  # the saved threshold reaches the target on the sample
    assert r["after_held_out_estimate"]["sensitivity"] > 0.8  # and close to it on unseen halves
    assert r["local"]["ece"] < r["before"]["ece"]
    assert r["auroc_ci95"][0] < r["auroc"] < r["auroc_ci95"][1]
    for block in (r["before"], r["local"]):
        for key in ("sensitivity", "specificity"):
            lo, hi = block[f"{key}_ci95"]
            assert 0 <= lo <= block[key] <= hi <= 1
    assert r["required_positives"] == 35 and r["site_prevalence"] is None
    assert not r["warnings"] and "Site 'test-site'" in format_report(profile)
    assert "95% CI" in format_report(profile)


def test_small_samples_warn_and_youden_works():
    probs, y = _shifted_site(n=120, seed=3)
    profile = calibrate_site(probs, y, "tiny", model_threshold=0.5, target_sensitivity=None, n_boot=50)
    assert profile.target_sensitivity is None and profile.report["warnings"]
    assert profile.report["required_positives"] == 97  # Youden's J: worst case s = 0.5


def test_wilson_ci_known_values():
    assert wilson_ci(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_ci(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_ci(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson_ci(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)  # Newcombe (1998), table I
    assert all(np.isnan(wilson_ci(0, 0)))


def test_required_positives_follows_buderer():
    # n = 1.96^2 s (1 - s) / 0.10^2, rounded up, never below 30 (the 0.95 target alone would need 19).
    assert [required_positives(t) for t in (0.95, 0.90, 0.85, 0.80, None)] == [30, 35, 49, 62, 97]
    assert required_positives(0.90, margin=0.05) == 139


def test_few_positives_warn_with_the_number_needed():
    rng = np.random.default_rng(4)
    y = np.r_[np.ones(12, int), np.zeros(388, int)]  # 400 consecutive X-rays at 3 % prevalence
    probs = sigmoid(rng.normal(0, 1, y.size) + 1.5 * y - 2)
    r = calibrate_site(probs, y, "few", model_threshold=0.5, target_sensitivity=0.9, n_boot=0).report
    assert len(r["warnings"]) == 1
    assert "Only 12 pneumonia cases" in r["warnings"][0] and "at least 35" in r["warnings"][0]
    assert "about 1170 consecutive X-rays" in r["warnings"][0]  # 35 / 0.03, rounded up to tens
    lo, hi = r["local"]["sensitivity_ci95"]
    assert hi - lo > 0.3  # 12 cases cannot pin the sensitivity down
    # Collected separately already (an enriched sample): ask for the missing cases instead.
    r = calibrate_site(probs, y, "few", 0.5, 0.9, n_boot=0, site_prevalence=0.01).report
    asked = "at least 35 pneumonia cases to pin it down to about +/-10 percentage points (23 more)."
    assert r["warnings"][0].endswith(asked)
    y = np.r_[np.ones(40, int), np.zeros(20, int)]  # enough cases, too few controls
    probs = sigmoid(rng.normal(0, 1, y.size) + 1.5 * y)
    r = calibrate_site(probs, y, "controls", model_threshold=0.5, n_boot=0).report
    assert len(r["warnings"]) == 1 and "Only 20 cases without pneumonia" in r["warnings"][0]


def _population(n: int = 200_000, prevalence: float = 0.03, seed: int = 0):
    """A hospital's X-rays: AUROC about 0.82, the released model miscalibrated there."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    return sigmoid(0.6 * (rng.normal(0, 1, n) + 1.3 * y) - 2.5), y


def test_enriched_sample_is_corrected_to_the_site_prevalence():
    probs, y = _population()
    rng = np.random.default_rng(1)
    picked = np.r_[rng.choice(np.flatnonzero(y == 1), 150, False), rng.choice(np.flatnonzero(y == 0), 150, False)]
    rest = np.setdiff1d(np.arange(y.size), picked)
    raw = calibrate_site(probs[picked], y[picked], "raw", 0.5, 0.9, n_boot=0)  # treated as consecutive
    enriched = calibrate_site(probs[picked], y[picked], "enriched", 0.5, 0.9, n_boot=0, site_prevalence=0.03)
    shift = prior_shift(0.5, 0.03)
    assert enriched.report["prior_shift"] == pytest.approx(shift) and enriched.report["site_prevalence"] == 0.03
    assert enriched.platt_a == raw.platt_a and enriched.platt_b == pytest.approx(raw.platt_b + shift)
    # The same decisions, at a threshold on the site's probability scale ...
    same = (raw.apply(probs[rest]) >= raw.threshold) == (enriched.apply(probs[rest]) >= enriched.threshold)
    assert same.all() and enriched.threshold < 0.1 < raw.threshold
    assert enriched.report["local"]["sensitivity"] == raw.report["local"]["sensitivity"]
    # ... and probabilities that are calibrated at the hospital, unlike the uncorrected ones.
    assert expected_calibration_error(y[rest], enriched.apply(probs[rest])) < 0.02
    assert expected_calibration_error(y[rest], raw.apply(probs[rest])) > 0.2
    # PPV / NPV reported for the site's prevalence, close to what the hospital would see.
    seen = binary_metrics(y[rest], enriched.apply(probs[rest]), enriched.threshold)
    local = enriched.report["local"]
    assert local["ppv"] == pytest.approx(seen["ppv"], abs=0.03) and raw.report["local"]["ppv"] > 0.5
    assert local["npv"] == pytest.approx(seen["npv"], abs=0.01)
    assert local["ece"] < 0.02 and enriched.report["before"]["ece"] < raw.report["before"]["ece"]
    assert "Enriched sample: site prevalence 3.0%" in format_report(enriched)


def test_predictive_values_match_counts_at_the_sample_prevalence():
    m = binary_metrics(np.r_[np.ones(40), np.zeros(160)].astype(int), np.r_[np.full(30, 0.9), np.full(10, 0.1),
                       np.full(20, 0.9), np.full(140, 0.1)], 0.5)  # fmt: skip
    assert predictive_values(m["sensitivity"], m["specificity"], 0.2) == pytest.approx((m["ppv"], m["npv"]))


def test_wilson_cis_cover_the_operating_point_the_saved_threshold_reaches():
    """The CIs are about the threshold saved in the profile: given that threshold, the counts are
    binomial in the sensitivity / specificity it reaches on all the hospital's other X-rays."""
    probs, y = _population(n=100_000, seed=2)
    rng = np.random.default_rng(3)
    covered, runs = np.zeros(2), 0
    for _ in range(120):
        picked = rng.choice(y.size, 500, replace=False)  # 500 consecutive X-rays, about 15 cases
        if y[picked].sum() < 2:
            continue
        profile = calibrate_site(probs[picked], y[picked], "s", 0.5, 0.9, n_boot=0, seed=runs)
        rest = np.ones(y.size, bool)
        rest[picked] = False
        reached = binary_metrics(y[rest], profile.apply(probs[rest]), profile.threshold)
        local = profile.report["local"]
        for i, key in enumerate(("sensitivity", "specificity")):
            lo, hi = local[f"{key}_ci95"]
            covered[i] += lo <= reached[key] <= hi
        runs += 1
    assert (covered / runs >= 0.85).all(), covered / runs  # nominal 0.95


def test_site_prevalence_must_be_a_proportion():
    probs, y = _shifted_site(n=200)
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            calibrate_site(probs, y, "x", 0.5, site_prevalence=bad, n_boot=0)


def test_profile_roundtrip_and_monotonic(tmp_path):
    profile = SiteProfile("x", platt_a=1.3, platt_b=0.7, threshold=0.4, target_sensitivity=0.9, n=10, n_positive=3)
    loaded = SiteProfile.load(profile.save(tmp_path / "x.json"))
    assert loaded == profile
    p = np.linspace(0.01, 0.99, 50)
    assert np.all(np.diff(loaded.apply(p)) > 0)


def test_needs_both_classes():
    with pytest.raises(ValueError):
        calibrate_site(np.full(10, 0.3), np.zeros(10), "x", 0.5)


def test_predictor_uses_site_profile(model_dir, png_bytes, tmp_path):
    from pneumonia_cxr.inference import OnnxPredictor, decode_image

    img = decode_image(png_bytes, "x.png")
    base = OnnxPredictor(model_dir)
    path = SiteProfile("s", 1.0, 2.0, threshold=0.123, target_sensitivity=0.9, n=10, n_positive=5).save(
        tmp_path / "s.json"
    )
    local = OnnxPredictor(model_dir, site_profile=path)
    raw = base.predict_raw([img])[0]
    assert local.threshold == 0.123 and base.threshold == base.model_threshold
    assert local.predict_proba([img])[0] == pytest.approx(float(sigmoid(np.log(raw / (1 - raw)) + 2.0)))


def test_predictor_refuses_a_profile_fitted_for_another_model(model_dir, tmp_path):
    import json

    from pneumonia_cxr.inference import OnnxPredictor
    from pneumonia_cxr.site_profile import model_id

    meta = json.loads((model_dir / "model_meta.json").read_text())
    other = {"name": "another-model", "version": "9", "threshold": meta["threshold"]}
    path = SiteProfile("s", 1.0, 0.0, 0.3, 0.9, 10, 5, report={"model": other}).save(tmp_path / "other.json")
    with pytest.raises(ValueError, match="another-model"):
        OnnxPredictor(model_dir, site_profile=path)
    retrained = {**model_id(meta), "threshold": meta["threshold"] + 0.01}
    path = SiteProfile("s", 1.0, 0.0, 0.3, 0.9, 10, 5, report={"model": retrained}).save(tmp_path / "retrained.json")
    with pytest.raises(ValueError, match="threshold"):
        OnnxPredictor(model_dir, site_profile=path)
    path = SiteProfile("s", 1.0, 0.0, 0.3, 0.9, 10, 5, report={"model": model_id(meta)}).save(tmp_path / "same.json")
    assert OnnxPredictor(model_dir, site_profile=path).threshold == 0.3


def test_calibrate_cli(model_dir, tmp_path):
    from typer.testing import CliRunner

    from pneumonia_cxr.cli import app

    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (80, 70), dtype=np.uint8)).save(buf, format="PNG")
        (tmp_path / f"{i}.png").write_bytes(buf.getvalue())
        rows.append({"file": f"{i}.png", "label": i % 2})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)
    out = tmp_path / "profile.json"
    result = CliRunner().invoke(
        app,
        ["calibrate", str(tmp_path / "labels.csv"), "--site", "demo", "--images-dir", str(tmp_path),
         "--model-dir", str(model_dir), "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "WARNING" in result.output  # 20 + 20 cases is below the recommended minimum
    profile = SiteProfile.load(out)
    assert profile.n == 40 and profile.report["model"]["name"] == "tiny"  # records the model it fits
    assert profile.report["site_prevalence"] is None
    enriched = tmp_path / "enriched.json"
    args = ["calibrate", str(tmp_path / "labels.csv"), "--site", "demo", "--images-dir", str(tmp_path),
            "--model-dir", str(model_dir)]  # fmt: skip
    result = CliRunner().invoke(app, [*args, "--site-prevalence", "0.05", "--out", str(enriched)])
    assert result.exit_code == 0, result.output
    assert "Enriched sample: site prevalence 5.0%" in result.output
    assert SiteProfile.load(enriched).report["site_prevalence"] == 0.05
    result = CliRunner().invoke(app, [*args, "--site-prevalence", "3", "--out", str(enriched)])
    assert result.exit_code != 0 and "between 0 and 1" in result.output
