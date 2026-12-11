"""Local validation kit: adapt the released model to a new hospital without retraining.

A model's discrimination may hold up at a new hospital while its probabilities and its
decision threshold do not (see the VinDr-PCXR results: AUROC 0.746, but the stored threshold
finds 7 % of pneumonia cases). A hospital that labels a few hundred of its own X-rays can:

1. measure discrimination locally (AUROC with a bootstrap 95 % CI);
2. recalibrate the probabilities with Platt scaling, ``sigmoid(a * logit + b)``, which corrects
   both over/under-confidence and the local prevalence;
3. choose a local threshold, either for a target sensitivity (default 0.90, a triage-style
   operating point) or Youden's J;
4. report the sensitivity / specificity that threshold reaches on the labelled sample, with
   Wilson 95 % CIs that show how few cases it rests on, and a calibration error measured by
   two-fold stratified cross-fitting (Platt fitted on one half, scored on the other); and
5. save a site profile that :class:`~pneumonia_cxr.inference.OnnxPredictor` applies.

Why the threshold's own counts and not held-out halves? A threshold set for a target
sensitivity depends only on the pneumonia cases. Given the threshold, the number of other X-rays
below it is binomial, so its Wilson CI covers the specificity the threshold reaches at the
hospital; and the number of cases above it gives a Wilson CI close to the exact,
model-free distribution of the sensitivity it reaches (Beta(m, n - m + 1) for m of n cases).
In simulations of 200-1,200 consecutive or enriched X-rays (scripts/site_calibration_coverage.py)
these CIs covered the values reached on the rest of the population 93-98 % of the time (89-96 %
for Youden's J, whose threshold also uses the other X-rays). The counts were also closer to those
values than two-fold held-out estimates, which measure thresholds fitted on half the cases: much
closer for specificity, about as close for sensitivity. Those estimates are still stored
(``after_held_out_estimate``).

How many cases? The PadChest lock box showed the risk: 200 consecutive local X-rays at 3 %
prevalence hold about 6 pneumonia cases, and the sensitivity reached with a threshold fitted on
them ranged from 0.48 to 1.00. :func:`required_positives` gives the number of pneumonia cases
needed to pin the sensitivity down to about +/-10 percentage points (35 at a 0.90 target).

Pneumonia cases are rare, so a hospital may collect them separately (an *enriched* sample, e.g.
50 cases and 150 controls). Sensitivity, specificity, AUROC and the threshold that reaches a
target sensitivity do not depend on the mix, but the probabilities, PPV and NPV do. With the
hospital's real prevalence (``site_prevalence``), the Platt intercept is moved by
``logit(site prevalence) - logit(sample prevalence)`` (Bayes' rule when only the class mix
changes), the threshold moves with it so every decision stays the same, PPV / NPV come from
sensitivity and specificity at the real prevalence, and the calibration error is weighted to it.

``app/static/site-calibration.js`` is a line-by-line port that runs the same steps in the web
demo's browser (``tests/test_site_calibration_js.py`` checks that both give the same profile).

This is not a substitute for a prospective clinical study; it is the minimum check before one.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .metrics import (
    binary_metrics,
    bootstrap_ci,
    expected_calibration_error,
    sigmoid,
    threshold_for_sensitivity,
    youden_threshold,
)
from .site_profile import SiteProfile
from .site_profile import logit as _logit

__all__ = [
    "SiteProfile",
    "calibrate_site",
    "fit_platt",
    "format_report",
    "predictive_values",
    "prior_shift",
    "required_positives",
    "wilson_ci",
]

MIN_PER_CLASS = 30  # below this, CIs are too wide to act on
MARGIN = 0.10  # half-width of the 95 % CI a local sensitivity estimate should reach
Z95 = 1.959963984540054  # standard normal 97.5 % quantile


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score 95 % CI of the proportion k / n (sound for small n and near 0 or 1)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    zz = z * z
    denom = 1 + zz / n
    center = (p + zz / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / denom
    return (0.0 if k == 0 else max(0.0, center - half), 1.0 if k == n else min(1.0, center + half))


def required_positives(target_sensitivity: float | None, margin: float = MARGIN) -> int:
    """Pneumonia cases needed for a 95 % CI of about +/-``margin`` around the target sensitivity.

    Buderer's sample size, n = z^2 s (1 - s) / margin^2 (35 at s = 0.90), never fewer than
    ``MIN_PER_CLASS``. Youden's J fixes no sensitivity in advance, so it takes the worst case
    s = 0.5.
    """
    s = 0.5 if target_sensitivity is None else float(target_sensitivity)
    return max(MIN_PER_CLASS, math.ceil(Z95 * Z95 * s * (1 - s) / (margin * margin)))


def prior_shift(sample_prevalence: float, site_prevalence: float) -> float:
    """Logit offset that moves probabilities calibrated at ``sample_prevalence`` to
    ``site_prevalence`` when only the class mix differs (Saerens et al., 2002)."""
    return float(_logit(site_prevalence) - _logit(sample_prevalence))


def predictive_values(sensitivity: float, specificity: float, prevalence: float) -> tuple[float, float]:
    """(PPV, NPV) at ``prevalence`` from sensitivity and specificity (Bayes' rule)."""
    tp, fp = sensitivity * prevalence, (1 - specificity) * (1 - prevalence)
    tn, fn = specificity * (1 - prevalence), (1 - sensitivity) * prevalence
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return float(ppv), float(npv)


def _shift_threshold(threshold: float, delta: float) -> float:
    """The threshold on prior-shifted probabilities that makes the same decisions."""
    if threshold <= 0.0 or threshold >= 1.0:
        return float(threshold)  # "everyone" / "no one" stays so at any prevalence
    return float(sigmoid(math.log(threshold / (1 - threshold)) + delta))


def _weighted_ece(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_bins: int = 15) -> float:
    """ECE with per-image weights (equal-width bins, as metrics.expected_calibration_error)."""
    ids = np.clip(np.digitize(p, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            total += abs(float(np.sum(w[m] * y[m])) - float(np.sum(w[m] * p[m])))
    return total / float(np.sum(w))


def fit_platt(logits: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    """(a, b) minimising the NLL of sigmoid(a * logit + b), lightly L2-regularised towards (1, 0)."""
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = params
        s = a * z + b
        return float(np.mean(np.logaddexp(0, s) - y * s) + l2 * ((a - 1) ** 2 + b**2))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _choose_threshold(y: np.ndarray, p: np.ndarray, target_sensitivity: float | None) -> float:
    if target_sensitivity is None:
        return youden_threshold(y, p)
    return threshold_for_sensitivity(y, p, target_sensitivity)


def calibrate_site(
    probs: np.ndarray,
    labels: np.ndarray,
    site: str,
    model_threshold: float,
    target_sensitivity: float | None = 0.90,
    seed: int = 42,
    n_boot: int = 1000,
    folds: np.ndarray | None = None,
    model: dict | None = None,
    site_prevalence: float | None = None,
) -> SiteProfile:
    """Fit a site profile on local, labelled model outputs and report what to expect.

    ``folds`` (0 / 1 per image) replaces the random stratified halves, e.g. to keep each
    patient's images in one half. ``model`` (name, version, threshold of the model that produced
    ``probs``) is stored in the report so a profile is never applied to another model.
    ``site_prevalence`` is the hospital's real pneumonia prevalence, for an enriched sample
    (cases collected separately): the profile's probabilities, PPV, NPV and calibration error
    are then corrected to it.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(labels).astype(int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if min(n_pos, n_neg) < 2:
        raise ValueError("Need both pneumonia and non-pneumonia cases to calibrate a site.")
    if site_prevalence is not None and not 0 < site_prevalence < 1:
        raise ValueError("site_prevalence must be between 0 and 1 (exclusive).")
    z = _logit(p)
    prevalence = n_pos / len(y)
    if site_prevalence is not None:  # importance weights that turn the sample's class mix into the site's
        weights = np.where(y == 1, site_prevalence / prevalence, (1 - site_prevalence) / (1 - prevalence))

    # Two-fold stratified cross-fitting: Platt + threshold fitted on one half, scored on the other.
    if folds is None:
        rng = np.random.default_rng(seed)
        fold = np.empty(len(y), dtype=int)
        for cls in (0, 1):
            idx = rng.permutation(np.flatnonzero(y == cls))
            fold[idx] = np.arange(len(idx)) % 2
    else:
        fold = np.asarray(folds)
        if fold.shape != y.shape or not np.isin(fold, (0, 1)).all():
            raise ValueError("folds must give 0 or 1 for every image.")
        fold = fold.astype(int)
        for k in (0, 1):
            if not (fold == k).any() or len(np.unique(y[fold != k])) < 2:
                raise ValueError("Each half must be non-empty and leave both classes to fit on.")
    oof_prob, oof_pred = np.empty(len(y)), np.empty(len(y), dtype=bool)
    for k in (0, 1):
        fit, held = fold != k, fold == k
        a, b = fit_platt(z[fit], y[fit])
        p_fit = sigmoid(a * z[fit] + b)
        thr = _choose_threshold(y[fit], p_fit, target_sensitivity)
        oof_pred[held] = sigmoid(a * z[held] + b) >= thr
        if site_prevalence is not None:  # this half's Platt fit absorbed its own class mix
            b += prior_shift(float(y[fit].mean()), site_prevalence)
        oof_prob[held] = sigmoid(a * z[held] + b)
    held_out = binary_metrics(y, oof_pred.astype(float), 0.5)

    a, b = fit_platt(z, y)
    p_local = sigmoid(a * z + b)
    threshold = _choose_threshold(y, p_local, target_sensitivity)
    local = binary_metrics(y, p_local, threshold)  # the saved threshold, measured on the sample
    shift = None
    if site_prevalence is not None:  # same decisions, probabilities for the site's real class mix
        shift = prior_shift(prevalence, site_prevalence)
        b, threshold = b + shift, _shift_threshold(threshold, shift)
    before = binary_metrics(y, p, model_threshold)
    ci = bootstrap_ci(y, p, model_threshold, n_boot=n_boot) if n_boot else {"auroc": (float("nan"),) * 2}

    def summary(m: dict, probs_for_ece: np.ndarray, with_ci: bool = True) -> dict:
        out = {k: m[k] for k in ("sensitivity", "specificity", "ppv", "npv")}
        if site_prevalence is None:
            out["ece"] = expected_calibration_error(y, probs_for_ece)
        else:
            out["ppv"], out["npv"] = predictive_values(m["sensitivity"], m["specificity"], site_prevalence)
            out["ece"] = _weighted_ece(y, probs_for_ece, weights)
        if with_ci:
            out["sensitivity_ci95"] = wilson_ci(m["tp"], m["tp"] + m["fn"])
            out["specificity_ci95"] = wilson_ci(m["tn"], m["tn"] + m["fp"])
        return out

    needed = required_positives(target_sensitivity)
    warnings = []
    if n_pos < needed:
        if site_prevalence is None:
            consecutive = math.ceil(needed / prevalence / 10) * 10
            how = (
                f"about {consecutive} consecutive X-rays at this prevalence, or collect cases separately and "
                "give the site prevalence"
            )
        else:  # the cases were already collected separately
            how = f"{needed - n_pos} more"
        warnings.append(
            f"Only {n_pos} pneumonia cases: the sensitivity this threshold reaches at the site is very "
            f"uncertain. Label at least {needed} pneumonia cases to pin it down to about +/-10 percentage points "
            f"({how})."
        )
    if n_neg < MIN_PER_CLASS:
        warnings.append(
            f"Only {n_neg} cases without pneumonia: the specificity is very uncertain. "
            f"Label at least {MIN_PER_CLASS}, ideally several hundred."
        )
    report = {
        "auroc": before["auroc"],
        "auroc_ci95": ci["auroc"],
        "prevalence": before["prevalence"],
        "site_prevalence": site_prevalence,
        "prior_shift": shift,
        "before": {"threshold": model_threshold, **summary(before, p)},
        "local": summary(local, oof_prob),  # ECE of the cross-fitted (out-of-half) probabilities
        "after_held_out_estimate": summary(held_out, oof_prob, with_ci=False),
        "required_positives": needed,
        "warnings": warnings,
    }
    if model:
        report["model"] = model
    return SiteProfile(site, a, b, threshold, target_sensitivity, len(y), n_pos, report=report)


def _with_ci(r: dict, key: str) -> str:
    lo, hi = r.get(f"{key}_ci95") or (float("nan"),) * 2
    return f"{key} {r[key]:.3f} (95% CI {lo:.3f}-{hi:.3f})"


def format_report(profile: SiteProfile) -> str:
    r = profile.report
    lo, hi = r["auroc_ci95"]
    b, h = r["before"], r["local"]
    target = f"target sensitivity {profile.target_sensitivity:.0%}" if profile.target_sensitivity else "Youden's J"
    lines = [
        f"Site '{profile.site}': {profile.n} images, {profile.n_positive} pneumonia (prevalence {r['prevalence']:.1%})",
    ]
    if r.get("site_prevalence") is not None:
        lines.append(
            f"  Enriched sample: site prevalence {r['site_prevalence']:.1%}; Platt intercept and threshold moved by "
            f"{r['prior_shift']:+.3f} on the logit scale; PPV, NPV and ECE are given at the site prevalence"
        )
    lines += [
        f"  Discrimination: AUROC {r['auroc']:.3f} (95% CI {lo:.3f}-{hi:.3f})",
        f"  Released threshold {b['threshold']:.3f}: {_with_ci(b, 'sensitivity')}, {_with_ci(b, 'specificity')}, "
        f"ECE {b['ece']:.3f}",
        f"  Local threshold ({target}): {_with_ci(h, 'sensitivity')}, {_with_ci(h, 'specificity')}, "
        f"PPV {h['ppv']:.3f}, NPV {h['npv']:.3f}, ECE {h['ece']:.3f} (cross-fitted)",
        f"  Profile: Platt a={profile.platt_a:.3f}, b={profile.platt_b:.3f}, local threshold {profile.threshold:.3f}",
    ]
    lines += [f"  WARNING: {w}" for w in r["warnings"]]
    return "\n".join(lines)
