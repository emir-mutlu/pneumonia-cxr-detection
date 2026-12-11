"""How trustworthy are the calibration panel's numbers? A simulation with a known population.

A hospital labels a sample of its X-rays and fits a site profile (``calibrate_site``). The
profile's threshold then meets all the hospital's other X-rays. This script draws many such
samples from a synthetic population (3 % pneumonia, AUROC about 0.82, the released model
miscalibrated there, like PadChest) and measures, for the threshold saved in the profile:

* how often the Wilson 95 % CIs of its sensitivity / specificity on the sample contain the values
  it reaches on the rest of the population (coverage; nominal 0.95), and
* the mean absolute error of two point estimates of those values: the threshold's own counts
  on the sample, and the two-fold held-out estimate (thresholds fitted on half the sample).

Samples are consecutive (the hospital's own mix) or enriched (cases collected separately; the
profile then gets the real prevalence). Run: ``python scripts/site_calibration_coverage.py``
(about two minutes). The numbers are quoted in ``site_calibration.py``.
"""

from __future__ import annotations

import numpy as np

from pneumonia_cxr.metrics import binary_metrics, sigmoid
from pneumonia_cxr.site_calibration import calibrate_site

N, PREVALENCE, REPEATS = 100_000, 0.03, 300
SAMPLES = [("consecutive", 200, 0), ("consecutive", 500, 0), ("consecutive", 1200, 0),
           ("enriched", 35, 100), ("enriched", 60, 200), ("enriched", 150, 300)]  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(N) < PREVALENCE).astype(int)
    probs = sigmoid(0.6 * (rng.normal(0, 1, N) + 1.3 * y) - 2.5)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    header = "| Sample | Target | Runs | Wilson CI coverage, sens / spec | Error of own counts | Error held-out |"
    print(header + "\n|---|---|---|---|---|---|")
    for target in (0.9, None):
        for kind, a, b in SAMPLES:
            covered, err_own, err_held, runs = np.zeros(2), np.zeros(2), np.zeros(2), 0
            for r in range(REPEATS):
                if kind == "consecutive":
                    picked = rng.choice(N, a, replace=False)
                else:
                    picked = np.r_[rng.choice(positives, a, replace=False), rng.choice(negatives, b, replace=False)]
                if min(y[picked].sum(), (1 - y[picked]).sum()) < 2:
                    continue
                try:
                    profile = calibrate_site(
                        probs[picked], y[picked], "sim", 0.5, target, seed=r, n_boot=0,
                        site_prevalence=PREVALENCE if kind == "enriched" else None,
                    )  # fmt: skip
                except ValueError:  # a half without both classes
                    continue
                rest = np.ones(N, bool)
                rest[picked] = False
                reached = binary_metrics(y[rest], profile.apply(probs[rest]), profile.threshold)
                own, held = profile.report["local"], profile.report["after_held_out_estimate"]
                for i, key in enumerate(("sensitivity", "specificity")):
                    lo, hi = own[f"{key}_ci95"]
                    covered[i] += lo <= reached[key] <= hi
                    err_own[i] += abs(own[key] - reached[key])
                    err_held[i] += abs(held[key] - reached[key])
                runs += 1
            size = f"{a} consecutive" if kind == "consecutive" else f"{a} cases + {b} controls"
            cov, own_e, held_e = covered / runs, err_own / runs, err_held / runs
            print(
                f"| {size} | {target or 'Youden'} | {runs} | {cov[0]:.2f} / {cov[1]:.2f} | "
                f"{own_e[0]:.3f} / {own_e[1]:.3f} | {held_e[0]:.3f} / {held_e[1]:.3f} |"
            )


if __name__ == "__main__":
    main()
