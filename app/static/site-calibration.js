"use strict";
/*
 * Local validation kit in the browser: a line-by-line port of pneumonia_cxr.site_calibration
 * and the metrics it uses, so a hospital can recalibrate the released model on its own labelled
 * X-rays without installing anything and without uploading an image.
 *
 * Same steps as `pneumo calibrate`:
 *   1. AUROC with a bootstrap 95 % CI;
 *   2. Platt scaling, sigmoid(a * logit + b), lightly L2-regularised towards (1, 0);
 *   3. a local threshold for a target sensitivity (or Youden's J), read off the ROC curve built
 *      exactly as scikit-learn builds it;
 *   4. an honest estimate from two-fold stratified cross-fitting;
 *   5. a profile with the same fields as SiteProfile, so `pneumo predict --site-profile` and the
 *      REST API (SITE_PROFILE) load it unchanged.
 * tests/test_site_calibration_js.py checks the results against the Python implementation.
 *
 * Works as a browser global (window.SiteCalibration) and as a CommonJS module (Node, tests).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.SiteCalibration = factory();
})(typeof self !== "undefined" ? self : this, function () {
  const MIN_PER_CLASS = 30; // below this, CIs are too wide to act on
  const EPS = 1e-6;

  const clip = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const safeDiv = (a, b) => (b ? a / b : NaN);

  function logit(p) {
    const q = clip(p, EPS, 1 - EPS);
    return Math.log(q / (1 - q));
  }

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-clip(z, -60, 60)));
  }

  /* Seeded PRNG (mulberry32): reproducible folds and bootstrap samples. */
  function makeRng(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* (a, b) minimising the mean NLL of sigmoid(a * z + b) + l2 * ((a - 1)^2 + b^2).
   * The objective is strictly convex, so Newton's method with a backtracking line search reaches
   * the same optimum as SciPy's L-BFGS-B in fit_platt, only more precisely. */
  function fitPlatt(z, y, l2 = 1e-3) {
    const n = z.length;
    const objective = (a, b) => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        const t = a * z[i] + b;
        s += Math.max(0, t) + Math.log1p(Math.exp(-Math.abs(t))) - y[i] * t;
      }
      return s / n + l2 * ((a - 1) ** 2 + b ** 2);
    };
    let a = 1;
    let b = 0;
    let f = objective(a, b);
    for (let iter = 0; iter < 100; iter++) {
      let ga = 0, gb = 0, haa = 0, hab = 0, hbb = 0;
      for (let i = 0; i < n; i++) {
        const p = sigmoid(a * z[i] + b);
        const r = p - y[i];
        const w = p * (1 - p);
        ga += r * z[i];
        gb += r;
        haa += w * z[i] * z[i];
        hab += w * z[i];
        hbb += w;
      }
      ga = ga / n + 2 * l2 * (a - 1);
      gb = gb / n + 2 * l2 * b;
      haa = haa / n + 2 * l2;
      hab /= n;
      hbb = hbb / n + 2 * l2;
      const det = haa * hbb - hab * hab;
      const da = -(hbb * ga - hab * gb) / det;
      const db = -(haa * gb - hab * ga) / det;
      const slope = ga * da + gb * db;
      if (!(slope < 0)) break; // at the optimum (or numerically flat)
      let step = 1;
      let next = objective(a + da, b + db);
      while (next > f + 1e-4 * step * slope && step > 1e-12) {
        step /= 2;
        next = objective(a + step * da, b + step * db);
      }
      a += step * da;
      b += step * db;
      const moved = Math.abs(step * da) + Math.abs(step * db);
      f = next;
      if (moved < 1e-13) break;
    }
    return { a, b };
  }

  /* sklearn.metrics.roc_curve(y, p) with drop_intermediate=True: thresholds at the distinct
   * scores (descending), collinear points dropped, then a leading (0, 0, +inf) point. */
  function rocCurve(y, p) {
    const n = p.length;
    const order = Array.from({ length: n }, (_, i) => i);
    order.sort((i, j) => p[i] - p[j] || i - j); // numpy argsort(kind="mergesort") ...
    order.reverse(); // ... [::-1]
    const tps = [], fps = [], thr = [];
    let tp = 0;
    for (let k = 0; k < n; k++) {
      tp += y[order[k]] ? 1 : 0;
      if (k === n - 1 || p[order[k + 1]] !== p[order[k]]) {
        tps.push(tp);
        fps.push(k + 1 - tp);
        thr.push(p[order[k]]);
      }
    }
    let keep = tps.map((_, k) => k);
    if (tps.length > 2) {
      keep = [0];
      for (let k = 1; k < tps.length - 1; k++) {
        const d2f = fps[k + 1] - fps[k] - (fps[k] - fps[k - 1]);
        const d2t = tps[k + 1] - tps[k] - (tps[k] - tps[k - 1]);
        if (d2f !== 0 || d2t !== 0) keep.push(k);
      }
      keep.push(tps.length - 1);
    }
    const P = tps[tps.length - 1];
    const N = fps[fps.length - 1];
    const fpr = [0], tpr = [0], thresholds = [Infinity];
    for (const k of keep) {
      fpr.push(fps[k] / N);
      tpr.push(tps[k] / P);
      thresholds.push(thr[k]);
    }
    return { fpr, tpr, thresholds };
  }

  /* Threshold maximising sensitivity + specificity - 1. */
  function youdenThreshold(y, p) {
    const { fpr, tpr, thresholds } = rocCurve(y, p);
    let best = 0;
    for (let k = 1; k < tpr.length; k++) if (tpr[k] - fpr[k] > tpr[best] - fpr[best]) best = k;
    return clip(thresholds[best], 0, 1);
  }

  /* Highest threshold whose sensitivity is at least `target`. */
  function thresholdForSensitivity(y, p, target) {
    const { tpr, thresholds } = rocCurve(y, p);
    let k = tpr.findIndex((v) => v >= target);
    if (k < 0) k = tpr.length - 1;
    return clip(thresholds[k], 0, 1);
  }

  function chooseThreshold(y, p, targetSensitivity) {
    return targetSensitivity == null ? youdenThreshold(y, p) : thresholdForSensitivity(y, p, targetSensitivity);
  }

  /* Ascending order and tie groups of the scores, shared by the AUROC and its bootstrap. */
  function tieGroups(p) {
    const order = Array.from({ length: p.length }, (_, i) => i).sort((i, j) => p[i] - p[j]);
    const starts = [0];
    for (let k = 1; k < order.length; k++) if (p[order[k]] !== p[order[k - 1]]) starts.push(k);
    starts.push(order.length);
    return { order, starts };
  }

  /* Weighted Mann-Whitney AUROC (ties count one half); `w` = how often each image is drawn. */
  function weightedAuroc(y, groups, w) {
    const { order, starts } = groups;
    let negBelow = 0, num = 0, nPos = 0, nNeg = 0;
    for (let g = 0; g + 1 < starts.length; g++) {
      let pos = 0, neg = 0;
      for (let k = starts[g]; k < starts[g + 1]; k++) {
        const i = order[k];
        const c = w ? w[i] : 1;
        if (y[i]) pos += c;
        else neg += c;
      }
      num += pos * (negBelow + 0.5 * neg);
      negBelow += neg;
      nPos += pos;
      nNeg += neg;
    }
    return nPos && nNeg ? num / (nPos * nNeg) : NaN;
  }

  function auroc(y, p) {
    return weightedAuroc(y, tieGroups(p), null);
  }

  /* ECE with 15 equal-width bins, as numpy.digitize(p, linspace(0, 1, 16)[1:-1]) assigns them. */
  function ece(y, p, nBins = 15) {
    const step = 1 / nBins;
    const count = new Float64Array(nBins), sumY = new Float64Array(nBins), sumP = new Float64Array(nBins);
    for (let i = 0; i < p.length; i++) {
      let b = 0;
      while (b < nBins - 1 && p[i] >= (b + 1) * step) b++;
      count[b] += 1;
      sumY[b] += y[i];
      sumP[b] += p[i];
    }
    let e = 0;
    for (let b = 0; b < nBins; b++) {
      if (count[b]) e += Math.abs(sumY[b] / count[b] - sumP[b] / count[b]) * (count[b] / p.length);
    }
    return e;
  }

  function binaryMetrics(y, p, threshold) {
    let tp = 0, fp = 0, tn = 0, fn = 0, pos = 0;
    for (let i = 0; i < p.length; i++) {
      const pred = p[i] >= threshold;
      if (y[i]) {
        pos += 1;
        if (pred) tp += 1;
        else fn += 1;
      } else if (pred) fp += 1;
      else tn += 1;
    }
    const twoClasses = pos > 0 && pos < p.length;
    return {
      n: p.length,
      prevalence: pos / p.length,
      auroc: twoClasses ? auroc(y, p) : NaN,
      sensitivity: safeDiv(tp, tp + fn),
      specificity: safeDiv(tn, tn + fp),
      ppv: safeDiv(tp, tp + fp),
      npv: safeDiv(tn, tn + fn),
      ece: ece(y, p),
      threshold,
      tp, fp, tn, fn,
    };
  }

  /* numpy.percentile, linear interpolation. */
  function percentile(sorted, q) {
    const h = (sorted.length - 1) * (q / 100);
    const lo = Math.floor(h);
    const hi = Math.min(lo + 1, sorted.length - 1);
    return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
  }

  /* Percentile bootstrap 95 % CI of the AUROC (resamples with a single class are skipped). */
  function bootstrapAurocCI(y, p, { nBoot = 1000, alpha = 0.05, seed = 0 } = {}) {
    const n = p.length;
    const groups = tieGroups(p);
    const rand = makeRng(seed);
    const w = new Float64Array(n);
    const values = [];
    for (let r = 0; r < nBoot; r++) {
      w.fill(0);
      for (let k = 0; k < n; k++) w[Math.floor(rand() * n)] += 1;
      const v = weightedAuroc(y, groups, w);
      if (!Number.isNaN(v)) values.push(v);
    }
    if (!values.length) return [NaN, NaN];
    values.sort((a, b) => a - b);
    return [percentile(values, (100 * alpha) / 2), percentile(values, 100 * (1 - alpha / 2))];
  }

  /* Random stratified halves: each class shuffled, then alternately assigned to fold 0 and 1. */
  function stratifiedFolds(y, seed = 42) {
    const rand = makeRng(seed);
    const fold = new Int8Array(y.length);
    for (const cls of [0, 1]) {
      const idx = [];
      for (let i = 0; i < y.length; i++) if ((y[i] ? 1 : 0) === cls) idx.push(i);
      for (let k = idx.length - 1; k > 0; k--) {
        const j = Math.floor(rand() * (k + 1));
        [idx[k], idx[j]] = [idx[j], idx[k]];
      }
      idx.forEach((i, k) => { fold[i] = k % 2; });
    }
    return fold;
  }

  function isoDate(d = new Date()) {
    const pad = (v) => String(v).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }

  /**
   * Fit a site profile on local, labelled outputs of the released model (calibrate_site).
   * probs: released-model probabilities (temperature-scaled); labels: 1 = pneumonia.
   * options: site, modelThreshold, targetSensitivity (null = Youden's J), seed, nBoot, folds,
   * model ({name, version, threshold}: stored so the profile is never applied to another model).
   */
  function calibrateSite(probs, labels, options = {}) {
    const {
      site = "site",
      modelThreshold,
      targetSensitivity = 0.9,
      seed = 42,
      nBoot = 1000,
      folds = null,
      model = null,
    } = options;
    if (!isNum(modelThreshold)) throw new Error("modelThreshold is required.");
    if (probs.length !== labels.length) throw new Error("probs and labels differ in length.");
    if (!Array.from(probs).every(isNum)) throw new Error("Every probability must be a finite number.");
    const n = probs.length;
    const p = Float64Array.from(probs, (v) => clip(v, EPS, 1 - EPS));
    const y = Int8Array.from(labels, (v) => (Number(v) ? 1 : 0));
    let nPos = 0;
    for (let i = 0; i < n; i++) nPos += y[i];
    const nNeg = n - nPos;
    if (Math.min(nPos, nNeg) < 2) throw new Error("Need both pneumonia and non-pneumonia cases to calibrate a site.");
    const z = Float64Array.from(p, logit);

    // Honest estimate: two-fold stratified cross-fitting of Platt scaling + threshold.
    let fold;
    if (folds == null) {
      fold = stratifiedFolds(y, seed);
    } else {
      if (folds.length !== n || !Array.from(folds).every((v) => v === 0 || v === 1)) {
        throw new Error("folds must give 0 or 1 for every image.");
      }
      fold = Int8Array.from(folds);
    }
    const oofProb = new Float64Array(n);
    const oofPred = new Float64Array(n);
    for (const k of [0, 1]) {
      const fit = [], held = [];
      for (let i = 0; i < n; i++) (fold[i] === k ? held : fit).push(i);
      const fitY = fit.map((i) => y[i]);
      const fitPos = fitY.reduce((s, v) => s + v, 0);
      if (!held.length || fitPos === 0 || fitPos === fit.length) {
        throw new Error("Each half must be non-empty and leave both classes to fit on.");
      }
      const { a, b } = fitPlatt(fit.map((i) => z[i]), fitY);
      const thr = chooseThreshold(fitY, fit.map((i) => sigmoid(a * z[i] + b)), targetSensitivity);
      for (const i of held) {
        oofProb[i] = sigmoid(a * z[i] + b);
        oofPred[i] = oofProb[i] >= thr ? 1 : 0;
      }
    }
    const heldOut = binaryMetrics(y, oofPred, 0.5);

    const { a, b } = fitPlatt(z, y);
    const threshold = chooseThreshold(y, Float64Array.from(z, (v) => sigmoid(a * v + b)), targetSensitivity);
    const before = binaryMetrics(y, p, modelThreshold);
    const ci = nBoot ? bootstrapAurocCI(y, p, { nBoot }) : [NaN, NaN];

    const keys = ["sensitivity", "specificity", "ppv", "npv"];
    const pick = (m) => Object.fromEntries(keys.map((k) => [k, m[k]]));
    const warnings = [];
    if (Math.min(nPos, nNeg) < MIN_PER_CLASS) {
      warnings.push(
        `Only ${nPos} pneumonia and ${nNeg} other cases: estimates are very uncertain. ` +
          `Collect at least ${MIN_PER_CLASS} of each, ideally several hundred images.`,
      );
    }
    const report = {
      auroc: before.auroc,
      auroc_ci95: ci,
      prevalence: before.prevalence,
      before: { threshold: modelThreshold, ...pick(before), ece: before.ece },
      after_held_out_estimate: { ...pick(heldOut), ece: ece(y, oofProb) },
      warnings,
    };
    if (model) report.model = model;
    return {
      site,
      platt_a: a,
      platt_b: b,
      threshold,
      target_sensitivity: targetSensitivity == null ? null : targetSensitivity,
      n,
      n_positive: nPos,
      created: isoDate(),
      report,
    };
  }

  /* Released-model probability -> probability recalibrated for the site (SiteProfile.apply). */
  function applyProfile(profile, prob) {
    return sigmoid(profile.platt_a * logit(prob) + profile.platt_b);
  }

  /* Read a profile JSON written by this page or by `pneumo calibrate` (Python writes NaN). */
  function parseProfile(text) {
    let data;
    try {
      data = JSON.parse(String(text).replace(/([:[,]\s*)-?(?:NaN|Infinity)\b/g, "$1null"));
    } catch (e) {
      throw Object.assign(new Error("The file is not valid JSON."), { code: "json" });
    }
    const ok =
      data && typeof data === "object" && isNum(data.platt_a) && isNum(data.platt_b) &&
      isNum(data.threshold) && data.threshold >= 0 && data.threshold <= 1;
    if (!ok) {
      throw Object.assign(new Error("The file is not a site profile (platt_a, platt_b and threshold are missing)."), {
        code: "fields",
      });
    }
    return {
      site: String(data.site || "site"),
      platt_a: data.platt_a,
      platt_b: data.platt_b,
      threshold: data.threshold,
      target_sensitivity: isNum(data.target_sensitivity) ? data.target_sensitivity : null,
      n: Number(data.n) || 0,
      n_positive: Number(data.n_positive) || 0,
      created: String(data.created || ""),
      report: data.report && typeof data.report === "object" ? data.report : {},
    };
  }

  /* SiteProfile.check_model: false if the profile was fitted on another model's outputs. */
  function fitsModel(profile, model) {
    const fitted = (profile.report && profile.report.model) || {};
    if (!model) return true;
    if (fitted.name && model.name && fitted.name !== model.name) return false;
    if (isNum(fitted.threshold) && isNum(model.threshold) && Math.abs(fitted.threshold - model.threshold) > 1e-6) {
      return false;
    }
    return true;
  }

  return {
    MIN_PER_CLASS,
    logit,
    sigmoid,
    fitPlatt,
    rocCurve,
    youdenThreshold,
    thresholdForSensitivity,
    auroc,
    ece,
    binaryMetrics,
    bootstrapAurocCI,
    stratifiedFolds,
    calibrateSite,
    applyProfile,
    parseProfile,
    fitsModel,
  };
});
