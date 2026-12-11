"""One-time ("lock box") external test on a held-out hospital, run exactly as pre-registered.

After many rounds of decisions made while looking at the same four test sets, their numbers
are slightly optimistic for whichever model was picked. A lock box is a test set that is opened
once, with the analysis fixed before anyone sees it. The plan has two parts, both committed
before the data were downloaded:

* ``docs/preregistration_<name>.md``: the questions, the decision rules and why;
* ``configs/lockbox/<name>.yaml``: the models with the SHA-256 of their checkpoints, the paired
  comparisons and the statistical settings, read by this module.

``pneumo lockbox configs/lockbox/<name>.yaml``:

1. refuses to run when the results already exist (the box is opened once), when any model's
   checkpoint differs from its pre-registered hash, or when the analysis code or the plan has
   uncommitted changes;
2. scores every model on the test set with ``evaluate.evaluate_run`` (each model's own global
   threshold, as a new hospital would get it before any local validation);
3. computes the pre-registered statistics and applies the decision rules (:func:`decide`, or
   :func:`decide_fora` for a plan with ``rules: fora``);
4. writes aggregate results only to ``reports/lockbox_<name>.json`` and ``.md``.

A plan with ``groups`` (FORA: children and adults) is analysed separately within each group: every
comparison, model summary and decision uses only that group's images.

Nothing here changes a model. A result that disappoints is reported, not tuned away.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from .metrics import binary_metrics, fit_temperature, sigmoid, threshold_for_sensitivity
from .paths import DATA_PROCESSED, DATA_RAW, REPORTS, ROOT, RUNS
from .site_calibration import fit_platt
from .site_profile import logit

# Files whose committed state the result depends on; uncommitted edits block the run.
TRACKED = ("src", "configs/lockbox", "docs")
# Decision rule sets: "standard" (VinDr-CXR, PadChest) and "fora" (children and adults separately).
RULE_SETS = ("standard", "fora")
STANDARD_COMPARISONS = ("primary", "raddino_vs_convnext", "pediatric_adaptation", "raddino_vs_released")
FORA_COMPARISONS = ("primary", "pediatric_adaptation", "raddino_vs_convnext")
FORA_GROUPS = ("children", "adults")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(chunk):
            h.update(buf)
    return h.hexdigest()


def load_plan(path: Path) -> dict:
    plan = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "source", "models", "comparisons", "statistics", "local_calibration"):
        if key not in plan:
            raise ValueError(f"{path}: the plan has no '{key}'")
    for name, cmp in plan["comparisons"].items():
        unknown = {cmp["a"], cmp["b"]} - set(plan["models"])
        if unknown:
            raise ValueError(f"comparison {name} names unknown models {sorted(unknown)}")
    rules = plan.setdefault("rules", "standard")
    if rules not in RULE_SETS:
        raise ValueError(f"{path}: unknown rules {rules!r}; known: {RULE_SETS}")
    needed = FORA_COMPARISONS if rules == "fora" else STANDARD_COMPARISONS
    missing = sorted(set(needed) - set(plan["comparisons"]))
    if missing:
        raise ValueError(f"{path}: the {rules} rules need the comparison(s) {missing}")
    groups = plan.get("groups") or {}
    if (rules == "fora") != bool(groups) or (groups and set(groups) != set(FORA_GROUPS)):
        raise ValueError(f"{path}: the fora rules, and only they, analyse the groups {FORA_GROUPS}")
    for name, spec in groups.items():
        if not isinstance(spec, dict) or not {"column", "value"} <= set(spec):
            raise ValueError(f"{path}: group {name} needs a 'column' and a 'value'")
    return plan


def check_models(plan: dict, runs_dir: Path = RUNS) -> dict[str, str]:
    """Every model must be byte-identical to the pre-registered checkpoint."""
    found = {}
    for key, m in plan["models"].items():
        path = runs_dir / m["run"] / "model.pt"
        if not path.exists():
            raise FileNotFoundError(f"{key}: {path} not found")
        found[key] = sha256_file(path)
        if found[key] != m["sha256"]:
            raise RuntimeError(
                f"{key}: {path} has SHA-256 {found[key]}, the plan registered {m['sha256']}. "
                "The model changed after pre-registration; the lock box cannot test it."
            )
    return found


def git_state(root: Path = ROOT, paths: tuple[str, ...] = TRACKED) -> dict:
    """Commit and cleanliness of the analysis code and plan."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain", "--", *paths).splitlines()}


def paired_bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """AUROC of every model on the same image-level resamples (resamples with one class are redrawn).
    Returns {model: array of n_boot AUROCs}; paired differences are taken between these arrays."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    out: dict[str, list[float]] = {k: [] for k in scores}
    while len(next(iter(out.values()))) < n_boot:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for k, s in scores.items():
            out[k].append(roc_auc_score(y[idx], s[idx]))
    return {k: np.asarray(v) for k, v in out.items()}


def percentile_ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    return float(np.percentile(samples, 100 * alpha / 2)), float(np.percentile(samples, 100 * (1 - alpha / 2)))


def verdict(ci: tuple[float, float]) -> str:
    """'better' / 'worse' when the 95 % CI of (a - b) excludes 0, otherwise 'no detectable difference'."""
    lo, hi = ci
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "no detectable difference"


def decide(verdicts: dict[str, str]) -> list[dict]:
    """The pre-registered decision rules, the same for every lock box (docs/preregistration_<name>.md,
    section 'Decisions').

    ``verdicts`` maps comparison name -> :func:`verdict` of (a - b) for ``primary`` (best vs
    released), ``raddino_vs_convnext``, ``pediatric_adaptation`` (best vs RAD-DINO 448) and
    ``raddino_vs_released``. Every rule that fires is returned, in order.
    """
    primary, adapt = verdicts["primary"], verdicts["pediatric_adaptation"]
    backbone, raddino_new = verdicts["raddino_vs_convnext"], verdicts["raddino_vs_released"]
    rules = []
    if primary == "better" and adapt != "worse":
        rules.append({
            "rule": "R1",
            "finding": "The best model is better than the released model at a new hospital, and the pediatric "
                       "adaptation does not hurt adults.",
            "action": "Adopt vindr_from_multi4_rad_dino_448 as the final model and write it up.",
        })  # fmt: skip
    if adapt == "worse":
        fallback = "multi4_rad_dino_448" if raddino_new == "better" else "the released model (multi_convnext_tiny)"
        rules.append({
            "rule": "R2",
            "finding": "The VinDr-PCXR adaptation makes the model worse on adults at a new hospital.",
            "action": f"For new adult hospitals recommend {fallback}; use the VinDr-adapted model only for "
                      "pediatric hospitals.",
        })  # fmt: skip
    if backbone != "better":
        rules.append({
            "rule": "R3",
            "finding": f"RAD-DINO 448 vs the 4-hospital ConvNeXt at a new hospital: {backbone}.",
            "action": "RAD-DINO's advantage is not confirmed outside the training hospitals; reconsider the "
                      "release plan (the 4-hospital ConvNeXt stays a candidate).",
        })  # fmt: skip
    if primary != "better":
        rules.append({
            "rule": "R4",
            "finding": f"Best model vs released model at a new hospital: {primary}.",
            "action": "The improvements are shown only at the training hospitals; the README says so and "
                      "makes no 'better at new hospitals' claim.",
        })  # fmt: skip
    return rules


def decide_fora(verdicts: dict[str, dict[str, str]]) -> list[dict]:
    """FORA's pre-registered decision rules (docs/preregistration_fora.md, section 'Decisions').

    ``verdicts`` maps each analysed age group (``children``, ``adults``; a group called off for too
    few positives is absent) to {comparison: :func:`verdict` of (a - b)} for ``primary`` (public
    RAD-DINO 448 vs released), ``pediatric_adaptation`` (best vs RAD-DINO 448, four hospitals) and
    ``raddino_vs_convnext`` (RAD-DINO 448 vs ConvNeXt, four hospitals). Every rule that fires is
    returned, in order.
    """
    groups = [g for g in FORA_GROUPS if g in verdicts]
    better = [g for g in groups if verdicts[g]["primary"] == "better"]
    worse = [g for g in groups if verdicts[g]["primary"] == "worse"]
    rules = []
    if worse:
        rules.append({
            "rule": "F2",
            "finding": f"The public-data RAD-DINO 448 is worse than the released model for {' and '.join(worse)} at "
                       "a new hospital.",
            "action": "Drop it as the demo candidate (a demo model must not be worse for any age group); the "
                      "released ConvNeXt stays.",
        })  # fmt: skip
    elif better:
        rules.append({
            "rule": "F1",
            "finding": f"The public-data RAD-DINO 448 is better than the released model for {' and '.join(better)} "
                       "at a new hospital whose images it never saw, and worse for no age group.",
            "action": "Keep it as the demo candidate: the next step is a pre-registered fix for its browser speed. "
                      f"Any claim of better accuracy at new hospitals is limited to {' and '.join(better)}.",
        })  # fmt: skip
    else:
        rules.append({
            "rule": "F3",
            "finding": "The public-data RAD-DINO 448 shows no detectable difference from the released model at a "
                       "new hospital.",
            "action": "Drop it as the demo candidate: its advantage on the earlier test sets is not confirmed "
                      "outside them; the released ConvNeXt stays and the README says so.",
        })  # fmt: skip
    if "children" in verdicts:
        adapt = verdicts["children"]["pediatric_adaptation"]
        if adapt == "better":
            rules.append({
                "rule": "F4",
                "finding": "The VinDr-PCXR adaptation helps children at a new hospital.",
                "action": "For children's hospitals keep recommending vindr_from_multi4_rad_dino_448 (local only).",
            })  # fmt: skip
        else:
            rules.append({
                "rule": "F4",
                "finding": f"The VinDr-PCXR adaptation vs the four-hospital RAD-DINO 448 for children at a new "
                           f"hospital: {adapt}.",
                "action": "Withdraw the recommendation to use the adapted model for children's hospitals: recommend "
                          "multi4_rad_dino_448 for children as for adults.",
            })  # fmt: skip
    for g in groups:
        backbone = verdicts[g]["raddino_vs_convnext"]
        if backbone != "better":
            rules.append({
                "rule": "F5",
                "finding": f"RAD-DINO 448 vs the four-hospital ConvNeXt for {g}, without pre-training overlap: "
                           f"{backbone}.",
                "action": f"RAD-DINO's advantage is not confirmed for {g} at a hospital outside its pre-training; "
                          f"the four-hospital ConvNeXt stays a candidate for {g}.",
            })  # fmt: skip
    return rules


def local_calibration_sim(
    y: np.ndarray,
    prob: np.ndarray,
    global_threshold: float,
    n_local: int,
    repeats: int,
    target_sensitivity: float,
    seed: int,
) -> dict:
    """What a hospital gains by labelling ``n_local`` of its own X-rays and running the calibration
    panel: Platt scaling plus a threshold for ``target_sensitivity``, fitted on a random local
    sample and measured on the remaining images. Compared with the model's global threshold on
    the same remaining images. Summaries are medians and 2.5-97.5 percentiles over ``repeats``."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    z = logit(np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1 - 1e-6))
    rows, skipped = [], 0
    for _ in range(repeats):
        local = np.zeros(len(y), dtype=bool)
        local[rng.choice(len(y), n_local, replace=False)] = True
        if y[local].sum() < 2 or y[~local].min() == y[~local].max():
            skipped += 1
            continue
        a, b = fit_platt(z[local], y[local])
        thr = threshold_for_sensitivity(y[local], sigmoid(a * z[local] + b), target_sensitivity)
        rest_p = sigmoid(a * z[~local] + b)
        after = binary_metrics(y[~local], rest_p, thr)
        before = binary_metrics(y[~local], sigmoid(z[~local]), global_threshold)
        rows.append({
            "local_positives": int(y[local].sum()),
            "sens_before": before["sensitivity"], "spec_before": before["specificity"], "ece_before": before["ece"],
            "sens_after": after["sensitivity"], "spec_after": after["specificity"], "ece_after": after["ece"],
        })  # fmt: skip
    df = pd.DataFrame(rows)
    out = {"n_local": n_local, "repeats": len(df), "skipped": skipped, "target_sensitivity": target_sensitivity}
    if df.empty:
        return out

    def summary(col: str) -> dict:
        v = df[col].to_numpy()
        return {
            "median": float(np.median(v)),
            "p2_5": float(np.percentile(v, 2.5)),
            "p97_5": float(np.percentile(v, 97.5)),
        }

    out |= {col: summary(col) for col in df.columns}
    out["share_reaching_target"] = float((df["sens_after"] >= target_sensitivity).mean())
    return out


def model_summary(ev: dict, preds: pd.DataFrame) -> dict:
    """Aggregate metrics of one model from its evaluation JSON and predictions."""
    keep = ("n", "prevalence", "auroc", "auprc", "threshold", "sensitivity", "specificity", "ppv", "npv")
    out = {k: ev[k] for k in keep} | {"auroc_ci95": ev["ci95"]["auroc"]}
    out |= {"ece_uncalibrated": ev["ece_uncalibrated"], "ece": ev["ece"]}
    out["in_distribution"], out["seen_in_pretraining"] = ev["in_distribution"], ev["seen_in_pretraining"]
    # Calibration a new hospital could reach with its own temperature (an upper bound; fitted on the test set).
    t = fit_temperature(preds["logit"].to_numpy(), preds["label"].to_numpy())
    out["ece_oracle_temperature"] = binary_metrics(preds["label"].to_numpy(), sigmoid(preds["logit"] / t), 0.5)["ece"]
    out["subgroups"] = ev.get("subgroups", {})
    out["hard_negatives"] = ev.get("hard_negatives", {})
    return out


def _same_order(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The first model's predictions, after checking that every model scored the same images."""
    first = next(iter(preds.values()))
    ids = first["image_id"].to_numpy()
    for key, df in preds.items():
        if not np.array_equal(df["image_id"].to_numpy(), ids):
            raise ValueError(f"{key}: predictions are not in the same image order as the other models")
    return first


def _comparisons(plan: dict, y: np.ndarray, scores: dict[str, np.ndarray], boot: dict[str, np.ndarray]) -> dict:
    """Every pre-registered paired comparison: AUROC difference (a - b), percentile CI and verdict."""
    comparisons = {}
    for name, cmp in plan["comparisons"].items():
        diff = boot[cmp["a"]] - boot[cmp["b"]]
        point = roc_auc_score(y, scores[cmp["a"]]) - roc_auc_score(y, scores[cmp["b"]])
        ci = percentile_ci(diff, plan["statistics"]["alpha"])
        comparisons[name] = {
            "a": cmp["a"], "b": cmp["b"], "question": cmp.get("question", ""),
            "auroc_difference": float(point), "ci95": ci, "verdict": verdict(ci),
        }  # fmt: skip
    return comparisons


def values_at_prevalence(sensitivity: float, specificity: float, prevalence: float) -> dict[str, float]:
    """PPV and NPV a hospital would see at its own prevalence (Bayes' rule). A case-control test
    set has an artificial prevalence, so its own PPV and NPV say little."""
    tp, fn = sensitivity * prevalence, (1 - sensitivity) * prevalence
    tn, fp = specificity * (1 - prevalence), (1 - specificity) * (1 - prevalence)
    return {
        "ppv_at_population_prevalence": float(tp / (tp + fp)) if tp + fp > 0 else float("nan"),
        "npv_at_population_prevalence": float(tn / (tn + fn)) if tn + fn > 0 else float("nan"),
    }


def subset_summary(df: pd.DataFrame, ev: dict, class_column: str) -> dict:
    """Aggregate metrics of one model on a subset of the test set (one age group), at the model's
    own global threshold and temperature (both from ``ev``, its evaluation on the whole set)."""
    y, prob, z = df["label"].to_numpy().astype(int), df["prob"].to_numpy(), df["logit"].to_numpy()
    m = binary_metrics(y, prob, ev["threshold"])
    keep = ("n", "prevalence", "auroc", "auprc", "threshold", "sensitivity", "specificity", "ppv", "npv")
    out = {k: m[k] for k in keep}
    out["ece_uncalibrated"] = binary_metrics(y, sigmoid(z), 0.5)["ece"]
    out["ece"] = m["ece"]
    t = fit_temperature(z, y)
    out["ece_oracle_temperature"] = binary_metrics(y, sigmoid(z / t), 0.5)["ece"]
    out["in_distribution"], out["seen_in_pretraining"] = ev["in_distribution"], ev["seen_in_pretraining"]
    nf = df[class_column].isin(["pneumonia", "no_finding"]).to_numpy()
    two = len(np.unique(y[nf])) == 2
    out["auroc_vs_no_finding_only"] = float(roc_auc_score(y[nf], z[nf])) if two else float("nan")
    if "sampling_weight" in df:  # case-control: weights undo the sampling of negatives
        w = df["sampling_weight"].to_numpy(dtype=np.float64)
        out["population_prevalence"] = float((w * y).sum() / w.sum())
        out |= values_at_prevalence(m["sensitivity"], m["specificity"], out["population_prevalence"])
    return out


def _subgroups_and_look_alikes(
    source: str, df: pd.DataFrame, flags: pd.DataFrame | None, threshold: float, class_column: str
) -> dict:
    from .evaluate import fora_subgroup_metrics, hard_negative_metrics  # imports torch

    out = {"subgroups": fora_subgroup_metrics(df, threshold) if source == "fora" else {}}
    if flags is not None:  # many findings: only look-alikes with at least 50 negatives in the group
        out["hard_negatives"] = hard_negative_metrics(df, flags, threshold, min_n=50, class_column=class_column)
    return out


def look_alike_flags(source: str, preds: pd.DataFrame, raw_dir: Path) -> pd.DataFrame | None:
    """Other findings of each test image, aligned with ``preds`` (for the grouped analysis)."""
    if source == "fora":
        from .data.fora import finding_flags

        return finding_flags(preds["study_id"], raw_dir)
    return None


def analyse_groups(
    plan: dict, preds: dict[str, pd.DataFrame], evals: dict[str, dict], flags: pd.DataFrame | None = None
) -> dict:
    """The pre-registered statistics separately within each group (FORA: children and adults). A
    group with fewer than ``min_positives`` positives is called off. ``flags``: look-alike findings
    aligned with the predictions' rows."""
    st, lc = plan["statistics"], plan["local_calibration"]
    first = _same_order(preds)
    class_column = plan.get("class_column", "vindr_class")
    groups, verdicts, called_off = {}, {}, []
    for g, spec in plan["groups"].items():
        mask = (first[spec["column"]] == spec["value"]).to_numpy()
        y = first["label"].to_numpy().astype(int)[mask]
        if y.sum() < max(1, plan.get("min_positives", 1)) or y.sum() == len(y):
            called_off.append(g)
            continue
        sub = {k: df[mask].reset_index(drop=True) for k, df in preds.items()}
        scores = {k: df["logit"].to_numpy() for k, df in sub.items()}
        boot = paired_bootstrap(y, scores, st["n_boot"], st["seed"])
        sub_flags = flags[mask].reset_index(drop=True) if flags is not None else None
        models = {}
        for key, df in sub.items():
            m = subset_summary(df, evals[key], class_column)
            m["run"] = plan["models"][key]["run"]
            m["auroc_ci95"] = percentile_ci(boot[key], st["alpha"])
            m |= _subgroups_and_look_alikes(plan["source"], df, sub_flags, evals[key]["threshold"], class_column)
            sim = {"repeats": lc["repeats"], "target_sensitivity": lc["target_sensitivity"], "seed": lc["seed"]}
            m["local_calibration"] = [
                local_calibration_sim(y, df["prob"].to_numpy(), evals[key]["threshold"], n_local=n, **sim)
                for n in lc["n_local"]
            ]
            models[key] = m
        cls = sub[next(iter(sub))][class_column].to_numpy()
        comparisons = _comparisons(plan, y, scores, boot)
        groups[g] = {
            "data": {
                "images": int(len(y)),
                "pneumonia": int(y.sum()),
                "no_finding": int(((cls == "no_finding") & (y == 0)).sum()),
                "other_finding": int(((cls != "no_finding") & (y == 0)).sum()),
            },
            "models": models,
            "comparisons": comparisons,
        }
        verdicts[g] = {name: c["verdict"] for name, c in comparisons.items()}
    if not groups:
        raise RuntimeError(f"Every group was called off ({called_off}); nothing to analyse.")
    y_all = first["label"].to_numpy().astype(int)
    cls_all = first[class_column].to_numpy()
    return {
        "data": {
            "images": int(len(y_all)),
            "pneumonia": int(y_all.sum()),
            "no_finding": int(((cls_all == "no_finding") & (y_all == 0)).sum()),
            "other_finding": int(((cls_all != "no_finding") & (y_all == 0)).sum()),
        },
        "groups": groups,
        "called_off": called_off,
        "decisions": decide_fora(verdicts),
    }


def analyse(
    plan: dict, preds: dict[str, pd.DataFrame], evals: dict[str, dict], flags: pd.DataFrame | None = None
) -> dict:
    """All pre-registered statistics from the models' test predictions (no I/O)."""
    if plan.get("groups"):
        return analyse_groups(plan, preds, evals, flags)
    st, lc = plan["statistics"], plan["local_calibration"]
    y = _same_order(preds)["label"].to_numpy().astype(int)
    scores = {k: df["logit"].to_numpy() for k, df in preds.items()}
    boot = paired_bootstrap(y, scores, st["n_boot"], st["seed"])
    comparisons = _comparisons(plan, y, scores, boot)

    class_column = plan.get("class_column", "vindr_class")  # pneumonia / no_finding / other
    no_finding = next(iter(preds.values()))[class_column].isin(["pneumonia", "no_finding"]).to_numpy()
    models = {}
    for key, df in preds.items():
        m = model_summary(evals[key], df)
        m["run"] = plan["models"][key]["run"]
        m["auroc_paired_bootstrap_ci95"] = percentile_ci(boot[key], st["alpha"])
        m["auroc_vs_no_finding_only"] = float(roc_auc_score(y[no_finding], scores[key][no_finding]))
        sim = {"repeats": lc["repeats"], "target_sensitivity": lc["target_sensitivity"], "seed": lc["seed"]}
        m["local_calibration"] = [
            local_calibration_sim(y, df["prob"].to_numpy(), evals[key]["threshold"], n_local=n, **sim)
            for n in lc["n_local"]
        ]
        models[key] = m

    verdicts = {name: c["verdict"] for name, c in comparisons.items()}
    return {
        "data": {
            "images": int(len(y)),
            "pneumonia": int(y.sum()),
            "no_finding": int((no_finding & (y == 0)).sum()),
            "other_finding": int((~no_finding).sum()),
        },
        "models": models,
        "comparisons": comparisons,
        "decisions": decide(verdicts),
    }


def run_lockbox(
    plan_path: Path,
    runs_dir: Path = RUNS,
    processed_dir: Path = DATA_PROCESSED,
    raw_dir: Path = DATA_RAW,
    out_dir: Path = REPORTS,
    require_clean_git: bool = True,
    resume: bool = False,
) -> dict:
    from .evaluate import evaluate_run

    plan = load_plan(plan_path)
    source, name = plan["source"], plan["name"]
    out_json = out_dir / f"lockbox_{name}.json"
    if out_json.exists():
        raise RuntimeError(f"{out_json} exists: this lock box was already opened. It is opened only once.")
    earlier = [key for key, m in plan["models"].items() if (runs_dir / m["run"] / f"preds_{source}_test.csv").exists()]
    if earlier and not resume:
        raise RuntimeError(
            f"{earlier} already have {source} test predictions, so the box was opened outside `pneumo lockbox` "
            "or an earlier run stopped half-way. If it stopped half-way, rerun with --resume (it is recorded)."
        )
    git = git_state() if require_clean_git else None
    if git and git["dirty"]:
        raise RuntimeError(f"Uncommitted changes in the analysis code or plan: {git['dirty'][:5]}. Commit them first.")
    hashes = check_models(plan, runs_dir)

    opened = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    preds, evals = {}, {}
    for key, m in plan["models"].items():
        run = runs_dir / m["run"]
        evals[key] = evaluate_run(run, sources=(source,), processed_dir=processed_dir, raw_dir=raw_dir,
                                  n_boot=plan["statistics"]["n_boot"])[source]  # fmt: skip
        preds[key] = pd.read_csv(run / f"preds_{source}_test.csv")
    flags = look_alike_flags(source, next(iter(preds.values())), raw_dir) if plan.get("groups") else None
    result = {
        "name": name,
        "plan": str(Path(plan_path).as_posix()),
        "plan_sha256": sha256_file(Path(plan_path)),
        "registered": str(plan.get("registered", "")),
        "opened_utc": opened,
        "git": git,
        "resumed": bool(earlier),
        "model_sha256": hashes,
    } | analyse(plan, preds, evals, flags)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    (out_dir / f"lockbox_{name}.md").write_text(to_markdown(result, plan), encoding="utf-8")
    return result


def _ci(ci) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _grouped_markdown(result: dict, plan: dict) -> str:
    d = result["data"]
    lines = [
        f"# Lock-box test: {plan.get('title', plan['name'])}",
        "",
        f"Pre-registered {result['registered']} ({result['plan']}); opened once on {result['opened_utc']}"
        + (f" at commit {result['git']['commit'][:7]}" if result.get("git") else "")
        + ". Models verified byte-identical to the registered checkpoints.",
        "",
        f"Test set: {d['images']} images, {d['pneumonia']} pneumonia, {d['no_finding']} with no finding, "
        f"{d['other_finding']} with other findings; one image per patient. Case-control: every pneumonia patient "
        "and a random sample of the others, so the test set's own prevalence, PPV and NPV are not the hospital's. "
        "The groups are analysed separately. Aggregate results only.",
    ]
    if result.get("called_off"):
        lines += ["", f"Called off for too few pneumonia cases: {', '.join(result['called_off'])}."]
    for g, res in result["groups"].items():
        gd = res["data"]
        lines += [
            "",
            f"## {plan['groups'][g].get('title', g)}",
            "",
            f"{gd['images']} images: {gd['pneumonia']} pneumonia, {gd['no_finding']} with no finding, "
            f"{gd['other_finding']} with other findings.",
            "",
            "| Model | AUROC [95% CI] | vs no finding only | Sensitivity / specificity at its global threshold | "
            "PPV / NPV at the hospital's prevalence | ECE |",
            "|---|---|---|---|---|---|",
        ]
        for key, m in res["models"].items():
            lo, hi = m["auroc_ci95"]
            ppv = (
                f"{m['ppv_at_population_prevalence']:.3f} / {m['npv_at_population_prevalence']:.3f} "
                f"(prevalence {m['population_prevalence']:.4f})"
                if "ppv_at_population_prevalence" in m
                else ""
            )
            lines.append(
                f"| {key} (`{m['run']}`) | {m['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | "
                f"{m['auroc_vs_no_finding_only']:.3f} | "
                f"{m['sensitivity']:.3f} / {m['specificity']:.3f} (threshold {m['threshold']:.3f}) | {ppv} | "
                f"{m['ece']:.3f} |"
            )
        lines += ["", "| Comparison (a - b) | Question | Difference [95% CI] | Verdict |", "|---|---|---|---|"]
        for name, c in res["comparisons"].items():
            lines.append(
                f"| {name}: {c['a']} - {c['b']} | {c['question']} | {c['auroc_difference']:+.3f} {_ci(c['ci95'])} | "
                f"{c['verdict']} |"
            )
    lines += ["", "## Decisions (rules fixed before opening)", ""]
    lines += [f"- **{r['rule']}**: {r['finding']} {r['action']}" for r in result["decisions"]] or ["- No rule fired."]
    lines += [
        "",
        "## Local calibration with the hospital's own labels (simulated)",
        "",
        "The local samples are drawn from the case-control test set, so they hold more pneumonia cases than a "
        "random sample of the hospital's X-rays would.",
        "",
        "| Group | Model | Local images (pneumonia, median) | Sensitivity before -> after | "
        "Specificity before -> after | ECE before -> after |",
        "|---|---|---|---|---|---|",
    ]
    for g, res in result["groups"].items():
        for key, m in res["models"].items():
            for s in m["local_calibration"]:
                if not s["repeats"]:
                    continue
                lines.append(
                    f"| {g} | {key} | {s['n_local']} ({s['local_positives']['median']:.0f}) | "
                    f"{s['sens_before']['median']:.2f} -> {s['sens_after']['median']:.2f} "
                    f"({s['sens_after']['p2_5']:.2f}-{s['sens_after']['p97_5']:.2f}) | "
                    f"{s['spec_before']['median']:.2f} -> {s['spec_after']['median']:.2f} | "
                    f"{s['ece_before']['median']:.3f} -> {s['ece_after']['median']:.3f} |"
                )
    return "\n".join(lines) + "\n"


def to_markdown(result: dict, plan: dict) -> str:
    if "groups" in result:
        return _grouped_markdown(result, plan)
    d = result["data"]
    lines = [
        f"# Lock-box test: {plan.get('title', plan['name'])}",
        "",
        f"Pre-registered {result['registered']} ({result['plan']}); opened once on {result['opened_utc']}"
        + (f" at commit {result['git']['commit'][:7]}" if result.get("git") else "")
        + ". Models verified byte-identical to the registered checkpoints.",
        "",
        f"Test set: {d['images']} images, {d['pneumonia']} pneumonia, {d['no_finding']} with no finding, "
        f"{d['other_finding']} with other findings. Aggregate results only.",
        "",
        "## Models",
        "",
        "| Model | AUROC [95% CI] | vs no finding only | Sensitivity / specificity at its global threshold | ECE |",
        "|---|---|---|---|---|",
    ]
    for key, m in result["models"].items():
        lo, hi = m["auroc_ci95"]
        lines.append(
            f"| {key} (`{m['run']}`) | {m['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | {m['auroc_vs_no_finding_only']:.3f} | "
            f"{m['sensitivity']:.3f} / {m['specificity']:.3f} (threshold {m['threshold']:.3f}) | {m['ece']:.3f} |"
        )
    lines += ["", "## Pre-registered comparisons (paired AUROC difference, a - b)", "",
              "| Comparison | Question | Difference [95% CI] | Verdict |", "|---|---|---|---|"]  # fmt: skip
    for name, c in result["comparisons"].items():
        lines.append(
            f"| {name}: {c['a']} - {c['b']} | {c['question']} | {c['auroc_difference']:+.3f} {_ci(c['ci95'])} | "
            f"{c['verdict']} |"
        )
    lines += ["", "## Decisions (rules fixed before opening)", ""]
    lines += [f"- **{r['rule']}**: {r['finding']} {r['action']}" for r in result["decisions"]] or ["- No rule fired."]
    lines += [
        "",
        "## Local calibration with the hospital's own labels (simulated)",
        "",
        "| Model | Local images | Sensitivity before -> after | Specificity before -> after | ECE before -> after |",
        "|---|---|---|---|---|",
    ]
    for key, m in result["models"].items():
        for s in m["local_calibration"]:
            if not s["repeats"]:
                continue
            lines.append(
                f"| {key} | {s['n_local']} | {s['sens_before']['median']:.2f} -> {s['sens_after']['median']:.2f} "
                f"({s['sens_after']['p2_5']:.2f}-{s['sens_after']['p97_5']:.2f}) | "
                f"{s['spec_before']['median']:.2f} -> {s['spec_after']['median']:.2f} | "
                f"{s['ece_before']['median']:.3f} -> {s['ece_after']['median']:.3f} |"
            )
    return "\n".join(lines) + "\n"
