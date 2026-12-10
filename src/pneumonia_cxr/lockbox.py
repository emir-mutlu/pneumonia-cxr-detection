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
3. computes the pre-registered statistics and applies the decision rules (:func:`decide`);
4. writes aggregate results only to ``reports/lockbox_<name>.json`` and ``.md``.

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


def analyse(plan: dict, preds: dict[str, pd.DataFrame], evals: dict[str, dict]) -> dict:
    """All pre-registered statistics from the models' test predictions (no I/O)."""
    st, lc = plan["statistics"], plan["local_calibration"]
    ids = next(iter(preds.values()))["image_id"].to_numpy()
    for key, df in preds.items():
        if not np.array_equal(df["image_id"].to_numpy(), ids):
            raise ValueError(f"{key}: predictions are not in the same image order as the other models")
    y = next(iter(preds.values()))["label"].to_numpy().astype(int)
    scores = {k: df["logit"].to_numpy() for k, df in preds.items()}
    boot = paired_bootstrap(y, scores, st["n_boot"], st["seed"])

    comparisons = {}
    for name, cmp in plan["comparisons"].items():
        diff = boot[cmp["a"]] - boot[cmp["b"]]
        point = roc_auc_score(y, scores[cmp["a"]]) - roc_auc_score(y, scores[cmp["b"]])
        ci = percentile_ci(diff, st["alpha"])
        comparisons[name] = {
            "a": cmp["a"], "b": cmp["b"], "question": cmp.get("question", ""),
            "auroc_difference": float(point), "ci95": ci, "verdict": verdict(ci),
        }  # fmt: skip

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
    result = {
        "name": name,
        "plan": str(Path(plan_path).as_posix()),
        "plan_sha256": sha256_file(Path(plan_path)),
        "registered": str(plan.get("registered", "")),
        "opened_utc": opened,
        "git": git,
        "resumed": bool(earlier),
        "model_sha256": hashes,
    } | analyse(plan, preds, evals)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    (out_dir / f"lockbox_{name}.md").write_text(to_markdown(result, plan), encoding="utf-8")
    return result


def _ci(ci) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def to_markdown(result: dict, plan: dict) -> str:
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
