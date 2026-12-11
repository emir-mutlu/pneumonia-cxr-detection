"""Pre-registered paired comparison of a newly trained candidate with a frozen model.

``pneumo compare configs/compare/<name>.yaml`` applies a plan that was written and committed
before the candidate was trained (``docs/preregistration_<name>.md``):

1. the candidate's saved config must equal the registered config file, the comparator's
   checkpoint must have the registered SHA-256, and the candidate must not have been scored on a
   hold-out (``paths.HOLDOUT_SOURCES``);
2. both runs' test predictions (written by ``pneumo evaluate``) are paired image by image;
3. per test set, a patient-clustered paired bootstrap gives AUROC(candidate) - AUROC(comparator)
   with a 95 % CI and a verdict (:func:`lockbox.verdict`);
4. the registered accuracy rule is applied, and aggregate results only are written to
   ``reports/compare_<name>.json`` and ``.md``.

Unlike a lock box, these test sets have been used for earlier decisions, so the result is a
pre-registered comparison on known test sets, not a fresh external test.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from .config import TrainConfig
from .lockbox import git_state, percentile_ci, sha256_file, verdict
from .paths import HOLDOUT_SOURCES, REPORTS, ROOT, RUNS

RULES = ("better_somewhere_worse_nowhere_clean",)


def load_plan(path: Path) -> dict:
    plan = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "candidate", "comparator", "test_sources", "statistics", "rule"):
        if key not in plan:
            raise ValueError(f"{path}: the plan has no '{key}'")
    held_out = sorted(set(plan["test_sources"]) & set(HOLDOUT_SOURCES))
    if held_out:
        raise ValueError(f"{held_out} are hold-out test sets; only `pneumo lockbox` may score them")
    if plan["rule"] not in RULES:
        raise ValueError(f"unknown rule {plan['rule']!r}; known rules: {RULES}")
    return plan


def paired_cluster_bootstrap(
    y: np.ndarray, scores: dict[str, np.ndarray], groups: np.ndarray, n_boot: int, seed: int
) -> dict[str, np.ndarray]:
    """AUROC of every model on the same resamples of patients: a drawn patient brings all of their
    images, which respects the correlation between them. Resamples with one class are redrawn.
    Returns {model: array of n_boot AUROCs}; paired differences are taken between these arrays."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    scores = {k: np.asarray(s, dtype=np.float64) for k, s in scores.items()}
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    out: dict[str, list[float]] = {k: [] for k in scores}
    while len(next(iter(out.values()))) < n_boot:
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        if y[idx].min() == y[idx].max():
            continue
        for k, s in scores.items():
            out[k].append(roc_auc_score(y[idx], s[idx]))
    return {k: np.asarray(v) for k, v in out.items()}


def accuracy_rule(verdicts: dict[str, str], seen_in_pretraining: dict[str, bool]) -> dict:
    """Rule A: better on at least one test set, worse on none, and better on at least one test set
    whose images the candidate's backbone did not see during pre-training."""
    better = [s for s, v in verdicts.items() if v == "better"]
    worse = [s for s, v in verdicts.items() if v == "worse"]
    clean_better = [s for s in better if not seen_in_pretraining[s]]
    return {"better": better, "worse": worse, "clean_better": clean_better, "passed": bool(clean_better) and not worse}


def load_preds(run_dir: Path, source: str) -> pd.DataFrame:
    path = Path(run_dir) / f"preds_{source}_test.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `pneumo evaluate {run_dir}` first")
    return pd.read_csv(path, usecols=["idx", "patient_id", "label", "prob"], dtype={"patient_id": str})


def compare_pair(a: pd.DataFrame, b: pd.DataFrame, n_boot: int, seed: int, alpha: float = 0.05) -> dict:
    """Paired AUROC difference a - b on the images both runs scored (they must be the same images)."""
    m = a.merge(b, on="idx", suffixes=("_a", "_b"), validate="one_to_one")
    if not len(m) == len(a) == len(b):
        raise ValueError("the two runs were scored on different images")
    if not (m["label_a"] == m["label_b"]).all() or not (m["patient_id_a"] == m["patient_id_b"]).all():
        raise ValueError("labels or patient ids differ between the two runs' predictions")
    y, pa, pb = m["label_a"].to_numpy(), m["prob_a"].to_numpy(), m["prob_b"].to_numpy()
    boot = paired_cluster_bootstrap(y, {"a": pa, "b": pb}, m["patient_id_a"].to_numpy(), n_boot, seed)
    auroc_a, auroc_b = float(roc_auc_score(y, pa)), float(roc_auc_score(y, pb))
    ci = percentile_ci(boot["a"] - boot["b"], alpha)
    return {
        "n": len(m),
        "n_positive": int(y.sum()),
        "n_patients": int(m["patient_id_a"].nunique()),
        "auroc_a": auroc_a,
        "auroc_a_ci95": percentile_ci(boot["a"], alpha),
        "auroc_b": auroc_b,
        "auroc_b_ci95": percentile_ci(boot["b"], alpha),
        "diff": auroc_a - auroc_b,
        "diff_ci95": ci,
        "verdict": verdict(ci),
    }


def check_candidate(plan: dict, runs_dir: Path = RUNS, root: Path = ROOT) -> str:
    """The candidate was trained with the registered config and never scored on a hold-out.
    Returns its checkpoint's SHA-256."""
    cand = plan["candidate"]
    run_dir = runs_dir / cand["run"]
    registered = TrainConfig.from_yaml(root / cand["config"]).to_dict()
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if saved != registered:
        keys = sorted(k for k in set(saved) | set(registered) if saved.get(k) != registered.get(k))
        raise RuntimeError(f"{cand['run']} was not trained with the registered {cand['config']}; differs in {keys}")
    scored = sorted(p.name for h in HOLDOUT_SOURCES for p in run_dir.glob(f"*_{h}_*"))
    if scored:
        raise RuntimeError(f"{cand['run']} was scored on a hold-out ({scored}); the plan forbids it")
    return sha256_file(run_dir / "model.pt")


def run_compare(plan_path: Path, runs_dir: Path = RUNS, reports_dir: Path = REPORTS, root: Path = ROOT) -> dict:
    plan = load_plan(plan_path)
    cand_run, comp = plan["candidate"]["run"], plan["comparator"]
    cand_sha = check_candidate(plan, runs_dir, root)
    comp_sha = sha256_file(runs_dir / comp["run"] / "model.pt")
    if comp_sha != comp["sha256"]:
        raise RuntimeError(f"{comp['run']}: SHA-256 {comp_sha} differs from the registered {comp['sha256']}")

    st = plan["statistics"]
    sites = {}
    for source, info in plan["test_sources"].items():
        a, b = load_preds(runs_dir / cand_run, source), load_preds(runs_dir / comp["run"], source)
        sites[source] = {**info, **compare_pair(a, b, st["n_boot"], st["seed"], st["alpha"])}
    rule = accuracy_rule(
        {s: r["verdict"] for s, r in sites.items()}, {s: bool(r["seen_in_pretraining"]) for s, r in sites.items()}
    )

    names = {"candidate": cand_run, "comparator": comp["run"]}
    descriptive = []
    for d in plan.get("descriptive", []):
        a_run, b_run = names.get(d["a"], d["a"]), names.get(d["b"], d["b"])
        per_site = {
            s: compare_pair(load_preds(runs_dir / a_run, s), load_preds(runs_dir / b_run, s), st["n_boot"], st["seed"])
            for s in plan["test_sources"]
        }
        descriptive.append({"a": a_run, "b": b_run, "note": d.get("note", ""), "sites": per_site})

    try:
        git = git_state(root, ("src", "configs", "docs"))
    except Exception:  # noqa: BLE001 - not a git checkout (tests)
        git = {"commit": None, "dirty": None}
    result = {
        "name": plan["name"],
        "title": plan.get("title", plan["name"]),
        "registered": plan.get("registered"),
        "analysed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git,
        "plan_sha256": sha256_file(Path(plan_path)),
        "candidate": {"run": cand_run, "sha256": cand_sha, "config": plan["candidate"]["config"]},
        "comparator": {"run": comp["run"], "sha256": comp_sha},
        "statistics": st,
        "sites": sites,
        "rule": {"name": plan["rule"], **rule},
        "descriptive": descriptive,
        "browser_gates": plan.get("browser_gates"),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"compare_{plan['name']}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (reports_dir / f"compare_{plan['name']}.md").write_text(to_markdown(result), encoding="utf-8")
    return result


def _ci(ci, signed: bool = False) -> str:
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"[{f.format(ci[0])}, {f.format(ci[1])}]"


def to_markdown(r: dict) -> str:
    st, rule = r["statistics"], r["rule"]
    commit = (r["git"].get("commit") or "unknown")[:7]
    lines = [
        f"# Pre-registered comparison: {r['title']}",
        "",
        f"Plan `{r['name']}`, registered {r['registered']}; analysed {r['analysed_utc']} at commit {commit}. "
        f"Candidate `{r['candidate']['run']}` (SHA-256 {r['candidate']['sha256'][:12]}, trained with the "
        f"registered `{r['candidate']['config']}`) against `{r['comparator']['run']}` (SHA-256 "
        f"{r['comparator']['sha256'][:12]}, as registered). Patient-clustered paired bootstrap, "
        f"{st['n_boot']} resamples, seed {st['seed']}, percentile 95 % CI.",
        "",
        "| Test set | Role | Images (positives) | Candidate AUROC | Comparator AUROC | Difference [95% CI] | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, x in r["sites"].items():
        mark = " §" if x["seen_in_pretraining"] else ""
        lines.append(
            f"| {s}{mark} | {x['role']} | {x['n']} ({x['n_positive']}) | {x['auroc_a']:.3f} {_ci(x['auroc_a_ci95'])} "
            f"| {x['auroc_b']:.3f} {_ci(x['auroc_b_ci95'])} | {x['diff']:+.3f} {_ci(x['diff_ci95'], True)} "
            f"| {x['verdict']} |"
        )
    outcome = "passed" if rule["passed"] else "not passed"
    lines += [
        "",
        "§ The candidate's backbone saw these images, without labels, during its self-supervised pre-training.",
        "",
        f"**Rule A** (better on at least one test set, worse on none, and better on at least one test set "
        f"the backbone did not see in pre-training): **{outcome}**. Better: {', '.join(rule['better']) or 'none'}; "
        f"worse: {', '.join(rule['worse']) or 'none'}; better on unseen test sets: "
        f"{', '.join(rule['clean_better']) or 'none'}.",
    ]
    for d in r["descriptive"]:
        lines += ["", f"Descriptive (no rule): `{d['a']}` − `{d['b']}`. {d['note']}", ""]
        lines += ["| Test set | a | b | Difference [95 % CI] |", "|---|---|---|---|"]
        for s, x in d["sites"].items():
            lines.append(
                f"| {s} | {x['auroc_a']:.3f} | {x['auroc_b']:.3f} | {x['diff']:+.3f} {_ci(x['diff_ci95'], True)} |"
            )
    return "\n".join(lines) + "\n"
