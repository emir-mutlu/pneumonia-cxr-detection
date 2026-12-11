"""Evaluate a trained run on the held-out test split of every source.

For each source we report threshold-free metrics (AUROC, AUPRC), metrics at the operating
point chosen on the *training sources'* validation data (so external results show the
real cost of a threshold that was not tuned for the new hospital), patient-clustered
bootstrap 95 % CIs, and calibration before / after temperature scaling. On RSNA, VinDr-PCXR,
CheXpert and VinDr-CXR we add subgroup results (sex, age, view position or X-ray system) and
the positives against strictly normal images only.

VinDr-CXR, PadChest and FORA are hold-outs (``paths.HOLDOUT_SOURCES``): only ``pneumo lockbox``
evaluates on them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data.chexpert import finding_flags
from .data.dataset import make_dataset
from .data.fora import finding_flags as fora_finding_flags
from .data.padchest import finding_flags as padchest_finding_flags
from .data.vindr_cxr import finding_flags as vindr_cxr_finding_flags
from .metrics import binary_metrics, bootstrap_ci, sigmoid
from .models import PRETRAINING_SOURCES
from .paths import DATA_PROCESSED, DATA_RAW, SOURCES, meta_path
from .train import _loader, get_device, load_checkpoint, predict_logits, training_sources


def _age_group(age: int) -> str:
    if age < 0 or age > 110:
        return "unknown"
    if age < 40:
        return "<40"
    if age < 60:
        return "40-59"
    return "60+"


def subgroup_metrics(df: pd.DataFrame, threshold: float) -> dict[str, dict]:
    out: dict[str, dict] = {}
    groupings = {
        "sex": df["sex"],
        "age": df["age"].map(_age_group),
        "view": df["view"],
    }
    for name, key in groupings.items():
        for value, g in df.groupby(key):
            if value == "unknown" or g["label"].nunique() < 2 or len(g) < 50:
                continue
            m = binary_metrics(g["label"].to_numpy(), g["prob"].to_numpy(), threshold)
            out[f"{name}={value}"] = {k: m[k] for k in ("n", "prevalence", "auroc", "sensitivity", "specificity")}
    strict = df[df["rsna_class"].isin(["Lung Opacity", "Normal"])]
    m = binary_metrics(strict["label"].to_numpy(), strict["prob"].to_numpy(), threshold)
    out["lung_opacity_vs_normal_only"] = {k: m[k] for k in ("n", "prevalence", "auroc", "sensitivity", "specificity")}
    return out


def _child_age_group(age: float) -> str:
    if age < 0:
        return "unknown"
    if age < 1:
        return "<1y"
    return "1-4y" if age < 5 else "5-9y"


def _fora_age_band(age: float) -> str:
    """FORA covers newborns to older adults: three bands for children, three for adults."""
    if not np.isfinite(age) or age < 0:
        return "unknown"
    for limit, band in ((2, "<2y"), (6, "2-5y"), (18, "6-17y"), (40, "18-39"), (65, "40-64")):
        if age < limit:
            return band
    return "65+"


def vindr_subgroup_metrics(
    df: pd.DataFrame,
    threshold: float,
    age_group=_child_age_group,
    class_column: str = "vindr_class",
    extra: tuple[str, ...] = (),
) -> dict[str, dict]:
    """VinDr-PCXR / VinDr-CXR / PadChest / FORA: sex, age band (children: Kermany covers 1-5 y; adults:
    pass ``age_group=_age_group``), X-ray system (pixel polarity, a proxy for the device where
    manufacturer tags are removed; the manufacturer when it is kept), the ``extra`` columns and
    pneumonia vs 'No finding' only.

    Subgroups need at least 10 positives and 10 negatives; smaller ones give meaningless AUROCs.
    """
    keys = ("n", "prevalence", "auroc", "sensitivity", "specificity")

    def summary(g: pd.DataFrame) -> dict:
        m = binary_metrics(g["label"].to_numpy(), g["prob"].to_numpy(), threshold)
        return {**{k: m[k] for k in keys}, "n_positive": int(g["label"].sum())}

    out: dict[str, dict] = {}
    groupings = {"sex": df["sex"], "age": df["age"].map(age_group)}
    if "photometric" in df:
        groupings["system"] = df["photometric"]
    if "manufacturer" in df:
        groupings["manufacturer"] = df["manufacturer"].astype("string").fillna("unknown").replace("", "unknown")
    for col in extra:
        groupings[col] = df[col].astype("string").fillna("unknown").replace("", "unknown")
    for name, key in groupings.items():
        for value, g in df.groupby(key):
            n_pos = int(g["label"].sum())
            if value == "unknown" or min(n_pos, len(g) - n_pos) < 10:
                continue
            out[f"{name}={value}"] = summary(g)
    out["pneumonia_vs_no_finding_only"] = summary(df[df[class_column].isin(["pneumonia", "no_finding"])])
    return out


def fora_subgroup_metrics(df: pd.DataFrame, threshold: float) -> dict[str, dict]:
    """FORA: sex, age band, scanner manufacturer, age group, view (PA / AP / frontal of unknown
    projection), anatomy (chest / chest-abdomen), modality (CR / DX), processing state and black area
    (large: more than 40 % of the cached image black; added before opening, descriptive only)."""
    extra = ("age_group", "view", "anatomy", "modality", "processing_state", "black_area")
    return vindr_subgroup_metrics(df, threshold, age_group=_fora_age_band, class_column="fora_class", extra=extra)


def chexpert_subgroup_metrics(df: pd.DataFrame, threshold: float) -> dict[str, dict]:
    """CheXpert: sex, adult age band, AP/PA view and pneumonia vs 'No Finding' only (>= 10 per class)."""
    keys = ("n", "prevalence", "auroc", "sensitivity", "specificity")

    def summary(g: pd.DataFrame) -> dict:
        m = binary_metrics(g["label"].to_numpy(), g["prob"].to_numpy(), threshold)
        return {**{k: m[k] for k in keys}, "n_positive": int(g["label"].sum())}

    out: dict[str, dict] = {}
    for name, key in {"sex": df["sex"], "age": df["age"].map(_age_group), "view": df["view"]}.items():
        for value, g in df.groupby(key):
            n_pos = int(g["label"].sum())
            if value in ("unknown", "Unknown") or min(n_pos, len(g) - n_pos) < 10:
                continue
            out[f"{name}={value}"] = summary(g)
    out["pneumonia_vs_no_finding_only"] = summary(df[df["chexpert_class"].isin(["pneumonia", "no_finding"])])
    return out


def hard_negative_metrics(
    df: pd.DataFrame, findings: pd.DataFrame, threshold: float, min_n: int = 20, class_column: str = "chexpert_class"
) -> dict[str, dict]:
    """Pneumonia against the negatives that carry each other finding (CheXpert, VinDr-CXR): AUROC
    and the share of those negatives flagged at the threshold. Shows which look-alikes cause the
    errors."""
    y, p = df["label"].to_numpy(), df["prob"].to_numpy()
    groups = {f: (y == 0) & (findings[f].to_numpy() == 1) for f in findings.columns}
    groups["No Finding"] = (y == 0) & (df[class_column].to_numpy() == "no_finding")
    out: dict[str, dict] = {}
    for name, neg in groups.items():
        if neg.sum() < min_n or (y == 1).sum() < min_n:
            continue
        keep = (y == 1) | neg
        m = binary_metrics(y[keep], p[keep], threshold)
        out[name] = {"n": int(neg.sum()), "auroc": m["auroc"], "flagged": 1.0 - m["specificity"]}
    return dict(sorted(out.items(), key=lambda kv: kv[1]["auroc"]))


def evaluate_run(
    run_dir: Path,
    sources: tuple[str, ...] = SOURCES,
    split: str = "test",
    processed_dir: Path = DATA_PROCESSED,
    n_boot: int = 1000,
    raw_dir: Path = DATA_RAW,
) -> dict[str, dict]:
    run_dir = Path(run_dir)
    device = get_device()
    model, ckpt = load_checkpoint(run_dir, device)
    cfg = ckpt["config"]
    temperature, threshold = ckpt["temperature"], ckpt["threshold"]
    learnt_from = training_sources(cfg, run_dir.parent)  # with init_from, also the base run's sources
    results = {}
    for source in sources:
        if not meta_path(source, processed_dir).exists():
            print(f"[{run_dir.name}] {source}: not prepared, skipped (run `pneumo prepare {source}`)")
            continue
        ds = make_dataset(source, split, False, cfg["img_size"], processed_dir)
        logits = predict_logits(model, _loader(ds, 64, False, 2), device)
        y = ds.labels.astype(int)
        p_raw, p_cal = sigmoid(logits), sigmoid(logits / temperature)

        preds = ds.meta.copy()
        preds["logit"], preds["prob"] = logits, p_cal
        preds.to_csv(run_dir / f"preds_{source}_{split}.csv", index=False)

        # A training site uses its own validation threshold (when the run stored one); any other
        # site gets the global threshold, as a new hospital would before local validation.
        site = ckpt.get("site_thresholds", {})
        thr = site.get(source, threshold)
        metrics = binary_metrics(y, p_cal, thr)
        metrics["threshold_kind"] = "site" if source in site else "global"
        if source in site:
            g = binary_metrics(y, p_cal, threshold)
            metrics["at_global_threshold"] = {k: g[k] for k in ("threshold", "sensitivity", "specificity")}
        metrics["ece_uncalibrated"] = binary_metrics(y, p_raw, 0.5)["ece"]
        metrics["in_distribution"] = source in learnt_from
        # e.g. CXR-pretrained DenseNet on CheXpert: never fine-tuned there, but not an external test either
        metrics["seen_in_pretraining"] = bool(cfg.get("pretrained", True)) and source in PRETRAINING_SOURCES.get(
            cfg["arch"], ()
        )
        metrics["ci95"] = bootstrap_ci(y, p_cal, thr, n_boot=n_boot, groups=preds["patient_id"].to_numpy())
        if source == "rsna":
            metrics["subgroups"] = subgroup_metrics(preds, thr)
        elif source == "vindr_pcxr":
            metrics["subgroups"] = vindr_subgroup_metrics(preds, thr)
        elif source == "chexpert":
            metrics["subgroups"] = chexpert_subgroup_metrics(preds, thr)
            flags = finding_flags(preds["image_id"], raw_dir)
            if flags is not None:
                metrics["hard_negatives"] = hard_negative_metrics(preds, flags, thr)
        elif source == "vindr_cxr":
            metrics["subgroups"] = vindr_subgroup_metrics(preds, thr, age_group=_age_group)
            flags = vindr_cxr_finding_flags(preds["image_id"], raw_dir)
            if flags is not None:
                metrics["hard_negatives"] = hard_negative_metrics(preds, flags, thr, class_column="vindr_class")
        elif source == "padchest":
            metrics["subgroups"] = vindr_subgroup_metrics(
                preds, thr, age_group=_age_group, class_column="padchest_class"
            )
            flags = padchest_finding_flags(preds["image_id"], raw_dir)
            if flags is not None:  # many labels: only look-alikes with at least 50 negatives
                metrics["hard_negatives"] = hard_negative_metrics(
                    preds, flags, thr, min_n=50, class_column="padchest_class"
                )
        elif source == "fora":  # children and adults together; the lock box analyses them separately
            metrics["subgroups"] = fora_subgroup_metrics(preds, thr)
            flags = fora_finding_flags(preds["study_id"], raw_dir)
            if flags is not None:
                metrics["hard_negatives"] = hard_negative_metrics(
                    preds, flags, thr, min_n=50, class_column="fora_class"
                )
        results[source] = metrics
        (run_dir / f"eval_{source}_{split}.json").write_text(json.dumps(metrics, indent=2))
        tag = (
            "in-distribution"
            if metrics["in_distribution"]
            else ("seen in pre-training" if metrics["seen_in_pretraining"] else "EXTERNAL")
        )
        lo, hi = metrics["ci95"]["auroc"]
        print(
            f"[{run_dir.name}] {source:8s} ({tag}): AUROC {metrics['auroc']:.4f} [{lo:.4f}-{hi:.4f}] "
            f"sens {metrics['sensitivity']:.3f} spec {metrics['specificity']:.3f} "
            f"acc {metrics['accuracy']:.3f} ECE {metrics['ece_uncalibrated']:.3f}->{metrics['ece']:.3f}"
        )
    torch.cuda.empty_cache()
    return results
