"""Aggregate every evaluated run into ``reports/results.md``, ``reports/results.json`` and figures."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from .metrics import sigmoid
from .paths import PUBLIC_SOURCES, REPORTS, RUNS, SOURCES

# Validated categorical palette (fixed order) and recessive chart chrome, light surface.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ_BLUE = ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

ARCH_NAMES = {
    "simple_cnn": "Simple CNN (scratch)",
    "resnet50.a1_in1k": "ResNet-50 (ImageNet)",
    "efficientnet_b0.ra_in1k": "EfficientNet-B0 (ImageNet)",
    "xrv_densenet121": "DenseNet-121 (CXR-pretrained)",
    "convnext_tiny.fb_in22k_ft_in1k": "ConvNeXt-T (ImageNet-22k)",
}
SOURCE_NAMES = {
    "kermany": "Kermany (pediatric)",
    "rsna": "RSNA (adult)",
    "vindr_pcxr": "VinDr-PCXR (pediatric, Vietnam)",
    "chexpert": "CheXpert (adult, Stanford)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "text.color": INK,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "lines.linewidth": 2.0,
            "savefig.facecolor": SURFACE,
        }
    )


SHORT_SOURCE = {"kermany": "Kermany", "rsna": "RSNA", "vindr_pcxr": "VinDr-PCXR", "chexpert": "CheXpert"}


def model_label(cfg: dict) -> str:
    arch = ARCH_NAMES.get(cfg["arch"], cfg["arch"])
    sources = "+".join(SHORT_SOURCE.get(s, s) for s in cfg["sources"])
    suffix = " · strong aug, balanced" if recipe(cfg) == "generalisation" else ""
    suffix += f" · {extra_data(cfg)}" if extra_data(cfg) else ""
    return f"{arch} · trained on {sources}{suffix}"


def extra_data(cfg: dict) -> str:
    if not cfg.get("hard_negatives"):
        return ""
    return "+ look-alike negatives" + (", same class ratio" if cfg.get("keep_class_ratio") else "")


def wrap_label(label: str, width: int = 75) -> str:
    """Move a long label's last ' · ' part to a second line, so one long run name does not
    squeeze every plot that lists models on its axis."""
    head, sep, tail = label.rpartition(" · ")
    return f"{head}\n{tail}" if sep and len(label) > width else label


def collect_runs(runs_dir: Path = RUNS) -> list[dict]:
    runs = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if (p / "train_summary.json").exists()):
        summary = json.loads((run_dir / "train_summary.json").read_text())
        evals = {
            src: json.loads((run_dir / f"eval_{src}_test.json").read_text())
            for src in SOURCES
            if (run_dir / f"eval_{src}_test.json").exists()
        }
        loc_file = run_dir / "localisation_rsna_test.json"
        runs.append(
            {
                "name": run_dir.name,
                "dir": run_dir,
                "config": summary["config"],
                "label": model_label(summary["config"]),
                "summary": summary,
                "eval": evals,
                "localisation": json.loads(loc_file.read_text()) if loc_file.exists() else None,
            }
        )
    return sorted(runs, key=_run_order)


def _run_order(run: dict) -> tuple:
    """Single-source runs first (Kermany, then RSNA), then two-, then three-source; within, by
    architecture, source combination and recipe (released before generalisation)."""
    sources = run["config"]["sources"]
    group = len(sources) if len(sources) > 1 else (0 if sources == ["kermany"] else 1)
    archs = list(ARCH_NAMES)
    arch = archs.index(run["config"]["arch"]) if run["config"]["arch"] in archs else len(archs)
    combo = tuple(SOURCES.index(s) if s in SOURCES else len(SOURCES) for s in sources)
    return group, arch, combo, recipe(run["config"]) != "released", run["name"]


def train_desc(cfg: dict) -> str:
    desc = " + ".join(cfg["sources"])
    desc += " (strong aug, balanced)" if recipe(cfg) == "generalisation" else ""
    return desc + (f" ({extra_data(cfg)})" if extra_data(cfg) else "")


def _site_mark(m: dict) -> str:
    return " ‡" if m.get("threshold_kind") == "site" else ""


def _test_mark(m: dict) -> str:
    """† external test; § the backbone's pre-training saw this dataset, so not external either."""
    if m.get("seen_in_pretraining"):
        return " §"
    return "" if m["in_distribution"] else " †"


def _aucs(sub: dict, *keys: str) -> str:
    return " / ".join(f"{sub[k]['auroc']:.3f}" if k in sub else "–" for k in keys)


def _fmt_ci(m: dict, key: str) -> str:
    lo, hi = m["ci95"][key]
    return f"{m[key]:.3f} ({lo:.3f}–{hi:.3f})"


def results_table(runs: list[dict]) -> str:
    lines = [
        "| Model | Train data | Params | Kermany test AUROC (95% CI) | Sens / Spec | RSNA test AUROC (95% CI) | Sens / Spec |",
        "|---|---|---:|---|---|---|---|",
    ]
    for r in runs:
        cells = [ARCH_NAMES.get(r["config"]["arch"], r["config"]["arch"]), train_desc(r["config"]),
                 f"{r['summary']['n_params'] / 1e6:.1f}M"]  # fmt: skip
        for src in ("kermany", "rsna"):
            m = r["eval"].get(src)
            if m is None:
                cells += ["–", "–"]
                continue
            cells += [
                _fmt_ci(m, "auroc") + _test_mark(m),
                f"{m['sensitivity']:.3f} / {m['specificity']:.3f}{_site_mark(m)}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "† external test set: hospital / population never seen in training; threshold transferred from the training data's validation split. "
        "‡ operating point = that hospital's own validation threshold (runs that store per-site thresholds); "
        "otherwise the run's single global threshold."
    )
    return "\n".join(lines)


def third_site_table(runs: list[dict], src: str = "vindr_pcxr") -> str:
    """VinDr-PCXR per model, with the clinically relevant splits and the X-ray system groups
    (MONOCHROME1 = the main system, 96 % of images; MONOCHROME2 = other systems)."""
    lines = [
        "| Model | Train data | AUROC (95% CI) | Sens / Spec | Pneumonia vs no finding only | AUROC <1 y / 1–4 y "
        "| AUROC main / other X-ray systems | Other systems: Sens / Spec |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        m = r["eval"].get(src)
        if m is None:
            continue
        sub = m.get("subgroups", {})
        strict = sub.get("pneumonia_vs_no_finding_only")
        other = sub.get("system=MONOCHROME2")
        lines.append(
            f"| {ARCH_NAMES.get(r['config']['arch'], r['config']['arch'])} | {train_desc(r['config'])} | "
            f"{_fmt_ci(m, 'auroc')}{_test_mark(m)} | {m['sensitivity']:.3f} / {m['specificity']:.3f}{_site_mark(m)} | "
            f"{strict['auroc'] if strict else float('nan'):.3f} | {_aucs(sub, 'age=<1y', 'age=1-4y')} | "
            f"{_aucs(sub, 'system=MONOCHROME1', 'system=MONOCHROME2')} | "
            + (f"{other['sensitivity']:.2f} / {other['specificity']:.2f} |" if other else "– |")
        )
    return "\n".join(lines)


def chexpert_table(runs: list[dict], src: str = "chexpert") -> str:
    """CheXpert per model: subgroups by view (AP = mostly bedside, sicker patients), age and the
    pneumonia-vs-'No Finding' split, which drops the look-alike findings from the negatives."""
    lines = [
        "| Model | Train data | AUROC (95% CI) | Sens / Spec | Pneumonia vs no finding only | AUROC AP / PA "
        "| AUROC age <40 / 40–59 / 60+ |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        m = r["eval"].get(src)
        if m is None:
            continue
        sub = m.get("subgroups", {})
        strict = sub.get("pneumonia_vs_no_finding_only")
        lines.append(
            f"| {ARCH_NAMES.get(r['config']['arch'], r['config']['arch'])} | {train_desc(r['config'])} | "
            f"{_fmt_ci(m, 'auroc')}{_test_mark(m)} | {m['sensitivity']:.3f} / {m['specificity']:.3f}{_site_mark(m)} | "
            f"{strict['auroc'] if strict else float('nan'):.3f} | {_aucs(sub, 'view=AP', 'view=PA')} | "
            f"{_aucs(sub, 'age=<40', 'age=40-59', 'age=60+')} |"
        )
    return "\n".join(lines)


def hard_negative_table(runs: list[dict], src: str = "chexpert") -> str:
    """Pneumonia against each group of negatives (one column per run): which look-alikes the
    models confuse with it. Rows ordered by the first run, hardest first."""
    shown = [r for r in runs if "hard_negatives" in r["eval"].get(src, {})]
    if not shown:
        return ""
    lines = [
        "| Negatives with | n | " + " | ".join(f"{train_desc(r['config'])}: AUROC / flagged" for r in shown) + " |",
        "|---|---:|" + "---|" * len(shown),
    ]
    for name, first in shown[0]["eval"][src]["hard_negatives"].items():
        cells = []
        for r in shown:
            h = r["eval"][src]["hard_negatives"].get(name)
            cells.append(f"{h['auroc']:.3f} / {h['flagged'] * 100:.0f} %" if h else "–")
        lines.append(f"| {name} | {first['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def recipe(cfg: dict) -> str:
    """'released' = mild augmentation, size-proportional sampling; 'generalisation' = strong + balanced."""
    strong = cfg.get("augment", "standard") == "strong" and cfg.get("balance_sources", False)
    return "generalisation" if strong else "released"


def loso_folds(runs: list[dict]) -> dict[str, dict[str, dict]]:
    """Unseen-hospital folds of the ConvNeXt-T runs: for each test hospital, the pair of runs (one
    per recipe) trained on the most hospitals without it. For Kermany, RSNA and VinDr-PCXR that is
    "train on the other two"; CheXpert gets the three-hospital pair. Runs trained on every
    hospital (the 4-hospital model) belong to no fold."""
    convnext = [r for r in runs if r["config"]["arch"].startswith("convnext")]
    folds: dict[str, dict[str, dict]] = {}
    for src in SOURCES:
        by_sites: dict[frozenset, dict[str, dict]] = {}
        for r in convnext:
            if src not in r["config"]["sources"] and src in r["eval"]:
                by_sites.setdefault(frozenset(r["config"]["sources"]), {})[recipe(r["config"])] = r
        complete = [s for s, pair in by_sites.items() if {"released", "generalisation"} <= set(pair)]
        if complete:
            best = max(complete, key=lambda s: (len(s), tuple(sorted(SOURCES.index(x) for x in s))))
            folds[src] = by_sites[best]
    return folds


def ensemble_auroc(a: dict, b: dict, src: str) -> float | None:
    """AUROC of the two runs' mean logit on ``src`` (from their saved test predictions)."""
    files = [r["dir"] / f"preds_{src}_test.csv" for r in (a, b)]
    if not all(f.exists() for f in files):
        return None
    pa, pb = (pd.read_csv(f) for f in files)
    if len(pa) != len(pb) or not (pa["idx"].to_numpy() == pb["idx"].to_numpy()).all():
        return None
    return float(roc_auc_score(pa["label"], (pa["logit"] + pb["logit"]) / 2))


def loso_table(runs: list[dict]) -> str:
    folds = loso_folds(runs)
    if not folds:
        return ""
    lines = [
        "| Unseen hospital | Trained on | Released recipe AUROC (95% CI) | Generalisation recipe AUROC (95% CI) "
        "| Δ AUROC | Two-model ensemble |",
        "|---|---|---|---|---:|---:|",
    ]
    rel, gen, ens = [], [], []
    for src, fold in folds.items():
        a, b = fold["released"], fold["generalisation"]
        ma, mb = a["eval"][src], b["eval"][src]
        rel.append(ma["auroc"])
        gen.append(mb["auroc"])
        ens.append(ensemble_auroc(a, b, src))
        trained = " + ".join(SHORT_SOURCE.get(s, s) for s in sorted(a["config"]["sources"], key=SOURCES.index))
        e = f"{ens[-1]:.3f}" if ens[-1] is not None else "–"
        lines.append(
            f"| {SOURCE_NAMES[src]} | {trained} | {_fmt_ci(ma, 'auroc')} | {_fmt_ci(mb, 'auroc')} "
            f"| {gen[-1] - rel[-1]:+.3f} | {e} |"
        )
    mean_e = f"{np.mean(ens):.3f}" if None not in ens else "–"
    lines.append(
        f"| **Mean** | | {np.mean(rel):.3f} | {np.mean(gen):.3f} | {np.mean(gen) - np.mean(rel):+.3f} | {mean_e} |"
    )
    return "\n".join(lines)


def calibration_table(runs: list[dict]) -> str:
    lines = [
        "| Model | Train data | Test set | ECE before | ECE after temperature scaling | Brier |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in runs:
        for src, m in r["eval"].items():
            if m["in_distribution"]:
                lines.append(
                    f"| {ARCH_NAMES.get(r['config']['arch'], r['config']['arch'])} | {train_desc(r['config'])} | "
                    f"{src} | {m['ece_uncalibrated']:.3f} | {m['ece']:.3f} | {m['brier']:.3f} |"
                )
    return "\n".join(lines)


def localisation_table(runs: list[dict]) -> str:
    lines = [
        "| Model | Train data | Pointing game hit rate | Random-point baseline | CAM energy in boxes | Uniform-map baseline |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in runs:
        loc = r["localisation"]
        if loc is None:
            continue
        a = loc["all_positives"]
        lines.append(
            f"| {ARCH_NAMES.get(r['config']['arch'], r['config']['arch'])} | {train_desc(r['config'])} | "
            f"{a['pointing_game_hit_rate']:.3f} | {a['random_point_hit_rate']:.3f} | {a['energy_in_box']:.3f} | {a['uniform_map_energy_in_box']:.3f} |"
        )
    return "\n".join(lines)


def subgroup_table(run: dict, src: str = "rsna") -> str:
    sub = run["eval"][src]["subgroups"]
    name = SHORT_SOURCE.get(src, src)
    lines = [
        f"| Subgroup ({name} test) | n | Prevalence | AUROC | Sensitivity | Specificity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, m in sub.items():
        lines.append(
            f"| {k} | {m['n']} | {m['prevalence']:.2f} | {m['auroc']:.3f} | {m['sensitivity']:.3f} | {m['specificity']:.3f} |"
        )
    return "\n".join(lines)


def _sources_present(runs: list[dict]) -> list[str]:
    return [s for s in SOURCES if any(s in r["eval"] for r in runs)]


def plot_roc(runs: list[dict], out: Path) -> None:
    srcs = _sources_present(runs)
    ncols = 2 if len(srcs) == 4 else len(srcs)  # four panels in a row are too wide for a README
    nrows = math.ceil(len(srcs) / ncols)
    # Constrained layout reserves room for the legends below each panel; tight_layout does not.
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 6.4 * nrows), squeeze=False, layout="constrained")
    for ax in axes.flat[len(srcs) :]:
        ax.set_visible(False)
    pretrain_seen = False
    for ax, src in zip(axes.flat, srcs, strict=False):
        for color, r in zip(SERIES, runs, strict=False):
            f = r["dir"] / f"preds_{src}_test.csv"
            if not f.exists() or src not in r["eval"]:
                continue
            p = pd.read_csv(f)
            fpr, tpr, _ = roc_curve(p["label"], p["prob"])
            m = r["eval"][src]
            seen = bool(m.get("seen_in_pretraining"))
            pretrain_seen |= seen
            ls = "-" if m["in_distribution"] else ((0, (5, 2, 1, 2)) if seen else (0, (4, 2)))
            mark = " §" if seen else ""
            ax.plot(fpr, tpr, color=color, ls=ls, label=f"{r['label']}  AUROC {m['auroc']:.3f}{mark}")
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":")
        ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate (1 − specificity)", ylabel="Sensitivity")
        ax.set_title(f"{SOURCE_NAMES[src]} test set", loc="left")
        ax.set_aspect("equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.2)  # below: never covers curves
    note = "Dashed lines: external evaluation (test hospital not seen in training)."
    if pretrain_seen:
        note += " Dash-dot (§): seen only in the backbone's chest X-ray pre-training, so not an external test."
    fig.suptitle(note, x=0.01, ha="left", color=MUTED, fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_domain_shift(runs: list[dict], out: Path) -> None:
    """Dot plot: AUROC on each test set, one row per model (hollow = external test set)."""
    srcs = _sources_present(runs)
    colors = dict(zip(SOURCES, SERIES, strict=False))
    rows = [r for r in runs if set(srcs) <= set(r["eval"])]
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(rows) + 1.4))
    pretrain_seen = False
    for y, r in enumerate(rows):
        points = sorted((r["eval"][s]["auroc"], s) for s in srcs)
        ax.plot([points[0][0], points[-1][0]], [y, y], color=AXIS, lw=2, zorder=1)
        last_above = last_below = None
        for value, src in points:
            color, m = colors[src], r["eval"][src]
            if m.get("seen_in_pretraining"):  # half-filled: seen in pre-training, never in fine-tuning
                pretrain_seen = True
                ax.plot([value], [y], ls="", marker="o", ms=8.4, mfc=color, mec=color, mew=2, fillstyle="left",
                        markerfacecoloralt=SURFACE, zorder=2)  # fmt: skip
            else:
                external = not m["in_distribution"]
                ax.scatter([value], [y], s=70, facecolor=SURFACE if external else color, edgecolor=color,
                           linewidth=2, zorder=2)  # fmt: skip
            # Labels go above the dot unless the previous label above is too close; then below,
            # or above again with a larger offset when the slot below is taken too.
            if last_above is None or value - last_above >= 0.035:
                offset, last_above = 9, value
            elif last_below is None or value - last_below >= 0.035:
                offset, last_below = -12, value
            else:
                offset = 18
            ax.annotate(f"{value:.3f}", (value, y), xytext=(0, offset), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK_2)  # fmt: skip
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=8, color=colors[s], label=f"{SOURCE_NAMES[s]} test") for s in srcs
    ] + [plt.Line2D([], [], ls="", marker="o", ms=8, mfc=SURFACE, mec=MUTED, mew=2, label="external (not in training)")]
    if pretrain_seen:
        handles.append(plt.Line2D([], [], ls="", marker="o", ms=8, mfc=MUTED, mec=MUTED, mew=2, fillstyle="left",
                                  markerfacecoloralt=SURFACE, label="seen only in pre-training (not external)"))  # fmt: skip
    ax.set_yticks(range(len(rows)), [wrap_label(r["label"]) for r in rows], fontsize=8.5, color=INK_2)
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlabel("AUROC")
    ax.grid(axis="y", visible=False)
    ax.set_title("AUROC on each hospital's test set", loc="left")
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reliability(run: dict, out: Path, n_bins: int = 10) -> None:
    srcs = [s for s, m in run["eval"].items() if m["in_distribution"]]
    fig, axes = plt.subplots(1, len(srcs), figsize=(4.6 * len(srcs), 4.3), squeeze=False)
    T = run["summary"]["temperature"]
    for ax, src in zip(axes[0], srcs, strict=True):
        p = pd.read_csv(run["dir"] / f"preds_{src}_test.csv")
        y = p["label"].to_numpy()
        for color, name, probs in ((SERIES[1], "before (raw)", sigmoid(p["logit"].to_numpy())),
                                   (SERIES[0], f"after temperature scaling (T={T:.2f})", p["prob"].to_numpy())):  # fmt: skip
            bins = np.linspace(0, 1, n_bins + 1)
            ids = np.clip(np.digitize(probs, bins[1:-1]), 0, n_bins - 1)
            xs, ys = [], []
            for b in range(n_bins):
                m = ids == b
                if m.sum() >= 10:
                    xs.append(probs[m].mean())
                    ys.append(y[m].mean())
            ax.plot(xs, ys, marker="o", ms=5, color=color, label=name)
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":", label="perfect calibration")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted P(pneumonia)", ylabel="Observed frequency")
        ax.set_title(f"Reliability · {SOURCE_NAMES[src]} test", loc="left")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(run: dict, out: Path) -> None:
    srcs = list(run["eval"])
    fig, axes = plt.subplots(1, len(srcs), figsize=(3.9 * len(srcs), 3.6), squeeze=False)
    thr = run["summary"]["threshold"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    for ax, src in zip(axes[0], srcs, strict=True):
        p = pd.read_csv(run["dir"] / f"preds_{src}_test.csv")
        cm = confusion_matrix(p["label"], p["prob"] >= thr, labels=[0, 1])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=9.5,
                        color="#ffffff" if share[i, j] > 0.55 else INK)  # fmt: skip
        ax.set_xticks([0, 1], ["No pneumonia", "Pneumonia"])
        ax.set_yticks([0, 1], ["No pneumonia", "Pneumonia"])
        ax.set(xlabel="Predicted", ylabel="Actual")
        ax.grid(False)
        tag = "" if run["eval"][src]["in_distribution"] else " (external)"
        ax.set_title(f"{SOURCE_NAMES[src]}{tag}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(run: dict, out: Path) -> None:
    h = pd.read_csv(run["dir"] / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(h["epoch"], h["train_loss"], color=SERIES[0], label="train")
    for color, src in zip(SERIES[1:], run["config"]["sources"], strict=False):
        axes[0].plot(h["epoch"], h[f"val_loss_{src}"], color=color, label=f"val · {src}")
        axes[1].plot(h["epoch"], h[f"val_auroc_{src}"], color=color, label=f"val · {src}")
    axes[0].set(xlabel="Epoch", ylabel="BCE loss")
    axes[0].set_title("Loss", loc="left")
    axes[1].set(xlabel="Epoch", ylabel="AUROC")
    axes[1].set_title("Validation AUROC", loc="left")
    best = run["summary"]["best_epoch"]
    for ax in axes:
        ax.axvline(best, color=MUTED, lw=1, ls=":")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_report(runs_dir: Path = RUNS, out_dir: Path = REPORTS, featured: str | None = None) -> Path:
    _style()
    runs = [r for r in collect_runs(runs_dir) if r["eval"]]
    if not runs:
        raise RuntimeError("No evaluated runs found. Run `pneumo evaluate` first.")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figures show the released recipe only (the recipe comparison has its own table); the ROC
    # panels keep to the public-data runs so every curve gets one of the 8 categorical colours.
    core = [r for r in runs if recipe(r["config"]) == "released"]
    public_core = [r for r in core if set(r["config"]["sources"]) <= set(PUBLIC_SOURCES)]
    plot_roc(public_core[: len(SERIES)], fig_dir / "roc_curves.png")
    plot_domain_shift(core, fig_dir / "domain_shift.png")
    feat = next((r for r in runs if r["name"] == featured), runs[-1])
    plot_reliability(feat, fig_dir / "reliability.png")
    plot_confusion(feat, fig_dir / "confusion_matrices.png")
    plot_history(feat, fig_dir / "training_curves.png")

    sections = [
        "# Results\n",
        "_Generated by `pneumo report` from the files in `runs/`. Do not edit by hand._\n",
        "## Discrimination (held-out test sets)\n",
        results_table(runs),
        "\n## Calibration (in-distribution test sets)\n",
        calibration_table(runs),
        "\n## Grad-CAM localisation vs radiologist boxes (RSNA test, all Lung Opacity images)\n",
        localisation_table(runs),
    ]
    if any("vindr_pcxr" in r["eval"] for r in runs):
        sections += [
            "\n## Third hospital: VinDr-PCXR (pediatric, Vietnam)\n",
            "Positive = Pneumonia, Broncho-pneumonia or Pleuro-pneumonia; negative = everything else, including "
            "bronchitis and bronchiolitis. † external: the model never saw this hospital and uses the global "
            "threshold from its own validation data; models trained on VinDr-PCXR use their VinDr-PCXR validation "
            "threshold. Children aged 5–9 are left out of the age columns (fewer than 10 pneumonia cases). "
            "X-ray systems: manufacturer tags are removed in this dataset, so pixel polarity separates the main "
            "system (MONOCHROME1, 1,337 test images, 11 % pneumonia) from the other systems (MONOCHROME2, 60 "
            "images, 42 % pneumonia; 44 % in training).\n",
            third_site_table(runs),
        ]
    chex = next((r["eval"]["chexpert"] for r in runs if "chexpert" in r["eval"]), None)
    if chex is not None:
        sections += [
            "\n## Fourth hospital: CheXpert (adults, Stanford Hospital, USA)\n",
            "† external: the model never saw CheXpert and uses its global threshold; a model trained on CheXpert's "
            "training split uses its CheXpert validation threshold (‡). § DenseNet-121's chest X-ray "
            "pre-training (TorchXRayVision CheXpert weights) used these images and their labels, so for it this is "
            f"not an external test. Test set: one frontal image per patient ({chex['n']:,} patients, "
            f"{chex['prevalence'] * 100:.0f} % pneumonia after enrichment; about 2 % in the full dataset, which changes "
            "PPV / NPV but not AUROC, sensitivity or specificity). Labels come from the radiology reports "
            "(CheXbert labeller); the negatives include consolidation, edema and effusion, which can look like "
            "pneumonia, hence the 'no finding only' column. AP views are mostly bedside images of sicker "
            "patients.\n",
            chexpert_table(runs),
        ]
        hard = hard_negative_table([feat] + [r for r in runs if "chexpert" in r["config"]["sources"]])
        if hard:
            sections += [
                "\n### Which negatives look like pneumonia (CheXpert test)\n",
                "Pneumonia images against each group of negatives, by the other findings the labeller found in "
                "them (an image can carry several). AUROC 0.5 = the model cannot tell them apart; flagged = share "
                "of that group above the model's threshold.\n",
                hard,
            ]
    loso = loso_table(runs)
    if loso:
        sections += [
            "\n## Leave one hospital out (ConvNeXt-T, tested on a hospital it never saw)\n",
            "Each fold uses the pair of runs (one per recipe) trained on the most hospitals that exclude the test "
            "one: the other two for Kermany, RSNA and VinDr-PCXR, all three for CheXpert. Released recipe: mild "
            "augmentation, sources sampled in proportion to their size. Generalisation recipe: strong exposure / "
            "gamma / blur / noise / equalisation / marker-erasing augmentation and hospital-balanced sampling. "
            "Ensemble: mean logit of the two.\n",
            loso,
        ]
    for src in ("rsna", "vindr_pcxr", "chexpert"):
        if src in feat["eval"] and "subgroups" in feat["eval"][src]:
            sections += [f"\n## Subgroups – {feat['label']}\n", subgroup_table(feat, src)]
    md = out_dir / "results.md"
    md.write_text("\n".join(sections) + "\n", encoding="utf-8")

    serialisable = [{k: v for k, v in r.items() if k != "dir"} for r in runs]
    (out_dir / "results.json").write_text(json.dumps(serialisable, indent=2, default=str))
    print(f"Wrote {md} and {len(list(fig_dir.glob('*.png')))} figures to {fig_dir}")
    return md
