"""How many local X-rays does a new hospital need to recalibrate the released model?

Simulation on two hospitals the released model never saw: VinDr-PCXR (children, Vietnam) and
CheXpert (adults, Stanford). A "local sample" of n labelled images is drawn from the hospital's
train + validation splits (patients disjoint from its test split; the released model was trained
on neither hospital), `calibrate_site` fits Platt scaling and a threshold for 90 % sensitivity on
it, and the resulting operating point is measured on the untouched test split. Repeated over many
random samples per n.

Needs the released model's predictions on each hospital's three splits:

    for split in train val test; do
      python -c "from pneumonia_cxr.evaluate import evaluate_run; \
                 evaluate_run('runs/multi_convnext_tiny', ('vindr_pcxr', 'chexpert'), '$split')"
    done

Writes reports/site_calibration.json and reports/figures/site_calibration.png (aggregates only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pneumonia_cxr.metrics import binary_metrics
from pneumonia_cxr.report import INK_2, MUTED, SERIES, _style, plt
from pneumonia_cxr.site_calibration import calibrate_site

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/multi_convnext_tiny")
SITES = {"vindr_pcxr": "VinDr-PCXR (children, Vietnam)", "chexpert": "CheXpert (adults, Stanford)"}
SIZES = (100, 200, 300, 500, 1000)
REPEATS = 200
TARGET = 0.90


def simulate(src: str, released: float) -> dict:
    pool = pd.concat([pd.read_csv(RUN / f"preds_{src}_{split}.csv") for split in ("train", "val")], ignore_index=True)
    test = pd.read_csv(RUN / f"preds_{src}_test.csv")
    y_test, p_test = test["label"].to_numpy(), test["prob"].to_numpy()
    before = binary_metrics(y_test, p_test, released)

    rng = np.random.default_rng(0)
    rows = []
    for n in SIZES:
        for _ in range(REPEATS):
            sample = pool.sample(n, random_state=int(rng.integers(1 << 31)))
            if sample["label"].sum() < 5:  # a local sample needs at least a few pneumonia cases
                continue
            profile = calibrate_site(sample["prob"], sample["label"], src, released, TARGET, n_boot=0)
            m = binary_metrics(y_test, profile.apply(p_test), profile.threshold)
            rows.append({"n": n, "sensitivity": m["sensitivity"], "specificity": m["specificity"]})
    df = pd.DataFrame(rows)
    return {
        "local_pool": {"images": len(pool), "pneumonia": int(pool["label"].sum())},
        "test": {"images": len(test), "pneumonia": int(y_test.sum())},
        "test_auroc": before["auroc"],
        "released_threshold_on_test": {"sensitivity": before["sensitivity"], "specificity": before["specificity"]},
        "by_local_sample_size": {
            int(n): {
                k: {q: float(g[k].quantile(v)) for q, v in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))}
                for k in ("sensitivity", "specificity")
            }
            | {"runs": int(len(g))}
            for n, g in df.groupby("n")
        },
    }


def plot(results: dict, out: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, len(results), figsize=(6.4 * len(results), 4.6), squeeze=False, sharey=True,
                             layout="constrained")  # fmt: skip
    x = np.arange(len(SIZES))
    for ax, (src, res) in zip(axes[0], results.items(), strict=True):
        s = res["by_local_sample_size"]
        for color, key, label in ((SERIES[0], "sensitivity", "Sensitivity"), (SERIES[1], "specificity", "Specificity")):
            med = [s[n][key]["median"] for n in SIZES]
            ax.fill_between(x, [s[n][key]["p10"] for n in SIZES], [s[n][key]["p90"] for n in SIZES],
                            color=color, alpha=0.15, lw=0)  # fmt: skip
            ax.plot(x, med, color=color, marker="o", ms=8, label=f"{label} after recalibration (median, 10–90 %)")
            ax.annotate(f"{med[-1]:.2f}", (x[-1], med[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK_2)  # fmt: skip
        ax.axhline(TARGET, color=MUTED, lw=1, ls=":", label=f"Target sensitivity ({TARGET * 100:.0f} %)")
        sens = res["released_threshold_on_test"]["sensitivity"]
        ax.axhline(sens, color=SERIES[0], lw=1, ls=(0, (4, 2)), label="Sensitivity at the released threshold")
        ax.set_xticks(x, [str(n) for n in SIZES])
        ax.set(ylim=(0, 1.02), xlabel="Labelled local X-rays used for recalibration")
        ax.set_title(SITES[src], loc="left", pad=16)
        ax.text(0, 1.015, f"test AUROC {res['test_auroc']:.3f} · sensitivity at the released threshold {sens:.2f}",
                transform=ax.transAxes, fontsize=8.5, color=INK_2)  # fmt: skip
    axes[0][0].set_ylabel("On the hospital's test set")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("Released model at hospitals it never saw, recalibrated without retraining", x=0.01, ha="left",
                 fontsize=11)  # fmt: skip
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    released = json.loads((RUN / "train_summary.json").read_text())["threshold"]
    results = {
        src: simulate(src, released)
        for src in SITES
        if all((RUN / f"preds_{src}_{split}.csv").exists() for split in ("train", "val", "test"))
    }
    summary = {"model": RUN.name, "target_sensitivity": TARGET, "repeats_per_size": REPEATS, "sites": results}
    Path("reports/site_calibration.json").write_text(json.dumps(summary, indent=2))
    plot(results, Path("reports/figures/site_calibration.png"))
    for src, res in results.items():
        print(src, "before:", res["released_threshold_on_test"])
        for n, v in res["by_local_sample_size"].items():
            print(f"  n={n:5d} sens {v['sensitivity']['median']:.3f} ({v['sensitivity']['p10']:.3f}-"
                  f"{v['sensitivity']['p90']:.3f}) spec {v['specificity']['median']:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
