"""Report tables from synthetic runs (no data or models needed)."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pneumonia_cxr.report import (
    _test_mark,
    chexpert_table,
    ensemble_auroc,
    hard_negative_table,
    loso_folds,
    loso_table,
    wrap_label,
)

CONVNEXT = "convnext_tiny.fb_in22k_ft_in1k"
SITES = ("kermany", "rsna", "vindr_pcxr", "chexpert")


def _metrics(auroc: float, in_distribution: bool = False, **extra) -> dict:
    return {"auroc": auroc, "ci95": {"auroc": (auroc - 0.02, auroc + 0.02)}, "in_distribution": in_distribution,
            "sensitivity": 0.8, "specificity": 0.7, **extra}  # fmt: skip


def _run(tmp_path, sources: list[str], strong: bool, arch: str = CONVNEXT) -> dict:
    name = f"{arch[:4]}_{'_'.join(sources)}_{'dg' if strong else 'base'}"
    cfg = {"arch": arch, "sources": sources, "augment": "strong" if strong else "standard", "balance_sources": strong}
    evals = {s: _metrics(0.9 if s in sources else 0.7 + 0.01 * strong, s in sources) for s in SITES}
    return {"name": name, "config": cfg, "eval": evals, "dir": tmp_path / name}


def _all_runs(tmp_path) -> list[dict]:
    combos = [["kermany", "rsna"], ["kermany", "vindr_pcxr"], ["rsna", "vindr_pcxr"], ["kermany", "rsna", "vindr_pcxr"]]
    runs = [_run(tmp_path, c, strong) for c in combos for strong in (False, True)]
    runs.append(_run(tmp_path, ["kermany"], False))  # single-site: in no fold
    runs.append(_run(tmp_path, ["kermany", "rsna"], False, arch="xrv_densenet121"))  # not ConvNeXt: ignored
    runs.append(_run(tmp_path, list(SITES), False))  # trained on every hospital: in no fold
    return runs


def test_each_unseen_hospital_gets_the_runs_trained_on_all_others(tmp_path):
    folds = loso_folds(_all_runs(tmp_path))
    assert set(folds) == set(SITES)
    trained_on = {src: set(fold["released"]["config"]["sources"]) for src, fold in folds.items()}
    assert trained_on == {
        "kermany": {"rsna", "vindr_pcxr"},
        "rsna": {"kermany", "vindr_pcxr"},
        "vindr_pcxr": {"kermany", "rsna"},
        "chexpert": {"kermany", "rsna", "vindr_pcxr"},  # no run trains on CheXpert: the 3-site runs
    }
    assert all(fold["generalisation"]["config"]["augment"] == "strong" for fold in folds.values())
    table = loso_table(_all_runs(tmp_path))
    assert len(table.splitlines()) == 2 + 4 + 1  # header, four folds, mean
    assert "| Kermany + RSNA + VinDr-PCXR |" in table


def test_ensemble_auroc_averages_logits_of_the_same_images(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    a, b = (_run(tmp_path, ["kermany", "rsna"], s) for s in (False, True))
    logits = {}
    for r in (a, b):
        r["dir"].mkdir()
        logits[r["name"]] = y + rng.normal(0, 1.5, len(y))
        pd.DataFrame({"idx": np.arange(len(y)), "label": y, "logit": logits[r["name"]]}).to_csv(
            r["dir"] / "preds_vindr_pcxr_test.csv", index=False
        )
    expected = roc_auc_score(y, (logits[a["name"]] + logits[b["name"]]) / 2)
    assert np.isclose(ensemble_auroc(a, b, "vindr_pcxr"), expected)
    assert ensemble_auroc(a, b, "chexpert") is None  # no predictions saved


def test_hard_negative_table_has_a_column_per_run(tmp_path):
    a, b = _run(tmp_path, ["kermany", "rsna"], False), _run(tmp_path, list(SITES), False)
    a["eval"]["chexpert"]["hard_negatives"] = {
        "Edema": {"n": 30, "auroc": 0.6, "flagged": 0.22},
        "No Finding": {"n": 40, "auroc": 0.93, "flagged": 0.0},
    }
    b["eval"]["chexpert"]["hard_negatives"] = {"No Finding": {"n": 40, "auroc": 0.95, "flagged": 0.01}}
    lines = hard_negative_table([a, b]).splitlines()
    assert len(lines) == 2 + 2 and "| Edema | 30 | 0.600 / 22 % | – |" in lines
    assert hard_negative_table([_run(tmp_path, ["rsna"], False)]) == ""


def test_marks_separate_external_from_pretraining_overlap(tmp_path):
    assert _test_mark(_metrics(0.9, True)) == ""
    assert _test_mark(_metrics(0.7)) == " †"
    assert _test_mark(_metrics(0.7, seen_in_pretraining=True)) == " §"
    run = _run(tmp_path, ["kermany"], False, arch="xrv_densenet121")
    run["eval"]["chexpert"].update(seen_in_pretraining=True, subgroups={"view=AP": {"auroc": 0.61}})
    row = chexpert_table([run]).splitlines()[-1]
    assert "§" in row and "0.610 / –" in row


def test_long_axis_labels_wrap_at_the_last_separator():
    short = "ConvNeXt-T (ImageNet-22k) · trained on Kermany+RSNA+VinDr-PCXR+CheXpert"
    assert wrap_label(short) == short
    assert wrap_label(short + " · + look-alike negatives") == short + "\n+ look-alike negatives"
