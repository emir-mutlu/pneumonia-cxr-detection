"""Pre-registered paired comparison (`pneumo compare`): statistics, rule and safeguards."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pneumonia_cxr.compare import accuracy_rule, load_plan, paired_cluster_bootstrap, run_compare
from pneumonia_cxr.config import TrainConfig
from pneumonia_cxr.lockbox import sha256_file

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs" / "compare" / "public_rad_dino.yaml"


def test_shipped_plan_is_consistent():
    plan = load_plan(PLAN)
    cfg = TrainConfig.from_yaml(ROOT / plan["candidate"]["config"])
    assert cfg.name == plan["candidate"]["run"] and cfg.sources == ["kermany", "rsna"]
    # the comparator is the released model, with the hash registered for the PadChest lock box
    padchest = yaml.safe_load((ROOT / "configs" / "lockbox" / "padchest.yaml").read_text(encoding="utf-8"))
    assert plan["comparator"] == {k: padchest["models"]["released"][k] for k in ("run", "sha256")}
    assert set(plan["test_sources"]) == {"kermany", "rsna", "vindr_pcxr", "chexpert"}


@pytest.mark.parametrize("bad", [{"test_sources": {"padchest": {}}}, {"rule": "anything_goes"}])
def test_plan_refuses_hold_outs_and_unknown_rules(tmp_path, bad):
    plan = {**yaml.safe_load(PLAN.read_text(encoding="utf-8")), **bad}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(plan))
    with pytest.raises(ValueError):
        load_plan(tmp_path / "p.yaml")


def test_paired_cluster_bootstrap():
    rng = np.random.default_rng(0)
    y = np.repeat(rng.integers(0, 2, 100), 2)  # 100 patients with two images each
    groups = np.repeat(np.arange(100), 2)
    good, poor = y + rng.normal(0, 0.3, 200), y + rng.normal(0, 1.5, 200)
    boot = paired_cluster_bootstrap(y, {"good": good, "same": good, "poor": poor}, groups, 300, 1)
    assert all(len(v) == 300 for v in boot.values())
    assert np.array_equal(boot["good"], boot["same"])
    assert np.percentile(boot["good"] - boot["poor"], 2.5) > 0


def test_accuracy_rule():
    seen = {"kermany": False, "rsna": True, "vindr_pcxr": False, "chexpert": True}
    none = dict.fromkeys(seen, "no detectable difference")
    assert accuracy_rule({**none, "vindr_pcxr": "better"}, seen)["passed"]
    assert not accuracy_rule({**none, "chexpert": "better", "rsna": "better"}, seen)["passed"]  # only seen sets
    assert not accuracy_rule({**none, "vindr_pcxr": "better", "chexpert": "worse"}, seen)["passed"]
    assert not accuracy_rule(none, seen)["passed"]


def _setup(tmp_path, cand_scale=0.3, comp_scale=1.5, config_override=None):
    """A registered config, a candidate run trained with it and a comparator, on two test sets."""
    rng = np.random.default_rng(0)
    root, runs = tmp_path / "root", tmp_path / "runs"
    (root / "configs").mkdir(parents=True)
    registered = {"name": "cand", "arch": "simple_cnn", "sources": ["kermany", "rsna"]}
    (root / "configs" / "cand.yaml").write_text(yaml.safe_dump(registered))
    saved = TrainConfig.from_dict({**registered, **(config_override or {})}).to_dict()
    for run, scale in (("cand", cand_scale), ("comp", comp_scale)):
        (runs / run).mkdir(parents=True)
        (runs / run / "model.pt").write_bytes(run.encode())
        for source in ("kermany", "vindr_pcxr"):
            y = np.repeat(np.random.default_rng(1).integers(0, 2, 150), 2)
            pd.DataFrame(
                {
                    "idx": np.arange(300),
                    "patient_id": np.repeat(np.arange(150), 2).astype(str),
                    "label": y,
                    "prob": 1 / (1 + np.exp(-(y * 2 - 1 + rng.normal(0, scale, 300)))),
                }
            ).to_csv(runs / run / f"preds_{source}_test.csv", index=False)
    (runs / "cand" / "config.json").write_text(json.dumps(saved))
    plan = {
        "name": "t",
        "candidate": {"run": "cand", "config": "configs/cand.yaml"},
        "comparator": {"run": "comp", "sha256": sha256_file(runs / "comp" / "model.pt")},
        "test_sources": {
            "kermany": {"role": "training hospital", "seen_in_pretraining": False},
            "vindr_pcxr": {"role": "external", "seen_in_pretraining": False},
        },
        "statistics": {"n_boot": 200, "seed": 3, "alpha": 0.05},
        "rule": "better_somewhere_worse_nowhere_clean",
        "descriptive": [{"a": "comparator", "b": "candidate", "note": "reverse"}],
    }
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    return tmp_path / "plan.yaml", runs, root


def test_run_compare_writes_aggregates_and_applies_the_rule(tmp_path):
    plan, runs, root = _setup(tmp_path)
    result = run_compare(plan, runs, tmp_path / "reports", root)
    assert result["rule"]["passed"] and set(result["rule"]["better"]) == {"kermany", "vindr_pcxr"}
    assert result["sites"]["vindr_pcxr"]["n"] == 300 and result["sites"]["vindr_pcxr"]["n_patients"] == 150
    assert result["descriptive"][0]["sites"]["kermany"]["verdict"] == "worse"
    md = (tmp_path / "reports" / "compare_t.md").read_text(encoding="utf-8")
    assert "**passed**" in md and "patient_id" not in md


def test_run_compare_refuses_a_changed_recipe_a_hold_out_score_or_another_comparator(tmp_path):
    plan, runs, root = _setup(tmp_path / "a", config_override={"lr": 1e-3})
    with pytest.raises(RuntimeError, match="registered"):
        run_compare(plan, runs, tmp_path / "reports", root)

    plan, runs, root = _setup(tmp_path / "b")
    (runs / "cand" / "preds_padchest_test.csv").write_text("idx\n")
    with pytest.raises(RuntimeError, match="hold-out"):
        run_compare(plan, runs, tmp_path / "reports", root)

    plan, runs, root = _setup(tmp_path / "c")
    (runs / "comp" / "model.pt").write_bytes(b"retrained")
    with pytest.raises(RuntimeError, match="SHA-256"):
        run_compare(plan, runs, tmp_path / "reports", root)
