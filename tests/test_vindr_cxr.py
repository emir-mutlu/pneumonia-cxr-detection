"""VinDr-CXR hold-out and the lock-box test, on tiny synthetic data (no real patient data)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pydicom = pytest.importorskip("pydicom")

from pneumonia_cxr.config import TrainConfig  # noqa: E402
from pneumonia_cxr.data.vindr_cxr import finding_flags, load_labels, locate_root, prepare_vindr_cxr  # noqa: E402
from pneumonia_cxr.lockbox import (  # noqa: E402
    decide,
    load_plan,
    local_calibration_sim,
    paired_bootstrap,
    run_lockbox,
    sha256_file,
    verdict,
)

LABELS = ["Aortic enlargement", "Consolidation", "Lung Opacity", "Pleural effusion", "COPD", "Lung tumor",
          "Pneumonia", "Tuberculosis", "Other diseases", "No finding"]  # fmt: skip
PLAN = Path(__file__).resolve().parents[1] / "configs" / "lockbox" / "vindr_cxr.yaml"


def _dicom(path, pixels: np.ndarray, age: str = "045Y", sex: str = "M"):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 16, 12, 11
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PatientAge, ds.PatientSex = age, sex
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _write_layout(root, n: int = 40, nested: str = "1.0.0") -> None:
    """PhysioNet layout as the download client may leave it, with a version folder in between."""
    base = root / nested if nested else root
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        labels = dict.fromkeys(LABELS, 0)
        kind = i % 4
        if kind == 0:
            labels["No finding"] = 1
        elif kind == 1:
            labels.update({"Pneumonia": 1, "Consolidation": 1})
        elif kind == 2:
            labels.update({"Tuberculosis": 1, "Lung Opacity": 1})
        else:
            labels.update({"Pleural effusion": 1, "COPD": 1})
        rows.append({"image_id": f"img{i:03d}", **labels})
        _dicom(base / "test" / f"img{i:03d}.dicom", rng.integers(0, 4096, (24, 20)), age=f"{30 + i:03d}Y",
               sex="FM"[i % 2])  # fmt: skip
    (base / "annotations").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(base / "annotations" / "image_labels_test.csv", index=False)


def test_load_labels_and_flags(tmp_path):
    raw = tmp_path / "vindr-cxr"
    _write_layout(raw, n=8)
    root = locate_root(raw)
    assert root == raw / "1.0.0"
    meta = load_labels(root).set_index("image_id")
    assert meta.loc["img000", ["label", "vindr_class"]].tolist() == [0, "no_finding"]
    assert meta.loc["img001", ["label", "vindr_class"]].tolist() == [1, "pneumonia"]
    assert meta.loc["img002", ["label", "vindr_class"]].tolist() == [0, "other"]
    assert meta.loc["img003", "file"] == "test/img003.dicom"
    flags = finding_flags(["img002", "img003", "missing"], tmp_path)
    assert "Pneumonia" not in flags and "No finding" not in flags
    assert flags["Tuberculosis"].tolist() == [1, 0, 0] and flags["COPD"].tolist() == [0, 1, 0]
    assert finding_flags(["img000"], tmp_path / "nowhere") is None


def test_missing_download_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="VinDr-CXR test set"):
        prepare_vindr_cxr(tmp_path, tmp_path / "out")


def test_prepare_is_test_only(tmp_path):
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "processed"
    _write_layout(raw_dir / "vindr-cxr", n=12)
    meta = prepare_vindr_cxr(raw_dir, out_dir, size=16, workers=1)
    assert len(meta) == 12 and set(meta["split"]) == {"test"}
    assert meta["label"].sum() == 3 and meta["age"].between(30, 50).all()
    images = np.load(out_dir / "vindr_cxr_images.npy")
    assert images.shape == (12, 16, 16) and images.dtype == np.uint8
    summary = json.loads((out_dir / "vindr_cxr_summary.json").read_text())
    assert summary["splits"]["test"]["pneumonia"] == 3 and summary["skipped_undecodable"]["count"] == 0


def test_undecodable_files_stop_preparation(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_layout(raw_dir / "vindr-cxr", n=8, nested="")
    (raw_dir / "vindr-cxr" / "test" / "img003.dicom").write_bytes(b"not a dicom")
    with pytest.raises(RuntimeError, match="could not be decoded"):
        prepare_vindr_cxr(raw_dir, tmp_path / "out", size=16, workers=1)
    meta = prepare_vindr_cxr(raw_dir, tmp_path / "out", size=16, workers=1, max_skip_fraction=0.2)
    assert len(meta) == 7 and "img003" not in set(meta["image_id"])


def test_hold_out_cannot_be_trained_on_or_evaluated_by_default():
    import typer

    from pneumonia_cxr.cli import _sources
    from pneumonia_cxr.paths import HOLDOUT_SOURCES, SOURCES

    with pytest.raises(ValueError, match="hold-out"):
        TrainConfig(name="x", sources=["kermany", "vindr_cxr"])
    assert "vindr_cxr" in HOLDOUT_SOURCES and "vindr_cxr" not in SOURCES  # `pneumo evaluate` default
    with pytest.raises(typer.BadParameter):
        _sources("vindr_cxr")  # `pneumo evaluate --source vindr_cxr`
    assert _sources("vindr_cxr", SOURCES + HOLDOUT_SOURCES) == ["vindr_cxr"]  # `pneumo prepare`


def test_registered_plan_is_consistent():
    plan = load_plan(PLAN)
    assert plan["source"] == "vindr_cxr"
    assert set(plan["models"]) == {"released", "convnext_4site", "raddino_448", "best"}
    assert all(len(m["sha256"]) == 64 for m in plan["models"].values())
    assert {"primary", "raddino_vs_convnext", "pediatric_adaptation", "raddino_vs_released"} == set(plan["comparisons"])


def test_verdict_and_decisions():
    assert verdict((0.01, 0.05)) == "better" and verdict((-0.05, -0.001)) == "worse"
    assert verdict((-0.01, 0.02)) == "no detectable difference"
    nd = "no detectable difference"
    base = {"primary": "better", "pediatric_adaptation": nd}
    base |= {"raddino_vs_convnext": "better", "raddino_vs_released": "better"}
    assert [r["rule"] for r in decide(base)] == ["R1"]
    hurt = base | {"pediatric_adaptation": "worse"}
    rules = decide(hurt)
    assert [r["rule"] for r in rules] == ["R2"] and "multi4_rad_dino_448" in rules[0]["action"]
    no_fallback = hurt | {"raddino_vs_released": nd}
    assert "released model" in decide(no_fallback)[0]["action"]
    nothing = {"primary": nd, "pediatric_adaptation": nd, "raddino_vs_convnext": nd, "raddino_vs_released": nd}
    assert [r["rule"] for r in decide(nothing)] == ["R3", "R4"]


def test_paired_bootstrap_detects_a_real_difference():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    good, bad = y * 1.5 + rng.normal(size=2000), y * 0.5 + rng.normal(size=2000)
    boot = paired_bootstrap(y, {"good": good, "bad": bad, "same": good}, n_boot=200, seed=0)
    diff = boot["good"] - boot["bad"]
    assert np.percentile(diff, 2.5) > 0
    assert np.allclose(boot["good"], boot["same"])  # identical models: identical resamples


def test_local_calibration_reaches_the_target():
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.08).astype(int)
    prob = 1 / (1 + np.exp(-(y * 2.0 + rng.normal(size=3000) - 3.5)))  # under-confident at 0.5
    out = local_calibration_sim(y, prob, 0.5, n_local=500, repeats=30, target_sensitivity=0.9, seed=0)
    assert out["repeats"] == 30 and out["sens_before"]["median"] < 0.2
    assert 0.8 < out["sens_after"]["median"] <= 1.0
    assert out["ece_after"]["median"] < out["ece_before"]["median"]


@pytest.fixture
def lockbox_setup(tmp_path):
    """Prepared hold-out, two tiny untrained runs and a plan registering their hashes."""
    import torch

    from pneumonia_cxr.models import build_model

    raw_dir, processed, runs = tmp_path / "raw", tmp_path / "processed", tmp_path / "runs"
    _write_layout(raw_dir / "vindr-cxr", n=40)
    prepare_vindr_cxr(raw_dir, processed, size=32, workers=1)
    models = {}
    for i, key in enumerate(("released", "convnext_4site", "raddino_448", "best")):
        run = runs / f"run{i}"
        run.mkdir(parents=True)
        cfg = TrainConfig(name=f"run{i}", arch="simple_cnn", pretrained=False, img_size=32, sources=["kermany"])
        torch.manual_seed(i)
        state = build_model("simple_cnn", pretrained=False).state_dict()
        ckpt = {"config": cfg.to_dict(), "state_dict": state, "temperature": 1.0, "threshold": 0.5}
        torch.save(ckpt, run / "model.pt")
        (run / "config.json").write_text(json.dumps(cfg.to_dict()))
        models[key] = {"run": f"run{i}", "sha256": sha256_file(run / "model.pt")}
    plan = load_plan(PLAN) | {"models": models, "statistics": {"n_boot": 50, "seed": 0, "alpha": 0.05}}
    plan["local_calibration"] = {"n_local": [20], "repeats": 5, "target_sensitivity": 0.9, "seed": 0}
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(yaml.safe_dump(plan))
    kwargs = {"runs_dir": runs, "processed_dir": processed, "raw_dir": raw_dir, "out_dir": tmp_path / "reports"}
    return plan_path, kwargs


def test_lockbox_opens_once(lockbox_setup):
    plan_path, kw = lockbox_setup
    result = run_lockbox(plan_path, require_clean_git=False, **kw)
    assert result["data"] == {"images": 40, "pneumonia": 10, "no_finding": 10, "other_finding": 20}
    assert set(result["comparisons"]) == set(load_plan(PLAN)["comparisons"])
    assert all(c["verdict"] in ("better", "worse", "no detectable difference") for c in result["comparisons"].values())
    assert result["decisions"] and not result["resumed"]
    m = result["models"]["best"]
    assert not m["in_distribution"] and len(m["local_calibration"]) == 1 and "hard_negatives" in m
    md = (kw["out_dir"] / "lockbox_vindr_cxr.md").read_text(encoding="utf-8")
    assert "Pre-registered comparisons" in md and "img0" not in md  # aggregate only
    with pytest.raises(RuntimeError, match="already opened"):
        run_lockbox(plan_path, require_clean_git=False, **kw)


def test_lockbox_refuses_changed_models_and_earlier_peeks(lockbox_setup):
    plan_path, kw = lockbox_setup
    plan = yaml.safe_load(plan_path.read_text())
    plan["models"]["best"]["sha256"] = "0" * 64
    changed = plan_path.with_name("changed.yaml")
    changed.write_text(yaml.safe_dump(plan))
    with pytest.raises(RuntimeError, match="changed after pre-registration"):
        run_lockbox(changed, require_clean_git=False, **kw)
    (kw["runs_dir"] / "run0" / "preds_vindr_cxr_test.csv").write_text("image_id\n")
    with pytest.raises(RuntimeError, match="already have vindr_cxr test predictions"):
        run_lockbox(plan_path, require_clean_git=False, **kw)
