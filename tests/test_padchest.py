"""PadChest hold-out and its lock box, on tiny synthetic data (no real patient data)."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from pneumonia_cxr.config import TrainConfig
from pneumonia_cxr.data.padchest import (
    LABELS_CSV,
    candidate_images,
    finding_flags,
    parse_labels,
    prepare_padchest,
    select_archives,
    selection_summary,
)
from pneumonia_cxr.lockbox import load_plan, run_lockbox, sha256_file

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs" / "lockbox" / "padchest.yaml"
VINDR_PLAN = ROOT / "configs" / "lockbox" / "vindr_cxr.yaml"
KINDS = ["['pneumonia', ' consolidation']", "['normal']", "['cardiomegaly', 'pleural effusion']",
         "['atypical pneumonia']", "['COPD signs']", "['normal']"]  # fmt: skip


def _row(i: int, **kw) -> dict:
    row = {
        "ImageID": f"im{i:04d}.png", "ImageDir": str(i % 3), "StudyDate_DICOM": "20150601",
        "PatientID": f"p{i:04d}", "PatientBirth": "1950.0", "PatientSex_DICOM": "MF"[i % 2],
        "Projection": "PA", "Manufacturer_DICOM": "Philips", "PhotometricInterpretation_DICOM": "MONOCHROME2",
        "MethodLabel": "Physician", "Labels": KINDS[i % len(KINDS)], "Report": "texto del informe",
    }  # fmt: skip
    return row | kw


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint16)).save(buf, format="PNG")
    return buf.getvalue()


def _write(raw: Path, rows: list[dict], images: dict[str, np.ndarray] | None = None, skip_zip=()) -> None:
    """Labels file plus one zip per ImageDir, laid out as the BIMCV mirror serves them."""
    base = raw / "padchest"
    base.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(base / LABELS_CSV, index=False, compression="gzip")
    rng = np.random.default_rng(0)
    for d in sorted({r["ImageDir"] for r in rows}):
        if d in skip_zip:
            continue
        with zipfile.ZipFile(base / f"{d}.zip", "w") as zf:
            for r in rows:
                if r["ImageDir"] == d:
                    pixels = (images or {}).get(r["ImageID"], rng.integers(0, 4096, (24, 20)))
                    zf.writestr(f"{d}/{r['ImageID']}", _png(pixels))


def test_parse_labels():
    assert parse_labels("['pneumonia', ' consolidation']") == {"pneumonia", "consolidation"}
    assert parse_labels("['COPD signs']") == {"copd signs"}
    assert parse_labels("") == frozenset() and parse_labels(float("nan")) == frozenset()
    assert parse_labels("[normal, unchanged]") == {"normal", "unchanged"}  # unquoted fallback


def test_candidate_rules():
    rows = [_row(i) for i in range(6)]
    rows += [
        _row(6, MethodLabel="RNN_model"),
        _row(7, Projection="L"),
        _row(8, PatientBirth="2005.0"),  # 10 years old
        _row(9, Labels="['exclude']"),
        _row(10, Labels="['unchanged']"),
        _row(11, Labels=""),
        _row(12, PatientID="p0000", Labels="['normal']"),  # second image of patient p0000
    ]
    cands = candidate_images(pd.DataFrame(rows).astype(str))
    assert set(cands["patient_id"]) == {f"p{i:04d}" for i in range(6)}  # one image per patient
    assert cands["patient_id"].is_unique
    by_id = cands.set_index("image_id")
    assert by_id.loc["im0001.png", ["label", "padchest_class"]].tolist() == [0, "no_finding"]
    assert by_id.loc["im0002.png", ["label", "padchest_class"]].tolist() == [0, "other"]
    assert by_id.loc["im0003.png", "label"] == 1  # atypical pneumonia counts
    again = candidate_images(pd.DataFrame(rows).astype(str))
    assert again["image_id"].tolist() == cands["image_id"].tolist()  # the draw is reproducible


def test_archive_selection_reaches_the_target_and_can_call_off():
    cands = pd.DataFrame({"image_dir": [0, 0, 1, 1, 2, 2, 3, 3], "label": [1, 0, 1, 1, 0, 0, 1, 0]})
    chosen = select_archives(cands, target=2, minimum=1, seed=5)
    assert cands[cands["image_dir"].isin(chosen)]["label"].sum() >= 2
    relabelled = cands.assign(label=[0, 1, 1, 0, 1, 0, 0, 1])  # the order ignores the labels
    order = select_archives(cands, target=99, minimum=0, seed=5)
    assert order == select_archives(relabelled, target=99, minimum=0, seed=5) == [0, 1, 2, 3]
    with pytest.raises(RuntimeError, match="called off"):
        select_archives(cands, target=10, minimum=10)


def test_prepare_caches_archives_one_by_one(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    rows = [_row(i) for i in range(18)]
    _write(raw, rows, skip_zip={"2"})
    summary = selection_summary(raw, target=1000, minimum=1)
    assert summary["archives"] == [0, 1, 2] and summary["files_to_download"] == ["2.zip"]
    assert summary["test_set"]["images"] == 18 and summary["test_set"]["pneumonia"] == 6

    assert prepare_padchest(raw, out, size=16, workers=1, target=1000, minimum=1) is None
    status = json.loads((out / "padchest_summary.json").read_text())
    assert status["status"] == "incomplete" and status["archives_still_needed"] == ["2.zip"]

    _write(raw, rows)  # the last archive arrives; the cached ones may be deleted
    (raw / "padchest" / "0.zip").unlink()
    meta = prepare_padchest(raw, out, size=16, workers=1, target=1000, minimum=1)
    assert len(meta) == 18 and set(meta["split"]) == {"test"} and meta["label"].sum() == 6
    images = np.load(out / "padchest_images.npy")
    assert images.shape == (18, 16, 16) and images.dtype == np.uint8
    done = json.loads((out / "padchest_summary.json").read_text())
    assert done["status"] == "complete" and done["splits"]["test"]["pneumonia"] == 6
    assert (out / "padchest_contact_sheet.png").exists()
    assert "texto" not in (out / "padchest_meta.csv").read_text()  # the report text is never read


def test_monochrome1_is_inverted_and_unreadable_files_stop(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    ramp = np.tile(np.linspace(0, 4000, 20), (24, 1))
    rows = [_row(i, ImageDir="0", PhotometricInterpretation_DICOM="MONOCHROME1" if i == 0 else "MONOCHROME2")
            for i in range(6)]  # fmt: skip
    _write(raw, rows, images={"im0000.png": ramp, "im0001.png": ramp})
    meta = prepare_padchest(raw, out, size=16, workers=1, target=1, minimum=1)
    images = np.load(out / "padchest_images.npy")
    first, second = (images[meta.index[meta["image_id"] == i][0]] for i in ("im0000.png", "im0001.png"))
    assert first[:, 0].mean() > 200 and second[:, 0].mean() < 50  # same ramp, opposite polarity

    rows.append(_row(99, ImageDir="0", Labels="['normal']"))
    _write(raw, rows)
    with zipfile.ZipFile(raw / "padchest" / "0.zip", "w") as zf:  # one image is junk
        for r in rows:
            zf.writestr(f"0/{r['ImageID']}", b"junk" if r["ImageID"] == "im0099.png" else _png(ramp))
    with pytest.raises(RuntimeError, match="could not be read"):
        prepare_padchest(raw, out, size=16, workers=1, target=1, minimum=1)
    meta = prepare_padchest(raw, out, size=16, workers=1, target=1, minimum=1, max_skip_fraction=0.5)
    assert "im0099.png" not in set(meta["image_id"])


def test_finding_flags(tmp_path):
    rows = [_row(i) for i in range(6)]
    _write(tmp_path, rows)
    flags = finding_flags(["im0002.png", "im0004.png", "missing.png"], tmp_path)
    assert "pneumonia" not in flags and "normal" not in flags
    assert flags["cardiomegaly"].tolist() == [1, 0, 0] and flags["copd signs"].tolist() == [0, 1, 0]
    assert finding_flags(["im0000.png"], tmp_path / "nowhere") is None


def test_padchest_is_a_hold_out():
    import typer

    from pneumonia_cxr.cli import _sources
    from pneumonia_cxr.models import PRETRAINING_SOURCES
    from pneumonia_cxr.paths import HOLDOUT_SOURCES, SOURCES

    with pytest.raises(ValueError, match="hold-out"):
        TrainConfig(name="x", sources=["kermany", "padchest"])
    assert "padchest" in HOLDOUT_SOURCES and "padchest" not in SOURCES
    with pytest.raises(typer.BadParameter):
        _sources("padchest")  # `pneumo evaluate --source padchest`
    assert "padchest" in PRETRAINING_SOURCES["rad_dino"]  # marked as seen in pre-training


def test_registered_plan_matches_the_vindr_plan():
    plan, vindr = load_plan(PLAN), load_plan(VINDR_PLAN)
    assert plan["source"] == "padchest" and plan["class_column"] == "padchest_class"
    assert plan["models"] == vindr["models"]  # the same four frozen checkpoints
    assert set(vindr["comparisons"]) < set(plan["comparisons"])
    clean = plan["comparisons"]["convnext_4site_vs_released"]
    assert (clean["a"], clean["b"]) == ("convnext_4site", "released")


def test_lockbox_runs_on_padchest(tmp_path):
    import torch

    from pneumonia_cxr.models import build_model

    raw, processed, runs = tmp_path / "raw", tmp_path / "processed", tmp_path / "runs"
    _write(raw, [_row(i) for i in range(36)])
    prepare_padchest(raw, processed, size=32, workers=1, target=1000, minimum=1)
    models = {}
    for i, key in enumerate(load_plan(PLAN)["models"]):
        run = runs / f"run{i}"
        run.mkdir(parents=True)
        cfg = TrainConfig(name=f"run{i}", arch="simple_cnn", pretrained=False, img_size=32, sources=["kermany"])
        torch.manual_seed(i)
        ckpt = {"config": cfg.to_dict(), "state_dict": build_model("simple_cnn", pretrained=False).state_dict(),
                "temperature": 1.0, "threshold": 0.5}  # fmt: skip
        torch.save(ckpt, run / "model.pt")
        (run / "config.json").write_text(json.dumps(cfg.to_dict()))
        models[key] = {"run": f"run{i}", "sha256": sha256_file(run / "model.pt")}
    plan = load_plan(PLAN) | {"models": models, "statistics": {"n_boot": 50, "seed": 0, "alpha": 0.05}}
    plan["local_calibration"] = {"n_local": [12], "repeats": 5, "target_sensitivity": 0.9, "seed": 0}
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(yaml.safe_dump(plan))
    out = tmp_path / "reports"
    result = run_lockbox(plan_path, runs_dir=runs, processed_dir=processed, raw_dir=raw, out_dir=out,
                         require_clean_git=False)  # fmt: skip
    assert result["data"] == {"images": 36, "pneumonia": 12, "no_finding": 12, "other_finding": 12}
    assert "convnext_4site_vs_released" in result["comparisons"] and result["decisions"]
    md = (out / "lockbox_padchest.md").read_text(encoding="utf-8")
    assert "Pre-registered comparisons" in md and "im00" not in md  # aggregate only
