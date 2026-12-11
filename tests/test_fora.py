"""FORA hold-out and its grouped lock box, on tiny synthetic data (no real patient data)."""

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pneumonia_cxr.config import TrainConfig
from pneumonia_cxr.data.fora import (
    DENIED_FLAG,
    EXCLUDED,
    NO_FINDING,
    PNEUMONIA,
    black_area,
    decode_jls,
    fetch_images,
    finding_flags,
    load_images,
    prepare_fora,
    select_from_images,
    select_test_set,
    selection_summary,
    to_display,
)
from pneumonia_cxr.data.remote_zip import RemoteZip
from pneumonia_cxr.lockbox import decide_fora, load_plan, run_lockbox, sha256_file

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs" / "lockbox" / "fora.yaml"
FINDINGS = [*PNEUMONIA, *EXCLUDED, NO_FINDING, "Consolidation", "Pleural effusion"]


def _study(study, patient, labels, images, batch="00"):
    """One study: its labels (finding -> 1 / -1 / 0) and images (dicts of metadata overrides)."""
    return {"study": study, "patient": patient, "batch": batch, "labels": labels, "images": images}


def _write_tables(raw: Path, studies: list[dict]) -> None:
    """Label table and per-batch metadata laid out as the Hugging Face repository serves them."""
    base = raw / "fora"
    (base / "labels").mkdir(parents=True, exist_ok=True)
    (base / "metadata").mkdir(parents=True, exist_ok=True)
    rows = [{"study_uid": s["study"], "split": "train"} | {f: s["labels"].get(f, np.nan) for f in FINDINGS}
            for s in studies]  # fmt: skip
    pd.DataFrame(rows).to_csv(base / "labels" / "fora_cxr_labels.csv", index=False)
    by_batch = defaultdict(list)
    for s in studies:
        for k, im in enumerate(s["images"]):
            view = im.get("view", "PA")
            member = f"{s['study']}/{s['study']}_{view.lower().replace('-?', '')}{'' if k == 0 else f'-{k + 1}'}.jls"
            part = im.get("part", 0)
            by_batch[s["batch"]].append({
                "patient_uid": s["patient"], "study_uid": s["study"], "series_id": f"{view}-{k}",
                "batch_id": s["batch"], "split": "train", "days_since_first_study": 0,
                "patient_age_years": im.get("age", 50), "patient_sex": "MF"[k % 2], "view": view,
                "anatomy": "chest", "processing_state": "ORIGINAL", "rows": 30, "columns": 20,
                "inverted_from_monochrome1": im.get("inverted", False), "window_center": 2000.0,
                "window_width": 4000.0, "file": f"images/batch{s['batch']}/batch{s['batch']}_part{part}.zip::{member}",
                "Modality": "DX", "Manufacturer": "SIEMENS", "KVP": 120,
            })  # fmt: skip
    for batch, rows_b in by_batch.items():
        pd.DataFrame(rows_b).to_csv(base / "metadata" / f"batch{batch}_metadata.csv", index=False)


def _rule_studies() -> list[dict]:
    return [
        _study("s01a", "p01", {"Pneumonia": 1}, [{"age": 50}, {"view": "lateral", "age": 50}]),
        _study("s01b", "p01", {NO_FINDING: 1}, [{"age": 49}]),  # p01 is a pneumonia patient
        _study("s02", "p02", {"Pneumonia": -1}, [{"age": 60}]),  # uncertain only: left out
        _study("s03a", "p03", {"Bronchopneumonia": -1}, [{"age": 61}]),
        _study("s03b", "p03", {"Consolidation": 1}, [{"age": 62}]),  # uncertain outranks negative: left out
        _study("s04a", "p04", {"Pneumonia": 1, "COVID-19 pneumonia pattern": 1}, [{"age": 40}]),  # excluded
        _study("s04b", "p04", {"Pneumonia": 0}, [{"age": 41}]),  # pneumonia denied: a negative
        _study("s05a", "p05", {"Pneumonia": 1}, [{"view": "lateral", "age": 30}]),  # lateral: not eligible
        _study("s05b", "p05", {NO_FINDING: 1}, [{"view": "AP", "age": 30}]),
        _study("s06", "p06", {"Pneumonia": 1}, [{"age": None}]),  # no age: not eligible
        _study("s07", "p07", {}, [{"age": 70}]),  # the report gave no label at all: not eligible
        _study("s08", "p08", {"Bronchopneumonia": 1}, [{"view": "frontal-?", "age": 4.5}]),  # child
        _study("s09", "p09", {NO_FINDING: 1}, [{"view": "AP", "age": 1.25}]),
        _study("s10", "p10", {"Consolidation": 1}, [{"age": 75}]),
        _study("s11", "p11", {"Parapneumonic effusion": -1}, [{"age": 80}]),  # excluded
    ]


def test_selection_rules(tmp_path):
    _write_tables(tmp_path, _rule_studies())
    test, summary = select_test_set(tmp_path, negatives=10, minimum=1)
    assert test["patient_id"].is_unique
    assert set(test["patient_id"]) == {"p01", "p04", "p05", "p08", "p09", "p10"}
    by_patient = test.set_index("patient_id")
    assert by_patient.loc["p01", "image_id"] == "s01a/s01a_pa.jls"  # the pneumonia image, not the lateral
    assert by_patient.loc["p01", ["label", "fora_class", "age_group"]].tolist() == [1, "pneumonia", "adults"]
    assert by_patient.loc["p04", ["label", "fora_class"]].tolist() == [0, "other"]
    assert by_patient.loc["p05", "fora_class"] == "no_finding"
    assert by_patient.loc["p08", ["label", "age_group"]].tolist() == [1, "children"]
    assert by_patient.loc["p09", ["fora_class", "age_group"]].tolist() == ["no_finding", "children"]
    adults = summary["patients_by_group"]["adults"]
    assert adults["pneumonia_patients"] == 1 and adults["uncertain_patients_left_out"] == 2
    assert adults["negative_patients_available"] == 3 and not adults["called_off"]
    assert summary["test_set"]["children"] == {"images": 2, "pneumonia": 1, "no_finding": 1, "other_finding": 0}
    again, _ = select_test_set(tmp_path, negatives=10, minimum=1)
    assert again["image_id"].tolist() == test["image_id"].tolist()  # reproducible


def _many(n_pos: int, n_neg: int, age: float, prefix: str) -> list[dict]:
    """Studies s<prefix>000... of patients <prefix>p000... (never hex, so never inside a SHA-256)."""
    out = []
    for i in range(n_pos + n_neg):
        labels = {"Pneumonia": 1} if i < n_pos else {NO_FINDING: 1} if i % 2 else {"Consolidation": 1}
        out.append(_study(f"s{prefix}{i:03d}", f"{prefix}p{i:03d}", labels, [{"age": age, "part": i % 2}],
                          batch=f"{i % 3:02d}"))  # fmt: skip
    return out


def test_negative_sampling_weights_and_call_off(tmp_path):
    _write_tables(tmp_path, _many(5, 20, 50, "a") + _many(1, 3, 7, "c"))
    images = load_images(tmp_path)
    test, summary = select_from_images(images, negatives=8, minimum=2)
    assert summary["patients_by_group"]["children"]["called_off"]  # one positive child only
    assert set(test["age_group"]) == {"adults"}
    assert test["label"].sum() == 5 and (test["label"] == 0).sum() == 8
    assert set(test.loc[test["label"] == 0, "sampling_weight"]) == {20 / 8}
    assert set(test.loc[test["label"] == 1, "sampling_weight"]) == {1.0}
    again, _ = select_from_images(images, negatives=8, minimum=2)
    assert again["image_id"].tolist() == test["image_id"].tolist()
    assert summary["archives_with_selected_images"] == test["archive"].nunique()
    assert summary["estimated_download_gb"] >= 0
    with pytest.raises(RuntimeError, match="called off"):
        select_from_images(images, negatives=8, minimum=6)


def test_to_display_applies_the_window_then_min_max():
    pixels = np.array([[0, 1000, 2000, 3000, 4000]], dtype=np.uint16)
    windowed = np.asarray(to_display(pixels, 2000.0, 2000.0))
    assert windowed.tolist() == [[0, 0, 128, 255, 255]]
    plain = np.asarray(to_display(pixels, float("nan"), float("nan")))
    assert plain.tolist() == [[0, 64, 128, 191, 255]]


def test_black_area_marks_images_mostly_black():
    images = np.full((3, 10, 10), 200, dtype=np.uint8)
    images[0, :5] = 0  # half black
    images[1, :4] = 8  # exactly 40 % black: not more than the limit
    images[2, :3] = 9  # not black at all
    assert black_area(images, chunk=2).tolist() == ["large", "small", "small"]
    assert black_area(images[:0]).tolist() == []


def _npy(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, pixels.astype(np.uint16))
    return buf.getvalue()


def _fake_decoder(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data))


class _LocalFetch:
    def __init__(self, blob: bytes):
        self.blob = blob

    def __call__(self, start: int, end: int) -> bytes:
        return self.blob[start:end]


def _archives(test: pd.DataFrame, pixels=None, leave_out=()) -> dict[str, bytes]:
    """In-memory archives holding the selected members (some deliberately left out)."""
    rng = np.random.default_rng(0)
    blobs = {}
    for archive, rows in test.groupby("archive"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("unrelated/other.jls", b"not selected")
            for member in rows["image_id"]:
                if member not in leave_out:
                    data = (pixels or {}).get(member, rng.integers(0, 4096, (30, 20)))
                    zf.writestr(member, _npy(data))
        blobs[archive] = buf.getvalue()
    return blobs


def test_fetch_writes_selected_members_and_resumes(tmp_path):
    _write_tables(tmp_path, _many(4, 6, 50, "a") + _many(4, 6, 8, "c"))
    test, _ = select_test_set(tmp_path, negatives=6, minimum=1)
    lost = test["image_id"].iloc[3]
    blobs = _archives(test, leave_out={lost})
    opened = []

    def opener(archive: str) -> RemoteZip:
        opened.append(archive)
        return RemoteZip(_LocalFetch(blobs[archive]), len(blobs[archive]))

    def broken(archive: str) -> RemoteZip:
        raise OSError("connection reset")

    first = test["archive"].min()
    with pytest.raises(OSError, match="failed to download"):
        fetch_images(tmp_path, workers=2, open_archive=lambda a: broken(a) if a == first else opener(a),
                     negatives=6, minimum=1)  # fmt: skip
    status = fetch_images(tmp_path, workers=2, open_archive=opener, negatives=6, minimum=1)
    assert status["present"] == len(test) - 1 and status["missing_from_archive"] == 1
    assert not (tmp_path / "fora" / "images" / lost).exists()
    assert not list((tmp_path / "fora" / "images").rglob("*.part"))
    assert not (tmp_path / "fora" / "images" / "unrelated").exists()  # only selected members
    opened.clear()
    again = fetch_images(tmp_path, workers=2, open_archive=opener, negatives=6, minimum=1)
    assert opened == [] and again["written_this_run"] == 0  # nothing left to fetch
    summary = selection_summary(tmp_path, negatives=6, minimum=1)
    assert summary["images_fetched"] == len(test) - 1 and summary["images_to_fetch"] == 1


def test_prepare_decodes_checks_and_stops(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    _write_tables(raw, _many(4, 6, 50, "a") + _many(4, 6, 8, "c"))
    kw = {"negatives": 6, "minimum": 1, "size": 16, "workers": 1, "decoder": _fake_decoder}
    assert prepare_fora(raw, out, **kw) is None  # nothing fetched yet
    assert json.loads((out / "fora_summary.json").read_text())["status"] == "incomplete"

    test, _ = select_test_set(raw, negatives=6, minimum=1)
    lost, small_child = test["image_id"].iloc[0], test["image_id"].iloc[1]
    in_black_field = np.zeros((30, 20), dtype=np.uint16)
    in_black_field[:6] = 4000  # four fifths of the image black after decoding
    blobs = _archives(test, pixels={small_child: in_black_field}, leave_out={lost})
    fetch_images(raw, workers=1, negatives=6, minimum=1,
                 open_archive=lambda a: RemoteZip(_LocalFetch(blobs[a]), len(blobs[a])))  # fmt: skip
    with pytest.raises(RuntimeError, match="could not be read"):  # 1 of 20 missing is above 1 %
        prepare_fora(raw, out, **kw)
    meta = prepare_fora(raw, out, max_skip_fraction=0.1, **kw)
    assert len(meta) == len(test) - 1 and lost not in set(meta["image_id"])
    assert set(meta["split"]) == {"test"} and set(meta["age_group"]) == {"children", "adults"}
    images = np.load(out / "fora_images.npy")
    assert images.shape == (len(meta), 16, 16) and images.dtype == np.uint8
    done = json.loads((out / "fora_summary.json").read_text())
    assert done["status"] == "complete" and done["skipped_unreadable"]["errors"] == {"MissingFromArchive": 1}
    assert set(done["groups"]) == {"children", "adults"} and (out / "fora_contact_sheet.png").exists()
    saved = pd.read_csv(out / "fora_meta.csv").set_index("image_id")["black_area"]
    assert saved[small_child] == "large" and (saved.drop(small_child) == "small").all()
    assert sum(g["black_area"].get("large", 0) for g in done["groups"].values()) == 1


def test_polarity_check_stops_preparation(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    studies = _many(2, 2, 50, "a")
    for i, s in enumerate(studies):
        s["images"][0]["inverted"] = i % 2 == 0
    _write_tables(raw, studies)
    test, summary = select_test_set(raw, negatives=2, minimum=1)
    assert summary["selected_inverted_from_monochrome1"] == 2
    inverted = set(load_images(raw).query("inverted")["image_id"])
    bright, dark = np.full((30, 20), 4000), np.full((30, 20), 0)
    bright[0, 0], dark[0, 0] = 0, 4000  # mostly bright vs mostly dark after min-max
    pixels = {m: (bright if m in inverted else dark) for m in test["image_id"]}
    blobs = _archives(test, pixels=pixels)
    fetch_images(raw, workers=1, negatives=2, minimum=1,
                 open_archive=lambda a: RemoteZip(_LocalFetch(blobs[a]), len(blobs[a])))  # fmt: skip
    with pytest.raises(RuntimeError, match="Polarity check failed"):
        prepare_fora(raw, out, negatives=2, minimum=1, size=16, workers=1, decoder=_fake_decoder)


def test_finding_flags(tmp_path):
    _write_tables(tmp_path, _rule_studies())
    flags = finding_flags(["s04b", "s10", "s01a", "missing"], tmp_path)
    assert flags["Consolidation"].tolist() == [0, 1, 0, 0]
    assert flags[DENIED_FLAG].tolist() == [1, 0, 0, 0]
    assert not set(PNEUMONIA) & set(flags) and NO_FINDING not in flags and "split" not in flags
    assert finding_flags(["s01a"], tmp_path / "nowhere") is None


def test_fora_subgroups_include_black_area():
    from pneumonia_cxr.evaluate import fora_subgroup_metrics  # imports torch

    n = 80
    df = pd.DataFrame(
        {"label": np.tile([1, 0], n // 2), "prob": np.random.default_rng(0).random(n), "sex": "F", "age": 3.0,
         "manufacturer": "SIEMENS", "age_group": "children", "view": "PA", "anatomy": "chest", "modality": "CR",
         "processing_state": "ORIGINAL", "fora_class": np.tile(["pneumonia", "no_finding"], n // 2),
         "black_area": np.repeat(["large", "small"], n // 2)}
    )  # fmt: skip
    sub = fora_subgroup_metrics(df, threshold=0.5)
    assert sub["black_area=large"]["n"] == sub["black_area=small"]["n"] == n // 2
    assert sub["black_area=large"]["n_positive"] == n // 4


def test_fora_is_a_hold_out():
    import typer

    from pneumonia_cxr.cli import _sources
    from pneumonia_cxr.models import PRETRAINING_SOURCES
    from pneumonia_cxr.paths import HOLDOUT_SOURCES, SOURCES

    with pytest.raises(ValueError, match="hold-out"):
        TrainConfig(name="x", sources=["kermany", "fora"])
    assert "fora" in HOLDOUT_SOURCES and "fora" not in SOURCES
    with pytest.raises(typer.BadParameter):
        _sources("fora")  # `pneumo evaluate --source fora`
    assert "fora" not in PRETRAINING_SOURCES["rad_dino"]  # not in RAD-DINO's pre-training


def test_registered_plan():
    plan = load_plan(PLAN)
    padchest = load_plan(ROOT / "configs" / "lockbox" / "padchest.yaml")
    stage3 = json.loads((ROOT / "reports" / "compare_public_rad_dino.json").read_text())
    assert plan["source"] == "fora" and plan["rules"] == "fora" and plan["class_column"] == "fora_class"
    assert set(plan["groups"]) == {"children", "adults"} and plan["min_positives"] == 200
    assert {k: plan["models"][k] for k in padchest["models"]} == padchest["models"]  # the same frozen four
    assert plan["models"]["raddino_public"] == {k: stage3["candidate"][k] for k in ("run", "sha256")}
    primary = plan["comparisons"]["primary"]
    assert (primary["a"], primary["b"]) == ("raddino_public", "released")


def test_plan_rules_are_checked(tmp_path):
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    for broken in ({"groups": {"adults": plan["groups"]["adults"]}}, {"rules": "standard"}, {"rules": "other"}):
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(plan | broken))
        with pytest.raises(ValueError):
            load_plan(path)


def test_fora_decisions():
    b, w, nd = "better", "worse", "no detectable difference"

    def v(primary, adapt=nd, backbone=b):
        return {"primary": primary, "pediatric_adaptation": adapt, "raddino_vs_convnext": backbone}

    rules = decide_fora({"children": v(b, adapt=b), "adults": v(b)})
    assert [r["rule"] for r in rules] == ["F1", "F4"] and "keep recommending" in rules[1]["action"]
    assert "children and adults" in rules[0]["action"]
    rules = decide_fora({"children": v(b), "adults": v(w)})
    assert [r["rule"] for r in rules] == ["F2", "F4"] and "Withdraw" in rules[1]["action"]
    rules = decide_fora({"children": v(nd), "adults": v(nd, backbone=nd)})
    assert [r["rule"] for r in rules] == ["F3", "F4", "F5"] and "adults" in rules[2]["finding"]
    rules = decide_fora({"adults": v(b)})  # children called off
    assert [r["rule"] for r in rules] == ["F1"] and "limited to adults" in rules[0]["action"]


def test_jpeg_ls_round_trip():
    imagecodecs = pytest.importorskip("imagecodecs")
    pixels = np.random.default_rng(0).integers(0, 4096, (40, 30)).astype(np.uint16)
    assert np.array_equal(decode_jls(bytes(imagecodecs.jpegls_encode(pixels))), pixels)


def test_lockbox_runs_on_fora(tmp_path):
    import torch

    from pneumonia_cxr.models import build_model

    raw, processed, runs = tmp_path / "raw", tmp_path / "processed", tmp_path / "runs"
    _write_tables(raw, _many(6, 12, 50, "a") + _many(6, 12, 6, "c"))  # 10 of each group's 12 negatives drawn
    test, _ = select_test_set(raw, negatives=10, minimum=1)
    blobs = _archives(test)
    fetch_images(raw, workers=1, negatives=10, minimum=1,
                 open_archive=lambda a: RemoteZip(_LocalFetch(blobs[a]), len(blobs[a])))  # fmt: skip
    prepare_fora(raw, processed, negatives=10, minimum=1, size=32, workers=1, decoder=_fake_decoder)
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
    plan |= {"min_positives": 2, "local_calibration": {"n_local": [8], "repeats": 5, "target_sensitivity": 0.9,
                                                       "seed": 0}}  # fmt: skip
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(yaml.safe_dump(plan))
    out = tmp_path / "reports"
    result = run_lockbox(plan_path, runs_dir=runs, processed_dir=processed, raw_dir=raw, out_dir=out,
                         require_clean_git=False)  # fmt: skip
    assert set(result["groups"]) == {"children", "adults"} and result["called_off"] == []
    assert result["data"]["images"] == 32 and result["data"]["pneumonia"] == 12
    adults = result["groups"]["adults"]
    assert adults["data"]["images"] == 16 and adults["data"]["pneumonia"] == 6
    assert adults["data"]["no_finding"] + adults["data"]["other_finding"] == 10
    assert set(adults["comparisons"]) == set(plan["comparisons"])
    m = adults["models"]["raddino_public"]
    assert m["prevalence"] == pytest.approx(6 / 16)  # the test set's own (case-control) prevalence
    assert m["population_prevalence"] == pytest.approx(6 / 18) and "ppv_at_population_prevalence" in m
    assert "hard_negatives" in m and "subgroups" in m and len(m["local_calibration"]) == 1
    assert [r["rule"] for r in result["decisions"]][0] in ("F1", "F2", "F3")
    md = (out / "lockbox_fora.md").read_text(encoding="utf-8")
    assert "Children (under 18)" in md and "Adults (18 or over)" in md and "Decisions" in md
    for ids in (test["image_id"], test["study_id"], test["patient_id"]):  # aggregate only
        assert not any(i in md for i in ids)
    with pytest.raises(RuntimeError, match="already opened"):
        run_lockbox(plan_path, runs_dir=runs, processed_dir=processed, raw_dir=raw, out_dir=out,
                    require_clean_git=False)  # fmt: skip
