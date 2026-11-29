"""CheXpert selective preparation on a synthetic copy of its layout (no real patient data)."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pneumonia_cxr.data.chexpert import (
    FINDINGS,
    finding_flags,
    load_labels,
    prepare_chexpert,
    select_hard_negatives,
    select_patients,
)
from pneumonia_cxr.data.dataset import make_dataset
from pneumonia_cxr.data.remote_zip import LinkExpired
from pneumonia_cxr.evaluate import chexpert_subgroup_metrics, hard_negative_metrics

HEADER = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", "Enlarged Cardiomediastinum", "Cardiomegaly",
          "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
          "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding"]  # fmt: skip


def _row(patient: int, view: str, frontal: str, pneumonia, no_finding=None) -> dict:
    row = dict.fromkeys(HEADER)
    row.update({
        "Path": f"CheXpert-v1.0/train/patient{patient:05d}/study1/view1_{frontal.lower()}.jpg",
        "Sex": "Female" if patient % 2 else "Male", "Age": 30 + patient, "Frontal/Lateral": frontal,
        "AP/PA": view, "Pneumonia": pneumonia, "No Finding": no_finding,
        "Edema": 1.0 if patient % 7 == 0 else None,
    })  # fmt: skip
    return row


def _layout(tmp_path, n_patients: int = 30):
    raw = tmp_path / "raw" / "chexpert"
    raw.mkdir(parents=True)
    rows = []
    for p in range(1, n_patients + 1):
        rows.append(
            _row(p, "AP" if p % 3 else "PA", "Frontal", 1.0 if p % 5 == 0 else np.nan, 1.0 if p % 4 == 0 else None)
        )
        rows.append(_row(p, None, "Lateral", np.nan))  # laterals are never used
    rows.append(_row(n_patients + 1, "AP", "Frontal", -1.0))  # uncertain: excluded
    pd.DataFrame(rows, columns=HEADER).to_csv(raw / "train_cheXbert.csv", index=False)

    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(buf, "w") as zf:
        for row in rows:
            img = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, (40, 32), dtype=np.uint8)).save(img, format="JPEG")
            zf.writestr(row["Path"], img.getvalue())
    return raw, buf.getvalue()


class Fetch:
    def __init__(self, blob: bytes, fail_after: int | None = None, error=OSError):
        self.blob, self.calls, self.fail_after, self.error = blob, 0, fail_after, error

    def __call__(self, start, end):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise self.error("simulated network failure")
        return self.blob[start:end]


def test_labels_and_selection(tmp_path):
    raw, _ = _layout(tmp_path)
    meta = load_labels(raw / "train_cheXbert.csv")
    assert len(meta) == 30  # 30 frontal; laterals and the uncertain image dropped
    assert set(meta["view"]) == {"AP", "PA"} and meta["label"].sum() == 6
    assert (meta.loc[meta["label"] == 1, "chexpert_class"] == "pneumonia").all()
    chosen = select_patients(meta, n_other_patients=5, seed=0)
    positives = set(meta.loc[meta["label"] == 1, "patient_id"])
    assert positives <= set(chosen["patient_id"]) and chosen["patient_id"].nunique() == 6 + 5


def test_one_image_per_patient_keeps_a_pneumonia_image():
    rows = []
    for p in range(1, 21):
        for study in range(1, 5):  # four studies each; patients 1-5 have pneumonia on study 3 only
            label = int(p <= 5 and study == 3)
            rows.append({"image_id": f"CheXpert-v1.0/train/patient{p:05d}/study{study}/view1_frontal.jpg",
                         "patient_id": f"patient{p:05d}", "label": label})  # fmt: skip
    meta = pd.DataFrame(rows)
    one = select_patients(meta, n_other_patients=10, seed=3)
    assert len(one) == 15 and one["patient_id"].is_unique
    assert one.loc[one["patient_id"].isin([f"patient{p:05d}" for p in range(1, 6)]), "label"].eq(1).all()
    assert one["label"].sum() == 5
    everything = select_patients(meta, n_other_patients=10, seed=3, one_per_patient=False)
    assert len(everything) == 15 * 4


def test_prepare_end_to_end_and_resume(tmp_path):
    raw, blob = _layout(tmp_path)
    out = tmp_path / "processed"
    # First run: the network dies after the index and a few images -> partial progress is kept.
    first = Fetch(blob, fail_after=8)
    with pytest.raises(OSError, match="run the command again"):
        prepare_chexpert(raw.parent, out, size=16, n_other_patients=100, workers=1, fetcher=(len(blob), first))
    done = np.load(out / "chexpert_done.npy")
    assert 0 < done.sum() < len(done)
    # Second run downloads only what is missing.
    second = Fetch(blob)
    meta = prepare_chexpert(raw.parent, out, size=16, n_other_patients=100, workers=2, fetcher=(len(blob), second))
    assert len(meta) == 30 and second.calls - 2 <= (~done).sum() + 2  # index + missing images only
    images = np.load(out / "chexpert_images.npy")
    assert images.shape == (30, 16, 16) and (meta[["orig_w", "orig_h"]].to_numpy() == [32, 40]).all()
    assert set(meta["split"]) == {"train", "val", "test"}
    assert meta.groupby("patient_id")["split"].nunique().max() == 1
    summary = json.loads((out / "chexpert_summary.json").read_text())
    assert sum(s["images"] for s in summary["splits"].values()) == 30
    assert not (out / "chexpert_done.npy").exists()


def test_expired_link_keeps_progress(tmp_path):
    raw, blob = _layout(tmp_path)
    out = tmp_path / "processed"
    with pytest.raises(LinkExpired, match="fresh link"):
        prepare_chexpert(
            raw.parent, out, size=16, workers=1, fetcher=(len(blob), Fetch(blob, fail_after=6, error=LinkExpired))
        )
    assert (out / "chexpert_done.npy").exists()


def test_missing_labels_file_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="AIMI"):
        prepare_chexpert(tmp_path, tmp_path / "out")


def test_chexpert_subgroups():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "label": rng.integers(0, 2, n),
            "sex": rng.choice(["Female", "Male"], n),
            "age": rng.choice([30, 50, 70], n),
            "view": rng.choice(["AP", "PA"], n),
            "chexpert_class": "other",
        }
    )
    df.loc[df["label"] == 1, "chexpert_class"] = "pneumonia"
    df.loc[(df["label"] == 0) & (rng.random(n) < 0.5), "chexpert_class"] = "no_finding"
    df["prob"] = np.clip(df["label"] * 0.5 + rng.random(n) * 0.6, 0, 1)
    sub = chexpert_subgroup_metrics(df, 0.5)
    assert {"sex=Female", "age=<40", "age=60+", "view=AP", "view=PA", "pneumonia_vs_no_finding_only"} <= set(sub)


def test_finding_flags_follow_the_labels_file(tmp_path):
    raw, _ = _layout(tmp_path)
    meta = load_labels(raw / "train_cheXbert.csv")
    flags = finding_flags(meta["image_id"], raw.parent)
    assert list(flags.columns) == list(FINDINGS) and len(flags) == len(meta)
    edema = meta["patient_id"].str[-5:].astype(int).mod(7).eq(0)
    assert (flags["Edema"].astype(bool) == edema).all() and flags["Fracture"].sum() == 0
    assert finding_flags(meta["image_id"], tmp_path / "nowhere") is None


def test_hard_negative_selection_skips_positive_and_base_patients():
    labels = pd.DataFrame({"image_id": [f"p{i}/s{j}" for i in range(6) for j in range(2)],
                           "patient_id": [f"p{i}" for i in range(6) for _ in range(2)],
                           "label": [1, 0] + [0] * 10})  # fmt: skip
    flags = pd.DataFrame(0, index=labels.index, columns=list(FINDINGS))
    flags.loc[[1, 3, 5, 8], "Edema"] = 1  # p0 (has pneumonia), p1, p2 (in the base selection), p4
    out = select_hard_negatives(labels, flags, exclude={"p2"}, n_patients=10, seed=0)
    assert out["image_id"].tolist() == ["p1/s1", "p4/s0"]
    assert select_hard_negatives(labels, flags, exclude={"p2"}, n_patients=1, seed=0)["patient_id"].nunique() == 1


def _png_blobs(labels: pd.DataFrame, seed: int) -> dict[str, bytes]:
    rng, blobs = np.random.default_rng(seed), {}
    for image_id in labels["image_id"]:
        buf = io.BytesIO()
        Image.fromarray(rng.integers(1, 256, (40, 32), dtype=np.uint8)).save(buf, format="PNG")
        blobs[image_id.split("/", 2)[-1].replace(".jpg", ".png")] = buf.getvalue()
    return blobs


def test_look_alike_negatives_only_train_and_reuse_the_cache(tmp_path):
    raw, _ = _layout(tmp_path, n_patients=60)
    blobs = _png_blobs(load_labels(raw / "train_cheXbert.csv"), seed=3)
    out = tmp_path / "out"
    base = prepare_chexpert(raw.parent, out, size=16, n_other_patients=20, workers=2, source=DictSource(blobs))
    base_images = np.load(out / "chexpert_images.npy")
    second = DictSource(blobs)
    grown = prepare_chexpert(raw.parent, out, size=16, n_other_patients=20, workers=2, source=second,
                             n_hard_negative_patients=100)  # fmt: skip
    added = grown[grown["hard_negative"] == 1]
    assert len(added) > 0 and (added["split"] == "train").all() and (added["label"] == 0).all()
    assert second.reads == len(added)  # the earlier images are reused, only the new ones are downloaded
    kept = grown[grown["hard_negative"] == 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept[["image_id", "idx", "split"]], base[["image_id", "idx", "split"]])
    assert (np.load(out / "chexpert_images.npy")[base["idx"]] == base_images[base["idx"]]).all()
    assert not (out / "chexpert_images_prev.npy").exists()
    summary = json.loads((out / "chexpert_summary.json").read_text())
    assert summary["added_look_alike_negatives"] == len(added)
    n_train = int((grown["split"] == "train").sum())  # training uses them only when a config asks for them
    assert len(make_dataset("chexpert", "train", False, 16, out)) == n_train - len(added)
    assert len(make_dataset("chexpert", "train", False, 16, out, hard_negatives=True)) == n_train


def test_hard_negatives_rank_look_alikes_first():
    rng = np.random.default_rng(0)
    n = 600
    label = rng.integers(0, 2, n)
    edema = ((label == 0) & (rng.random(n) < 0.4)).astype(int)
    df = pd.DataFrame({"label": label})
    df["chexpert_class"] = np.where(label == 1, "pneumonia", np.where(edema == 1, "other", "no_finding"))
    df["prob"] = np.where(label == 1, 0.7, np.where(edema == 1, 0.65, 0.1)) + rng.normal(0, 0.1, n)  # edema looks alike
    flags = pd.DataFrame({"Edema": edema, "Fracture": np.zeros(n, dtype=int)})
    out = hard_negative_metrics(df, flags, threshold=0.5)
    assert list(out) == ["Edema", "No Finding"]  # hardest first; no image has a fracture
    assert out["Edema"]["auroc"] < 0.7 < out["No Finding"]["auroc"]
    assert out["Edema"]["flagged"] > 0.5 > out["No Finding"]["flagged"]


class DictSource:
    """Stands in for RedivisSource: one PNG per image, keyed like CheXpert Plus file names."""

    def __init__(self, blobs: dict[str, bytes]):
        self.blobs, self.reads = blobs, 0

    def resolve(self, image_id):
        key = image_id.split("/", 2)[-1].replace(".jpg", ".png")
        return key if key in self.blobs else None

    def size(self, key):
        return len(self.blobs[key])

    def read(self, key):
        self.reads += 1
        return self.blobs[key]


def test_prepare_from_file_source_skips_missing_images(tmp_path, capsys):
    raw, _ = _layout(tmp_path)
    labels = load_labels(raw / "train_cheXbert.csv")
    rng = np.random.default_rng(1)
    blobs = {}
    for image_id in labels["image_id"].iloc[1:]:  # the first image is absent from the source
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (40, 32), dtype=np.uint8)).save(buf, format="PNG")
        blobs[image_id.split("/", 2)[-1].replace(".jpg", ".png")] = buf.getvalue()
    source = DictSource(blobs)
    meta = prepare_chexpert(raw.parent, tmp_path / "out", size=16, n_other_patients=100, workers=2, source=source)
    assert len(meta) == 29 and source.reads == 29
    assert "1 selected images are not in the download source" in capsys.readouterr().out


def test_corrupt_source_image_is_skipped_not_retried(tmp_path, capsys):
    raw, _ = _layout(tmp_path)
    labels = load_labels(raw / "train_cheXbert.csv")
    rng = np.random.default_rng(2)
    blobs = {}
    for image_id in labels["image_id"]:
        buf = io.BytesIO()
        Image.fromarray(rng.integers(1, 256, (40, 32), dtype=np.uint8)).save(buf, format="PNG")
        blobs[image_id.split("/", 2)[-1].replace(".jpg", ".png")] = buf.getvalue()
    bad = sorted(blobs)[3]
    blobs[bad] = blobs[bad][:8] + b"\x00" * 64  # PNG signature, then garbage: an intact download of a broken file
    out = tmp_path / "out"
    meta = prepare_chexpert(raw.parent, out, size=16, n_other_patients=100, workers=2, source=DictSource(blobs))
    assert "1 images are corrupt at the source" in capsys.readouterr().out
    keys = meta["image_id"].str.split("/", n=2).str[-1].str.replace(".jpg", ".png")
    assert len(meta) == 29 and bad not in set(keys)
    images = np.load(out / "chexpert_images.npy")
    assert len(images) == 30 and (images[meta["idx"]].max(axis=(1, 2)) > 0).all()  # idx skips the blank row
    summary = json.loads((out / "chexpert_summary.json").read_text())
    assert summary["skipped"] == {"not_in_source": 0, "corrupt": 1}
    assert not (out / "chexpert_done.npy").exists()
