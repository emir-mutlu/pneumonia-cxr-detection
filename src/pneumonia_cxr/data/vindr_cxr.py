"""VinDr-CXR test set (Vietnam, adults, two Hanoi hospitals) -> cached uint8 array + metadata.

This source is a **hold-out**: it is never trained, tuned or evaluated on by default. It is
opened exactly once, by ``pneumo lockbox configs/lockbox/vindr_cxr.yaml``, as pre-registered in
``docs/preregistration_vindr_cxr.md``. Only the official test split (3,000 PA images, labels by
the consensus of five radiologists) is used; the training split is never downloaded.

PhysioNet credentialed-access data (PhysioNet Credentialed Health Data License 1.5.0): a
credentialed account, the CITI "Data or Specimens Only Research" course and the signed data use
agreement are needed. Download only the test images and the labels with the official client::

    physionet download vindr-cxr --version 1.0.0 --include "test/*" --include "annotations/*" \
        --include SHA256SUMS.txt --jobs 8 --output data/raw/vindr-cxr

The images are never redistributed by this project; only aggregate metrics are published.

Labels come from ``annotations/image_labels_test.csv`` (one row per image):

* ``Pneumonia`` (a global label, i.e. the radiologists' impression) -> label 1
* ``No finding`` only                                               -> label 0
* anything else (tuberculosis, lung tumour, COPD, effusion, ...)    -> label 0 (hard negatives)

The dataset has no patient identifiers, so every image is treated as its own patient.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..paths import DATA_PROCESSED, DATA_RAW, images_path, meta_path
from .imaging import CACHE_SIZE, dicom_to_gray, resize_square
from .vindr_pcxr import acquisition_info, parse_age_years

SOURCE = "vindr_cxr"
RAW_NAME = "vindr-cxr"
LABELS = ("annotations", "image_labels_test.csv")
IMAGES = "test"
ID_COLUMNS = ("image_id", "rad_id")  # compared lower-case; the test file has no radiologist column
PNEUMONIA = "pneumonia"
NO_FINDING = "no finding"
# Undecodable files (corrupt or an unsupported codec) are excluded and counted, up to this share;
# beyond it preparation stops so the decoder can be fixed before any model sees the data.
MAX_SKIP_FRACTION = 0.01


def _child(folder: Path, name: str) -> Path | None:
    """``folder / name``, matched case-insensitively (the dataset page writes 'Test', 'Annotations')."""
    if (folder / name).exists():
        return folder / name
    if folder.is_dir():
        for child in folder.iterdir():
            if child.name.lower() == name.lower():
                return child
    return None


def locate_root(raw: Path) -> Path:
    """The folder holding ``annotations/`` and ``test/``: ``raw`` itself or a version folder
    below it (download clients may add ``1.0.0/`` or ``files/vindr-cxr/1.0.0/``)."""
    candidates = [raw, *sorted(p for p in raw.rglob("*") if p.is_dir() and len(p.relative_to(raw).parts) <= 3)]
    for folder in candidates:
        labels = _child(folder, LABELS[0])
        if labels is not None and _child(labels, LABELS[1]) is not None:
            return folder
    raise FileNotFoundError(
        f"No {'/'.join(LABELS)} under {raw}. Download the VinDr-CXR test set from PhysioNet "
        "(see the docstring of pneumonia_cxr.data.vindr_cxr)."
    )


def _labels_table(root: Path) -> pd.DataFrame:
    df = pd.read_csv(_child(_child(root, LABELS[0]), LABELS[1]))
    df.columns = [c.strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    for need in ("image_id", PNEUMONIA, NO_FINDING):
        if need not in lower:
            raise ValueError(f"image_labels_test.csv has no '{need}' column; columns: {list(df.columns)}")
    if df[lower["image_id"]].duplicated().any():
        raise ValueError("image_labels_test.csv has several rows per image; expected one consensus row each.")
    return df.rename(columns={lower["image_id"]: "image_id"})


def _label_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.lower() not in ID_COLUMNS]


def load_labels(root: Path) -> pd.DataFrame:
    """One row per test image with the binary label, a coarse class and its DICOM path."""
    df = _labels_table(root)
    labels = _label_columns(df)
    flags = (df[labels].fillna(0).astype(float) > 0).astype(int)
    col = {c.lower(): c for c in labels}
    positive = flags[col[PNEUMONIA]]
    no_finding_only = (flags[col[NO_FINDING]] == 1) & (flags.sum(axis=1) == 1)
    images = _child(root, IMAGES)
    folder = images.name if images is not None else IMAGES
    return pd.DataFrame(
        {
            "image_id": df["image_id"].astype(str),
            "official_split": "test",
            "label": positive.to_numpy(),
            "vindr_class": np.select([positive == 1, no_finding_only], ["pneumonia", "no_finding"], "other"),
            "file": [f"{folder}/{i}.dicom" for i in df["image_id"].astype(str)],
        }
    )


def finding_flags(image_ids, raw_dir: Path = DATA_RAW) -> pd.DataFrame | None:
    """1 where the radiologists marked each other finding or diagnosis, aligned with ``image_ids``
    (None when the labels file is not there). Used to see which look-alikes cause false alarms."""
    try:
        root = locate_root(raw_dir / RAW_NAME)
    except FileNotFoundError:
        return None
    df = _labels_table(root).set_index("image_id")
    others = [c for c in _label_columns(df.reset_index()) if c.lower() not in (PNEUMONIA, NO_FINDING)]
    flags = (df[others].fillna(0).astype(float) > 0).astype(int)
    return flags.reindex([str(i) for i in image_ids]).fillna(0).astype(int).reset_index(drop=True)


def _read_dicom(args: tuple[str, int]) -> tuple[np.ndarray | None, dict]:
    import pydicom

    path, size = args
    try:
        ds = pydicom.dcmread(path)
        img = dicom_to_gray(ds)  # stored window applied, MONOCHROME1 inverted
    except Exception as e:  # corrupt file or missing codec plugin: reported, never silently kept
        return None, {"error": type(e).__name__, "message": str(e)[:200]}
    info = {
        "orig_h": int(img.height),
        "orig_w": int(img.width),
        "view": str(getattr(ds, "ViewPosition", "") or ""),
        "sex": str(getattr(ds, "PatientSex", "") or ""),
        "age": parse_age_years(getattr(ds, "PatientAge", "") or ""),
        "manufacturer": str(getattr(ds, "Manufacturer", "") or ""),
        **acquisition_info(ds),
    }
    return resize_square(img, size), info


def prepare_vindr_cxr(
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    size: int = CACHE_SIZE,
    workers: int = 8,
    max_skip_fraction: float = MAX_SKIP_FRACTION,
) -> pd.DataFrame:
    """Decode the test DICOMs with the same pipeline as every other hospital. Reads labels only
    to store them next to the images; no model is involved, so the hold-out stays unopened."""
    root = locate_root(raw_dir / RAW_NAME)
    meta = load_labels(root).sort_values("image_id", ignore_index=True)
    missing = [f for f in meta["file"] if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(meta)} test DICOM files are missing under {root}.")

    tasks = [(str(root / f), size) for f in meta["file"]]
    arrays, infos = [], []
    with Pool(workers) as pool:
        for arr, info in tqdm(pool.imap(_read_dicom, tasks, chunksize=16), total=len(tasks), desc=SOURCE):
            arrays.append(arr)
            infos.append(info)
    failed = [i for i, a in enumerate(arrays) if a is None]
    errors = pd.Series([infos[i]["error"] for i in failed]).value_counts().to_dict()
    if len(failed) > max_skip_fraction * len(meta):
        example = infos[failed[0]]["message"]
        raise RuntimeError(
            f"{len(failed)} of {len(meta)} DICOMs could not be decoded ({errors}), e.g. '{example}'. "
            "JPEG 2000 files need `pip install pylibjpeg-openjpeg`; fix the decoder and prepare again."
        )
    keep = [i for i, a in enumerate(arrays) if a is not None]
    meta = pd.concat([meta.iloc[keep].reset_index(drop=True), pd.DataFrame([infos[i] for i in keep])], axis=1)
    meta["patient_id"] = meta["image_id"]  # no patient ids in this dataset
    meta["idx"] = np.arange(len(meta))
    meta["source"] = SOURCE
    meta["split"] = "test"  # test only: there is deliberately no train or val split

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(images_path(SOURCE, out_dir), np.stack([arrays[i] for i in keep]).astype(np.uint8))
    cols = [
        "idx", "source", "image_id", "patient_id", "label", "vindr_class", "official_split", "view", "sex",
        "age", "manufacturer", "photometric", "transfer_syntax", "bits_stored", "orig_w", "orig_h", "split",
    ]  # fmt: skip
    meta = meta[cols]
    meta.to_csv(meta_path(SOURCE, out_dir), index=False)
    summary = summarise(meta) | {"skipped_undecodable": {"count": len(failed), "errors": errors}}
    (out_dir / f"{SOURCE}_summary.json").write_text(json.dumps(summary, indent=2))
    return meta


def summarise(meta: pd.DataFrame) -> dict:
    """Aggregate counts only (safe to print and publish)."""

    def counts(col: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in meta[col].fillna("").replace("", "unknown").value_counts().items()}

    known_age = meta["age"] >= 0
    return {
        "splits": {
            split: {
                "images": int(len(g)),
                "pneumonia": int(g["label"].sum()),
                "no_finding": int((g["vindr_class"] == "no_finding").sum()),
                "other_finding": int((g["vindr_class"] == "other").sum()),
            }
            for split, g in meta.groupby("split")
        },
        "sex": counts("sex"),
        "view": counts("view"),
        "manufacturer": counts("manufacturer"),
        "photometric": counts("photometric"),
        "transfer_syntax": counts("transfer_syntax"),
        "age_years": {
            "known": int(known_age.sum()),
            "median": float(meta.loc[known_age, "age"].median()) if known_age.any() else None,
        },
    }
