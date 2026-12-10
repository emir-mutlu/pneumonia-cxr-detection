"""PadChest (Hospital San Juan, Alicante, Spain) -> test-only cached uint8 array + metadata.

This source is a **hold-out**: it is never trained, tuned or evaluated on by default. It is
opened exactly once, by ``pneumo lockbox configs/lockbox/padchest.yaml``, as pre-registered in
``docs/preregistration_padchest.md``. Every selection rule below is part of that registration.

Access: the request form on bimcv.cipf.es/bimcv-projects/padchest/ gives a download link. The
PadChest Research Use Agreement allows research use only and forbids passing on the data or the
link, so neither appears in this repository; only aggregate results are published.

Expected layout under ``data/raw/padchest/``::

    PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz   labels and DICOM metadata
    <ImageDir>.zip                                              16-bit PNGs, one archive per folder

Only the archives listed by ``pneumo padchest-select`` are needed (the full set is about 1 TB).
``pneumo prepare padchest`` caches each archive it finds, so an archive can be deleted once
cached, and assembles the test set when all of them are cached.

Test set (pre-registered):

* reports labelled by physicians (``MethodLabel == "Physician"``), not by the RNN labeller;
* frontal views (``Projection`` PA, AP or AP_horizontal) of patients aged 18 or over;
* at least one label, no ``exclude`` label, and not only ``unchanged``;
* one image per patient, chosen at random (seed 20261210), so the images are independent;
* label 1 if the labels include ``pneumonia`` or ``atypical pneumonia``; class ``no_finding`` if
  the only label is ``normal``, otherwise ``other``;
* archives taken in a random order (seed 20261211, independent of the labels) until the selected
  images include at least 400 pneumonia cases; all archives if there are fewer; below 200 the
  test is called off.

The report text is never loaded (only the columns in ``COLUMNS`` are read).
"""

from __future__ import annotations

import ast
import io
import json
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ..paths import DATA_PROCESSED, DATA_RAW, images_path, meta_path
from .imaging import CACHE_SIZE, resize_square, to_uint8_gray

SOURCE = "padchest"
RAW_NAME = "padchest"
LABELS_CSV = "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz"
COLUMNS = (
    "ImageID", "ImageDir", "StudyDate_DICOM", "PatientID", "PatientBirth", "PatientSex_DICOM", "Projection",
    "Manufacturer_DICOM", "PhotometricInterpretation_DICOM", "MethodLabel", "Labels",
)  # fmt: skip
FRONTAL = ("PA", "AP", "AP_horizontal")
MIN_AGE = 18
PNEUMONIA = frozenset({"pneumonia", "atypical pneumonia"})
NORMAL = "normal"
PATIENT_SEED = 20261210
ARCHIVE_SEED = 20261211
TARGET_POSITIVES = 400
MIN_POSITIVES = 200
MAX_SKIP_FRACTION = 0.01
# Label-free decoder check: images stored as MONOCHROME1 and MONOCHROME2 should look alike on
# average once decoded. A larger gap in median brightness means the inversion rule is wrong.
MAX_POLARITY_GAP = 0.15
PARTS = "padchest_parts"
CHUNK = 32  # images decoded per batch (16-bit PNGs are several MB each)


def labels_file(raw_dir: Path = DATA_RAW) -> Path:
    path = raw_dir / RAW_NAME / LABELS_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Request PadChest at bimcv.cipf.es/bimcv-projects/padchest/ and download only "
            f"{LABELS_CSV} first (see the docstring of pneumonia_cxr.data.padchest)."
        )
    return path


def read_labels_csv(path: Path) -> pd.DataFrame:
    """The metadata and label columns, as strings; the report text is not read."""
    df = pd.read_csv(path, usecols=lambda c: c in COLUMNS, dtype=str, keep_default_na=False)
    missing = sorted(set(COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"{path.name} has no column(s) {missing}")
    return df


def parse_labels(value) -> frozenset[str]:
    """``"['pneumonia', ' consolidation']"`` -> ``{'pneumonia', 'consolidation'}`` (lower case)."""
    if not isinstance(value, str) or not value.strip() or value.strip().lower() == "nan":
        return frozenset()
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        items = value.strip("[]").split(",")
    if isinstance(items, str):
        items = [items]
    return frozenset(s for s in (str(i).strip().strip("'\"").strip().lower() for i in items) if s and s != "nan")


def _age(df: pd.DataFrame) -> pd.Series:
    study_year = pd.to_numeric(df["StudyDate_DICOM"].str.strip().str[:4], errors="coerce")
    return study_year - pd.to_numeric(df["PatientBirth"], errors="coerce")


def candidate_images(df: pd.DataFrame, seed: int = PATIENT_SEED) -> pd.DataFrame:
    """The pre-registered test population over all archives: eligible images, one per patient."""
    labels = df["Labels"].map(parse_labels)
    age = _age(df)
    keep = (
        (df["MethodLabel"].str.strip() == "Physician")
        & df["Projection"].str.strip().isin(FRONTAL)
        & (age >= MIN_AGE)
        & labels.map(bool)
        & ~labels.map(lambda s: "exclude" in s)
        & ~labels.map(lambda s: s <= {"unchanged"})
    )
    kept = labels[keep]
    out = pd.DataFrame(
        {
            "image_id": df.loc[keep, "ImageID"].str.strip(),
            "image_dir": pd.to_numeric(df.loc[keep, "ImageDir"], errors="coerce"),
            "patient_id": df.loc[keep, "PatientID"].str.strip(),
            "label": kept.map(lambda s: int(bool(s & PNEUMONIA))),
            "padchest_class": kept.map(
                lambda s: "pneumonia" if s & PNEUMONIA else ("no_finding" if s == {NORMAL} else "other")
            ),
            "official_split": "test",
            "view": df.loc[keep, "Projection"].str.strip(),
            "sex": df.loc[keep, "PatientSex_DICOM"].str.strip(),
            "age": age[keep],
            "manufacturer": df.loc[keep, "Manufacturer_DICOM"].str.strip(),
            "photometric": df.loc[keep, "PhotometricInterpretation_DICOM"].str.strip(),
        }
    )
    out = out.dropna(subset=["image_dir"]).astype({"image_dir": int})
    out = out.drop_duplicates("image_id").sort_values("image_id", ignore_index=True)
    out["_draw"] = np.random.default_rng(seed).random(len(out))
    out = out.sort_values(["patient_id", "_draw"]).drop_duplicates("patient_id").drop(columns="_draw")
    return out.sort_values("image_id", ignore_index=True)


def select_archives(
    cands: pd.DataFrame, target: int = TARGET_POSITIVES, minimum: int = MIN_POSITIVES, seed: int = ARCHIVE_SEED
) -> list[int]:
    """Archives in a random order fixed by ``seed`` (it depends only on the archive numbers) until
    the selected images hold ``target`` pneumonia cases."""
    dirs = sorted(int(d) for d in cands["image_dir"].unique())
    positives = cands.groupby("image_dir")["label"].sum()
    chosen, total = [], 0
    for d in np.random.default_rng(seed).permutation(dirs):
        chosen.append(int(d))
        total += int(positives.get(d, 0))
        if total >= target:
            break
    if total < minimum:
        raise RuntimeError(
            f"Only {total} pneumonia cases meet the pre-registered criteria; the minimum is {minimum}, "
            "so the PadChest test is called off (docs/preregistration_padchest.md)."
        )
    return sorted(chosen)


def select_test_set(
    raw_dir: Path = DATA_RAW, target: int = TARGET_POSITIVES, minimum: int = MIN_POSITIVES
) -> tuple[pd.DataFrame, list[int]]:
    cands = candidate_images(read_labels_csv(labels_file(raw_dir)))
    archives = select_archives(cands, target, minimum)
    return cands[cands["image_dir"].isin(archives)].reset_index(drop=True), archives


def _counts(meta: pd.DataFrame) -> dict[str, int]:
    return {
        "images": int(len(meta)),
        "pneumonia": int(meta["label"].sum()),
        "no_finding": int((meta["padchest_class"] == "no_finding").sum()),
        "other_finding": int((meta["padchest_class"] == "other").sum()),
    }


def selection_summary(
    raw_dir: Path = DATA_RAW, target: int = TARGET_POSITIVES, minimum: int = MIN_POSITIVES
) -> dict:
    """Which archives to download, with aggregate counts (labels only; no image, no model)."""
    meta, archives = select_test_set(raw_dir, target, minimum)
    present = [a for a in archives if (raw_dir / RAW_NAME / f"{a}.zip").exists()]
    return {
        "archives": archives,
        "files_to_download": [f"{a}.zip" for a in archives if a not in present],
        "test_set": _counts(meta),
    }


def _decode(data: bytes) -> tuple[np.ndarray | None, dict]:
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            img = to_uint8_gray(np.asarray(im))  # 16-bit min-max, as for every 16-bit PNG
    except Exception as e:  # corrupt file or unsupported format: reported, never silently kept
        return None, {"error": type(e).__name__, "message": str(e)[:200]}
    return img, {"orig_h": int(img.height), "orig_w": int(img.width)}


def _cache_archive(archive: Path, rows: pd.DataFrame, part: Path, size: int, workers: int) -> None:
    """Decode one archive's selected images to ``part`` (an .npz), before any polarity inversion."""
    with zipfile.ZipFile(archive) as zf:
        members = {Path(n).name: n for n in zf.namelist() if n.lower().endswith(".png")}
        ids = rows["image_id"].tolist()
        images = np.zeros((len(ids), size, size), dtype=np.uint8)
        ok = np.zeros(len(ids), dtype=bool)
        orig = np.zeros((len(ids), 2), dtype=np.int32)
        errors = np.full(len(ids), "", dtype=object)
        with Pool(workers) as pool:
            for start in tqdm(range(0, len(ids), CHUNK), desc=f"{SOURCE} {archive.name}"):
                batch = ids[start : start + CHUNK]
                data = []
                for i in batch:
                    try:
                        data.append(zf.read(members[i]))
                    except KeyError:
                        data.append(b"")  # listed in the labels but not in the archive
                for j, (img, info) in enumerate(pool.map(_decode, data), start=start):
                    if img is None:
                        errors[j] = info["error"] if data[j - start] else "MissingFromArchive"
                        continue
                    images[j], ok[j], orig[j] = resize_square(img, size), True, (info["orig_h"], info["orig_w"])
    tmp = part.with_suffix(".tmp.npz")
    np.savez(tmp, image_id=np.array(ids), images=images, ok=ok, orig=orig, errors=errors.astype(str), size=size)
    tmp.replace(part)


def _part_is_current(part: Path, ids: list[str], size: int) -> bool:
    """A cached archive counts only if it holds exactly these images at this size."""
    if not part.exists():
        return False
    with np.load(part, allow_pickle=False) as p:
        return int(p["size"]) == size and p["image_id"].tolist() == ids


def _contact_sheet(images: np.ndarray, path: Path, n: int = 24, cols: int = 6, side: int = 128) -> None:
    """Random decoded images, no labels, for the account owner to check orientation and polarity
    locally. Stays in data/processed (never committed, never shown to anyone else)."""
    pick = np.random.default_rng(0).choice(len(images), min(n, len(images)), replace=False)
    rows = -(-len(pick) // cols)
    sheet = Image.new("L", (cols * side, rows * side))
    for k, i in enumerate(pick):
        tile = Image.fromarray(images[i]).resize((side, side), Image.Resampling.BILINEAR)
        sheet.paste(tile, ((k % cols) * side, (k // cols) * side))
    sheet.save(path)


def prepare_padchest(
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    size: int = CACHE_SIZE,
    workers: int = 8,
    target: int = TARGET_POSITIVES,
    minimum: int = MIN_POSITIVES,
    max_skip_fraction: float = MAX_SKIP_FRACTION,
) -> pd.DataFrame | None:
    """Cache every selected archive that is present; once all are cached, assemble the test set.
    Returns the metadata when complete, otherwise None (the summary lists what is missing). Labels
    are read only to select and store them; no model is involved, so the hold-out stays unopened."""
    meta, archives = select_test_set(raw_dir, target, minimum)
    parts = out_dir / PARTS
    parts.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{SOURCE}_summary.json"
    pending = []
    for a in archives:
        part = parts / f"{a}.npz"
        if _part_is_current(part, meta.loc[meta["image_dir"] == a, "image_id"].tolist(), size):
            continue
        archive = raw_dir / RAW_NAME / f"{a}.zip"
        if not archive.exists():
            pending.append(a)
            continue
        _cache_archive(archive, meta[meta["image_dir"] == a], part, size, workers)
    if pending:
        summary_path.write_text(json.dumps({
            "status": "incomplete",
            "cached_archives": len(archives) - len(pending),
            "archives_still_needed": [f"{a}.zip" for a in pending],
        }, indent=2))  # fmt: skip
        return None

    ids, images, ok, orig, errors = [], [], [], [], []
    for a in archives:
        with np.load(parts / f"{a}.npz", allow_pickle=False) as p:
            ids += p["image_id"].tolist()
            images.append(p["images"])
            ok.append(p["ok"])
            orig.append(p["orig"])
            errors += p["errors"].tolist()
    images, ok, orig = np.concatenate(images), np.concatenate(ok), np.concatenate(orig)
    meta = meta.set_index("image_id").loc[ids].reset_index()
    failed = [e for e, good in zip(errors, ok, strict=True) if not good]
    error_counts = pd.Series(failed, dtype=str).value_counts().to_dict()
    if len(failed) > max_skip_fraction * len(meta):
        raise RuntimeError(
            f"{len(failed)} of {len(meta)} selected PNGs could not be read ({error_counts}); "
            "fix the decoder or re-download the archives, then prepare again."
        )

    meta, images, orig = meta[ok].reset_index(drop=True), images[ok], orig[ok]
    invert = (meta["photometric"] == "MONOCHROME1").to_numpy()
    images[invert] = 255 - images[invert]  # bone bright, as for every other source
    brightness = images.reshape(len(images), -1).mean(axis=1) / 255.0
    medians = {k: float(np.median(brightness[(meta["photometric"] == k).to_numpy()]))
               for k in sorted(meta["photometric"].unique())}  # fmt: skip
    gap = abs(medians["MONOCHROME1"] - medians["MONOCHROME2"]) if {"MONOCHROME1", "MONOCHROME2"} <= set(medians) else 0.0
    if gap > MAX_POLARITY_GAP:
        raise RuntimeError(
            f"Polarity check failed: median brightness by stored polarity {medians} (gap {gap:.2f} > "
            f"{MAX_POLARITY_GAP}). The MONOCHROME1 inversion rule does not fit these PNGs; fix it before any model runs."
        )

    meta["orig_h"], meta["orig_w"] = orig[:, 0], orig[:, 1]
    meta["idx"] = np.arange(len(meta))
    meta["source"] = SOURCE
    meta["split"] = "test"  # test only: there is deliberately no train or val split
    cols = [
        "idx", "source", "image_id", "patient_id", "label", "padchest_class", "official_split", "view", "sex",
        "age", "manufacturer", "photometric", "image_dir", "orig_w", "orig_h", "split",
    ]  # fmt: skip
    meta = meta[cols]
    np.save(images_path(SOURCE, out_dir), images)
    meta.to_csv(meta_path(SOURCE, out_dir), index=False)
    _contact_sheet(images, out_dir / f"{SOURCE}_contact_sheet.png")
    summary = summarise(meta) | {
        "status": "complete",
        "archives": archives,
        "skipped_unreadable": {"count": len(failed), "errors": error_counts},
        "polarity_check": {"median_brightness": medians, "gap": gap, "max_gap": MAX_POLARITY_GAP},
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return meta


def finding_flags(image_ids, raw_dir: Path = DATA_RAW) -> pd.DataFrame | None:
    """1 where the physicians marked each other label, aligned with ``image_ids`` (None when the
    labels file is not there). Used to see which look-alikes cause false alarms."""
    path = raw_dir / RAW_NAME / LABELS_CSV
    if not path.exists():
        return None
    df = read_labels_csv(path).drop_duplicates("ImageID")
    labels = df.set_index(df["ImageID"].str.strip())["Labels"].map(parse_labels)
    sel = [labels.get(str(i), frozenset()) for i in image_ids]
    names = sorted(set().union(*sel) - PNEUMONIA - {NORMAL})
    return pd.DataFrame({n: [int(n in s) for s in sel] for n in names}, index=range(len(sel)))


def summarise(meta: pd.DataFrame) -> dict:
    """Aggregate counts only (safe to print and publish)."""

    def counts(col: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in meta[col].fillna("").replace("", "unknown").value_counts().items()}

    return {
        "splits": {"test": _counts(meta)},
        "patients": int(meta["patient_id"].nunique()),
        "sex": counts("sex"),
        "view": counts("view"),
        "manufacturer": counts("manufacturer"),
        "photometric": counts("photometric"),
        "age_years": {"median": float(meta["age"].median()) if len(meta) else None},
    }
