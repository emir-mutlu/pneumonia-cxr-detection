"""FORA (Istanbul Medipol University hospitals, Turkey) -> test-only cached uint8 array + metadata.

This source is a **hold-out**: it is never trained, tuned or evaluated on by default. It is opened
exactly once, by ``pneumo lockbox configs/lockbox/fora.yaml``, as pre-registered in
``docs/preregistration_fora.md``. Every selection rule below is part of that registration.

Access: the Hugging Face dataset ``Forithmus/FORA`` is gated; the account owner accepted its
terms. Licence CC BY-NC-SA 4.0 plus the gate's terms: research and education only, no
redistribution of the dataset or any part of it. Images, labels and patient-level rows stay on
this computer; only aggregate results are published.

Local layout under ``data/raw/fora/`` (revision ``42772df``; the tables were downloaded once, the
reports never)::

    labels/fora_cxr_labels.csv       one row per study: 311 findings mined from the report by a
                                     language model (1 asserted, -1 uncertain, 0 denied, empty)
    metadata/batchNN_metadata.csv    one row per image: age, sex, view, scanner, display window,
                                     file = "<archive>::<member>"
    images/<member>                  the selected images only (16-bit JPEG-LS), written by
                                     ``pneumo fora-fetch``

The 392 image archives (1.8 TB) are never downloaded whole. ``pneumo fora-fetch`` reads each
needed archive's index and then each selected image with one HTTP Range request from the signed
URL the Hub redirects to (``remote_zip``), checks its CRC-32 and writes it; the URL expires and is
then resolved again. ``pneumo prepare fora`` reads only local files.

Test set (pre-registered):

* every batch and both of FORA's own splits (this project never trains on FORA);
* eligible image: frontal view (PA, AP or frontal of unknown projection), age recorded, and a
  study whose report gave at least one label;
* class of an image, from its study's labels: *excluded* if a COVID-19 pneumonia pattern, a
  non-infectious pneumonia or a parapneumonic effusion is asserted or uncertain; otherwise
  *pneumonia* if pneumonia or an infectious subtype is asserted, *uncertain* if one of them is
  uncertain, else *negative*;
* one image per patient: the patient's class is the highest among their eligible images
  (pneumonia > uncertain > negative) and one image of that class is drawn at random
  (seed 20261211);
* age group at that image: children (under 18) and adults (18 or over), analysed separately;
* uncertain patients are left out; every pneumonia patient is kept and 4,000 negative patients per
  group are drawn at random (seed 20261212); a group with fewer than 200 pneumonia patients is
  called off;
* negatives are ``no_finding`` when the report asserts a normal study, otherwise ``other``.

Preprocessing: JPEG-LS decoded (``imagecodecs``), the scanner's display window applied (stored in
the released pixel values), min-max to 8 bit, 256 px cache. No inversion: the providers already
inverted MONOCHROME1 images.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ..paths import DATA_PROCESSED, DATA_RAW, images_path, meta_path
from .imaging import CACHE_SIZE, contact_sheet, resize_square, to_uint8_gray
from .remote_zip import LinkExpired, RefreshingFetch, RemoteZip

SOURCE = "fora"
RAW_NAME = "fora"
REPO_ID = "Forithmus/FORA"
REVISION = "42772df7fa714cd35abd3c4245e3de9e44916f2f"
LABELS_CSV = "labels/fora_cxr_labels.csv"
METADATA_DIR = "metadata"
IMAGES_DIR = "images"
FETCH_STATUS = "fetch_status.json"
META_COLUMNS = (
    "patient_uid", "study_uid", "batch_id", "split", "patient_age_years", "patient_sex", "view", "anatomy",
    "processing_state", "rows", "columns", "inverted_from_monochrome1", "window_center", "window_width", "file",
    "Modality", "Manufacturer",
)  # fmt: skip

FRONTAL = ("PA", "AP", "frontal-?")
ADULT_AGE = 18
GROUPS = ("children", "adults")
# Infectious pneumonia: the positive class when asserted.
PNEUMONIA = (
    "Pneumonia", "Lobar pneumonia", "Bronchopneumonia", "Round pneumonia", "Necrotizing pneumonia",
    "Aspiration pneumonia / pneumonitis", "Viral pneumonia pattern (general, non-COVID)",
    "Pneumocystis pneumonia (PCP/PJP)",
)  # fmt: skip
# Asserted or uncertain, these put a study outside both classes: COVID-19 is not the question
# (the models learnt from pre-COVID pneumonia), the others are not infectious pneumonia or imply it.
EXCLUDED = (
    "COVID-19 pneumonia pattern", "Chronic eosinophilic pneumonia (CEP)",
    "Cryptogenic organizing pneumonia (COP/BOOP)", "Exogenous lipoid pneumonia",
    "Radiation pneumonitis / radiation-induced lung disease", "Parapneumonic effusion",
)  # fmt: skip
NO_FINDING = "No Finding / Normal study"
DENIED_FLAG = "Pneumonia denied in the report"
CLASS_RANK = {"pneumonia": 0, "uncertain": 1, "negative": 2}

IMAGE_SEED = 20261211
NEGATIVE_SEED = 20261212
NEGATIVES_PER_GROUP = 4000
MIN_POSITIVES = 200
MAX_SKIP_FRACTION = 0.01
# Label-free decoder check: images the providers inverted from MONOCHROME1 and images stored as
# MONOCHROME2 should look alike on average once decoded.
MAX_POLARITY_GAP = 0.15
# Descriptive subgroup, added after decoder check 2 and before opening: Fujifilm and Konica Minolta
# store the plate's unexposed area as black, so a small child can sit inside a large black field.
BLACK_LEVEL = 8  # a cached pixel at most this (of 255) counts as black
LARGE_BLACK_AREA = 0.4  # "large" when more than this share of the cached image is black
# For download estimates only: the dataset card's total size over the pixels of all its images.
DATASET_BYTES = 1.80e12
CHUNK_ROWS = 20000


def raw_root(raw_dir: Path = DATA_RAW) -> Path:
    return raw_dir / RAW_NAME


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. With access to {REPO_ID} granted, download only labels/, metadata/ and splits.csv "
            f"at revision {REVISION[:7]} into data/raw/fora/ (see docs/DATASETS.md); the reports are not needed."
        )
    return path


def read_labels(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Per study: the label columns that decide the class, and whether the report gave any label."""
    path = _require(raw_root(raw_dir) / LABELS_CSV)
    wanted = ["study_uid", *PNEUMONIA, *EXCLUDED, NO_FINDING]
    missing = sorted(set(wanted) - set(pd.read_csv(path, nrows=0).columns))
    if missing:
        raise ValueError(f"{path.name} has no column(s) {missing}")
    parts = []
    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS, dtype={"study_uid": str}):
        part = chunk[wanted].copy()
        part["any_label"] = chunk.drop(columns=["study_uid", "split"], errors="ignore").notna().any(axis=1)
        parts.append(part)
    labels = pd.concat(parts, ignore_index=True).drop_duplicates("study_uid")
    return labels.set_index("study_uid")


def read_metadata(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """One row per image, only the columns this project uses."""
    folder = _require(raw_root(raw_dir) / METADATA_DIR)
    files = sorted(folder.glob("batch*_metadata.csv"))
    if not files:
        raise FileNotFoundError(f"No batchNN_metadata.csv in {folder}")
    ids = {c: str for c in ("patient_uid", "study_uid", "batch_id", "file", "patient_sex")}
    meta = pd.concat(
        [pd.read_csv(f, usecols=lambda c: c in META_COLUMNS, dtype=ids) for f in files], ignore_index=True
    )
    missing = sorted(set(META_COLUMNS) - set(meta.columns))
    if missing:
        raise ValueError(f"FORA metadata has no column(s) {missing}")
    return meta


def load_images(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Every image with the project's column names, joined with its study's labels."""
    meta = read_metadata(raw_dir)
    archive_member = meta["file"].str.split("::", n=1, expand=True)
    images = pd.DataFrame({
        "image_id": archive_member[1],
        "archive": archive_member[0],
        "patient_id": meta["patient_uid"],
        "study_id": meta["study_uid"],
        "batch_id": meta["batch_id"],
        "official_split": meta["split"],
        "age": pd.to_numeric(meta["patient_age_years"], errors="coerce"),
        "sex": meta["patient_sex"].fillna("unknown").replace("", "unknown"),
        "view": meta["view"].fillna("unknown"),
        "anatomy": meta["anatomy"].fillna("unknown"),
        "processing_state": meta["processing_state"].fillna("unknown"),
        "modality": meta["Modality"].fillna("unknown"),
        "manufacturer": meta["Manufacturer"].fillna("unknown"),
        "inverted": meta["inverted_from_monochrome1"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"]),
        "window_center": pd.to_numeric(meta["window_center"], errors="coerce"),
        "window_width": pd.to_numeric(meta["window_width"], errors="coerce"),
        "rows": pd.to_numeric(meta["rows"], errors="coerce"),
        "columns": pd.to_numeric(meta["columns"], errors="coerce"),
    })  # fmt: skip
    return images.join(read_labels(raw_dir), on="study_id")


def eligible(images: pd.DataFrame) -> pd.Series:
    """Frontal view, age recorded, and a report that gave at least one label."""
    has_label = images["any_label"].astype("boolean").fillna(False).astype(bool)
    return images["view"].isin(FRONTAL) & images["age"].notna() & has_label


def image_classes(images: pd.DataFrame) -> pd.Series:
    """'excluded' / 'pneumonia' / 'uncertain' / 'negative', from each image's study labels."""
    pneumonia = images[list(PNEUMONIA)]
    excluded = images[list(EXCLUDED)].isin([1, -1]).any(axis=1)
    asserted = (pneumonia == 1).any(axis=1)
    uncertain = (pneumonia == -1).any(axis=1)
    classes = np.select([excluded, asserted, uncertain], ["excluded", "pneumonia", "uncertain"], "negative")
    return pd.Series(classes, index=images.index)


def candidate_patients(images: pd.DataFrame, seed: int = IMAGE_SEED) -> pd.DataFrame:
    """One eligible image per patient: of the patient's highest class (pneumonia > uncertain >
    negative), drawn at random; with its age group."""
    e = images[eligible(images)].assign(image_class=lambda d: image_classes(d))
    e = e[e["image_class"] != "excluded"].sort_values("image_id", ignore_index=True)
    e["_draw"] = np.random.default_rng(seed).random(len(e))
    e["_rank"] = e["image_class"].map(CLASS_RANK)
    e = e.sort_values(["patient_id", "_rank", "_draw"]).drop_duplicates("patient_id")
    e["age_group"] = np.where(e["age"] < ADULT_AGE, "children", "adults")
    return e.drop(columns=["_draw", "_rank"]).sort_values("image_id", ignore_index=True)


def _bytes_per_pixel(images: pd.DataFrame) -> float:
    return DATASET_BYTES / float((images["rows"] * images["columns"]).sum())


def select_from_images(
    images: pd.DataFrame,
    negatives: int = NEGATIVES_PER_GROUP,
    minimum: int = MIN_POSITIVES,
    image_seed: int = IMAGE_SEED,
    negative_seed: int = NEGATIVE_SEED,
) -> tuple[pd.DataFrame, dict]:
    """The pre-registered test set and aggregate counts of every step (no image, no model)."""
    cands = candidate_patients(images, image_seed)
    parts, groups = [], {}
    for gi, group in enumerate(GROUPS):
        c = cands[cands["age_group"] == group]
        pos = c[c["image_class"] == "pneumonia"]
        neg = c[c["image_class"] == "negative"].sort_values("patient_id", ignore_index=True)
        draw = np.random.default_rng([negative_seed, gi]).random(len(neg))
        take = neg.iloc[np.argsort(draw, kind="stable")[:negatives]]
        groups[group] = {
            "pneumonia_patients": int(len(pos)),
            "uncertain_patients_left_out": int((c["image_class"] == "uncertain").sum()),
            "negative_patients_available": int(len(neg)),
            "negative_patients_selected": int(len(take)),
            "called_off": bool(len(pos) < minimum),
        }
        if groups[group]["called_off"]:
            continue
        weight = len(neg) / len(take) if len(take) else 1.0  # undoes the negative sampling (population prevalence)
        parts += [pos.assign(sampling_weight=1.0), take.assign(sampling_weight=weight)]
    if not parts:
        raise RuntimeError(
            f"Every age group has fewer than {minimum} pneumonia patients that meet the pre-registered criteria, "
            "so the FORA test is called off (docs/preregistration_fora.md)."
        )
    test = pd.concat(parts, ignore_index=True).sort_values("image_id", ignore_index=True)
    test["label"] = (test["image_class"] == "pneumonia").astype(int)
    normal = test[NO_FINDING].eq(1).to_numpy()
    test["fora_class"] = np.where(test["label"] == 1, "pneumonia", np.where(normal, "no_finding", "other"))

    is_eligible = eligible(images)
    classes = image_classes(images[is_eligible])
    summary = {
        "revision": REVISION,
        "images_in_metadata": int(len(images)),
        "frontal_images": int(images["view"].isin(FRONTAL).sum()),
        "eligible_images": int(is_eligible.sum()),
        "eligible_images_by_class": {str(k): int(v) for k, v in classes.value_counts().items()},
        "patients_by_group": groups,
        "test_set": _counts(test),
        # Decoder check 1 compares these with the rest; it can only catch an error if both kinds are selected.
        "selected_inverted_from_monochrome1": int(test["inverted"].sum()),
        "archives_with_selected_images": int(test["archive"].nunique()),
        "estimated_download_gb": round(
            float((test["rows"] * test["columns"]).sum()) * _bytes_per_pixel(images) / 1e9, 1
        ),
    }
    return test, summary


def select_test_set(
    raw_dir: Path = DATA_RAW, negatives: int = NEGATIVES_PER_GROUP, minimum: int = MIN_POSITIVES
) -> tuple[pd.DataFrame, dict]:
    return select_from_images(load_images(raw_dir), negatives, minimum)


def _counts(meta: pd.DataFrame) -> dict:
    def one(df: pd.DataFrame) -> dict[str, int]:
        return {
            "images": int(len(df)),
            "pneumonia": int(df["label"].sum()),
            "no_finding": int((df["fora_class"] == "no_finding").sum()),
            "other_finding": int((df["fora_class"] == "other").sum()),
        }

    return {"all": one(meta)} | {g: one(meta[meta["age_group"] == g]) for g in GROUPS}


def _image_path(raw_dir: Path, image_id: str) -> Path:
    return raw_root(raw_dir) / IMAGES_DIR / image_id


def _fetch_status(raw_dir: Path) -> dict:
    path = raw_root(raw_dir) / FETCH_STATUS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def selection_summary(
    raw_dir: Path = DATA_RAW, negatives: int = NEGATIVES_PER_GROUP, minimum: int = MIN_POSITIVES
) -> dict:
    """What `pneumo fora-select` prints: aggregate counts and the download still needed."""
    test, summary = select_test_set(raw_dir, negatives, minimum)
    present = test["image_id"].map(lambda i: _image_path(raw_dir, i).exists())
    summary["images_fetched"] = int(present.sum())
    summary["images_to_fetch"] = int((~present).sum())
    return summary


# --------------------------------------------------------------------------- fetching


def hf_fetcher(
    filename: str, repo_id: str = REPO_ID, revision: str = REVISION, token: str | None = None
) -> RefreshingFetch:
    """Range reads of one file of the gated dataset repository. The Hub answers the request (sent
    with the local Hugging Face login's token) with a redirect to a signed file-server URL, which
    needs no token, so the token never goes to the file server. The URL expires and is then
    resolved again. It is never printed or logged."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    for name in ("httpx", "httpcore", "huggingface_hub"):  # request logs would show the signed URL
        logging.getLogger(name).setLevel(logging.WARNING)

    def resolve() -> str:
        info = get_hf_file_metadata(hf_hub_url(repo_id, filename, repo_type="dataset", revision=revision), token=token)
        location = info.location or ""
        if not location.startswith("https://") or (urlparse(location).hostname or "") == "huggingface.co":
            raise RuntimeError(f"{filename}: the Hub did not redirect to a file server, so range reads are not possible.")
        return location

    return RefreshingFetch(resolve)


def _open_hf_archive(archive: str) -> RemoteZip:
    fetch = hf_fetcher(archive)
    return RemoteZip(fetch, fetch.size)


def fetch_images(
    raw_dir: Path = DATA_RAW,
    workers: int = 8,
    open_archive: Callable[[str], RemoteZip] | None = None,
    negatives: int = NEGATIVES_PER_GROUP,
    minimum: int = MIN_POSITIVES,
) -> dict:
    """Download the selected images that are not on disk yet (resumable; network access). Each
    worker takes one archive at a time: it reads the archive's index, then each selected member
    with one range request, checks its CRC-32 and writes it under data/raw/fora/images/. Returns
    aggregate counts; data/raw/fora/fetch_status.json records the members missing from their
    archive (local only)."""
    test, _ = select_test_set(raw_dir, negatives, minimum)
    known_missing = set(_fetch_status(raw_dir).get("missing_from_archive", []))
    present = test["image_id"].map(lambda i: _image_path(raw_dir, i).exists())
    todo = test[~present & ~test["image_id"].isin(known_missing)]
    open_archive = open_archive or _open_hf_archive
    lock = threading.Lock()
    counts = {"written": 0, "bytes": 0, "failed": 0}
    first_error: list[str] = []
    missing = set(known_missing)
    bar = tqdm(total=len(todo), desc=f"{SOURCE} fetch", unit="img")

    def failed(e: Exception, n: int = 1) -> None:
        with lock:
            counts["failed"] += n
            if not first_error:  # error texts name no signed URL (see remote_zip)
                first_error.append(f"{type(e).__name__}: {str(e)[:200]}")

    def work(archive: str, members: list[str]) -> None:
        try:
            rz = open_archive(archive)
        except LinkExpired:
            raise
        except Exception as e:  # noqa: BLE001 - counted; retried on the next run
            failed(e, len(members))
            bar.update(len(members))
            return
        for member in members:
            try:
                if member not in rz:
                    with lock:
                        missing.add(member)
                    continue
                data = rz.read(member)  # CRC-32 checked
                path = _image_path(raw_dir, member)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                part.write_bytes(data)
                part.replace(path)  # a file under its final name is always complete
                with lock:
                    counts["written"] += 1
                    counts["bytes"] += len(data)
            except LinkExpired:
                raise
            except Exception as e:  # noqa: BLE001 - counted; retried on the next run
                failed(e)
            finally:
                bar.update()

    expired = None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(work, a, g["image_id"].tolist()) for a, g in todo.groupby("archive", sort=True)]
        for fut in as_completed(futures):
            try:
                fut.result()
            except LinkExpired as e:
                expired = e
                for f in futures:
                    f.cancel()
    bar.close()
    present = test["image_id"].map(lambda i: _image_path(raw_dir, i).exists())
    status = {
        "selected": int(len(test)),
        "present": int(present.sum()),
        "missing_from_archive": sorted(missing),
        "written_this_run": counts["written"],
        "bytes_this_run": counts["bytes"],
        "failed_this_run": counts["failed"],
        "first_error": first_error[0] if first_error else "",
    }
    (raw_root(raw_dir) / FETCH_STATUS).write_text(json.dumps(status, indent=2), encoding="utf-8")
    if expired is not None:
        raise LinkExpired(f"{expired} Progress is saved; run `pneumo fora-fetch` again.") from None
    if counts["failed"]:
        raise OSError(
            f"{counts['failed']} images failed to download (first error: {status['first_error']}); run "
            "`pneumo fora-fetch` again to retry only those."
        )
    return status | {"missing_from_archive": len(missing)}


# --------------------------------------------------------------------------- decoding


def decode_jls(data: bytes) -> np.ndarray:
    """JPEG-LS bytes -> 16-bit pixel array."""
    try:
        import imagecodecs
    except ImportError:
        raise ImportError("Decoding FORA's JPEG-LS images needs imagecodecs: pip install imagecodecs") from None
    return imagecodecs.jpegls_decode(data)


def to_display(pixels: np.ndarray, center: float, width: float) -> Image.Image:
    """16-bit pixels -> 8-bit image: the scanner's display window when there is one (stored in the
    released pixel values), then min-max to 8 bit, as ``imaging.dicom_to_gray`` does for DICOM
    sources. No inversion: the providers already inverted MONOCHROME1 images."""
    x = np.asarray(pixels, dtype=np.float32)
    if x.ndim == 3:
        x = x[..., 0]
    if np.isfinite(center) and np.isfinite(width) and width > 0:
        x = np.clip((x - (center - width / 2.0)) / width, 0.0, 1.0)
    return to_uint8_gray(x)


def black_area(images: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """``"large"`` where more than 40 % of a cached image is black, else ``"small"`` (label-free)."""
    share = np.zeros(len(images))
    for i in range(0, len(images), chunk):
        share[i : i + chunk] = (images[i : i + chunk] <= BLACK_LEVEL).mean(axis=(1, 2))
    return np.where(share > LARGE_BLACK_AREA, "large", "small")


def _decode_file(task: tuple) -> tuple[np.ndarray | None, tuple[int, int], str]:
    path, center, width, size, decoder = task
    try:
        img = to_display((decoder or decode_jls)(Path(path).read_bytes()), center, width)
    except ImportError:
        raise
    except Exception as e:  # corrupt file: reported and excluded, never silently kept
        return None, (0, 0), type(e).__name__
    return resize_square(img, size), (img.height, img.width), ""


def prepare_fora(
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    size: int = CACHE_SIZE,
    workers: int = 8,
    negatives: int = NEGATIVES_PER_GROUP,
    minimum: int = MIN_POSITIVES,
    max_skip_fraction: float = MAX_SKIP_FRACTION,
    decoder: Callable[[bytes], np.ndarray] | None = None,
) -> pd.DataFrame | None:
    """Decode the fetched images into the 256 px cache (local files only). Returns the metadata, or
    None while images are still to be fetched. Labels are read only to select and store them; no
    model is involved, so the hold-out stays unopened."""
    meta, _ = select_test_set(raw_dir, negatives, minimum)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{SOURCE}_summary.json"
    known_missing = set(_fetch_status(raw_dir).get("missing_from_archive", []))
    present = meta["image_id"].map(lambda i: _image_path(raw_dir, i).exists()).to_numpy()
    not_fetched = ~present & ~meta["image_id"].isin(known_missing).to_numpy()
    if not_fetched.any():
        summary_path.write_text(json.dumps({
            "status": "incomplete",
            "images_fetched": int(present.sum()),
            "images_still_needed": int(not_fetched.sum()),
        }, indent=2))  # fmt: skip
        return None

    n = len(meta)
    images = np.zeros((n, size, size), dtype=np.uint8)
    orig = np.zeros((n, 2), dtype=np.int32)
    errors = np.full(n, "MissingFromArchive", dtype=object)
    todo = np.flatnonzero(present)
    tasks = [
        (str(_image_path(raw_dir, meta.at[i, "image_id"])), float(meta.at[i, "window_center"]),
         float(meta.at[i, "window_width"]), size, decoder)
        for i in todo
    ]  # fmt: skip
    if workers <= 1:
        results = map(_decode_file, tasks)
        pool = None
    else:
        pool = Pool(workers)
        results = pool.imap(_decode_file, tasks, chunksize=4)
    try:
        for i, (img, hw, err) in tqdm(zip(todo, results, strict=True), total=len(todo), desc=f"{SOURCE} decode"):
            errors[i] = err
            if img is not None:
                images[i], orig[i] = img, hw
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    ok = errors == ""
    error_counts = pd.Series(errors[~ok], dtype=str).value_counts().to_dict()
    if (~ok).sum() > max_skip_fraction * n:
        raise RuntimeError(
            f"{(~ok).sum()} of {n} selected images could not be read ({error_counts}); fix the decoder or fetch "
            "them again, then prepare again."
        )

    meta, images, orig = meta[ok].reset_index(drop=True), images[ok], orig[ok]
    brightness = images.reshape(len(images), -1).mean(axis=1) / 255.0
    inverted = meta["inverted"].to_numpy(bool)
    medians = {
        name: float(np.median(brightness[mask]))
        for name, mask in (("inverted_from_monochrome1", inverted), ("stored_monochrome2", ~inverted))
        if mask.any()
    }
    gap = abs(medians["inverted_from_monochrome1"] - medians["stored_monochrome2"]) if len(medians) == 2 else 0.0
    if gap > MAX_POLARITY_GAP:
        raise RuntimeError(
            f"Polarity check failed: median brightness by original polarity {medians} (gap {gap:.2f} > "
            f"{MAX_POLARITY_GAP}). Fix the decoding before any model runs."
        )

    meta["orig_h"], meta["orig_w"] = orig[:, 0], orig[:, 1]
    meta["black_area"] = black_area(images)
    meta["idx"] = np.arange(len(meta))
    meta["source"] = SOURCE
    meta["split"] = "test"  # test only: there is deliberately no train or val split
    cols = [
        "idx", "source", "image_id", "patient_id", "study_id", "label", "fora_class", "age_group", "age", "sex",
        "view", "anatomy", "processing_state", "modality", "manufacturer", "inverted", "black_area", "batch_id",
        "archive", "official_split", "sampling_weight", "orig_w", "orig_h", "split",
    ]  # fmt: skip
    meta = meta[cols]
    np.save(images_path(SOURCE, out_dir), images)
    meta.to_csv(meta_path(SOURCE, out_dir), index=False)
    contact_sheet(images, out_dir / f"{SOURCE}_contact_sheet.png")
    summary = summarise(meta) | {
        "status": "complete",
        "skipped_unreadable": {"count": int((~ok).sum()), "errors": error_counts},
        "polarity_check": {"median_brightness": medians, "gap": gap, "max_gap": MAX_POLARITY_GAP},
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return meta


def finding_flags(study_ids, raw_dir: Path = DATA_RAW) -> pd.DataFrame | None:
    """1 where the study's report asserted each other finding, aligned with ``study_ids``, plus
    whether it explicitly denied pneumonia (suspected and ruled out). The pneumonia family and
    'no finding' are left out. None when the label table is not there. Used to see which
    look-alikes cause false alarms."""
    path = raw_root(raw_dir) / LABELS_CSV
    if not path.exists():
        return None
    studies = [str(s) for s in study_ids]
    wanted = set(studies)
    parts = [c[c["study_uid"].isin(wanted)] for c in pd.read_csv(path, chunksize=CHUNK_ROWS, dtype={"study_uid": str})]
    labels = pd.concat(parts).drop_duplicates("study_uid").set_index("study_uid").reindex(studies)
    skip = {"split", *PNEUMONIA, *EXCLUDED, NO_FINDING}
    flags = {c: (labels[c].to_numpy() == 1).astype(int) for c in labels.columns if c not in skip}
    flags[DENIED_FLAG] = (labels["Pneumonia"].to_numpy() == 0).astype(int)
    return pd.DataFrame(flags, index=range(len(studies)))


def summarise(meta: pd.DataFrame) -> dict:
    """Aggregate counts only (safe to print and publish)."""

    def counts(df: pd.DataFrame, col: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in df[col].astype(str).value_counts().items()}

    totals = _counts(meta)
    out = {"splits": {"test": totals["all"]}, "patients": int(meta["patient_id"].nunique()), "groups": {}}
    for g in GROUPS:
        df = meta[meta["age_group"] == g]
        if df.empty:
            continue
        out["groups"][g] = totals[g] | {
            "age_years_median": float(df["age"].median()),
            **{col: counts(df, col) for col in ("sex", "view", "anatomy", "processing_state", "modality",
                                                "manufacturer", "inverted", "black_area") if col in df},
        }  # fmt: skip
    return out
