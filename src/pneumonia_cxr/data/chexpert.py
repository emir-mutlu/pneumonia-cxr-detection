"""CheXpert (Stanford Hospital, adults) -> cached uint8 array + metadata, downloaded selectively.

Stanford University Dataset Research Use Agreement: research use only, no redistribution.
Put ``train_cheXbert.csv`` (23 MB, from the CheXpert page on Stanford AIMI) in
``data/raw/chexpert/``. ``pneumo prepare chexpert`` then fetches only the selected frontal images,
caches them at 256 px and resumes after interruptions. Two download routes:

* **Redivis (default)**: CheXpert Plus on https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x
  (request access, then ``pip install redivis``; the client asks you to sign in once in the
  browser). Each image is read as its own PNG file.
* **Legacy ZIP**: if ``data/raw/chexpert/zip_url.txt`` holds a personal download link of
  ``CheXpert-v1.0.zip``, the members are read from the 471 GB archive with HTTP range requests.

Labels come from the CheXbert report labeller (``train_cheXbert.csv``):

* Pneumonia = 1                 -> label 1
* Pneumonia = -1 (uncertain)    -> excluded
* otherwise                     -> label 0 (``no_finding`` if "No Finding" = 1, else ``other``)

Frontal AP/PA images only. Selection: every patient with a positive frontal image plus a random
sample of the other patients, one frontal image per patient (a pneumonia image for positive
patients). This enriches pneumonia to ~38 % (2 % in the full data), which changes PPV/NPV but not
AUROC, sensitivity or specificity. Patient-level 70/10/20 split.

Images missing from the download source, or whose file arrives intact but cannot be decoded, are
skipped and counted in ``chexpert_summary.json``; network failures are retried by running again.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ..paths import DATA_PROCESSED, DATA_RAW, images_path, meta_path
from .imaging import CACHE_SIZE, resize_square, to_uint8_gray
from .remote_zip import Fetch, LinkExpired, RemoteZip, http_fetcher, read_url_file
from .splits import check_no_patient_leak, patient_split

SOURCE = "chexpert"
RAW_NAME = "chexpert"
LABELS_CSV = "train_cheXbert.csv"
URL_FILE = "zip_url.txt"
# The labeller's other observations ("Pneumonia" and "No Finding" are the label itself).
FINDINGS = ("Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
            "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices")  # fmt: skip
# Findings that can look like pneumonia on a radiograph: the negatives the models confuse with it.
LOOK_ALIKES = ("Lung Opacity", "Consolidation", "Edema", "Pleural Effusion", "Atelectasis")


class CorruptImage(Exception):
    """The file arrived intact (checksum verified) but is not a decodable image: retrying cannot help."""


def load_labels(csv: Path) -> pd.DataFrame:
    """Frontal AP/PA images with a definite pneumonia label, one row per image."""
    df = pd.read_csv(csv)
    df = df[(df["Frontal/Lateral"] == "Frontal") & df["AP/PA"].isin(["AP", "PA"]) & (df["Pneumonia"] != -1)]
    label = (df["Pneumonia"] == 1).astype(int)
    return pd.DataFrame(
        {
            "image_id": df["Path"].to_numpy(),
            "patient_id": df["Path"].str.extract(r"(patient\d+)", expand=False).to_numpy(),
            "label": label.to_numpy(),
            "chexpert_class": np.select([label == 1, df["No Finding"] == 1], ["pneumonia", "no_finding"], "other"),
            "view": df["AP/PA"].to_numpy(),
            "sex": df["Sex"].to_numpy(),
            "age": df["Age"].fillna(-1).astype(int).to_numpy(),
        }
    )


def finding_flags(image_ids, raw_dir: Path = DATA_RAW) -> pd.DataFrame | None:
    """1 where the report labeller marked each other finding positive, aligned with ``image_ids``
    (None when the labels file is not there)."""
    csv = raw_dir / RAW_NAME / LABELS_CSV
    if not csv.exists():
        return None
    labels = pd.read_csv(csv, usecols=["Path", *FINDINGS]).drop_duplicates("Path").set_index("Path")
    return (labels.reindex(list(image_ids)) == 1).astype(int).reset_index(drop=True)


def select_patients(
    meta: pd.DataFrame, n_other_patients: int, seed: int = 42, one_per_patient: bool = True
) -> pd.DataFrame:
    """All patients with a pneumonia-positive image plus ``n_other_patients`` random other patients.

    With ``one_per_patient`` (default) each patient contributes a single frontal image: a
    pneumonia-labelled one for positive patients, a random one for the others. Follow-up images
    of the same patient add little information but most of the download.
    """
    positive = set(meta.loc[meta["label"] == 1, "patient_id"])
    others = np.array(sorted(set(meta["patient_id"]) - positive))
    rng = np.random.default_rng(seed)
    chosen_others = set(rng.choice(others, size=min(n_other_patients, len(others)), replace=False))
    selected = meta[meta["patient_id"].isin(positive | chosen_others)]
    if one_per_patient:
        candidates = selected[~selected["patient_id"].isin(positive) | (selected["label"] == 1)]
        selected = candidates.sample(frac=1.0, random_state=seed).drop_duplicates("patient_id")
    return selected.sort_values("image_id", ignore_index=True)


def select_hard_negatives(
    labels: pd.DataFrame, flags: pd.DataFrame, exclude: set, n_patients: int, seed: int = 42
) -> pd.DataFrame:
    """``n_patients`` more patients without pneumonia, each with one frontal X-ray showing a
    finding that can look like it (``LOOK_ALIKES``). ``flags`` is aligned with ``labels``; patients
    in ``exclude`` (the base selection) are left out. Used for training only."""
    look_alike = (flags[list(LOOK_ALIKES)] == 1).any(axis=1).to_numpy()
    positive = set(labels.loc[labels["label"] == 1, "patient_id"])
    eligible = look_alike & (labels["label"] == 0).to_numpy() & ~labels["patient_id"].isin(exclude | positive).to_numpy()
    pool = labels[eligible]
    patients = np.array(sorted(pool["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(patients, size=min(n_patients, len(patients)), replace=False))
    picked = pool[pool["patient_id"].isin(chosen)].sample(frac=1.0, random_state=seed).drop_duplicates("patient_id")
    return picked.sort_values("image_id", ignore_index=True)


class ZipSource:
    """Members of the legacy CheXpert-v1.0.zip, read with HTTP range requests."""

    def __init__(self, archive_size: int, fetch: Fetch):
        self.rz = RemoteZip(fetch, archive_size)

    def resolve(self, image_id: str) -> str | None:
        tail = image_id.split("/", 1)[-1]
        return next((c for c in (image_id, tail, f"CheXpert-v1.0/{tail}") if c in self.rz), None)

    def size(self, key: str) -> int:
        return self.rz.infos[key].compress_size

    def read(self, key: str) -> bytes:
        return self.rz.read(key)


class RedivisSource:
    """CheXpert Plus PNGs on Stanford's Redivis, one file per image (the official route since 2026)."""

    DATASET = ("aimi", "chexpert_plus:5yyj:v1_0")
    TABLE = "png_train:s6cj"

    def __init__(self):
        import logging

        import redivis

        # The HTTP stack's retry warnings print signed download URLs; keep them out of logs.
        for name in ("urllib3", "urllib3_future", "niquests", "quic", "qh3"):
            logging.getLogger(name).setLevel(logging.CRITICAL)
        owner, dataset = self.DATASET
        table = redivis.organization(owner).dataset(dataset).table(self.TABLE)
        # File.name is only the base name; the "file_name" property holds the full patient/study/view path.
        self.files = {(f.properties or {}).get("file_name") or f.name: f for f in table.list_files()}

    def resolve(self, image_id: str) -> str | None:
        key = image_id.split("/", 2)[-1].replace(".jpg", ".png")  # patientX/studyY/viewZ_frontal.png
        return key if key in self.files else None

    def size(self, key: str) -> int:
        return int((self.files[key].properties or {}).get("size") or 0)

    def read(self, key: str) -> bytes:
        file = self.files[key]
        data = file.read()
        expected = (file.properties or {}).get("md5_hash")  # base64-encoded MD5, as in Google Cloud Storage
        if expected and base64.b64encode(hashlib.md5(data).digest()).decode() != expected:
            raise OSError(f"MD5 mismatch for {key}")
        return data


def _default_source(raw: Path):
    url_file = raw / URL_FILE
    if url_file.exists() and url_file.read_text(encoding="utf-8").strip():
        return ZipSource(*http_fetcher(read_url_file(url_file)))
    return RedivisSource()


def prepare_chexpert(
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    size: int = CACHE_SIZE,
    n_other_patients: int = 5000,
    seed: int = 42,
    workers: int = 8,
    fetcher: tuple[int, Fetch] | None = None,
    source=None,
    fractions: dict[str, float] | None = None,
    n_hard_negative_patients: int = 0,
) -> pd.DataFrame:
    raw = raw_dir / RAW_NAME
    if not (raw / LABELS_CSV).exists():
        raise FileNotFoundError(
            f"Missing {raw / LABELS_CSV}. Download it from the CheXpert page on Stanford AIMI (see docs/DATASETS.md)."
        )
    labels = load_labels(raw / LABELS_CSV)
    meta = select_patients(labels, n_other_patients, seed).assign(hard_negative=0)
    if n_hard_negative_patients:  # appended after the base rows, so those keep their positions and split
        flags = finding_flags(labels["image_id"], raw_dir)
        extra = select_hard_negatives(labels, flags, set(meta["patient_id"]), n_hard_negative_patients, seed)
        meta = pd.concat([meta, extra.assign(hard_negative=1)], ignore_index=True)
    source = source or (ZipSource(*fetcher) if fetcher else _default_source(raw))
    keys = [source.resolve(p) for p in meta["image_id"]]
    available = np.array([k is not None for k in keys])
    if not available.any():
        raise FileNotFoundError("None of the selected images were found in the download source.")
    if not available.all():
        print(f"{SOURCE}: {(~available).sum()} selected images are not in the download source and are skipped")
    meta = meta[available].reset_index(drop=True)
    names = [k for k in keys if k is not None]
    n = len(meta)
    print(
        f"{SOURCE}: {n} frontal images of {meta['patient_id'].nunique()} patients "
        f"({int(meta['label'].sum())} pneumonia, {int(meta['hard_negative'].sum())} added look-alike negatives)"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    img_file, done_file = images_path(SOURCE, out_dir), out_dir / f"{SOURCE}_done.npy"
    sizes_file, sig_file = out_dir / f"{SOURCE}_sizes.npy", out_dir / f"{SOURCE}_selection.txt"
    prev_file = out_dir / f"{SOURCE}_images_prev.npy"
    signature = hashlib.sha256(("\n".join(names) + f"\n{size}").encode()).hexdigest()
    resume = all(f.exists() for f in (img_file, done_file, sizes_file, sig_file)) and sig_file.read_text() == signature

    def save_progress() -> None:
        images.flush()
        np.save(done_file, done)
        np.save(sizes_file, sizes)

    if resume:
        images = np.load(img_file, mmap_mode="r+")
        done, sizes = np.load(done_file), np.load(sizes_file)
    else:
        # A finished earlier cache (its meta file exists, no progress file) is reused image by image,
        # so growing the selection downloads only the new images.
        finished = meta_path(SOURCE, out_dir).exists() and img_file.exists() and not done_file.exists()
        if finished and not prev_file.exists():
            img_file.replace(prev_file)
        images = np.lib.format.open_memmap(img_file, mode="w+", dtype=np.uint8, shape=(n, size, size))
        done, sizes = np.zeros(n, dtype=bool), np.zeros((n, 2), dtype=np.int32)
        if prev_file.exists() and meta_path(SOURCE, out_dir).exists():
            reused = _reuse_previous(prev_file, pd.read_csv(meta_path(SOURCE, out_dir)), meta, images, sizes, done)
            print(f"{SOURCE}: reusing {reused} images from the previous download")
        sig_file.write_text(signature)
        save_progress()
        prev_file.unlink(missing_ok=True)

    def work(i: int) -> tuple[np.ndarray, tuple[int, int]]:
        data = source.read(names[i])  # network and checksum errors propagate: retried on the next run
        try:
            with Image.open(io.BytesIO(data)) as img:
                gray = to_uint8_gray(img)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
            raise CorruptImage(str(e)) from e
        return resize_square(gray, size), gray.size

    todo = np.flatnonzero(~done)
    print(f"{SOURCE}: downloading {len(todo)} images, {sum(source.size(names[i]) for i in todo) / 1e9:.1f} GB")
    failed, corrupt = 0, np.zeros(n, dtype=bool)
    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(total=n, initial=n - len(todo), desc=SOURCE) as bar:
        futures = {pool.submit(work, int(i)): int(i) for i in todo}
        try:
            for k, fut in enumerate(as_completed(futures), 1):
                i = futures[fut]
                try:
                    arr, wh = fut.result()
                except LinkExpired:
                    raise
                except CorruptImage:
                    corrupt[i] = True
                except Exception:  # noqa: BLE001 - counted and retried on the next run
                    failed += 1
                else:
                    images[i], sizes[i], done[i] = arr, wh, True
                bar.update()
                if k % 500 == 0:
                    save_progress()
        except LinkExpired as e:
            for f in futures:
                f.cancel()
            save_progress()
            raise LinkExpired(f"{e} Progress is saved: put a fresh link in {raw / URL_FILE} and run again.") from None
    save_progress()
    if corrupt.any():
        print(f"{SOURCE}: {corrupt.sum()} images are corrupt at the source (checksum OK, image data unreadable) "
              "and are skipped")  # fmt: skip
    if failed:
        raise OSError(f"{failed} images failed to download or decode; run the command again to retry only those.")

    meta["idx"] = np.arange(n)  # rows of the cached array; a skipped image leaves its row blank
    meta["source"] = SOURCE
    meta["orig_w"], meta["orig_h"] = sizes[:, 0], sizes[:, 1]
    meta = meta[~corrupt].reset_index(drop=True)
    # The base selection is split exactly as without the extra patients (same rows, same seed), so
    # the test set does not change; added look-alike negatives only train.
    base = meta["hard_negative"] == 0
    meta["split"] = "train"
    meta.loc[base, "split"] = patient_split(meta[base], fractions or {"train": 0.7, "val": 0.1, "test": 0.2}, seed=seed)
    check_no_patient_leak(meta)
    cols = ["idx", "source", "image_id", "patient_id", "label", "chexpert_class", "view", "sex", "age",
            "orig_w", "orig_h", "hard_negative", "split"]  # fmt: skip
    meta = meta[cols]
    meta.to_csv(meta_path(SOURCE, out_dir), index=False)
    summary = {**summarise(meta), "added_look_alike_negatives": int(meta["hard_negative"].sum()),
               "skipped": {"not_in_source": int((~available).sum()), "corrupt": int(corrupt.sum())}}  # fmt: skip
    (out_dir / f"{SOURCE}_summary.json").write_text(json.dumps(summary, indent=2))
    for f in (done_file, sizes_file):
        f.unlink(missing_ok=True)
    return meta


def _reuse_previous(
    prev_file: Path, prev_meta: pd.DataFrame, meta: pd.DataFrame, images, sizes, done
) -> int:
    """Copy the cached rows of images that the new selection contains again (matched by image id)."""
    prev = np.load(prev_file, mmap_mode="r")
    if prev.shape[1:] != images.shape[1:]:
        del prev
        return 0
    old_idx = dict(zip(prev_meta["image_id"], prev_meta["idx"], strict=True))
    old_wh = dict(zip(prev_meta["image_id"], zip(prev_meta["orig_w"], prev_meta["orig_h"], strict=True), strict=True))
    rows = [(i, old_idx[image_id]) for i, image_id in enumerate(meta["image_id"]) if image_id in old_idx]
    if rows:
        new, old = (np.array(x) for x in zip(*rows, strict=True))
        images[new] = prev[old]
        sizes[new] = [old_wh[meta["image_id"].iat[i]] for i in new]
        done[new] = True
    del prev  # release the memory map so the file can be deleted (Windows)
    return len(rows)


def summarise(meta: pd.DataFrame) -> dict:
    """Aggregate counts only (safe to print and publish)."""
    return {
        "splits": {
            split: {
                "images": int(len(g)),
                "patients": int(g["patient_id"].nunique()),
                "pneumonia": int(g["label"].sum()),
                "no_finding": int((g["chexpert_class"] == "no_finding").sum()),
                "other": int((g["chexpert_class"] == "other").sum()),
            }
            for split, g in meta.groupby("split")
        },
        "view": {str(k): int(v) for k, v in meta["view"].value_counts().items()},
        "sex": {str(k): int(v) for k, v in meta["sex"].value_counts().items()},
        "age_median": float(meta.loc[meta["age"] >= 0, "age"].median()),
    }
