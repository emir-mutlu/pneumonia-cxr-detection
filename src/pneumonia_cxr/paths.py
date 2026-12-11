"""Project directory layout. Override the root with the PNEUMO_ROOT environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PNEUMO_ROOT", Path.cwd())).resolve()
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

SOURCES = ("kermany", "rsna", "vindr_pcxr", "chexpert")
# Downloadable without an account; vindr_pcxr needs PhysioNet access, chexpert a Stanford AIMI account.
PUBLIC_SOURCES = ("kermany", "rsna")
# Test-only hold-out hospitals: never trained or tuned on and not evaluated by `pneumo evaluate`.
# Each is opened once, by `pneumo lockbox`, as pre-registered in docs/preregistration_<name>.md.
HOLDOUT_SOURCES = ("vindr_cxr", "padchest", "fora")


def images_path(source: str, processed_dir: Path = DATA_PROCESSED) -> Path:
    return processed_dir / f"{source}_images.npy"


def meta_path(source: str, processed_dir: Path = DATA_PROCESSED) -> Path:
    return processed_dir / f"{source}_meta.csv"
