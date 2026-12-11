"""A hospital's local operating point, written by ``pneumo calibrate``.

numpy and the standard library only, so the torch-free serving image (ONNX Runtime + FastAPI,
no scipy / scikit-learn) can load and apply it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def model_id(meta: dict) -> dict:
    """What a profile records about the model it was fitted on (from model_meta.json)."""
    return {"name": meta.get("name"), "version": meta.get("package_version"), "threshold": float(meta["threshold"])}


@dataclass
class SiteProfile:
    """Platt recalibration and local threshold for one site: a hospital, or one X-ray machine of it.

    For an enriched labelled sample (``report["site_prevalence"]`` set), ``platt_b`` and
    ``threshold`` already include the correction to the site's real prevalence, so applying a
    profile never needs the report.
    """

    site: str
    platt_a: float
    platt_b: float
    threshold: float
    target_sensitivity: float | None
    n: int
    n_positive: int
    created: str = field(default_factory=lambda: date.today().isoformat())
    report: dict = field(default_factory=dict)

    def apply(self, prob: np.ndarray | float) -> np.ndarray:
        """Model probability (already temperature-scaled) -> locally recalibrated probability."""
        return _sigmoid(self.platt_a * logit(np.atleast_1d(prob)) + self.platt_b)

    def check_model(self, meta: dict) -> None:
        """Raise ``ValueError`` if the profile was fitted on another model's outputs.

        Profiles without a recorded model (older ``pneumo calibrate`` output) are accepted.
        """
        fitted = (self.report or {}).get("model") or {}
        name, threshold = fitted.get("name"), fitted.get("threshold")
        if name and meta.get("name") and name != meta["name"]:
            raise ValueError(f"Site profile '{self.site}' was fitted for model '{name}', not '{meta['name']}'.")
        if threshold is not None and abs(float(threshold) - float(meta["threshold"])) > 1e-6:
            raise ValueError(
                f"Site profile '{self.site}' was fitted for a model with threshold {float(threshold):.6f}, "
                f"not {float(meta['threshold']):.6f}."
            )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> SiteProfile:
        return cls(**json.loads(Path(path).read_text()))
