"""Training configuration loaded from YAML files in ``configs/``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .paths import HOLDOUT_SOURCES


@dataclass
class TrainConfig:
    name: str
    arch: str = "convnext_tiny.fb_in22k_ft_in1k"
    pretrained: bool = True
    sources: list[str] = field(default_factory=lambda: ["kermany"])
    img_size: int = 224
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    patience: int = 4
    drop_path_rate: float = 0.1
    # ViT fine-tuning (rad_dino): learning rate of transformer block i of n is lr * layer_decay ** (n - i).
    layer_decay: float | None = None
    # Recompute activations in the backward pass: less GPU memory, about 30 % slower (timm backbones).
    grad_checkpointing: bool = False
    # Start from an earlier run's weights (a run name in runs/ or a folder with model.pt) instead of
    # the pre-trained backbone, e.g. to adapt a multi-hospital model to one hospital. Same arch.
    init_from: str | None = None
    num_workers: int = 4
    seed: int = 42
    amp: bool = True
    # "standard" (mild, anatomically plausible) or "strong" (adds exposure / gamma / blur / noise /
    # equalisation / small erasures to break hospital-specific cues; see data/dataset.py).
    augment: str = "standard"
    # Draw every training source equally often instead of in proportion to its size.
    balance_sources: bool = False
    # Also train on the added look-alike negatives (CheXpert patients without pneumonia whose X-ray
    # shows edema, effusion, consolidation, ...; `pneumo prepare chexpert --chexpert-hard-negatives`).
    hard_negatives: bool = False
    # With hard_negatives: per epoch, a source with added negatives contributes only as many
    # negatives as it has without them, drawn afresh from all of them, so its class ratio and the
    # epoch length stay as without the extras and only the variety of negatives grows.
    keep_class_ratio: bool = False
    # Optional cap on training images per source (for smoke tests and CI).
    max_train_samples: int | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        held_out = sorted(set(self.sources) & set(HOLDOUT_SOURCES))
        if held_out:
            raise ValueError(f"{held_out} are hold-out test sets (pre-registered lock box); never train on them")
        if self.keep_class_ratio and not self.hard_negatives:
            raise ValueError("keep_class_ratio only applies together with hard_negatives: true")
        if self.keep_class_ratio and self.balance_sources:
            raise ValueError("keep_class_ratio and balance_sources choose different samplers; use one")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> TrainConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
