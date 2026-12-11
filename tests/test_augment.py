"""Strong (hospital-agnostic) augmentation, hospital-balanced and class-ratio sampling, configs."""

import collections
from pathlib import Path

import pandas as pd
import pytest
import torch

from pneumonia_cxr.config import TrainConfig
from pneumonia_cxr.data.dataset import CXRDataset, RandomGamma, build_transforms
from pneumonia_cxr.train import ClassRatioSampler, balanced_sampler

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("augment", ["standard", "strong"])
def test_train_transforms_shape_and_range(augment):
    torch.manual_seed(0)
    tf = build_transforms(True, 64, augment)
    img = torch.randint(0, 256, (1, 96, 96), dtype=torch.uint8)
    for _ in range(25):
        out = tf(img)
        assert out.shape == (1, 64, 64) and out.dtype == torch.float32
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_eval_transform_ignores_augment():
    img = torch.randint(0, 256, (1, 96, 96), dtype=torch.uint8)
    assert torch.equal(build_transforms(False, 64, "strong")(img), build_transforms(False, 64)(img))


def test_unknown_augment_is_rejected():
    with pytest.raises(ValueError):
        build_transforms(True, 64, "extreme")


def test_random_gamma_is_monotonic_and_bounded():
    x = torch.linspace(0, 1, 101).view(1, 1, -1)
    y = RandomGamma((0.5, 2.0), p=1.0)(x)
    assert y.min() >= 0 and y.max() <= 1 and (y.diff() >= 0).all()
    assert torch.equal(RandomGamma(p=0.0)(x), x)


def test_balanced_sampler_draws_sources_equally():
    sizes = [100, 1000, 300]
    draws = list(balanced_sampler(sizes, seed=0))
    assert len(draws) == sum(sizes)
    bounds = torch.tensor(sizes).cumsum(0).tolist()
    per_source = collections.Counter(next(i for i, b in enumerate(bounds) if d < b) for d in draws)
    share = [per_source[i] / len(draws) for i in range(3)]
    assert all(abs(s - 1 / 3) < 0.04 for s in share)


def test_config_accepts_new_keys():
    cfg = TrainConfig.from_dict({"name": "x", "augment": "strong", "balance_sources": True})
    assert cfg.augment == "strong" and cfg.balance_sources


def _dataset(labels: list[int], extra: list[int] | None = None) -> CXRDataset:
    meta = pd.DataFrame({"idx": range(len(labels)), "label": labels})
    if extra is not None:
        meta["hard_negative"] = extra
    return CXRDataset(Path("unused.npy"), meta, transform=None)


def test_class_ratio_sampler_keeps_the_ratio_and_rotates_negatives():
    plain = _dataset([1, 0, 0, 1])  # dataset positions 0-3: no extras, every image every epoch
    # positions 4-11: two positives, one original negative (6) and five added negatives (7-11)
    extended = _dataset([1, 1, 0, 0, 0, 0, 0, 0], extra=[0, 0, 0, 1, 1, 1, 1, 1])
    sampler = ClassRatioSampler([plain, extended], seed=0)
    assert len(sampler) == 4 + 2 + 1
    seen = set()
    for _ in range(50):
        epoch = list(sampler)
        assert len(epoch) == len(set(epoch)) == len(sampler)
        assert set(range(6)) <= set(epoch)
        negatives = set(epoch) - set(range(6))
        assert len(negatives) == 1  # as many negatives as without the extras...
        seen |= negatives
    assert seen == set(range(6, 12))  # ...drawn afresh from all of them
    assert list(ClassRatioSampler([plain, extended], seed=1)) == list(ClassRatioSampler([plain, extended], seed=1))


def test_keep_class_ratio_needs_hard_negatives_and_no_source_balancing():
    assert TrainConfig.from_dict({"name": "x", "hard_negatives": True, "keep_class_ratio": True}).keep_class_ratio
    with pytest.raises(ValueError, match="hard_negatives"):
        TrainConfig.from_dict({"name": "x", "keep_class_ratio": True})
    with pytest.raises(ValueError, match="balance_sources"):
        TrainConfig.from_dict({"name": "x", "hard_negatives": True, "keep_class_ratio": True, "balance_sources": True})


@pytest.mark.parametrize(
    "path",
    sorted(p for p in CONFIGS.rglob("*.yaml") if not {"lockbox", "compare"} & set(p.parts)),
    ids=lambda p: p.stem,
)
def test_every_shipped_config_loads(path):  # training configs; lockbox/ and compare/ hold evaluation plans
    assert TrainConfig.from_yaml(path).name == path.stem
