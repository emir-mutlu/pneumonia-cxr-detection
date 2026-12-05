"""Training loop: AdamW + warmup/cosine schedule, bf16 autocast, early stopping on validation
AUROC, then temperature scaling and threshold selection on the validation set only."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Sampler, WeightedRandomSampler
from tqdm import tqdm

from .config import TrainConfig
from .data.dataset import CXRDataset, make_dataset
from .metrics import binary_metrics, fit_temperature, sigmoid, youden_threshold
from .models import build_model, count_parameters, get_device, load_checkpoint  # noqa: F401 (re-exported)
from .paths import DATA_PROCESSED, RUNS


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds the legacy global RNG used by third-party code
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader(ds, batch_size: int, shuffle: bool, num_workers: int, sampler=None) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=shuffle,
    )


def balanced_sampler(sizes: list[int], seed: int) -> WeightedRandomSampler:
    """Every source is drawn equally often; an epoch still has sum(sizes) draws."""
    weights = torch.cat([torch.full((n,), 1.0 / (len(sizes) * n), dtype=torch.double) for n in sizes])
    return WeightedRandomSampler(
        weights, num_samples=int(sum(sizes)), replacement=True, generator=torch.Generator().manual_seed(seed)
    )


class ClassRatioSampler(Sampler[int]):
    """One epoch shows every training image once, except that a source with added look-alike
    negatives contributes only as many negatives as it has without them, drawn afresh each epoch
    from all its negatives. The extras then change which negatives the model sees, not the
    source's class ratio or the epoch length."""

    def __init__(self, datasets: list[CXRDataset], seed: int):
        fixed, self.pools, offset = [], [], 0
        for ds in datasets:
            index = np.arange(offset, offset + len(ds))
            offset += len(ds)
            extra = ds.meta["hard_negative"].to_numpy() == 1 if "hard_negative" in ds.meta else np.zeros(len(ds), bool)
            negative = ds.labels == 0
            if not extra.any():
                fixed.append(index)
                continue
            fixed.append(index[~negative])
            self.pools.append((index[negative], int((negative & ~extra).sum())))
        self.fixed = np.concatenate(fixed)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.fixed) + sum(k for _, k in self.pools)

    def __iter__(self):
        drawn = [self.rng.choice(pool, size=k, replace=False) for pool, k in self.pools]
        order = np.concatenate([self.fixed, *drawn])
        self.rng.shuffle(order)
        return iter(order.tolist())


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = True) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


def _layer_id(name: str, n_blocks: int) -> int:
    """0 = patch / position embeddings, i + 1 = transformer block i, n_blocks + 1 = final norm, head."""
    if ".blocks." in name:
        return int(name.split(".blocks.")[1].split(".")[0]) + 1
    if any(k in name for k in ("patch_embed", "pos_embed", "cls_token", "reg_token")):
        return 0
    return n_blocks + 1


def _param_groups(model: nn.Module, weight_decay: float, lr: float, layer_decay: float | None = None) -> list[dict]:
    """No weight decay on biases and norms. With ``layer_decay`` (ViT backbones), block i of n gets
    lr * layer_decay ** (n - i): the pre-trained early layers move least."""
    n_blocks = len({n.split(".blocks.")[1].split(".")[0] for n, _ in model.named_parameters() if ".blocks." in n})
    groups: dict[tuple[int, bool], dict] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer = _layer_id(name, n_blocks) if layer_decay else 0
        no_decay = p.ndim <= 1 or name.endswith(".bias")
        scale = layer_decay ** (n_blocks + 1 - layer) if layer_decay else 1.0
        group = groups.setdefault(
            (layer, no_decay), {"params": [], "weight_decay": 0.0 if no_decay else weight_decay, "lr": lr * scale}
        )
        group["params"].append(p)
    return list(groups.values())


def _lr_lambda(warmup_steps: int, total_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return f


def _run_folder(name: str, runs_dir: Path) -> Path:
    """An ``init_from`` value: a run name in ``runs_dir``, or a folder path."""
    return runs_dir / name if (runs_dir / name).is_dir() else Path(name)


def init_from_run(model: nn.Module, cfg: TrainConfig, runs_dir: Path = RUNS) -> None:
    """Load the weights of the run named by ``cfg.init_from`` into ``model``."""
    run = _run_folder(cfg.init_from, runs_dir)
    ckpt = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    if ckpt["config"]["arch"] != cfg.arch:
        raise ValueError(f"init_from {run} is a {ckpt['config']['arch']} model, this config trains {cfg.arch}")
    model.load_state_dict(ckpt["state_dict"])


def training_sources(cfg: dict, runs_dir: Path = RUNS) -> list[str]:
    """Every source a run learnt from: its own, then through ``init_from`` those of the runs its
    weights started from (their test sets are not external for it)."""
    sources = list(cfg["sources"])
    if cfg.get("init_from"):
        run = _run_folder(cfg["init_from"], runs_dir)
        if (run / "config.json").exists():
            base = json.loads((run / "config.json").read_text())
        else:
            base = torch.load(run / "model.pt", map_location="cpu", weights_only=False)["config"]
        sources += [s for s in training_sources(base, runs_dir) if s not in sources]
    return sources


def post_hoc_calibration(
    model: nn.Module, loaders: dict[str, DataLoader], labels: dict[str, np.ndarray], device: torch.device, amp: bool
) -> dict:
    """Temperature, global Youden threshold and one threshold per source, on validation data only."""
    sources = list(loaders)
    val_logits = np.concatenate([predict_logits(model, loaders[s], device, amp) for s in sources])
    val_y = np.concatenate([labels[s] for s in sources])
    temperature = fit_temperature(val_logits, val_y)
    val_probs = sigmoid(val_logits / temperature)
    threshold = youden_threshold(val_y, val_probs)
    # One global threshold cannot serve hospitals with different prevalence and image appearance,
    # so every source also gets its own Youden threshold on its own validation data.
    site_thresholds, start = {}, 0
    for s in sources:
        end = start + len(labels[s])
        site_thresholds[s] = youden_threshold(val_y[start:end], val_probs[start:end])
        start = end
    return {
        "temperature": temperature,
        "threshold": threshold,
        "site_thresholds": site_thresholds,
        "val_metrics": binary_metrics(val_y, val_probs, threshold),
    }


def train(cfg: TrainConfig, runs_dir: Path = RUNS, processed_dir: Path = DATA_PROCESSED, mlflow: bool = False) -> Path:
    seed_everything(cfg.seed)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    run_dir = runs_dir / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    train_args = (cfg.img_size, processed_dir, cfg.max_train_samples, cfg.seed, cfg.augment)
    train_sets = [make_dataset(s, "train", True, *train_args, hard_negatives=cfg.hard_negatives) for s in cfg.sources]
    val_cap = None if cfg.max_train_samples is None else max(64, cfg.max_train_samples // 4)
    val_sets = {s: make_dataset(s, "val", False, cfg.img_size, processed_dir, val_cap, cfg.seed) for s in cfg.sources}
    train_ds = ConcatDataset(train_sets)
    sampler = None
    if cfg.balance_sources and len(train_sets) > 1:
        sampler = balanced_sampler([len(ds) for ds in train_sets], cfg.seed)
    elif cfg.keep_class_ratio:
        sampler = ClassRatioSampler(train_sets, cfg.seed)
    train_loader = _loader(train_ds, cfg.batch_size, True, cfg.num_workers, sampler)
    val_workers = min(2, cfg.num_workers)  # eval transforms are cheap; fewer spawned processes
    val_loaders = {s: _loader(ds, cfg.batch_size * 2, False, val_workers) for s, ds in val_sets.items()}

    model = build_model(cfg.arch, cfg.pretrained and not cfg.init_from, cfg.drop_path_rate, cfg.img_size)
    if cfg.init_from:
        init_from_run(model, cfg, runs_dir)
    model = model.to(device).to(memory_format=torch.channels_last)
    if cfg.grad_checkpointing:
        model.backbone.set_grad_checkpointing(True)
    n_params = count_parameters(model)
    per_epoch = f", {len(sampler)} per epoch" if sampler is not None else ""
    info = f"{n_params / 1e6:.1f}M params | train {len(train_ds)} images{per_epoch} | device {device}"
    print(f"[{cfg.name}] {cfg.arch}: {info}")

    optimizer = torch.optim.AdamW(_param_groups(model, cfg.weight_decay, cfg.lr, cfg.layer_decay), lr=cfg.lr)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda(int(cfg.warmup_epochs * steps_per_epoch), total_steps)
    )
    loss_fn = nn.BCEWithLogitsLoss()
    amp = cfg.amp and device.type == "cuda"

    tracker = None
    if mlflow:
        import mlflow as tracker

        tracker.set_experiment("pneumonia-cxr")
        tracker.start_run(run_name=cfg.name)
        tracker.log_params({k: str(v) for k, v in cfg.to_dict().items()})

    history = []
    best_score, best_epoch, bad_epochs = -1.0, -1, 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        running, seen = 0.0, 0
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{cfg.epochs}", leave=False)
        for x, y in bar:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(model(x).float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(y)
            seen += len(y)
            bar.set_postfix(loss=f"{running / seen:.4f}")

        row = {"epoch": epoch + 1, "train_loss": running / seen, "lr": scheduler.get_last_lr()[0]}
        aurocs = []
        for s, loader in val_loaders.items():
            logits = predict_logits(model, loader, device, amp)
            y_val = val_sets[s].labels
            m = binary_metrics(y_val, sigmoid(logits), 0.5)
            p = np.clip(sigmoid(logits), 1e-7, 1 - 1e-7)
            row[f"val_loss_{s}"] = float(-np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p)))
            row[f"val_auroc_{s}"] = m["auroc"]
            aurocs.append(m["auroc"])
        # Mean of per-source AUROCs: pooling sources would reward separating hospitals.
        row["val_score"] = float(np.mean(aurocs))
        row["elapsed_s"] = time.time() - t0
        history.append(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        if tracker:
            tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch + 1)

        if row["val_score"] > best_score:
            best_score, best_epoch, bad_epochs = row["val_score"], epoch + 1, 0
            torch.save(model.state_dict(), run_dir / "best_weights.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"Early stopping after epoch {epoch + 1} (best epoch {best_epoch}).")
                break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # Post-hoc calibration and operating points, on validation data only, for every source the model
    # learnt from (with init_from, also the sources of the run it started from).
    model.load_state_dict(torch.load(run_dir / "best_weights.pt", map_location=device, weights_only=True))
    for s in training_sources(cfg.to_dict(), runs_dir):
        if s not in val_sets:
            val_sets[s] = make_dataset(s, "val", False, cfg.img_size, processed_dir, val_cap, cfg.seed)
            val_loaders[s] = _loader(val_sets[s], cfg.batch_size * 2, False, val_workers)
    calibration = post_hoc_calibration(model, val_loaders, {s: ds.labels for s, ds in val_sets.items()}, device, amp)
    temperature, threshold = calibration["temperature"], calibration["threshold"]
    site_thresholds, val_metrics = calibration["site_thresholds"], calibration["val_metrics"]

    checkpoint = {
        "config": cfg.to_dict(),
        "state_dict": model.state_dict(),
        **calibration,
        "best_epoch": best_epoch,
        "n_params": n_params,
        "train_seconds": time.time() - t0,
    }
    torch.save(checkpoint, run_dir / "model.pt")
    (run_dir / "best_weights.pt").unlink(missing_ok=True)
    summary = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{cfg.name}] best epoch {best_epoch} | T={temperature:.3f} | threshold={threshold:.3f} "
        f"(per site: {', '.join(f'{s} {t:.3f}' for s, t in site_thresholds.items())}) | "
        f"val AUROC {val_metrics['auroc']:.4f}"
    )
    if tracker:
        tracker.log_metrics(
            {"temperature": temperature, "threshold": threshold, "val_auroc_final": val_metrics["auroc"]}
        )
        tracker.log_artifact(str(run_dir / "train_summary.json"))
        tracker.end_run()
    return run_dir
