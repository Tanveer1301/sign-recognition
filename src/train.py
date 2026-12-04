"""Common training loop, single-batch overfit sanity check, and checkpointing."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data.datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    KINETICS_MEAN,
    KINETICS_STD,
    PoseLandmarkDataset,
    VideoClipDataset,
    build_datasets,
)
from .models import build_model
from .utils import count_parameters_millions, model_size_mb, seed_everything


def _topk_correct(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 5)) -> Dict[int, int]:
    max_k = min(max(ks), logits.size(1))
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    out: Dict[int, int] = {}
    for k in ks:
        eff_k = min(k, logits.size(1))
        out[k] = int(correct[:eff_k].reshape(-1).float().sum().item())
    return out


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def make_dataloader(
    dataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    """Create DataLoader respecting Apple Silicon macOS spawn constraints."""
    eff_workers = min(4, max(0, int(num_workers)))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
        drop_last=False,
    )


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct_1 = 0
    correct_5 = 0
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)

            bsz = targets.size(0)
            total_loss += float(loss.item()) * bsz
            total_samples += bsz
            hits = _topk_correct(logits, targets, ks=(1, 5))
            correct_1 += hits[1]
            correct_5 += hits[5]

    n = max(1, total_samples)
    return total_loss / n, correct_1 / n, correct_5 / n


def run_overfit_sanity_check(
    model_name: str,
    manifest_df: pd.DataFrame,
    num_classes: int,
    cfg: Dict[str, Any],
    device: torch.device,
    steps: int = 80,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Verify a model can overfit one deterministic small batch."""
    seed_everything(int(cfg.get("seed", 42)))
    train_df = manifest_df[manifest_df["split"] == "train"].iloc[:batch_size]
    name = model_name.lower()

    if name == "spoter":
        ds = PoseLandmarkDataset(train_df, is_train=False, cfg=cfg)
    elif name == "mobilenetv2_gru":
        ds = VideoClipDataset(
            train_df,
            "cache_2d_path",
            int(cfg["data"]["image_size_2d"]),
            IMAGENET_MEAN,
            IMAGENET_STD,
            is_train=False,
            cfg=cfg,
        )
    else:
        ds = VideoClipDataset(
            train_df,
            "cache_3d_path",
            int(cfg["data"]["image_size_3d"]),
            KINETICS_MEAN,
            KINETICS_STD,
            is_train=False,
            cfg=cfg,
        )

    loader = DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=0)
    inputs, targets = next(iter(loader))
    inputs = inputs.to(device)
    targets = targets.to(device)

    model = build_model(model_name, num_classes=num_classes, cfg=cfg).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    init_loss = None
    init_acc = None
    final_loss = 0.0
    final_acc = 0.0

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            acc = float((logits.argmax(dim=1) == targets).float().mean().item())
        if step == 0:
            init_loss = float(loss.item())
            init_acc = acc
        final_loss = float(loss.item())
        final_acc = acc
        if final_acc == 1.0 and final_loss < 0.05:
            break

    return {
        "model": model_name,
        "batch_size": int(targets.size(0)),
        "steps_run": step + 1,
        "init_loss": round(init_loss or 0.0, 4),
        "final_loss": round(final_loss, 4),
        "init_acc": round(init_acc or 0.0, 4),
        "final_acc": round(final_acc, 4),
        "passed": bool(final_acc >= 0.99 or (final_loss < (init_loss or 1e9) * 0.2)),
    }


def train_model(
    model_name: str,
    manifest_df: pd.DataFrame,
    num_classes: int,
    cfg: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    pilot: bool = False,
    seed: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Train one model with shared protocol, early stopping, and checkpoint resume."""
    eff_seed = int(seed if seed is not None else cfg.get("seed", 42))
    seed_everything(eff_seed)

    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("models", {}).get(model_name, {})
    data_cfg = cfg.get("data", {})

    max_epochs = int(
        train_cfg.get("pilot_epochs", 2) if pilot else train_cfg.get("max_epochs", 30)
    )
    patience = int(train_cfg.get("early_stopping_patience", 8))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.1))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    scheduler_type = str(train_cfg.get("scheduler", "cosine")).lower()
    warmup_epochs = int(train_cfg.get("warmup_epochs", 2))

    if pilot:
        batch_size = int(train_cfg.get("pilot_batch_size", 4))
        grad_accum_steps = 1
    else:
        batch_size = int(model_cfg.get("batch_size", 8))
        grad_accum_steps = max(1, int(model_cfg.get("grad_accum_steps", 1)))

    lr = float(model_cfg.get("lr", 3e-4))
    weight_decay = float(model_cfg.get("weight_decay", 1e-4))

    train_ds, val_ds, _ = build_datasets(model_name, manifest_df, cfg)
    nw = 0 if model_name.lower() == "spoter" else int(data_cfg.get("num_workers", 2))
    train_loader = make_dataloader(train_ds, batch_size, True, device, nw)
    val_loader = make_dataloader(val_ds, batch_size, False, device, nw)

    model = build_model(model_name, num_classes=num_classes, cfg=cfg).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps)
    if scheduler_type == "one_cycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=max_epochs,
            steps_per_epoch=steps_per_epoch,
        )
    else:
        def _lr_lambda(epoch_idx: int) -> float:
            if warmup_epochs > 0 and epoch_idx < warmup_epochs and max_epochs > warmup_epochs:
                return float(epoch_idx + 1) / float(warmup_epochs)
            denom = max(1, max_epochs - min(warmup_epochs, max_epochs - 1))
            progress = min(1.0, max(0.0, (epoch_idx - warmup_epochs) / denom))
            return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = checkpoint_dir / "last.pt"
    best_ckpt = checkpoint_dir / "best.pt"
    history_path = checkpoint_dir / "history.json"

    start_epoch = 0
    best_val_top1 = -1.0
    epochs_no_improve = 0
    total_train_sec = 0.0
    history: List[Dict[str, Any]] = []

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_top1 = float(ckpt["best_val_top1"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        total_train_sec = float(ckpt.get("total_train_sec", 0.0))
        history = list(ckpt.get("history", []))
        print(f"[{model_name}] Resuming from epoch {start_epoch}/{max_epochs}")

    for epoch in range(start_epoch, max_epochs):
        _sync_device(device)
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(inputs)
                raw_loss = criterion(logits, targets)
                loss = raw_loss / grad_accum_steps

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            is_step = ((batch_idx + 1) % grad_accum_steps == 0) or (
                batch_idx + 1 == len(train_loader)
            )
            if is_step:
                if use_amp:
                    scaler.unscale_(optimizer)
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler_type == "one_cycle":
                    scheduler.step()

            bsz = targets.size(0)
            running_loss += float(raw_loss.item()) * bsz
            running_correct += int((logits.argmax(dim=1) == targets).sum().item())
            running_total += bsz

        if scheduler_type != "one_cycle":
            scheduler.step()

        train_loss = running_loss / max(1, running_total)
        train_top1 = running_correct / max(1, running_total)
        val_loss, val_top1, val_top5 = _evaluate_loader(
            model, val_loader, criterion, device
        )
        _sync_device(device)
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        cur_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 5),
            "train_top1": round(train_top1, 5),
            "val_loss": round(val_loss, 5),
            "val_top1": round(val_top1, 5),
            "val_top5": round(val_top5, 5),
            "lr": cur_lr,
            "epoch_sec": round(epoch_sec, 3),
        }
        history.append(row)

        improved = val_top1 > best_val_top1
        if improved:
            best_val_top1 = val_top1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        state = {
            "epoch": epoch,
            "model_name": model_name,
            "num_classes": num_classes,
            "seed": eff_seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "best_val_top1": best_val_top1,
            "epochs_no_improve": epochs_no_improve,
            "total_train_sec": total_train_sec,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if improved:
            torch.save(state, best_ckpt)

        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"[{model_name} | seed={eff_seed}] Epoch {epoch+1:02d}/{max_epochs:02d} "
            f"loss={train_loss:.4f} acc={train_top1:.3f} | "
            f"val_loss={val_loss:.4f} val_top1={val_top1:.3f} val_top5={val_top5:.3f} | "
            f"{epoch_sec:.2f}s{' *BEST*' if improved else ''}"
        )

        if not pilot and epochs_no_improve >= patience:
            print(
                f"[{model_name}] Early stopping triggered after {patience} epochs "
                f"without val_top1 improvement."
            )
            break

    epochs_run = len(history)
    sec_per_epoch = total_train_sec / max(1, epochs_run)
    return {
        "model": model_name,
        "seed": eff_seed,
        "device": str(device),
        "epochs_run": epochs_run,
        "best_val_top1": round(best_val_top1, 5),
        "train_time_min": round(total_train_sec / 60.0, 3),
        "sec_per_epoch": round(sec_per_epoch, 3),
        "params_M": round(count_parameters_millions(model), 3),
        "model_size_MB": round(model_size_mb(model), 3),
        "best_checkpoint": str(best_ckpt),
        "history_path": str(history_path),
    }

