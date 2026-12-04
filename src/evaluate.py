"""Test-set evaluation, per-class metrics, latency benchmarking, and plots."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .data.datasets import build_datasets
from .models import build_model
from .train import make_dataloader
from .utils import count_parameters_millions, model_size_mb


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_inference_latency_ms(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    iters: int = 30,
) -> float:
    """Measure single-clip inference latency in milliseconds on ``device``."""
    model.eval()
    x = sample_input.unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        _sync_device(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        _sync_device(device)
        elapsed = time.perf_counter() - t0
    return (elapsed / iters) * 1000.0


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    out_path: Path,
    title: str,
) -> None:
    """Save normalized or raw confusion matrix heatmap."""
    n = len(class_names)
    fig_size = max(8, min(22, int(n * 0.22) + 4))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    if n <= 30:
        ticks = np.arange(n)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=90, fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_training_curves(
    history: List[Dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    """Plot train/val loss and top-1 accuracy curves."""
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="o", markersize=3)
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [h["train_top1"] for h in history], label="Train Top-1", marker="o", markersize=3)
    ax2.plot(epochs, [h["val_top1"] for h in history], label="Val Top-1", marker="o", markersize=3)
    ax2.plot(epochs, [h["val_top5"] for h in history], label="Val Top-5", linestyle="--", marker="x", markersize=3)
    ax2.set_title(f"{title} — Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_model(
    model_name: str,
    manifest_df: pd.DataFrame,
    id_to_label: Dict[int, str],
    cfg: Dict[str, Any],
    device: torch.device,
    checkpoint_path: Path,
    results_dir: Path,
    train_meta: Dict[str, Any] | None = None,
    suffix: str = "",
) -> Dict[str, Any]:
    """Evaluate best checkpoint ONCE on test split and export per-class CSV + plots."""
    num_classes = len(id_to_label)
    class_names = [id_to_label[i] for i in range(num_classes)]
    _, _, test_ds = build_datasets(model_name, manifest_df, cfg)

    nw = 0 if model_name.lower() == "spoter" else int(cfg.get("data", {}).get("num_workers", 2))
    batch_size = int(cfg.get("models", {}).get(model_name, {}).get("batch_size", 8))
    test_loader = make_dataloader(test_ds, batch_size=batch_size, shuffle=False, device=device, num_workers=nw)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(model_name, num_classes=num_classes, cfg=cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    top5_hits = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets_dev = targets.to(device)
            logits = model(inputs)
            k = min(5, logits.size(1))
            _, topk = logits.topk(k, dim=1)
            top5_hits += int(topk.eq(targets_dev.view(-1, 1)).any(dim=1).sum().item())
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.tolist())
            total += len(targets)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    top1 = float((y_true == y_pred).mean()) if total > 0 else 0.0
    top5 = float(top5_hits / max(1, total))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    )

    sample_x, _ = test_ds[0]
    latency_ms = measure_inference_latency_ms(model, sample_x, device=device)

    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{model_name}{suffix}"

    # Per-class CSV
    rep_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    for idx, cname in enumerate(class_names):
        cls_metrics = rep_dict.get(cname, {})
        support = int(cm[idx].sum())
        cls_acc = float(cm[idx, idx] / support) if support > 0 else 0.0
        per_class_rows.append(
            {
                "class_id": idx,
                "gloss": cname,
                "support": support,
                "accuracy": round(cls_acc, 4),
                "precision": round(float(cls_metrics.get("precision", 0.0)), 4),
                "recall": round(float(cls_metrics.get("recall", 0.0)), 4),
                "f1": round(float(cls_metrics.get("f1-score", 0.0)), 4),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(results_dir / f"per_class_{tag}.csv", index=False)

    # Confusion matrix PNG
    plot_confusion_matrix(
        cm,
        class_names,
        results_dir / f"confusion_matrix_{tag}.png",
        title=f"{model_name} Test Confusion Matrix (Top-1={top1:.3f})",
    )

    # Load full training history (not truncated at best epoch) if available
    history = ckpt.get("history", [])
    hist_file = checkpoint_path.parent / "history.json"
    if hist_file.exists():
        import json as _json
        with hist_file.open("r", encoding="utf-8") as hf:
            history = _json.load(hf)

    if history:
        plot_training_curves(
            history,
            results_dir / f"training_curves_{tag}.png",
            title=model_name,
        )

    meta = train_meta or {}
    epochs_run = int(meta.get("epochs_run", len(history)))
    if "train_time_min" in meta:
        total_sec = float(meta["train_time_min"]) * 60.0
    else:
        last_ckpt = checkpoint_path.parent / "last.pt"
        if last_ckpt.exists():
            last_data = torch.load(last_ckpt, map_location="cpu", weights_only=False)
            total_sec = float(last_data.get("total_train_sec", ckpt.get("total_train_sec", 0.0)))
        else:
            total_sec = float(ckpt.get("total_train_sec", 0.0))
    sec_per_epoch = float(meta.get("sec_per_epoch", total_sec / max(1, epochs_run)))

    # Record top confusions for comparison commentary
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    top_confusions = []
    flat_idx = np.argsort(cm_no_diag.ravel())[::-1][:5]
    for fi in flat_idx:
        r, c = divmod(int(fi), num_classes)
        cnt = int(cm_no_diag[r, c])
        if cnt > 0:
            top_confusions.append((class_names[r], class_names[c], cnt))

    return {
        "model": model_name,
        "top1": round(top1, 4),
        "top5": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "params_M": round(count_parameters_millions(model), 3),
        "model_size_MB": round(model_size_mb(model), 3),
        "latency_ms": round(latency_ms, 2),
        "train_time_min": round(total_sec / 60.0, 3),
        "sec_per_epoch": round(sec_per_epoch, 3),
        "epochs_run": epochs_run,
        "seed": int(ckpt.get("seed", cfg.get("seed", 42))),
        "device": str(device),
        "top_confusions": top_confusions,
    }

