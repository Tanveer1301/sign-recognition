"""Generate Stage 1 (data_report.md) and Stage 2 (summary.csv, comparison.md) reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def write_data_report(
    out_path: Path,
    manifest_df: pd.DataFrame,
    dataset_stats: Dict[str, Any],
    adapter_summary: Dict[str, Any],
    landmark_summary: Dict[str, Any],
    dropped_classes: List[str],
    license_info: str,
    anomalies: List[str],
) -> None:
    """Write ``results/data_report.md`` summarizing dataset and landmark statistics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_classes = int(manifest_df["label"].nunique())
    split_counts = manifest_df["split"].value_counts().to_dict()
    class_train_counts = (
        manifest_df[manifest_df["split"] == "train"].groupby("label").size()
    )
    class_all_counts = manifest_df.groupby("label").size()
    frames_stats = manifest_df["num_raw_frames"].describe()

    lines = [
        "# Stage 1: Dataset & Landmark Report",
        "",
        "## 1. Dataset Overview",
        f"- **Dataset root**: `{dataset_stats.get('root', 'unknown')}`",
        f"- **Total files / size on disk**: {dataset_stats.get('total_files', 0)} files "
        f"({dataset_stats.get('total_size_mb', 0.0)} MB), extensions: `{dataset_stats.get('extensions', {})}`",
        f"- **Classes retained**: {num_classes}",
        f"- **Dropped classes (< min_train_clips)**: {len(dropped_classes)} "
        f"{dropped_classes if dropped_classes else '(none)'}",
        f"- **Clips per split**: train={split_counts.get('train', 0)}, "
        f"val={split_counts.get('val', 0)}, test={split_counts.get('test', 0)} "
        f"(total={len(manifest_df)})",
        f"- **Clips per class (all splits)**: min={int(class_all_counts.min())}, "
        f"mean={class_all_counts.mean():.2f}, max={int(class_all_counts.max())}",
        f"- **Train clips per class**: min={int(class_train_counts.min())}, "
        f"mean={class_train_counts.mean():.2f}, max={int(class_train_counts.max())}",
        f"- **Frames per clip**: min={int(frames_stats['min'])}, "
        f"mean={frames_stats['mean']:.2f}, max={int(frames_stats['max'])}",
        f"- **Signer IDs available**: {adapter_summary.get('has_signer_ids', False)}",
        f"- **Dataset-shipped pose files**: {adapter_summary.get('pose_folders_present', [])} "
        f"({adapter_summary.get('pose_format', 'none')})",
        "",
        "## 2. MediaPipe Holistic Landmark Extraction",
        f"- **Keypoint layout (49 points)**: 7 upper-body pose points "
        "(nose, L/R shoulder, L/R elbow, L/R wrist) + 21 left hand + 21 right hand.",
        f"- **Left/Right Hand Convention**: {landmark_summary.get('hand_convention', '')}",
        "- **Normalization**: Centered at shoulder midpoint and scaled by Euclidean shoulder width; "
        "frames missing a shoulder fall back to the clip's median valid shoulder midpoint/width "
        "(or `(0.5, 0.5)` / `0.30` if shoulders are missing throughout the clip). Missing points stay `(0, 0, 0)`.",
        "",
        "| Split | Clips | Frames | Nose Det. | Both Shoulders Det. | Left Hand Det. | Right Hand Det. | Either Hand Det. | Both Hands Det. | Shoulder Fallback Clips |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for split, st in landmark_summary.get("splits", {}).items():
        lines.append(
            f"| {split} | {st['clips']} | {st['frames']} | "
            f"{st['nose_rate']:.1%} | {st['both_shoulders_rate']:.1%} | "
            f"{st['left_hand_rate']:.1%} | {st['right_hand_rate']:.1%} | "
            f"{st['either_hand_rate']:.1%} | {st['both_hands_rate']:.1%} | "
            f"{st['shoulder_fallback_clips']} ({st['shoulder_fallback_clip_rate']:.1%}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Anomalies & Formatting Notes",
        ]
    )
    if anomalies:
        for item in anomalies:
            lines.append(f"- {item}")
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "## 4. License & Terms",
            f"- {license_info}",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_and_comparison(
    results_dir: Path,
    eval_rows: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    env_info: Dict[str, Any],
) -> None:
    """Write ``results/summary.csv`` and ``results/comparison.md``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_cols = [
        "model",
        "top1",
        "top5",
        "macro_f1",
        "params_M",
        "model_size_MB",
        "latency_ms",
        "train_time_min",
        "sec_per_epoch",
        "epochs_run",
        "seed",
        "device",
    ]
    clean_rows = [{c: r[c] for c in summary_cols} for r in eval_rows]
    summary_df = pd.DataFrame(clean_rows, columns=summary_cols)
    summary_df.to_csv(results_dir / "summary.csv", index=False)

    video3d_arch = cfg.get("models", {}).get("video3d", {}).get("arch", "r2plus1d_18")
    lines = [
        "# Stage 2: Word-Level Sign Recognition Model Comparison",
        "",
        "## 1. Benchmark Results (Test Split, Best-Validation Checkpoints)",
        "",
        "| Model | Top-1 | Top-5 | Macro-F1 | Params (M) | Size (MB) | Latency (ms/clip) | Train Time (min) | Sec/Epoch | Epochs | Seed | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in clean_rows:
        lines.append(
            f"| {r['model']} | {r['top1']:.4f} | {r['top5']:.4f} | {r['macro_f1']:.4f} | "
            f"{r['params_M']:.3f} | {r['model_size_MB']:.3f} | {r['latency_ms']:.2f} | "
            f"{r['train_time_min']:.2f} | {r['sec_per_epoch']:.2f} | {r['epochs_run']} | "
            f"{r['seed']} | {r['device']} |"
        )

    lines.extend(["", "## 2. Factual Observations & Most-Confused Glosses"])
    if clean_rows:
        best_top1 = max(clean_rows, key=lambda x: x["top1"])
        fastest = min(clean_rows, key=lambda x: x["latency_ms"])
        smallest = min(clean_rows, key=lambda x: x["params_M"])
        lines.append(
            f"- **Highest test Top-1**: `{best_top1['model']}` ({best_top1['top1']:.4f}, Macro-F1 {best_top1['macro_f1']:.4f})."
        )
        lines.append(
            f"- **Lowest inference latency**: `{fastest['model']}` ({fastest['latency_ms']:.2f} ms/clip on `{fastest['device']}`)."
        )
        lines.append(
            f"- **Smallest parameter footprint**: `{smallest['model']}` ({smallest['params_M']:.3f}M params, {smallest['model_size_MB']:.2f} MB)."
        )

    for r in eval_rows:
        confs = r.get("top_confusions", [])
        if confs:
            conf_str = ", ".join(f"{a} -> {b} ({n})" for a, b, n in confs)
            lines.append(f"- **`{r['model']}` most-confused test pairs**: {conf_str}.")
        else:
            lines.append(f"- **`{r['model']}` most-confused test pairs**: no misclassifications on test set.")

    lines.extend(
        [
            "",
            "## 3. Environment & Protocol",
            f"- **Hardware / OS**: {env_info.get('chip', 'unknown')}, {env_info.get('os', 'unknown')}, "
            f"PyTorch {env_info.get('torch', 'unknown')}, torchvision {env_info.get('torchvision', 'unknown')}.",
            f"- **Shared protocol**: AdamW, label smoothing {cfg['training']['label_smoothing']}, "
            f"effective batch size 16 via gradient accumulation, `{cfg['training']['scheduler']}` schedule, "
            f"early stopping patience {cfg['training']['early_stopping_patience']} (max {cfg['training']['max_epochs']} epochs).",
            f"- **Optional VideoMAE**: Disabled by default (`models.videomae.enabled: {cfg['models']['videomae']['enabled']}`).",
            "",
            "## 4. Deviations from Original Papers",
            f"- **3D CNN (`{video3d_arch}`)**: Uses `torchvision.models.video.{video3d_arch}` Kinetics-400 weights on 16-frame 112x112 pre-extracted clips with Dropout(0.3) + linear head; horizontal flip disabled to preserve sign handedness.",
            "- **SPOTER**: Follows Bohacek & Hruz (WACVW 2022) Transformer encoder-decoder (6 encoder layers, 6 custom decoder layers without target self-attention, single learned class query, learned positional encoding). Differences: (1) input uses 49 MediaPipe Holistic 2D landmarks (7 upper-body + 21 left hand + 21 right hand) instead of 54 OpenPose/Vision keypoints; (2) uses a linear projection from `49*2=98` to `hidden_dim=108` (`nhead=9`); (3) batched training (`batch_size=16`) with AdamW + cosine schedule and label smoothing `0.1` instead of SGD with batch size 1 and 55-dim/unbatched setup.",
            "- **MobileNetV2+BiGRU**: Uses ImageNet-pretrained `mobilenet_v2` features at 160x160 resolution, 2-layer bidirectional GRU (`hidden_size=256`), and temporal mean pooling.",
            "",
            "## 5. Limitations",
            "- **Small sample size**: WLASL100 averages ~14.4 training clips and ~2.6 test clips per gloss, yielding high variance on individual test classes.",
            "- **No signer IDs**: The Kaggle `thtrnphc/wlasl100` distribution does not provide signer IDs, so signer overlap between train/val/test splits cannot be ruled out.",
            "- **Pre-extracted frames**: Frames were already subsampled to 16 frames at 256x256 RGB by the Kaggle dataset creator, capping temporal resolution and preventing raw-video frame rate tuning.",
            "- **Landmark occlusions**: MediaPipe hand detection can drop on motion-blurred or low-contrast frames, introducing zeroed landmarks for SPOTER.",
        ]
    )

    (results_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

