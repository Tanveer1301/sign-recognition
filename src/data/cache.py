"""Frame sampling, uint8 .npy caching, and manifest creation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from .base import ClipSample


def sample_frame_indices(num_raw_frames: int, target_frames: int) -> np.ndarray:
    """Uniformly sample ``target_frames`` indices, repeating via clamped indices if shorter."""
    if num_raw_frames <= 0:
        raise ValueError("Clip must contain at least 1 frame.")
    if num_raw_frames == target_frames:
        return np.arange(target_frames, dtype=np.int64)
    if num_raw_frames < target_frames:
        # Uniformly stretch and clamp indices to [0, num_raw_frames - 1]
        idx = np.round(np.linspace(0, num_raw_frames - 1, target_frames)).astype(np.int64)
        return np.clip(idx, 0, num_raw_frames - 1)
    return np.round(np.linspace(0, num_raw_frames - 1, target_frames)).astype(np.int64)


def load_and_resize_frames(
    frame_paths: List[Path],
    indices: np.ndarray,
    size: int,
) -> np.ndarray:
    """Read sampled frames as RGB uint8 array of shape ``(T, size, size, 3)``."""
    frames: List[np.ndarray] = []
    # Cache decoded images by raw index in case indices repeat frames
    decoded: Dict[int, np.ndarray] = {}
    for idx in indices:
        idx_int = int(idx)
        if idx_int not in decoded:
            fpath = frame_paths[idx_int]
            bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(f"Failed to read image: {fpath}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != size or rgb.shape[1] != size:
                interp = (
                    cv2.INTER_AREA
                    if rgb.shape[0] > size or rgb.shape[1] > size
                    else cv2.INTER_LINEAR
                )
                rgb = cv2.resize(rgb, (size, size), interpolation=interp)
            decoded[idx_int] = rgb
        frames.append(decoded[idx_int])
    return np.stack(frames, axis=0).astype(np.uint8)


def build_manifest(
    samples: List[ClipSample],
    min_train_clips: int,
    val_ratio_if_missing: float,
    seed: int,
    pilot_num_classes: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, int], List[str]]:
    """Filter classes, create val split if missing, and build manifest DataFrame.

    Returns:
        ``(manifest_df, label_to_id, dropped_classes)``
    """
    if not samples:
        raise ValueError("No samples discovered by dataset adapter.")

    # Ensure val split exists; if absent, create stratified val split from train
    splits_present = {s.split for s in samples}
    if "val" not in splits_present:
        train_idx = [i for i, s in enumerate(samples) if s.split == "train"]
        train_labels = [samples[i].label for i in train_idx]
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=val_ratio_if_missing, random_state=seed
        )
        _, val_rel_idx = next(sss.split(train_idx, train_labels))
        val_abs_idx = {train_idx[j] for j in val_rel_idx}
        updated: List[ClipSample] = []
        for i, s in enumerate(samples):
            if i in val_abs_idx:
                updated.append(
                    ClipSample(
                        clip_id=s.clip_id,
                        frame_paths=s.frame_paths,
                        label=s.label,
                        split="val",
                        signer_id=s.signer_id,
                        metadata=s.metadata,
                    )
                )
            else:
                updated.append(s)
        samples = updated

    # Count training clips per class and drop classes below threshold
    train_counts: Counter[str] = Counter(
        s.label for s in samples if s.split == "train"
    )
    all_labels = sorted({s.label for s in samples})
    kept_labels = [lbl for lbl in all_labels if train_counts[lbl] >= min_train_clips]
    dropped_labels = [lbl for lbl in all_labels if train_counts[lbl] < min_train_clips]

    if pilot_num_classes is not None and pilot_num_classes > 0:
        kept_labels = kept_labels[:pilot_num_classes]

    kept_set = set(kept_labels)
    label_to_id = {lbl: idx for idx, lbl in enumerate(kept_labels)}

    rows: List[Dict[str, Any]] = []
    for s in samples:
        if s.label not in kept_set:
            continue
        rows.append(
            {
                "clip_id": s.clip_id,
                "label": s.label,
                "class_id": label_to_id[s.label],
                "split": s.split,
                "num_raw_frames": len(s.frame_paths),
                "signer_id": s.signer_id or "",
                "source_dir": s.metadata.get("source_dir", ""),
                "frame_paths_json": json.dumps([str(p) for p in s.frame_paths]),
            }
        )

    df = pd.DataFrame(rows)
    return df, label_to_id, dropped_labels


def cache_clip_frames(
    manifest_df: pd.DataFrame,
    samples_by_clip: Dict[str, ClipSample],
    cache_3d_dir: Path,
    cache_2d_dir: Path,
    num_frames: int,
    image_size_3d: int,
    image_size_2d: int,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Cache resized uint8 ``(T, H, W, 3)`` .npy arrays for 3D and 2D models."""
    cache_3d_dir.mkdir(parents=True, exist_ok=True)
    cache_2d_dir.mkdir(parents=True, exist_ok=True)

    paths_3d: List[str] = []
    paths_2d: List[str] = []

    for row in tqdm(
        manifest_df.itertuples(index=False),
        total=len(manifest_df),
        desc="Caching frames",
    ):
        clip_id = str(row.clip_id)
        sample = samples_by_clip[clip_id]
        indices = sample_frame_indices(len(sample.frame_paths), num_frames)

        p3d = cache_3d_dir / f"{clip_id}.npy"
        p2d = cache_2d_dir / f"{clip_id}.npy"

        if overwrite or not p3d.exists():
            arr_3d = load_and_resize_frames(sample.frame_paths, indices, image_size_3d)
            np.save(p3d, arr_3d)
        if overwrite or not p2d.exists():
            arr_2d = load_and_resize_frames(sample.frame_paths, indices, image_size_2d)
            np.save(p2d, arr_2d)

        paths_3d.append(str(p3d))
        paths_2d.append(str(p2d))

    out_df = manifest_df.copy()
    out_df["cache_3d_path"] = paths_3d
    out_df["cache_2d_path"] = paths_2d
    return out_df

