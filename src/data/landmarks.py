"""MediaPipe Holistic landmark extraction and shoulder-centered normalization.

Extracts 49 2D keypoints per frame:
  - Indices 0..6   : Pose upper body [nose(0), L_shoulder(11), R_shoulder(12),
                     L_elbow(13), R_elbow(14), L_wrist(15), R_wrist(16)]
  - Indices 7..27  : 21 Left-hand landmarks (signer's anatomical left hand)
  - Indices 28..48 : 21 Right-hand landmarks (signer's anatomical right hand)

Raw landmarks are saved as float32 ``(T, 49, 3)`` with channels ``(x, y, detected_mask)``.
Normalized landmarks shift origin to the shoulder midpoint and scale by shoulder width,
keeping missing points at ``(0.0, 0.0, 0.0)``.
"""

from __future__ import annotations

import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tqdm import tqdm

from .base import ClipSample
from .cache import sample_frame_indices

DEFAULT_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16]


def ensure_mediapipe_model(model_dir: Path, model_filename: str, model_url: str) -> Path:
    """Download the MediaPipe .task asset if not already cached locally."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / model_filename
    if not model_path.exists():
        urllib.request.urlretrieve(model_url, model_path)
    return model_path


def normalize_clip_landmarks(raw: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Normalize ``(T, 49, 3)`` raw landmarks by shoulder midpoint and shoulder width.

    Args:
        raw: Array of shape ``(T, 49, 3)`` containing ``(x, y, detected_mask)``.
    Returns:
        ``(normalized_array, used_fallback_flag)``
    """
    t_len = raw.shape[0]
    norm = np.zeros_like(raw, dtype=np.float32)

    # Indices 1 and 2 in our 49-point layout are L_shoulder and R_shoulder
    l_sh = raw[:, 1, :2]
    r_sh = raw[:, 2, :2]
    both_valid = (raw[:, 1, 2] > 0.0) & (raw[:, 2, 2] > 0.0)
    widths = np.linalg.norm(l_sh - r_sh, axis=-1)
    valid_scale = both_valid & (widths > 1e-4)

    used_clip_fallback = False
    if np.any(valid_scale):
        valid_midpoints = 0.5 * (l_sh[valid_scale] + r_sh[valid_scale])
        median_mid = np.median(valid_midpoints, axis=0)
        median_width = float(np.median(widths[valid_scale]))
    else:
        # Fallback if shoulders are completely occluded/cropped in every frame
        used_clip_fallback = True
        median_mid = np.array([0.5, 0.5], dtype=np.float32)
        median_width = 0.30

    for t in range(t_len):
        if valid_scale[t]:
            mid = 0.5 * (l_sh[t] + r_sh[t])
            scale = float(widths[t])
        else:
            mid = median_mid
            scale = median_width

        mask = raw[t, :, 2] > 0.0
        norm[t, mask, :2] = (raw[t, mask, :2] - mid) / scale
        norm[t, mask, 2] = 1.0

    return norm, used_clip_fallback


def extract_landmarks_for_manifest(
    manifest_df: pd.DataFrame,
    samples_by_clip: Dict[str, ClipSample],
    raw_dir: Path,
    norm_dir: Path,
    model_path: Path,
    num_frames: int,
    pose_indices: List[int] | None = None,
    min_pose_det_conf: float = 0.5,
    min_pose_lm_conf: float = 0.5,
    min_hand_lm_conf: float = 0.5,
    pose_vis_threshold: float = 0.3,
    overwrite: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run MediaPipe HolisticLandmarker on sampled clip frames and save raw + norm .npy."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)
    pose_idx = pose_indices or DEFAULT_POSE_INDICES

    options = mp_vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        min_pose_detection_confidence=min_pose_det_conf,
        min_pose_landmarks_confidence=min_pose_lm_conf,
        min_hand_landmarks_confidence=min_hand_lm_conf,
    )

    split_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    raw_paths: List[str] = []
    norm_paths: List[str] = []

    with mp_vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for row in tqdm(
            manifest_df.itertuples(index=False),
            total=len(manifest_df),
            desc="Extracting landmarks",
        ):
            clip_id = str(row.clip_id)
            split = str(row.split)
            raw_path = raw_dir / f"{clip_id}.npy"
            norm_path = norm_dir / f"{clip_id}.npy"

            if not overwrite and raw_path.exists() and norm_path.exists():
                raw_arr = np.load(raw_path)
                _, used_fallback = normalize_clip_landmarks(raw_arr)
            else:
                sample = samples_by_clip[clip_id]
                indices = sample_frame_indices(len(sample.frame_paths), num_frames)
                raw_arr = np.zeros((num_frames, 49, 3), dtype=np.float32)

                decoded_results: Dict[int, np.ndarray] = {}
                for t, frame_idx in enumerate(indices):
                    f_idx = int(frame_idx)
                    if f_idx in decoded_results:
                        raw_arr[t] = decoded_results[f_idx]
                        continue

                    frame_vec = np.zeros((49, 3), dtype=np.float32)
                    bgr = cv2.imread(str(sample.frame_paths[f_idx]), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        res = landmarker.detect(mp_image)

                        if res.pose_landmarks and len(res.pose_landmarks) >= 17:
                            for k_out, p_idx in enumerate(pose_idx):
                                lm = res.pose_landmarks[p_idx]
                                vis = getattr(lm, "visibility", 1.0)
                                if vis is None or vis >= pose_vis_threshold:
                                    frame_vec[k_out] = [lm.x, lm.y, 1.0]

                        if res.left_hand_landmarks and len(res.left_hand_landmarks) == 21:
                            for h_i, lm in enumerate(res.left_hand_landmarks):
                                frame_vec[7 + h_i] = [lm.x, lm.y, 1.0]

                        if res.right_hand_landmarks and len(res.right_hand_landmarks) == 21:
                            for h_i, lm in enumerate(res.right_hand_landmarks):
                                frame_vec[28 + h_i] = [lm.x, lm.y, 1.0]

                    decoded_results[f_idx] = frame_vec
                    raw_arr[t] = frame_vec

                norm_arr, used_fallback = normalize_clip_landmarks(raw_arr)
                np.save(raw_path, raw_arr)
                np.save(norm_path, norm_arr)

            # Accumulate per-split detection statistics
            t_frames = raw_arr.shape[0]
            split_stats[split]["clips"] += 1
            split_stats[split]["frames"] += t_frames
            split_stats[split]["nose_detected_frames"] += int((raw_arr[:, 0, 2] > 0).sum())
            split_stats[split]["both_shoulders_frames"] += int(
                ((raw_arr[:, 1, 2] > 0) & (raw_arr[:, 2, 2] > 0)).sum()
            )
            split_stats[split]["left_hand_frames"] += int((raw_arr[:, 7, 2] > 0).sum())
            split_stats[split]["right_hand_frames"] += int((raw_arr[:, 28, 2] > 0).sum())
            split_stats[split]["either_hand_frames"] += int(
                ((raw_arr[:, 7, 2] > 0) | (raw_arr[:, 28, 2] > 0)).sum()
            )
            split_stats[split]["both_hands_frames"] += int(
                ((raw_arr[:, 7, 2] > 0) & (raw_arr[:, 28, 2] > 0)).sum()
            )
            if used_fallback:
                split_stats[split]["shoulder_fallback_clips"] += 1

            raw_paths.append(str(raw_path))
            norm_paths.append(str(norm_path))

    summary: Dict[str, Any] = {
        "hand_convention": (
            "Anatomical signer perspective verified on WLASL100 frames: "
            "MediaPipe left_hand_landmarks aligns with pose[15] (L_wrist, viewer's right x>0.5); "
            "right_hand_landmarks aligns with pose[16] (R_wrist, viewer's left x<0.5)."
        ),
        "splits": {},
    }
    for split, st in sorted(split_stats.items()):
        f_cnt = max(1, st["frames"])
        c_cnt = max(1, st["clips"])
        summary["splits"][split] = {
            "clips": st["clips"],
            "frames": st["frames"],
            "nose_rate": round(st["nose_detected_frames"] / f_cnt, 4),
            "both_shoulders_rate": round(st["both_shoulders_frames"] / f_cnt, 4),
            "left_hand_rate": round(st["left_hand_frames"] / f_cnt, 4),
            "right_hand_rate": round(st["right_hand_frames"] / f_cnt, 4),
            "either_hand_rate": round(st["either_hand_frames"] / f_cnt, 4),
            "both_hands_rate": round(st["both_hands_frames"] / f_cnt, 4),
            "shoulder_fallback_clips": st.get("shoulder_fallback_clips", 0),
            "shoulder_fallback_clip_rate": round(
                st.get("shoulder_fallback_clips", 0) / c_cnt, 4
            ),
        }

    out_df = manifest_df.copy()
    out_df["landmarks_raw_path"] = raw_paths
    out_df["landmarks_norm_path"] = norm_paths
    return out_df, summary

