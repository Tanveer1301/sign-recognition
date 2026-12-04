"""PyTorch Dataset classes with memory-mapped caches and domain-appropriate augmentations."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


def _apply_temporal_jitter(t_len: int, max_jitter: int) -> np.ndarray:
    if max_jitter <= 0:
        return np.arange(t_len, dtype=np.int64)
    shift = random.randint(-max_jitter, max_jitter)
    idx = np.clip(np.arange(t_len, dtype=np.int64) + shift, 0, t_len - 1)
    return idx


class VideoClipDataset(Dataset):
    """Memory-mapped uint8 video clip dataset for 2D+RNN and 3D CNN models."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        cache_column: str,
        image_size: int,
        mean: Tuple[float, float, float],
        std: Tuple[float, float, float],
        is_train: bool,
        cfg: Dict[str, Any],
    ) -> None:
        self.df = manifest_df.reset_index(drop=True)
        self.cache_column = cache_column
        self.image_size = int(image_size)
        self.mean = list(mean)
        self.std = list(std)
        self.is_train = is_train

        data_cfg = cfg.get("data", {})
        self.horizontal_flip = bool(data_cfg.get("horizontal_flip", False))
        self.crop_scale = tuple(data_cfg.get("crop_scale", [0.7, 1.0]))
        self.rotation_deg = float(data_cfg.get("rotation_deg", 10.0))
        self.color_jitter_vals = data_cfg.get("color_jitter", [0.2, 0.2, 0.2, 0.05])
        self.temporal_jitter = int(data_cfg.get("temporal_jitter", 1))

        self.color_jitter = (
            T.ColorJitter(
                brightness=self.color_jitter_vals[0],
                contrast=self.color_jitter_vals[1],
                saturation=self.color_jitter_vals[2],
                hue=self.color_jitter_vals[3],
            )
            if is_train
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        # Memory-mapped read avoids loading the whole dataset into RAM
        mmap_arr = np.load(row[self.cache_column], mmap_mode="r")
        t_len = mmap_arr.shape[0]
        if self.is_train:
            t_idx = _apply_temporal_jitter(t_len, self.temporal_jitter)
            clip_np = np.array(mmap_arr[t_idx], copy=True)
        else:
            clip_np = np.array(mmap_arr, copy=True)

        # Convert (T, H, W, C) uint8 -> (T, C, H, W) uint8 tensor
        clip = torch.from_numpy(clip_np).permute(0, 3, 1, 2).contiguous()

        if self.is_train:
            # Sample one consistent spatial transform across all T frames
            _, _, h, w = clip.shape
            i, j, th, tw = T.RandomResizedCrop.get_params(
                clip, scale=self.crop_scale, ratio=(0.85, 1.15)
            )
            clip = TF.resized_crop(
                clip,
                top=i,
                left=j,
                height=th,
                width=tw,
                size=[self.image_size, self.image_size],
                antialias=True,
            )
            if self.rotation_deg > 0:
                angle = random.uniform(-self.rotation_deg, self.rotation_deg)
                clip = TF.rotate(clip, angle=angle)
            if self.horizontal_flip and random.random() < 0.5:
                clip = TF.horizontal_flip(clip)
            if self.color_jitter is not None:
                clip = self.color_jitter(clip)
        else:
            clip = TF.center_crop(clip, output_size=[self.image_size, self.image_size])

        clip = clip.float().div_(255.0)
        clip = TF.normalize(clip, mean=self.mean, std=self.std)
        label_id = int(row["class_id"])
        return clip, label_id


class PoseLandmarkDataset(Dataset):
    """Dataset of normalized 49-point pose landmarks ``(T, 49, 3)`` for SPOTER."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        is_train: bool,
        cfg: Dict[str, Any],
    ) -> None:
        self.df = manifest_df.reset_index(drop=True)
        self.is_train = is_train

        data_cfg = cfg.get("data", {})
        self.temporal_jitter = int(data_cfg.get("temporal_jitter", 1))
        aug_cfg = cfg.get("pose_augmentation", {})
        self.rotation_deg = float(aug_cfg.get("rotation_deg", 12.0))
        self.squeeze_range = tuple(aug_cfg.get("squeeze_range", [0.88, 1.12]))
        self.perspective_scale = float(aug_cfg.get("perspective_scale", 0.08))
        self.joint_rotation_deg = float(aug_cfg.get("joint_rotation_deg", 8.0))
        self.noise_std = float(aug_cfg.get("noise_std", 0.005))

    def __len__(self) -> int:
        return len(self.df)

    def _augment_pose(self, arr: np.ndarray) -> np.ndarray:
        """Apply SPOTER-inspired pose augmentations to detected keypoints only."""
        out = arr.copy()
        mask = out[:, :, 2] > 0.0
        coords = out[:, :, :2]  # (T, 49, 2)

        # 1. Global in-plane rotation
        if self.rotation_deg > 0:
            theta = math.radians(random.uniform(-self.rotation_deg, self.rotation_deg))
            c, s = math.cos(theta), math.sin(theta)
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            coords = coords @ rot.T

        # 2. Anisotropic squeeze / scale
        sx = random.uniform(self.squeeze_range[0], self.squeeze_range[1])
        sy = random.uniform(self.squeeze_range[0], self.squeeze_range[1])
        coords[..., 0] *= sx
        coords[..., 1] *= sy

        # 3. Perspective-like projective tilt
        if self.perspective_scale > 0:
            px = random.uniform(-self.perspective_scale, self.perspective_scale)
            py = random.uniform(-self.perspective_scale, self.perspective_scale)
            denom = np.clip(1.0 + px * coords[..., 0] + py * coords[..., 1], 0.5, 2.0)
            coords[..., 0] /= denom
            coords[..., 1] /= denom

        # 4. Small per-limb / local hand rotation around wrist
        if self.joint_rotation_deg > 0:
            for start, end in ((7, 28), (28, 49)):
                hand_mask = mask[:, start]
                if np.any(hand_mask):
                    j_theta = math.radians(
                        random.uniform(-self.joint_rotation_deg, self.joint_rotation_deg)
                    )
                    jc, js = math.cos(j_theta), math.sin(j_theta)
                    jrot = np.array([[jc, -js], [js, jc]], dtype=np.float32)
                    wrist = coords[hand_mask, start : start + 1, :]
                    rel = coords[hand_mask, start:end, :] - wrist
                    coords[hand_mask, start:end, :] = (rel @ jrot.T) + wrist

        # 5. Tiny coordinate jitter
        if self.noise_std > 0:
            coords += np.random.normal(0.0, self.noise_std, size=coords.shape).astype(
                np.float32
            )

        out[:, :, :2] = np.where(mask[..., None], coords, 0.0)
        return out

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        mmap_arr = np.load(row["landmarks_norm_path"], mmap_mode="r")
        t_len = mmap_arr.shape[0]
        if self.is_train:
            t_idx = _apply_temporal_jitter(t_len, self.temporal_jitter)
            pose_np = np.array(mmap_arr[t_idx], copy=True, dtype=np.float32)
            pose_np = self._augment_pose(pose_np)
        else:
            pose_np = np.array(mmap_arr, copy=True, dtype=np.float32)

        label_id = int(row["class_id"])
        return torch.from_numpy(pose_np), label_id


def build_datasets(
    model_name: str,
    manifest_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[Dataset, Dataset, Dataset]:
    """Create ``(train_dataset, val_dataset, test_dataset)`` for a model."""
    name = model_name.lower()
    train_df = manifest_df[manifest_df["split"] == "train"]
    val_df = manifest_df[manifest_df["split"] == "val"]
    test_df = manifest_df[manifest_df["split"] == "test"]

    data_cfg = cfg.get("data", {})
    if name == "spoter":
        return (
            PoseLandmarkDataset(train_df, is_train=True, cfg=cfg),
            PoseLandmarkDataset(val_df, is_train=False, cfg=cfg),
            PoseLandmarkDataset(test_df, is_train=False, cfg=cfg),
        )

    if name == "mobilenetv2_gru":
        size = int(data_cfg.get("image_size_2d", 160))
        cache_col = "cache_2d_path"
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif name in ("video3d", "r2plus1d_18", "r3d_18", "s3d"):
        size = int(data_cfg.get("image_size_3d", 112))
        cache_col = "cache_3d_path"
        mean, std = KINETICS_MEAN, KINETICS_STD
    else:
        raise ValueError(f"Unsupported model dataset mapping for '{model_name}'")

    return (
        VideoClipDataset(train_df, cache_col, size, mean, std, is_train=True, cfg=cfg),
        VideoClipDataset(val_df, cache_col, size, mean, std, is_train=False, cfg=cfg),
        VideoClipDataset(test_df, cache_col, size, mean, std, is_train=False, cfg=cfg),
    )

