"""Dataset adapter for the Kaggle WLASL100 pre-extracted frames layout."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .base import ClipSample, DatasetAdapter, register_adapter

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_frame_sort_key(path: Path) -> Tuple[int, str]:
    """Sort frame paths numerically by trailing integer suffix (e.g. sign_2 before sign_10)."""
    match = re.search(r"(\d+)$", path.stem)
    if match:
        return (int(match.group(1)), path.name)
    return (0, path.name)


@register_adapter("wlasl_frames")
class WLASLFramesAdapter(DatasetAdapter):
    """Adapter for ``thtrnphc/wlasl100`` directory layout:

    ``<root>/preprocessing/{train,val,test}/frames/<gloss>/<clip_id>/*.jpg``
    (also supports ``<root>/{train,val,test}/frames/...`` if pointing directly inside).
    """

    def _resolve_base_dir(self) -> Path:
        if (self.root_dir / "preprocessing").is_dir():
            return self.root_dir / "preprocessing"
        return self.root_dir

    def discover_samples(self) -> List[ClipSample]:
        base_dir = self._resolve_base_dir()
        samples: List[ClipSample] = []

        for split in ("train", "val", "test"):
            split_dir = base_dir / split
            if not split_dir.is_dir():
                continue
            frames_root = split_dir / "frames"
            if not frames_root.is_dir():
                frames_root = split_dir

            for class_dir in sorted(frames_root.iterdir(), key=lambda p: p.name.lower()):
                if not class_dir.is_dir():
                    continue
                label = class_dir.name
                for clip_dir in sorted(class_dir.iterdir(), key=lambda p: p.name.lower()):
                    if not clip_dir.is_dir():
                        continue
                    frame_paths = sorted(
                        [
                            p
                            for p in clip_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                        ],
                        key=natural_frame_sort_key,
                    )
                    if not frame_paths:
                        continue
                    # Use split/label/clip_id internally if needed, keep raw clip_id unique
                    clip_id = clip_dir.name
                    samples.append(
                        ClipSample(
                            clip_id=clip_id,
                            frame_paths=frame_paths,
                            label=label,
                            split=split,
                            signer_id=None,
                            metadata={"source_dir": str(clip_dir)},
                        )
                    )
        return samples

    def get_license_info(self) -> str:
        return (
            "WLASL100 (Kaggle: thtrnphc/wlasl100) derives from the WLASL dataset "
            "(Li et al., WACV 2020), governed by the Computational Use of Data "
            "Agreement (C-UDA): academic, educational, and non-commercial research use only."
        )

    def get_inspection_summary(self) -> Dict[str, Any]:
        base_dir = self._resolve_base_dir()
        pose_dirs = [
            split
            for split in ("train", "val", "test")
            if (base_dir / split / "pose").is_dir()
        ]
        return {
            "base_dir": str(base_dir),
            "pose_folders_present": pose_dirs,
            "pose_format": "256x256 RGB .jpg rendered skeleton images (not coordinate arrays)",
            "has_signer_ids": False,
        }

