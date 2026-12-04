"""Sign language recognition model architectures and factory."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from .mobilenet_gru import MobileNetV2BiGRU
from .spoter import SPOTER
from .video3d import Video3DClassifier
from .videomae import VideoMAEClassifier


def build_model(model_name: str, num_classes: int, cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate one of the configured sign recognition models."""
    models_cfg = cfg.get("models", {})
    name = model_name.lower()

    if name == "mobilenetv2_gru":
        mcfg = models_cfg.get("mobilenetv2_gru", {})
        return MobileNetV2BiGRU(
            num_classes=num_classes,
            pretrained=bool(mcfg.get("pretrained", True)),
            hidden_size=int(mcfg.get("hidden_size", 256)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dropout=float(mcfg.get("dropout", 0.3)),
            freeze_backbone=bool(mcfg.get("freeze_backbone", False)),
        )

    if name in ("video3d", "r2plus1d_18", "r3d_18", "s3d"):
        mcfg = models_cfg.get("video3d", {})
        arch = mcfg.get("arch", "r2plus1d_18") if name == "video3d" else name
        return Video3DClassifier(
            num_classes=num_classes,
            arch=arch,
            pretrained=bool(mcfg.get("pretrained", True)),
            dropout=float(mcfg.get("dropout", 0.3)),
        )

    if name == "spoter":
        mcfg = models_cfg.get("spoter", {})
        return SPOTER(
            num_classes=num_classes,
            num_keypoints=int(mcfg.get("num_keypoints", 49)),
            coord_dims=int(mcfg.get("coord_dims", 2)),
            hidden_dim=int(mcfg.get("hidden_dim", 108)),
            nhead=int(mcfg.get("nhead", 9)),
            num_encoder_layers=int(mcfg.get("num_encoder_layers", 6)),
            num_decoder_layers=int(mcfg.get("num_decoder_layers", 6)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 2048)),
            dropout=float(mcfg.get("dropout", 0.1)),
            max_frames=int(mcfg.get("max_frames", 64)),
        )

    if name == "videomae":
        mcfg = models_cfg.get("videomae", {})
        if not bool(mcfg.get("enabled", False)):
            raise RuntimeError(
                "Model 'videomae' is disabled by default in configs/default.yaml."
            )
        return VideoMAEClassifier(
            num_classes=num_classes,
            model_name=str(
                mcfg.get("model_name", "MCG-NJU/videomae-base-finetuned-kinetics")
            ),
        )

    raise ValueError(f"Unknown model name: '{model_name}'")


__all__ = [
    "MobileNetV2BiGRU",
    "Video3DClassifier",
    "SPOTER",
    "VideoMAEClassifier",
    "build_model",
]
