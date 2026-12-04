"""3D CNN video classification wrapper using torchvision Kinetics-400 models."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.video import (
    R2Plus1D_18_Weights,
    R3D_18_Weights,
    S3D_Weights,
    r2plus1d_18,
    r3d_18,
    s3d,
)


class Video3DClassifier(nn.Module):
    """3D CNN baseline wrapping torchvision video architectures."""

    SUPPORTED_ARCHS = ("r2plus1d_18", "r3d_18", "s3d")

    def __init__(
        self,
        num_classes: int,
        arch: str = "r2plus1d_18",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        arch_l = arch.lower()
        self.arch = arch_l

        if arch_l == "r2plus1d_18":
            weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
            self.backbone = r2plus1d_18(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        elif arch_l == "r3d_18":
            weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
            self.backbone = r3d_18(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        elif arch_l == "s3d":
            weights = S3D_Weights.KINETICS400_V1 if pretrained else None
            self.backbone = s3d(weights=weights)
            # S3D classifier is Sequential(Dropout, Conv3d(1024, 400, kernel_size=1))
            in_channels = self.backbone.classifier[1].in_channels
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Conv3d(in_channels, num_classes, kernel_size=1, stride=1, bias=True),
            )
        else:
            raise ValueError(
                f"Unsupported 3D CNN arch '{arch}'. Choose from {self.SUPPORTED_ARCHS}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Video tensor of shape ``(B, T, C, H, W)``.
        Returns:
            Logits of shape ``(B, num_classes)``.
        """
        # torchvision video models expect (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        return self.backbone(x)

