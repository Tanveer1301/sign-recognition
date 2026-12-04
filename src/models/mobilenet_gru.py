"""MobileNetV2 + BiGRU baseline for frame-sequence sign language recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class MobileNetV2BiGRU(nn.Module):
    """Per-frame MobileNetV2 spatial backbone followed by a Bidirectional GRU."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = backbone.last_channel  # 1280 for MobileNetV2

        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False

        self.feat_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Video tensor of shape ``(B, T, C, H, W)``.
        Returns:
            Logits of shape ``(B, num_classes)``.
        """
        b, t, c, h, w = x.shape
        frames = x.reshape(b * t, c, h, w)
        feats = self.pool(self.features(frames)).flatten(1)  # (B*T, 1280)
        feats = feats.reshape(b, t, -1)
        feats = self.feat_dropout(feats)
        seq_out, _ = self.gru(feats)  # (B, T, 2*hidden_size)
        pooled = seq_out.mean(dim=1)  # Temporal mean pooling
        logits = self.classifier(self.head_dropout(pooled))
        return logits

