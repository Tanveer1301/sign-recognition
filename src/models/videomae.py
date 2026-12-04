"""Optional VideoMAE wrapper (disabled by default on MacBook Air M2)."""

from __future__ import annotations

import torch
import torch.nn as nn


class VideoMAEClassifier(nn.Module):
    """Wrapper around HuggingFace VideoMAEForVideoClassification (optional)."""

    def __init__(
        self,
        num_classes: int,
        model_name: str = "MCG-NJU/videomae-base-finetuned-kinetics",
    ) -> None:
        super().__init__()
        try:
            from transformers import VideoMAEForVideoClassification
        except ImportError as exc:
            raise ImportError(
                "VideoMAE requires the `transformers` package, which is optional and "
                "disabled by default on Apple Silicon. Install `transformers` and enable "
                "`models.videomae.enabled: true` in configs/default.yaml to use it."
            ) from exc

        self.model = VideoMAEForVideoClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass expecting ``(B, T, C, H, W)``."""
        return self.model(pixel_values=x).logits

