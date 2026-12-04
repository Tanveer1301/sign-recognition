"""SPOTER (Sign POse-based TransformER) implementation.

Reference:
    Bohacek & Hruz, "Sign Pose-based Transformer for Word-level Sign Language
    Recognition" (WACVW 2022), https://github.com/maty-bohacek/spoter (Apache-2.0).

Adapted for batched training and 49 MediaPipe landmarks (nose, upper body, left/right
hands) via a linear coordinate projection into ``hidden_dim`` while preserving
SPOTER's encoder-decoder structure, single learned class query, learned positional
encoding, and custom decoder layer without redundant target self-attention.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn


def _get_clones(mod: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(mod) for _ in range(n)])


class SPOTERTransformerDecoderLayer(nn.TransformerDecoderLayer):
    """TransformerDecoderLayer omitting redundant self-attention on the 1-token query."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
        )
        del self.self_attn
        # PyTorch >=2.x TransformerDecoder.forward inspects layers[0].self_attn.batch_first
        object.__setattr__(self, "self_attn", SimpleNamespace(batch_first=False))

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> torch.Tensor:
        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(
            tgt,
            memory,
            memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class SPOTER(nn.Module):
    """SPOTER-style Transformer encoder-decoder for pose-based isolated sign recognition."""

    def __init__(
        self,
        num_classes: int,
        num_keypoints: int = 49,
        coord_dims: int = 2,
        hidden_dim: int = 108,
        nhead: int = 9,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_frames: int = 64,
    ) -> None:
        super().__init__()
        if hidden_dim % nhead != 0:
            raise ValueError(
                f"SPOTER hidden_dim ({hidden_dim}) must be divisible by nhead ({nhead})."
            )

        self.num_keypoints = num_keypoints
        self.coord_dims = coord_dims
        in_features = num_keypoints * coord_dims

        # Project flattened per-frame pose coordinates (49 * 2 = 98) to d_model (108)
        self.input_proj = (
            nn.Identity()
            if in_features == hidden_dim
            else nn.Linear(in_features, hidden_dim)
        )
        self.pos_embed = nn.Parameter(torch.randn(max_frames, 1, hidden_dim) * 0.02)
        self.class_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=False,
        )
        custom_decoder_layer = SPOTERTransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
        )
        self.transformer.decoder.layers = _get_clones(
            custom_decoder_layer, num_decoder_layers
        )
        self.linear_class = nn.Linear(hidden_dim, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            inputs: Pose tensor of shape ``(B, T, K, D)`` or ``(B, T, K*D)``.
        Returns:
            Logits of shape ``(B, num_classes)``.
        """
        if inputs.dim() == 4:
            # Slice to coord_dims (e.g. x, y) if mask channel is also provided
            inputs = inputs[..., : self.coord_dims]
            b, t, k, d = inputs.shape
            x = inputs.reshape(b, t, k * d)
        elif inputs.dim() == 3:
            b, t, _ = inputs.shape
            x = inputs
        else:
            raise ValueError(f"Expected 3D or 4D pose input, got shape {inputs.shape}")

        x = self.input_proj(x.float())  # (B, T, hidden_dim)
        src = x.permute(1, 0, 2)  # (T, B, hidden_dim)
        src = src + self.pos_embed[:t]
        tgt = self.class_query.expand(1, b, -1)  # (1, B, hidden_dim)

        decoded = self.transformer(src, tgt)  # (1, B, hidden_dim)
        logits = self.linear_class(decoded.squeeze(0))  # (B, num_classes)
        return logits

