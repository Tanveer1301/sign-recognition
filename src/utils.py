"""Shared utilities: seeding, device selection, config loading, and model sizing."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def ensure_mps_fallback() -> None:
    """Enable CPU fallback for any op not yet implemented on Apple MPS."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def seed_everything(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch backends."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(preferred: str = "auto") -> torch.device:
    """Select compute device automatically (cuda > mps > cpu) or honor explicit override."""
    ensure_mps_fallback()
    req = (preferred or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is unavailable.")
        return torch.device("cuda")
    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested via --device mps, but MPS is unavailable.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{preferred}'. Choose from: auto, cuda, mps, cpu.")


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def count_parameters_millions(model: torch.nn.Module) -> float:
    """Return total trainable + frozen parameter count in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def model_size_mb(model: torch.nn.Module) -> float:
    """Estimate in-memory model parameter + buffer footprint in megabytes."""
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024.0 * 1024.0)

