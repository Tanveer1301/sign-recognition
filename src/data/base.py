"""Abstract dataset adapter interface for word-level sign language datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type


@dataclass(frozen=True)
class ClipSample:
    """Dataset-agnostic representation of a single sign video clip stored as frames."""

    clip_id: str
    frame_paths: List[Path]
    label: str
    split: str  # Expected normalized split name: "train", "val", or "test"
    signer_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Abstract interface that every sign-language dataset adapter must implement.

    New datasets (e.g., Bangla Sign Language / BdSL) can be plugged in by
    subclassing ``DatasetAdapter`` and registering the adapter name in
    ``ADAPTER_REGISTRY``, without changing any model or training code.
    """

    adapter_name: str = "base"

    def __init__(self, root_dir: Path, config: Dict[str, Any]) -> None:
        self.root_dir = Path(root_dir)
        self.config = config

    @abstractmethod
    def discover_samples(self) -> List[ClipSample]:
        """Scan ``self.root_dir`` and return all discovered clip samples."""

    def get_license_info(self) -> str:
        """Return dataset license/terms text if available in the dataset directory."""
        return "Unknown / check dataset source card."

    def get_inspection_summary(self) -> Dict[str, Any]:
        """Return optional dataset-specific metadata discovered during scanning."""
        return {}


ADAPTER_REGISTRY: Dict[str, Type[DatasetAdapter]] = {}


def register_adapter(name: str):
    """Decorator to register a DatasetAdapter implementation by config name."""

    def _decorator(cls: Type[DatasetAdapter]) -> Type[DatasetAdapter]:
        cls.adapter_name = name
        ADAPTER_REGISTRY[name] = cls
        return cls

    return _decorator


def create_adapter(name: str, root_dir: Path, config: Dict[str, Any]) -> DatasetAdapter:
    """Instantiate a registered dataset adapter by name."""
    if name not in ADAPTER_REGISTRY:
        available = ", ".join(sorted(ADAPTER_REGISTRY)) or "<none>"
        raise ValueError(f"Unknown dataset adapter '{name}'. Available: {available}")
    return ADAPTER_REGISTRY[name](root_dir=root_dir, config=config)

