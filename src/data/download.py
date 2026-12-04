"""Dataset download and layout inspection helpers."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import kagglehub


def download_kaggle_dataset(dataset_slug: str) -> Path:
    """Download dataset via kagglehub (reusing local cache if present) and return Path."""
    path_str = kagglehub.dataset_download(dataset_slug)
    return Path(path_str)


def format_directory_tree(root: Path, max_depth: int = 3, max_entries_per_dir: int = 15) -> str:
    """Render a compact directory tree up to ``max_depth``."""
    lines: List[str] = [f"{root}/"]

    def _walk(current: Path, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            lines.append(f"{prefix}└── <permission denied>")
            return

        shown = entries[:max_entries_per_dir]
        hidden_count = max(0, len(entries) - len(shown))
        for idx, entry in enumerate(shown):
            is_last = idx == len(shown) - 1 and hidden_count == 0
            connector = "└── " if is_last else "├── "
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{prefix}{connector}{entry.name}{suffix}")
            if entry.is_dir() and depth < max_depth:
                ext_prefix = prefix + ("    " if is_last else "│   ")
                _walk(entry, ext_prefix, depth + 1)
        if hidden_count > 0:
            lines.append(f"{prefix}└── ... ({hidden_count} more entries)")

    _walk(root, "", 1)
    return "\n".join(lines)


def inspect_dataset_stats(root: Path) -> Dict[str, Any]:
    """Compute file counts by extension and total disk size under ``root``."""
    ext_counts: Counter[str] = Counter()
    total_files = 0
    total_dirs = 0
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root):
        total_dirs += len(dirnames)
        for fname in filenames:
            total_files += 1
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower() or "<no_ext>"
            ext_counts[ext] += 1
            try:
                total_bytes += fpath.stat().st_size
            except OSError:
                pass

    return {
        "root": str(root),
        "total_dirs": total_dirs,
        "total_files": total_files,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "extensions": dict(ext_counts.most_common()),
    }

