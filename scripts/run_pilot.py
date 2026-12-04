"""End-to-end pilot pipeline: prep 20 classes, sanity-overfit, train 2 epochs, estimate full runtime."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from src.utils import load_config  # noqa: E402


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end pilot pipeline and estimate full runtime.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--models", nargs="+", default=["mobilenetv2_gru", "video3d", "spoter"])
    args = parser.parse_args()

    py = sys.executable
    _run([py, "scripts/01_prepare_data.py", "--config", args.config, "--pilot"])
    _run(
        [
            py,
            "scripts/02_train.py",
            "--config",
            args.config,
            "--pilot",
            "--no-resume",
            "--sanity-check",
            "--device",
            args.device,
            "--models",
            *args.models,
        ]
    )
    _run(
        [
            py,
            "scripts/03_evaluate.py",
            "--config",
            args.config,
            "--pilot",
            "--device",
            args.device,
            "--models",
            *args.models,
        ]
    )

    cfg = load_config(PROJECT_ROOT / args.config)
    pilot_df = pd.read_csv(PROJECT_ROOT / "data/manifest_pilot.csv")
    pilot_train = int((pilot_df["split"] == "train").sum())
    # Estimate full train size from pilot ratio (100 classes vs 20 classes)
    est_full_train = pilot_train * (100.0 / max(1, pilot_df["label"].nunique()))
    max_epochs = int(cfg["training"]["max_epochs"])

    meta_path = PROJECT_ROOT / cfg["paths"]["results_dir"] / "train_meta_pilot.json"
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    print("\n=== Pilot Runtime & Full-Run Estimates (30 epochs, 100 classes) ===")
    for row in meta:
        sec_ep = float(row["sec_per_epoch"])
        est_full_ep = sec_ep * (est_full_train / max(1, pilot_train))
        est_hours = (est_full_ep * max_epochs) / 3600.0
        flag = " [WARNING: >3h, consider CUDA GPU]" if est_hours > 3.0 else ""
        print(
            f"- {row['model']}: pilot {sec_ep:.2f} s/epoch -> "
            f"est. full {est_full_ep:.1f} s/epoch (~{est_hours:.2f} hrs for {max_epochs} epochs){flag}"
        )


if __name__ == "__main__":
    main()

