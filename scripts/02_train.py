"""Stage 2 training entry point for all sign language recognition models."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from src.train import run_overfit_sanity_check, train_model  # noqa: E402
from src.utils import load_config, select_device  # noqa: E402

DEFAULT_MODELS = ["mobilenetv2_gru", "video3d", "spoter"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train word-level sign recognition models.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Models to train (mobilenetv2_gru, video3d, spoter, videomae).",
    )
    parser.add_argument("--pilot", action="store_true", help="Run pilot mode (20 classes, 2 epochs).")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds to run (starting at config.seed).")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto, cuda, mps, cpu).")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing last.pt checkpoint.")
    parser.add_argument("--sanity-check", action="store_true", help="Run single-batch overfit check first.")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / args.config)
    device = select_device(args.device or cfg.get("device", "auto"))
    print(f"Using device: {device}")

    paths_cfg = cfg["paths"]
    manifest_path = PROJECT_ROOT / (
        "data/manifest_pilot.csv" if args.pilot else paths_cfg["manifest_path"]
    )
    vocab_path = PROJECT_ROOT / (
        "data/vocab_pilot.json" if args.pilot else paths_cfg["vocab_path"]
    )
    manifest_df = pd.read_csv(manifest_path)
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    num_classes = len(vocab["label_to_id"])

    mode_tag = "pilot" if args.pilot else "full"
    base_seed = int(cfg.get("seed", 42))
    ckpt_root = PROJECT_ROOT / paths_cfg["checkpoints_dir"] / mode_tag

    if args.sanity_check:
        print("\n=== Single-Batch Overfit Sanity Checks ===")
        for model_name in args.models:
            res = run_overfit_sanity_check(
                model_name=model_name,
                manifest_df=manifest_df,
                num_classes=num_classes,
                cfg=cfg,
                device=device,
            )
            print(json.dumps(res))
            if not res["passed"]:
                raise RuntimeError(f"Sanity check failed for {model_name}: {res}")

    train_records: List[dict] = []
    for seed_offset in range(args.seeds):
        cur_seed = base_seed + seed_offset
        for model_name in args.models:
            ckpt_dir = ckpt_root / f"{model_name}_seed{cur_seed}"
            meta = train_model(
                model_name=model_name,
                manifest_df=manifest_df,
                num_classes=num_classes,
                cfg=cfg,
                device=device,
                checkpoint_dir=ckpt_dir,
                pilot=args.pilot,
                seed=cur_seed,
                resume=not args.no_resume,
            )
            train_records.append(meta)

    meta_out = PROJECT_ROOT / paths_cfg["results_dir"] / f"train_meta_{mode_tag}.json"
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(train_records, f, indent=2)
    print(f"\nSaved training metadata to {meta_out}")


if __name__ == "__main__":
    main()

