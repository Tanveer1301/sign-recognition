"""Stage 2 evaluation & report generation from best-validation checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from src.evaluate import evaluate_model  # noqa: E402
from src.report import write_summary_and_comparison  # noqa: E402
from src.utils import load_config, select_device  # noqa: E402

DEFAULT_MODELS = ["mobilenetv2_gru", "video3d", "spoter"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate best-val checkpoints on test set and build reports.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / args.config)
    device = select_device(args.device or cfg.get("device", "auto"))
    paths_cfg = cfg["paths"]
    mode_tag = "pilot" if args.pilot else "full"

    manifest_path = PROJECT_ROOT / (
        "data/manifest_pilot.csv" if args.pilot else paths_cfg["manifest_path"]
    )
    vocab_path = PROJECT_ROOT / (
        "data/vocab_pilot.json" if args.pilot else paths_cfg["vocab_path"]
    )
    manifest_df = pd.read_csv(manifest_path)
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    id_to_label = {int(k): v for k, v in vocab["id_to_label"].items()}

    results_dir = PROJECT_ROOT / (
        "results/pilot" if args.pilot else paths_cfg["results_dir"]
    )
    ckpt_root = PROJECT_ROOT / paths_cfg["checkpoints_dir"] / mode_tag

    meta_path = PROJECT_ROOT / paths_cfg["results_dir"] / f"train_meta_{mode_tag}.json"
    train_meta_lookup: Dict[tuple, Dict[str, Any]] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            for m in json.load(f):
                train_meta_lookup[(m["model"], int(m["seed"]))] = m

    base_seed = int(cfg.get("seed", 42))
    eval_rows: List[Dict[str, Any]] = []

    for seed_offset in range(args.seeds):
        cur_seed = base_seed + seed_offset
        suffix = f"_seed{cur_seed}" if args.seeds > 1 else ""
        for model_name in args.models:
            best_ckpt = ckpt_root / f"{model_name}_seed{cur_seed}" / "best.pt"
            if not best_ckpt.exists():
                print(f"[WARN] Missing checkpoint {best_ckpt}; skipping {model_name} seed={cur_seed}.")
                continue
            row = evaluate_model(
                model_name=model_name,
                manifest_df=manifest_df,
                id_to_label=id_to_label,
                cfg=cfg,
                device=device,
                checkpoint_path=best_ckpt,
                results_dir=results_dir,
                train_meta=train_meta_lookup.get((model_name, cur_seed)),
                suffix=suffix,
            )
            eval_rows.append(row)

    env_info = {
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "chip": platform.machine(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    write_summary_and_comparison(results_dir, eval_rows, cfg, env_info)

    if args.seeds > 1 and eval_rows:
        df = pd.DataFrame(eval_rows)
        agg = df.groupby("model")[["top1", "top5", "macro_f1"]].agg(["mean", "std"])
        print("\nMulti-seed summary (mean +- std):")
        print(agg)

    print(f"\nEvaluation complete. Summary saved to {results_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()

