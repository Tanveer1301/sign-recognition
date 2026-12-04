"""Stage 1 entry point: download/inspect dataset, build manifest, cache frames, extract landmarks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.data.wlasl_frames  # noqa: F401,E402  (registers adapter)
from src.data.base import create_adapter  # noqa: E402
from src.data.cache import build_manifest, cache_clip_frames  # noqa: E402
from src.data.download import (  # noqa: E402
    download_kaggle_dataset,
    format_directory_tree,
    inspect_dataset_stats,
)
from src.data.landmarks import (  # noqa: E402
    ensure_mediapipe_model,
    extract_landmarks_for_manifest,
)
from src.report import write_data_report  # noqa: E402
from src.utils import load_config, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare sign language dataset, caches, and landmarks.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--pilot", action="store_true", help="Prepare only pilot_num_classes classes.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing caches/landmarks.")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / args.config)
    seed_everything(int(cfg.get("seed", 42)))

    ds_cfg = cfg["dataset"]
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    lm_cfg = cfg["landmarks"]

    raw_dir_cfg = ds_cfg.get("raw_dir")
    if raw_dir_cfg:
        dataset_root = Path(raw_dir_cfg)
    else:
        dataset_root = download_kaggle_dataset(ds_cfg["kaggle_slug"])

    print(f"Dataset root: {dataset_root}")
    print("\nDirectory tree (depth 3):")
    print(format_directory_tree(dataset_root, max_depth=3))
    dataset_stats = inspect_dataset_stats(dataset_root)
    print(
        f"\nFiles: {dataset_stats['total_files']}, "
        f"Size: {dataset_stats['total_size_mb']} MB, "
        f"Extensions: {dataset_stats['extensions']}"
    )

    adapter = create_adapter(ds_cfg["adapter"], root_dir=dataset_root, config=cfg)
    samples = adapter.discover_samples()
    print(f"Discovered {len(samples)} clips across {len({s.label for s in samples})} classes.")

    pilot_classes = int(ds_cfg.get("pilot_num_classes", 20)) if args.pilot else None
    manifest_df, label_to_id, dropped_classes = build_manifest(
        samples=samples,
        min_train_clips=int(ds_cfg.get("min_train_clips_per_class", 5)),
        val_ratio_if_missing=float(ds_cfg.get("val_ratio_if_missing", 0.15)),
        seed=int(cfg.get("seed", 42)),
        pilot_num_classes=pilot_classes,
    )

    samples_by_clip = {s.clip_id: s for s in samples}
    num_frames = int(data_cfg.get("num_frames", 16))

    manifest_df = cache_clip_frames(
        manifest_df=manifest_df,
        samples_by_clip=samples_by_clip,
        cache_3d_dir=PROJECT_ROOT / paths_cfg["cache_3d_dir"],
        cache_2d_dir=PROJECT_ROOT / paths_cfg["cache_2d_dir"],
        num_frames=num_frames,
        image_size_3d=int(data_cfg.get("image_size_3d", 112)),
        image_size_2d=int(data_cfg.get("image_size_2d", 160)),
        overwrite=args.overwrite,
    )

    mp_model_path = ensure_mediapipe_model(
        model_dir=PROJECT_ROOT / paths_cfg["mediapipe_model_dir"],
        model_filename=lm_cfg["model_filename"],
        model_url=lm_cfg["model_url"],
    )
    manifest_df, landmark_summary = extract_landmarks_for_manifest(
        manifest_df=manifest_df,
        samples_by_clip=samples_by_clip,
        raw_dir=PROJECT_ROOT / paths_cfg["landmarks_raw_dir"],
        norm_dir=PROJECT_ROOT / paths_cfg["landmarks_norm_dir"],
        model_path=mp_model_path,
        num_frames=num_frames,
        pose_indices=list(lm_cfg.get("pose_indices", [0, 11, 12, 13, 14, 15, 16])),
        min_pose_det_conf=float(lm_cfg.get("min_pose_detection_confidence", 0.5)),
        min_pose_lm_conf=float(lm_cfg.get("min_pose_landmarks_confidence", 0.5)),
        min_hand_lm_conf=float(lm_cfg.get("min_hand_landmarks_confidence", 0.5)),
        pose_vis_threshold=float(lm_cfg.get("pose_visibility_threshold", 0.3)),
        overwrite=args.overwrite,
    )

    manifest_path = PROJECT_ROOT / (
        "data/manifest_pilot.csv" if args.pilot else paths_cfg["manifest_path"]
    )
    vocab_path = PROJECT_ROOT / (
        "data/vocab_pilot.json" if args.pilot else paths_cfg["vocab_path"]
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False)
    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "label_to_id": label_to_id,
                "id_to_label": {str(v): k for k, v in label_to_id.items()},
                "dropped_classes": dropped_classes,
            },
            f,
            indent=2,
        )

    anomalies = [
        "Frame filenames use unpadded integer indices (e.g. `accident_0.jpg`, `accident_1.jpg`, `accident_10.jpg`), so numeric suffix sorting is required to avoid temporal scrambling.",
        "Dataset includes a `pose/` directory containing 256x256 RGB rendered skeleton `.jpg` images rather than coordinate arrays; MediaPipe Holistic landmarks were extracted freshly from `frames/`.",
        "All clips are pre-subsampled to exactly 16 frames at 256x256 RGB; no signer IDs are included.",
    ]

    report_path = PROJECT_ROOT / (
        "results/data_report_pilot.md" if args.pilot else f"{paths_cfg['results_dir']}/data_report.md"
    )
    write_data_report(
        out_path=report_path,
        manifest_df=manifest_df,
        dataset_stats=dataset_stats,
        adapter_summary=adapter.get_inspection_summary(),
        landmark_summary=landmark_summary,
        dropped_classes=dropped_classes,
        license_info=adapter.get_license_info(),
        anomalies=anomalies,
    )

    print(f"\nSaved manifest: {manifest_path} ({len(manifest_df)} clips, {len(label_to_id)} classes)")
    print(f"Saved data report: {report_path}")
    print("Landmark detection summary:")
    print(json.dumps(landmark_summary["splits"], indent=2))


if __name__ == "__main__":
    main()

