"""Overview status endpoint computed dynamically from files on disk."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import List

import fastapi
import mediapipe as mp
import pandas as pd
import torch
import torchvision
import uvicorn
from fastapi import APIRouter, Request

from webapp.schemas import EnvironmentInfo, PipelineStageStatus, StatusResponse

router = APIRouter(prefix="/api", tags=["overview"])


def _safe_chip_name() -> str:
    if platform.system() == "Darwin":
        try:
            import subprocess

            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=1,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass
    return platform.machine()


@router.get("/status", response_model=StatusResponse)
def get_status(request: Request) -> StatusResponse:
    """Compute pipeline progress dynamically from disk artifacts and environment info."""
    registry = request.app.state.registry
    root: Path = registry.project_root
    cfg = registry.cfg

    manifest_path = root / cfg["paths"]["manifest_path"]
    raw_lm_dir = root / cfg["paths"]["landmarks_raw_dir"]
    summary_path = root / cfg["paths"]["results_dir"] / "summary.csv"

    num_classes = len(registry.id_to_label)
    total_clips = 0
    if manifest_path.is_file():
        try:
            df = pd.read_csv(manifest_path, usecols=["clip_id", "label"])
            total_clips = len(df)
            if num_classes == 0:
                num_classes = int(df["label"].nunique())
        except Exception:
            pass

    lm_count = len(list(raw_lm_dir.glob("*.npy"))) if raw_lm_dir.is_dir() else 0

    # Stage 1: Video / Data + Landmarks
    if manifest_path.is_file() and total_clips > 0 and lm_count >= total_clips:
        data_status = "done"
        data_detail = f"{total_clips} clips across {num_classes} classes; {lm_count} landmark files."
    elif manifest_path.is_file() or lm_count > 0:
        data_status = "in_progress"
        data_detail = f"Partial preparation: {total_clips} manifest rows, {lm_count} landmark files."
    else:
        data_status = "not_started"
        data_detail = "Run scripts/01_prepare_data.py to prepare frames and landmarks."

    # Stage 2: Word Recognizer
    trained_models = set()
    if summary_path.is_file():
        try:
            sdf = pd.read_csv(summary_path)
            if "model" in sdf.columns:
                trained_models = set(sdf["model"].astype(str).tolist())
        except Exception:
            pass
    models_list = registry.list_models()
    avail_count = sum(1 for m in models_list if m["status"] == "available")
    core_models = {"spoter", "mobilenetv2_gru", "video3d"}
    if core_models.issubset(trained_models):
        rec_status = "done"
        rec_detail = "All 3 core models trained and evaluated."
    elif trained_models or avail_count > 0:
        rec_status = "in_progress"
        rec_detail = (
            f"Evaluated: {sorted(trained_models) or 'none'}; "
            f"checkpoints on disk: {avail_count}/3 core models."
        )
    else:
        rec_status = "not_started"
        rec_detail = "No trained checkpoints found."

    # Stub stage checks (inspect router IS_STUB flags dynamically)
    from webapp.routers import animation, game, sentence_builder

    sb_status = "not_started" if getattr(sentence_builder, "IS_STUB", True) else "done"
    anim_status = "not_started" if getattr(animation, "IS_STUB", True) else "done"
    game_status = "not_started" if getattr(game, "IS_STUB", True) else "done"

    stages: List[PipelineStageStatus] = [
        PipelineStageStatus(
            id="video_data",
            title_key="pipeline.video_data",
            status=data_status,
            detail=data_detail,
            route="/dataset",
            planned_api="/api/glosses",
            stub=False,
        ),
        PipelineStageStatus(
            id="word_recognizer",
            title_key="pipeline.word_recognizer",
            status=rec_status,
            detail=rec_detail,
            route="/results",
            planned_api="/api/predict",
            stub=False,
        ),
        PipelineStageStatus(
            id="gloss_sequence",
            title_key="pipeline.gloss_sequence",
            status=sb_status,
            detail="Planned: continuous sliding-window gloss buffer feeding sentence builder.",
            route="/sentence-builder",
            planned_api="/api/sentence/gloss-sequence",
            stub=True,
        ),
        PipelineStageStatus(
            id="sentence_builder",
            title_key="pipeline.sentence_builder",
            status=sb_status,
            detail="Stub: gloss sequence -> local Ollama LLM -> response gloss.",
            route="/sentence-builder",
            planned_api="/api/sentence/generate",
            stub=True,
        ),
        PipelineStageStatus(
            id="animation",
            title_key="pipeline.animation",
            status=anim_status,
            detail="Stub: response gloss -> landmark sequence canvas player.",
            route="/animation",
            planned_api="/api/animation/sequence",
            stub=True,
        ),
        PipelineStageStatus(
            id="game",
            title_key="pipeline.game",
            status=game_status,
            detail="Stub: interactive sign practice & feedback game.",
            route="/game",
            planned_api="/api/game/challenge",
            stub=True,
        ),
    ]

    env = EnvironmentInfo(
        os=f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        chip=_safe_chip_name(),
        python=sys.version.split()[0],
        device=str(registry.device),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        mediapipe=mp.__version__,
        fastapi=fastapi.__version__,
        uvicorn=uvicorn.__version__,
        landmarks_version=registry.landmarks_version,
    )

    return StatusResponse(
        project_root=str(root),
        landmarks_version=registry.landmarks_version,
        dataset_name=str(cfg.get("dataset", {}).get("kaggle_slug", "wlasl100")),
        num_classes=num_classes,
        total_clips=total_clips,
        stages=stages,
        environment=env,
        license_note=(
            "WLASL100 (thtrnphc/wlasl100) is governed by C-UDA (academic/non-commercial "
            "research use only). Local app only — do not deploy or redistribute raw dataset images."
        ),
    )
