"""Prediction endpoint supporting dataset clips, video uploads, and webcam frame sequences."""

from __future__ import annotations

import base64
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from src.data.cache import sample_frame_indices
from webapp.routers.dataset import (
    HAND_CONNECTIONS,
    POSE_CONNECTIONS,
    _validate_clip_id,
    compute_detection_stats,
)
from webapp.schemas import ModelPredictionResult, PredictResponse

router = APIRouter(prefix="/api", tags=["predict"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB limit
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _rgb_to_data_url(rgb: np.ndarray, max_dim: int = 256) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode preview frame.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _read_video_frames(video_path: Path, target_frames: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not decode uploaded video file.")
    raw_frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            raw_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if len(raw_frames) >= 600:  # cap memory for very long local clips
                break
    finally:
        cap.release()

    if not raw_frames:
        raise HTTPException(status_code=400, detail="Uploaded video contains 0 readable frames.")
    idx = sample_frame_indices(len(raw_frames), target_frames)
    return [raw_frames[int(i)] for i in idx]


@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    models: Optional[List[str]] = Form(default=None),
    clip_id: Optional[str] = Form(default=None),
    save_for_testing: bool = Form(default=False),
    video: Optional[UploadFile] = File(default=None),
    webcam_frames: Optional[List[UploadFile]] = File(default=None),
) -> PredictResponse:
    """Run one or more available sign-recognition models on a clip, video, or webcam frames."""
    registry = request.app.state.registry
    cfg = registry.cfg
    num_frames = int(cfg["data"]["num_frames"])

    # Normalize requested models (supports repeated fields or comma-separated)
    requested_models: List[str] = []
    if models:
        for item in models:
            for part in item.split(","):
                p = part.strip().lower()
                if p and p not in requested_models:
                    requested_models.append(p)
    else:
        requested_models = [
            m["name"] for m in registry.list_models() if m["status"] == "available"
        ]

    if not requested_models:
        raise HTTPException(status_code=400, detail="No available models selected.")

    # Verify all requested models exist and have checkpoints before processing input
    model_infos = {m["name"]: m for m in registry.list_models()}
    for mname in requested_models:
        if mname not in model_infos:
            raise HTTPException(status_code=400, detail=f"Unknown model '{mname}'.")
        if model_infos[mname]["status"] != "available":
            raise HTTPException(
                status_code=400,
                detail=f"Model '{mname}' is unavailable: {model_infos[mname].get('reason')}",
            )

    sources_provided = sum(
        [
            bool(clip_id),
            video is not None and bool(video.filename),
            bool(webcam_frames),
        ]
    )
    if sources_provided != 1:
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one input: clip_id, video upload, or webcam_frames.",
        )

    warnings: List[str] = []
    saved_upload_path: Optional[str] = None
    ground_truth: Optional[str] = None
    pose_raw: np.ndarray
    pose_norm: np.ndarray
    video_2d: Optional[np.ndarray] = None
    video_3d: Optional[np.ndarray] = None
    rgb_frames: Optional[List[np.ndarray]] = None
    preview_urls: List[str] = []

    if clip_id:
        input_source = "dataset_clip"
        _validate_clip_id(clip_id)
        manifest_path = registry.project_root / cfg["paths"]["manifest_path"]
        if not manifest_path.is_file():
            raise HTTPException(status_code=404, detail="data/manifest.csv not found.")
        df = pd.read_csv(manifest_path, dtype={"clip_id": str})
        sub = df[df["clip_id"] == clip_id]
        if sub.empty:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
        row = sub.iloc[0]
        ground_truth = str(row["label"])

        pose_raw = np.load(str(row["landmarks_raw_path"])).astype(np.float32)
        pose_norm = np.load(str(row["landmarks_norm_path"])).astype(np.float32)
        if Path(str(row["cache_2d_path"])).is_file():
            video_2d = np.load(str(row["cache_2d_path"]), mmap_mode="r")
        if Path(str(row["cache_3d_path"])).is_file():
            video_3d = np.load(str(row["cache_3d_path"]), mmap_mode="r")
        preview_urls = [f"/api/clip/{clip_id}/frame/{i}" for i in range(int(pose_raw.shape[0]))]

    elif video is not None and video.filename:
        input_source = "video_upload"
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video type '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTS)}",
            )

        payload = await video.read()
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded video exceeds the 50 MB limit.",
            )
        if len(payload) == 0:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tf.write(payload)
                tmp_path = Path(tf.name)

            rgb_frames = _read_video_frames(tmp_path, num_frames)
            pose_raw, pose_norm = registry.extract_landmarks_from_rgb_frames(rgb_frames)
            preview_urls = [_rgb_to_data_url(f) for f in rgb_frames]

            if save_for_testing:
                save_dir = registry.project_root / "data" / "saved_uploads"
                save_dir.mkdir(parents=True, exist_ok=True)
                dest = save_dir / f"{uuid.uuid4().hex[:12]}{ext}"
                shutil.copy2(tmp_path, dest)
                saved_upload_path = str(dest.relative_to(registry.project_root))
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        warnings.append(
            "Uploaded videos differ from WLASL100 training conditions (lighting, framing, background), so accuracy may be lower."
        )

    else:
        input_source = "webcam_frames"
        assert webcam_frames is not None
        total_bytes = 0
        decoded_frames: List[np.ndarray] = []
        for wf in webcam_frames:
            ext = Path(wf.filename or "frame.jpg").suffix.lower() or ".jpg"
            if ext not in ALLOWED_IMAGE_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported webcam frame extension '{ext}'.",
                )
            chunk = await wf.read()
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Webcam payload exceeds 50 MB.")
            arr = np.frombuffer(chunk, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                decoded_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if not decoded_frames:
            raise HTTPException(status_code=400, detail="No valid webcam frames decoded.")

        idx = sample_frame_indices(len(decoded_frames), num_frames)
        rgb_frames = [decoded_frames[int(i)] for i in idx]
        pose_raw, pose_norm = registry.extract_landmarks_from_rgb_frames(rgb_frames)
        preview_urls = [_rgb_to_data_url(f) for f in rgb_frames]

        if save_for_testing:
            save_dir = registry.project_root / "data" / "saved_uploads" / f"webcam_{uuid.uuid4().hex[:10]}"
            save_dir.mkdir(parents=True, exist_ok=True)
            for i, rgb in enumerate(rgb_frames):
                cv2.imwrite(str(save_dir / f"frame_{i:02d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            saved_upload_path = str(save_dir.relative_to(registry.project_root))

        warnings.append(
            "Webcam captures from a new person/environment differ from WLASL100 training clips, so accuracy may be substantially lower."
        )

    detection = compute_detection_stats(pose_raw)
    if detection.either_hand_rate < 0.4:
        warnings.append(
            f"Low hand detection rate ({detection.either_hand_rate:.0%} of frames with at least one hand detected); predictions may be unreliable."
        )

    predictions: List[ModelPredictionResult] = []
    max_epochs = int(cfg["training"].get("max_epochs", 30))
    for mname in requested_models:
        pred = registry.predict_clip_array(
            model_name=mname,
            pose_norm=pose_norm,
            video_uint8_2d=video_2d,
            video_uint8_3d=video_3d,
            raw_rgb_frames=rgb_frames,
        )
        if pred["top5"] and pred["top5"][0]["confidence"] < 0.35:
            warnings.append(
                f"Low-confidence prediction from {mname} (top-1 confidence {pred['top5'][0]['confidence']:.1%})."
            )
        if pred.get("epochs_run") is not None and pred["epochs_run"] < 5:
            warnings.append(
                f"{mname} checkpoint only completed {pred['epochs_run']}/{max_epochs} epochs and is preliminary."
            )
        predictions.append(ModelPredictionResult(**pred))

    # Deduplicate warnings while preserving order
    dedup_warnings = list(dict.fromkeys(warnings))

    return PredictResponse(
        input_source=input_source,  # type: ignore[arg-type]
        clip_id=clip_id,
        ground_truth_gloss=ground_truth,
        landmarks_version=registry.landmarks_version,
        num_frames_sampled=int(pose_raw.shape[0]),
        frames_data_urls=preview_urls,
        landmarks_raw=np.round(pose_raw, 5).tolist(),
        pose_connections=POSE_CONNECTIONS,
        hand_connections=HAND_CONNECTIONS,
        detection=detection,
        predictions=predictions,
        warnings=dedup_warnings,
        saved_upload_path=saved_upload_path,
    )
