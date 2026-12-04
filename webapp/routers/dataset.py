"""Dataset Explorer endpoints with strict path-traversal protection."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request, Response

from webapp.schemas import (
    ClipFramesResponse,
    ClipLandmarksResponse,
    ClipsResponse,
    ClipSummary,
    DataReportResponse,
    GlossesResponse,
    GlossSummary,
    HandDetectionStats,
)

router = APIRouter(prefix="/api", tags=["dataset"])

SAFE_CLIP_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

POSE_CONNECTIONS: List[List[int]] = [
    [1, 2],
    [1, 3],
    [3, 5],
    [2, 4],
    [4, 6],
    [0, 1],
    [0, 2],
]

HAND_CONNECTIONS: List[List[int]] = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
]


def compute_detection_stats(raw_arr: np.ndarray) -> HandDetectionStats:
    """Compute per-clip keypoint detection rates from ``(T, 49, 3)`` array."""
    t_cnt = max(1, int(raw_arr.shape[0]))
    nose = float((raw_arr[:, 0, 2] > 0).sum() / t_cnt)
    shoulders = float(((raw_arr[:, 1, 2] > 0) & (raw_arr[:, 2, 2] > 0)).sum() / t_cnt)
    lh = float((raw_arr[:, 7, 2] > 0).sum() / t_cnt)
    rh = float((raw_arr[:, 28, 2] > 0).sum() / t_cnt)
    either = float(((raw_arr[:, 7, 2] > 0) | (raw_arr[:, 28, 2] > 0)).sum() / t_cnt)
    both = float(((raw_arr[:, 7, 2] > 0) & (raw_arr[:, 28, 2] > 0)).sum() / t_cnt)
    return HandDetectionStats(
        nose_rate=round(nose, 4),
        both_shoulders_rate=round(shoulders, 4),
        left_hand_rate=round(lh, 4),
        right_hand_rate=round(rh, 4),
        either_hand_rate=round(either, 4),
        both_hands_rate=round(both, 4),
    )


def _load_manifest(request: Request) -> pd.DataFrame:
    registry = request.app.state.registry
    manifest_path = registry.project_root / registry.cfg["paths"]["manifest_path"]
    if not manifest_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Manifest file data/manifest.csv not found. Run scripts/01_prepare_data.py first.",
        )
    return pd.read_csv(manifest_path, dtype={"clip_id": str})


def _validate_clip_id(clip_id: str) -> str:
    if not SAFE_CLIP_ID_RE.match(clip_id):
        raise HTTPException(status_code=400, detail="Invalid clip_id format.")
    return clip_id


def _safe_resolve_under(candidate: Path, allowed_roots: List[Path]) -> Path:
    resolved = candidate.resolve()
    for root in allowed_roots:
        if resolved.is_relative_to(root.resolve()):
            return resolved
    raise HTTPException(status_code=403, detail="Access denied: path outside allowed data directory.")


@router.get("/glosses", response_model=GlossesResponse)
def get_glosses(
    request: Request,
    q: Optional[str] = Query(default=None, description="Case-insensitive substring filter."),
) -> GlossesResponse:
    """List glosses and per-split clip counts."""
    df = _load_manifest(request)
    counts = (
        df.groupby(["class_id", "label", "split"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    rows: List[GlossSummary] = []
    q_lower = q.strip().lower() if q else None
    for _, r in counts.sort_values("label").iterrows():
        gloss = str(r["label"])
        if q_lower and q_lower not in gloss.lower():
            continue
        tr = int(r.get("train", 0))
        va = int(r.get("val", 0))
        te = int(r.get("test", 0))
        rows.append(
            GlossSummary(
                class_id=int(r["class_id"]),
                gloss=gloss,
                train=tr,
                val=va,
                test=te,
                total=tr + va + te,
            )
        )
    return GlossesResponse(total_glosses=len(rows), glosses=rows)


@router.get("/clips", response_model=ClipsResponse)
def get_clips(
    request: Request,
    gloss: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2500),
) -> ClipsResponse:
    """Filter clips by gloss, split, or clip_id/gloss search."""
    df = _load_manifest(request)
    if gloss:
        df = df[df["label"] == gloss]
    if split:
        df = df[df["split"] == split]
    if q:
        ql = q.strip().lower()
        df = df[
            df["label"].str.lower().str.contains(ql, regex=False)
            | df["clip_id"].astype(str).str.lower().str.contains(ql, regex=False)
        ]

    total = len(df)
    df = df.head(limit)
    clips = [
        ClipSummary(
            clip_id=str(r["clip_id"]),
            gloss=str(r["label"]),
            class_id=int(r["class_id"]),
            split=str(r["split"]),
            num_raw_frames=int(r["num_raw_frames"]),
        )
        for _, r in df.iterrows()
    ]
    return ClipsResponse(total=total, clips=clips)


@router.get("/clip/{clip_id}/frames", response_model=ClipFramesResponse)
def get_clip_frames(clip_id: str, request: Request) -> ClipFramesResponse:
    """Return ordered API frame URLs for a clip."""
    _validate_clip_id(clip_id)
    df = _load_manifest(request)
    sub = df[df["clip_id"] == clip_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
    row = sub.iloc[0]
    num_frames = int(request.app.state.registry.cfg["data"]["num_frames"])
    urls = [f"/api/clip/{clip_id}/frame/{idx}" for idx in range(num_frames)]
    return ClipFramesResponse(
        clip_id=clip_id,
        gloss=str(row["label"]),
        split=str(row["split"]),
        num_frames=num_frames,
        frame_urls=urls,
    )


@router.get("/clip/{clip_id}/frame/{frame_idx}")
def get_clip_frame_image(clip_id: str, frame_idx: int, request: Request) -> Response:
    """Serve one read-only JPEG frame for a clip, guarded against path traversal."""
    if os.environ.get("PUBLIC_DEMO_MODE", "").lower() in ("1", "true", "yes"):
        raise HTTPException(
            status_code=403,
            detail=(
                "Raw WLASL100 dataset images are disabled in PUBLIC_DEMO_MODE to comply "
                "with C-UDA academic non-redistribution terms."
            ),
        )
    _validate_clip_id(clip_id)
    if frame_idx < 0 or frame_idx > 128:
        raise HTTPException(status_code=400, detail="Invalid frame index.")

    registry = request.app.state.registry
    df = _load_manifest(request)
    sub = df[df["clip_id"] == clip_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
    row = sub.iloc[0]

    allowed_roots = [
        registry.project_root / "data",
        Path.home() / ".cache" / "kagglehub",
    ]
    raw_dir_cfg = registry.cfg.get("dataset", {}).get("raw_dir")
    if raw_dir_cfg:
        allowed_roots.append(Path(raw_dir_cfg))

    # Prefer original 256x256 JPEG when present on disk, otherwise serve from cache_2d
    try:
        frame_paths = json.loads(str(row["frame_paths_json"]))
        if 0 <= frame_idx < len(frame_paths):
            cand = Path(frame_paths[frame_idx])
            safe_path = _safe_resolve_under(cand, allowed_roots)
            if safe_path.is_file():
                return Response(content=safe_path.read_bytes(), media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception:
        pass

    cache_path = _safe_resolve_under(Path(str(row["cache_2d_path"])), allowed_roots)
    if not cache_path.is_file():
        raise HTTPException(status_code=404, detail="Cached clip frames not found on disk.")
    arr = np.load(cache_path, mmap_mode="r")
    if frame_idx >= arr.shape[0]:
        raise HTTPException(status_code=404, detail="Frame index out of range.")
    bgr = cv2.cvtColor(np.array(arr[frame_idx], copy=True), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@router.get("/clip/{clip_id}/landmarks", response_model=ClipLandmarksResponse)
def get_clip_landmarks(clip_id: str, request: Request) -> ClipLandmarksResponse:
    """Return raw (T, 49, 3) landmarks and per-clip detection stats."""
    _validate_clip_id(clip_id)
    registry = request.app.state.registry
    df = _load_manifest(request)
    sub = df[df["clip_id"] == clip_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
    row = sub.iloc[0]

    raw_path = _safe_resolve_under(
        Path(str(row["landmarks_raw_path"])),
        [registry.project_root / "data"],
    )
    if not raw_path.is_file():
        raise HTTPException(status_code=404, detail="Raw landmark file not found.")

    arr = np.load(raw_path).astype(np.float32)
    stats = compute_detection_stats(arr)
    return ClipLandmarksResponse(
        clip_id=clip_id,
        gloss=str(row["label"]),
        split=str(row["split"]),
        landmarks_version=registry.landmarks_version,
        num_frames=int(arr.shape[0]),
        num_keypoints=int(arr.shape[1]),
        pose_connections=POSE_CONNECTIONS,
        hand_connections=HAND_CONNECTIONS,
        landmarks_raw=np.round(arr, 5).tolist(),
        detection=stats,
    )


@router.get("/data/report", response_model=DataReportResponse)
def get_data_report(request: Request) -> DataReportResponse:
    """Return parsed split counts, landmark detection table, and data_report.md."""
    registry = request.app.state.registry
    root = registry.project_root
    report_path = root / registry.cfg["paths"]["results_dir"] / "data_report.md"
    markdown = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""

    split_counts: Dict[str, int] = {}
    manifest_path = root / registry.cfg["paths"]["manifest_path"]
    if manifest_path.is_file():
        df = pd.read_csv(manifest_path, usecols=["split"])
        split_counts = {str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()}

    # Parse landmark summary table from data_report.md cleanly if present
    landmark_summary: Dict[str, Dict[str, float]] = {}
    for line in markdown.splitlines():
        if line.startswith("| ") and not line.startswith("| Split") and not line.startswith("|---"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 9 and parts[0] in ("train", "val", "test"):
                def _pct(val: str) -> float:
                    return float(val.rstrip("%")) if val.endswith("%") else 0.0
                landmark_summary[parts[0]] = {
                    "clips": int(parts[1]),
                    "frames": int(parts[2]),
                    "nose": _pct(parts[3]),
                    "both_shoulders": _pct(parts[4]),
                    "left_hand": _pct(parts[5]),
                    "right_hand": _pct(parts[6]),
                    "either_hand": _pct(parts[7]),
                    "both_hands": _pct(parts[8]),
                }

    return DataReportResponse(
        markdown=markdown,
        split_counts=split_counts,
        landmark_summary=landmark_summary,
    )
