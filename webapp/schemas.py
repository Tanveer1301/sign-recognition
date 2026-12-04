"""Pydantic response and request schemas for the local FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: str
    code: str = "error"


class PipelineStageStatus(BaseModel):
    id: str
    title_key: str
    status: Literal["done", "in_progress", "not_started"]
    detail: str
    route: Optional[str] = None
    planned_api: Optional[str] = None
    stub: bool = False


class EnvironmentInfo(BaseModel):
    os: str
    chip: str
    python: str
    device: str
    torch: str
    torchvision: str
    mediapipe: str
    fastapi: str
    uvicorn: str
    landmarks_version: str


class StatusResponse(BaseModel):
    project_root: str
    landmarks_version: str
    dataset_name: str
    num_classes: int
    total_clips: int
    stages: List[PipelineStageStatus]
    environment: EnvironmentInfo
    license_note: str


class ModelInfo(BaseModel):
    name: str
    display_name: str
    modality: Literal["pose", "video"]
    status: Literal["available", "unavailable"]
    reason: Optional[str] = None
    selected_seed: Optional[int] = None
    available_seeds: List[int] = Field(default_factory=list)
    best_val_top1: Optional[float] = None
    epochs_run: Optional[int] = None
    max_epochs: int = 30
    params_M: Optional[float] = None
    landmarks_version: str


class ModelsResponse(BaseModel):
    landmarks_version: str
    device: str
    models: List[ModelInfo]


class GlossSummary(BaseModel):
    class_id: int
    gloss: str
    train: int
    val: int
    test: int
    total: int


class GlossesResponse(BaseModel):
    total_glosses: int
    glosses: List[GlossSummary]


class ClipSummary(BaseModel):
    clip_id: str
    gloss: str
    class_id: int
    split: str
    num_raw_frames: int


class ClipsResponse(BaseModel):
    total: int
    clips: List[ClipSummary]


class ClipFramesResponse(BaseModel):
    clip_id: str
    gloss: str
    split: str
    num_frames: int
    frame_urls: List[str]


class HandDetectionStats(BaseModel):
    nose_rate: float
    both_shoulders_rate: float
    left_hand_rate: float
    right_hand_rate: float
    either_hand_rate: float
    both_hands_rate: float


class ClipLandmarksResponse(BaseModel):
    clip_id: str
    gloss: str
    split: str
    landmarks_version: str
    num_frames: int
    num_keypoints: int
    pose_connections: List[List[int]]
    hand_connections: List[List[int]]
    landmarks_raw: List[List[List[float]]]
    detection: HandDetectionStats


class DataReportResponse(BaseModel):
    markdown: str
    split_counts: Dict[str, int]
    landmark_summary: Dict[str, Any]


class SummaryRow(BaseModel):
    model: str
    top1: float
    top5: float
    macro_f1: float
    params_M: float
    model_size_MB: float
    latency_ms: float
    train_time_min: float
    sec_per_epoch: float
    epochs_run: int
    seed: int
    device: str
    landmarks_version: str = "v1"


class AggregatedSummaryRow(BaseModel):
    model: str
    landmarks_version: str
    seeds: List[int]
    top1_mean: float
    top1_std: float
    top5_mean: float
    top5_std: float
    macro_f1_mean: float
    macro_f1_std: float
    params_M: float
    model_size_MB: float
    latency_ms_mean: float
    train_time_min_mean: float
    sec_per_epoch_mean: float
    epochs_run: int
    device: str


class MissingResultInfo(BaseModel):
    model: str
    status: str
    reason: str


class ResultsSummaryResponse(BaseModel):
    available_versions: List[str]
    raw_rows: List[SummaryRow]
    aggregated: List[AggregatedSummaryRow]
    missing_models: List[MissingResultInfo]
    version_comparison: Dict[str, List[AggregatedSummaryRow]] = Field(default_factory=dict)


class PerClassRow(BaseModel):
    class_id: int
    gloss: str
    support: int
    accuracy: float
    precision: float
    recall: float
    f1: float


class PerClassResponse(BaseModel):
    model: str
    seed: Optional[int] = None
    available_models: List[str]
    rows: List[PerClassRow]


class ReportsResponse(BaseModel):
    comparison_md: str
    data_report_md: str
    artifacts: List[str]


class TopKPrediction(BaseModel):
    gloss: str
    class_id: int
    confidence: float


class ModelPredictionResult(BaseModel):
    model: str
    selected_seed: int
    best_val_top1: Optional[float] = None
    epochs_run: Optional[int] = None
    latency_ms: float
    top5: List[TopKPrediction]


class PredictResponse(BaseModel):
    input_source: Literal["dataset_clip", "video_upload", "webcam_frames"]
    clip_id: Optional[str] = None
    ground_truth_gloss: Optional[str] = None
    landmarks_version: str
    num_frames_sampled: int
    frames_data_urls: List[str]
    landmarks_raw: List[List[List[float]]]
    pose_connections: List[List[int]]
    hand_connections: List[List[int]]
    detection: HandDetectionStats
    predictions: List[ModelPredictionResult]
    warnings: List[str]
    saved_upload_path: Optional[str] = None


class StubStageResponse(BaseModel):
    stage: str
    status: Literal["not_started"] = "not_started"
    description: str
    planned_routes: List[str]
