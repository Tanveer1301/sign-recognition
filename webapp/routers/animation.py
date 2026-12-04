"""Stub router for Stage 4: Skeleton Animation Player."""

from __future__ import annotations

from fastapi import APIRouter

from webapp.schemas import StubStageResponse

IS_STUB = True

router = APIRouter(prefix="/api/animation", tags=["animation (stub)"])


@router.get("/status", response_model=StubStageResponse)
def animation_status() -> StubStageResponse:
    """Report stub metadata for the future Animation stage."""
    return StubStageResponse(
        stage="animation",
        status="not_started",
        description=(
            "Planned stage: stitch and interpolate data/landmarks_raw gloss sequences into "
            "a smooth HTML5 canvas skeleton animation."
        ),
        planned_routes=[
            "POST /api/animation/sequence",
            "GET /api/animation/gloss/{gloss}",
        ],
    )
