"""Stub router for Stage 3: Sentence Builder (gloss sequence -> LLM -> response gloss)."""

from __future__ import annotations

from fastapi import APIRouter

from webapp.schemas import StubStageResponse

IS_STUB = True

router = APIRouter(prefix="/api/sentence", tags=["sentence_builder (stub)"])


@router.get("/status", response_model=StubStageResponse)
def sentence_builder_status() -> StubStageResponse:
    """Report stub metadata for the future Sentence Builder stage."""
    return StubStageResponse(
        stage="sentence_builder",
        status="not_started",
        description=(
            "Planned stage: aggregate continuous gloss sequences and convert/respond via a "
            "local Ollama LLM."
        ),
        planned_routes=[
            "POST /api/sentence/gloss-sequence",
            "POST /api/sentence/generate",
        ],
    )
