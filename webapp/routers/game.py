"""Stub router for Stage 5: Interactive Sign Practice Game."""

from __future__ import annotations

from fastapi import APIRouter

from webapp.schemas import StubStageResponse

IS_STUB = True

router = APIRouter(prefix="/api/game", tags=["game (stub)"])


@router.get("/status", response_model=StubStageResponse)
def game_status() -> StubStageResponse:
    """Report stub metadata for the future Game stage."""
    return StubStageResponse(
        stage="game",
        status="not_started",
        description=(
            "Planned stage: interactive sign practice challenges with live webcam feedback "
            "and score tracking."
        ),
        planned_routes=[
            "GET /api/game/challenge",
            "POST /api/game/attempt",
        ],
    )
