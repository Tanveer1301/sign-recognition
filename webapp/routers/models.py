"""Model availability and metadata endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from webapp.schemas import ModelInfo, ModelsResponse

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models", response_model=ModelsResponse)
def list_models(request: Request) -> ModelsResponse:
    """List registered models, checkpoint availability, best-val seeds, and reasons."""
    registry = request.app.state.registry
    raw = registry.list_models()
    return ModelsResponse(
        landmarks_version=registry.landmarks_version,
        device=str(registry.device),
        models=[ModelInfo(**item) for item in raw],
    )
