"""FastAPI application factory for the local sign-recognition web app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from webapp.registry import ModelRegistry
from webapp.routers import (
    animation,
    dataset,
    game,
    models,
    predict,
    results,
    sentence_builder,
    status,
)

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_app(
    project_root: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    root = Path(project_root or DEFAULT_PROJECT_ROOT).resolve()
    app = FastAPI(
        title="Sign Language Recognition Local App",
        description=(
            "Local Next.js + FastAPI interface for WLASL100/BdSL data exploration, "
            "benchmark results, and live inference."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Local-only CORS by default; extendable via CORS_ORIGINS for Vercel frontend -> remote backend
    extra_origins = [
        o.strip()
        for o in os.environ.get("CORS_ORIGINS", "").split(",")
        if o.strip()
    ]
    allow_origins = [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        *extra_origins,
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.state.registry = ModelRegistry(project_root=root, config_path=config_path)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc.detail), "code": f"http_{exc.status_code}"},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc), "code": "internal_error"},
        )

    # Register API routers first so they always take precedence over static files
    app.include_router(status.router)
    app.include_router(models.router)
    app.include_router(dataset.router)
    app.include_router(results.router)
    app.include_router(predict.router)
    app.include_router(sentence_builder.router)
    app.include_router(animation.router)
    app.include_router(game.router)

    # Serve Next.js static export (`webapp/frontend/out`) when built
    next_out = root / "webapp" / "frontend" / "out"
    if next_out.is_dir():
        app.mount("/", StaticFiles(directory=str(next_out), html=True), name="nextjs-ui")

    return app


app = create_app()
