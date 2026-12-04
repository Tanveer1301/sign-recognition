"""Evaluation results endpoints reading strictly from results/*.csv and markdown files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from webapp.registry import MODEL_SPECS
from webapp.schemas import (
    AggregatedSummaryRow,
    MissingResultInfo,
    PerClassResponse,
    PerClassRow,
    ReportsResponse,
    ResultsSummaryResponse,
    SummaryRow,
)

router = APIRouter(prefix="/api/results", tags=["results"])

SAFE_ARTIFACT_RE = re.compile(r"^[A-Za-z0-9_.-]+\.png$")


def _read_summary_csv(csv_path: Path, version_tag: str) -> List[SummaryRow]:
    if not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path)
    rows: List[SummaryRow] = []
    for _, r in df.iterrows():
        rows.append(
            SummaryRow(
                model=str(r["model"]),
                top1=float(r["top1"]),
                top5=float(r["top5"]),
                macro_f1=float(r["macro_f1"]),
                params_M=float(r["params_M"]),
                model_size_MB=float(r["model_size_MB"]),
                latency_ms=float(r["latency_ms"]),
                train_time_min=float(r["train_time_min"]),
                sec_per_epoch=float(r["sec_per_epoch"]),
                epochs_run=int(r["epochs_run"]),
                seed=int(r["seed"]),
                device=str(r["device"]),
                landmarks_version=str(r.get("landmarks_version", version_tag)),
            )
        )
    return rows


def _aggregate_rows(rows: List[SummaryRow]) -> List[AggregatedSummaryRow]:
    grouped: Dict[tuple, List[SummaryRow]] = {}
    for row in rows:
        grouped.setdefault((row.model, row.landmarks_version), []).append(row)

    out: List[AggregatedSummaryRow] = []
    for (model, ver), grp in grouped.items():
        top1s = np.array([g.top1 for g in grp], dtype=np.float64)
        top5s = np.array([g.top5 for g in grp], dtype=np.float64)
        f1s = np.array([g.macro_f1 for g in grp], dtype=np.float64)
        lats = np.array([g.latency_ms for g in grp], dtype=np.float64)
        ttimes = np.array([g.train_time_min for g in grp], dtype=np.float64)
        spe = np.array([g.sec_per_epoch for g in grp], dtype=np.float64)
        ddof = 1 if len(grp) > 1 else 0
        out.append(
            AggregatedSummaryRow(
                model=model,
                landmarks_version=ver,
                seeds=[g.seed for g in grp],
                top1_mean=float(top1s.mean()),
                top1_std=float(top1s.std(ddof=ddof)),
                top5_mean=float(top5s.mean()),
                top5_std=float(top5s.std(ddof=ddof)),
                macro_f1_mean=float(f1s.mean()),
                macro_f1_std=float(f1s.std(ddof=ddof)),
                params_M=grp[0].params_M,
                model_size_MB=grp[0].model_size_MB,
                latency_ms_mean=float(lats.mean()),
                train_time_min_mean=float(ttimes.mean()),
                sec_per_epoch_mean=float(spe.mean()),
                epochs_run=max(g.epochs_run for g in grp),
                device=grp[0].device,
            )
        )
    return out


@router.get("/summary", response_model=ResultsSummaryResponse)
def get_results_summary(request: Request) -> ResultsSummaryResponse:
    """Read summary.csv (and optional v2 summary if present) without altering numbers."""
    registry = request.app.state.registry
    results_dir = registry.project_root / registry.cfg["paths"]["results_dir"]
    active_ver = registry.landmarks_version

    raw_rows = _read_summary_csv(results_dir / "summary.csv", active_ver)
    version_sources: Dict[str, List[SummaryRow]] = {}
    if raw_rows:
        version_sources[active_ver] = raw_rows

    # Check if secondary landmark version results exist (e.g. results/v2/summary.csv or results/v1/summary.csv)
    for ver in ("v1", "v2"):
        cand = results_dir / ver / "summary.csv"
        alt = results_dir / f"summary_{ver}.csv"
        ver_rows = _read_summary_csv(cand if cand.is_file() else alt, ver)
        if ver_rows and ver not in version_sources:
            version_sources[ver] = ver_rows
            raw_rows.extend(ver_rows)

    aggregated = _aggregate_rows(raw_rows)
    version_comparison = {
        ver: _aggregate_rows(vrows) for ver, vrows in sorted(version_sources.items())
    }

    present_models = {r.model for r in raw_rows}
    model_infos = {m["name"]: m for m in registry.list_models()}
    missing: List[MissingResultInfo] = []
    for name, spec in MODEL_SPECS.items():
        if name not in present_models:
            info = model_infos.get(name, {})
            if name == "mobilenetv2_gru" and info.get("status") == "available":
                reason = (
                    f"Not evaluated yet ({info.get('epochs_run', 0)}/{info.get('max_epochs', 30)} "
                    "epochs checkpoint saved; ~1.75h estimated full run on M2)."
                )
            else:
                reason = info.get("reason") or spec.unavailable_hint
            missing.append(
                MissingResultInfo(
                    model=name,
                    status="not trained yet",
                    reason=reason,
                )
            )

    return ResultsSummaryResponse(
        available_versions=sorted(version_sources.keys()) or [active_ver],
        raw_rows=raw_rows,
        aggregated=aggregated,
        missing_models=missing,
        version_comparison=version_comparison,
    )


@router.get("/per_class", response_model=PerClassResponse)
def get_per_class_results(
    request: Request,
    model: str = Query(default="spoter"),
    seed: Optional[int] = Query(default=None),
) -> PerClassResponse:
    """Return per_class_<model>.csv sorted ascending by F1 (worst classes first)."""
    registry = request.app.state.registry
    results_dir = registry.project_root / registry.cfg["paths"]["results_dir"]
    safe_model = re.sub(r"[^a-zA-Z0-9_-]", "", model.lower())

    available_models = sorted(
        {
            p.stem.replace("per_class_", "").split("_seed")[0]
            for p in results_dir.glob("per_class_*.csv")
        }
        if results_dir.is_dir()
        else set()
    )

    if seed is not None:
        csv_path = results_dir / f"per_class_{safe_model}_seed{seed}.csv"
    else:
        csv_path = results_dir / f"per_class_{safe_model}.csv"
        if not csv_path.is_file():
            matches = sorted(results_dir.glob(f"per_class_{safe_model}_seed*.csv"))
            if matches:
                csv_path = matches[0]

    if not csv_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Per-class results for model '{safe_model}' not found yet.",
        )

    df = pd.read_csv(csv_path).sort_values(["f1", "accuracy", "gloss"], ascending=[True, True, True])
    rows = [
        PerClassRow(
            class_id=int(r["class_id"]),
            gloss=str(r["gloss"]),
            support=int(r["support"]),
            accuracy=float(r["accuracy"]),
            precision=float(r["precision"]),
            recall=float(r["recall"]),
            f1=float(r["f1"]),
        )
        for _, r in df.iterrows()
    ]
    return PerClassResponse(
        model=safe_model,
        seed=seed,
        available_models=available_models,
        rows=rows,
    )


@router.get("/reports", response_model=ReportsResponse)
def get_reports(request: Request) -> ReportsResponse:
    """Return comparison.md, data_report.md, and list of PNG plot artifacts."""
    registry = request.app.state.registry
    results_dir = registry.project_root / registry.cfg["paths"]["results_dir"]
    comp_path = results_dir / "comparison.md"
    data_path = results_dir / "data_report.md"

    artifacts = (
        sorted(p.name for p in results_dir.glob("*.png"))
        if results_dir.is_dir()
        else []
    )
    return ReportsResponse(
        comparison_md=comp_path.read_text(encoding="utf-8") if comp_path.is_file() else "",
        data_report_md=data_path.read_text(encoding="utf-8") if data_path.is_file() else "",
        artifacts=artifacts,
    )


@router.get("/artifact/{filename}")
def get_result_artifact(filename: str, request: Request) -> FileResponse:
    """Serve PNG plots from results/ safely with path-traversal protection."""
    if not SAFE_ARTIFACT_RE.match(filename) or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")

    registry = request.app.state.registry
    results_dir = (registry.project_root / registry.cfg["paths"]["results_dir"]).resolve()
    target = (results_dir / filename).resolve()
    if not target.is_relative_to(results_dir):
        raise HTTPException(status_code=403, detail="Access denied.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact '{filename}' not found.")
    return FileResponse(target, media_type="image/png")
