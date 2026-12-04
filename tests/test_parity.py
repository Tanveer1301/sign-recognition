"""Parity test: API predictions on 20 random test clips must match offline eval."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets import build_datasets  # noqa: E402
from src.models import build_model  # noqa: E402
from webapp.app import create_app  # noqa: E402


def test_api_matches_offline_evaluation_on_20_random_test_clips() -> None:
    app = create_app(project_root=PROJECT_ROOT)
    client = TestClient(app)
    registry = app.state.registry
    cfg = registry.cfg

    manifest_df = pd.read_csv(PROJECT_ROOT / cfg["paths"]["manifest_path"], dtype={"clip_id": str})
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    with (PROJECT_ROOT / cfg["paths"]["vocab_path"]).open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    id_to_label = {int(k): v for k, v in vocab["id_to_label"].items()}
    num_classes = len(id_to_label)

    rng = random.Random(42)
    sample_positions = sorted(rng.sample(range(len(test_df)), k=min(20, len(test_df))))
    available_models = [m["name"] for m in registry.list_models() if m["status"] == "available"]
    assert len(available_models) >= 1

    for model_name in available_models:
        _, _, test_ds = build_datasets(model_name, manifest_df, cfg)
        _, ckpt_meta = registry.get_model(model_name)

        offline_cfg = json.loads(json.dumps(cfg))
        if model_name in offline_cfg.get("models", {}):
            offline_cfg["models"][model_name]["pretrained"] = False

        ckpt = torch.load(ckpt_meta.path, map_location=registry.device, weights_only=False)
        offline_model = build_model(model_name, num_classes=num_classes, cfg=offline_cfg)
        offline_model.load_state_dict(ckpt["model_state_dict"])
        offline_model.to(registry.device)
        offline_model.eval()

        for pos in sample_positions:
            clip_id = str(test_df.iloc[pos]["clip_id"])
            x, _ = test_ds[pos]
            with torch.no_grad():
                logits = offline_model(x.unsqueeze(0).to(registry.device))
                probs = torch.softmax(logits, dim=1).squeeze(0)
                top_probs, top_ids = torch.topk(probs, k=5)

            offline_top5 = [
                (id_to_label[int(cid)], float(p))
                for cid, p in zip(top_ids.cpu().tolist(), top_probs.cpu().tolist())
            ]

            res = client.post("/api/predict", data={"models": model_name, "clip_id": clip_id})
            assert res.status_code == 200
            api_top5 = [
                (item["gloss"], float(item["confidence"]))
                for item in res.json()["predictions"][0]["top5"]
            ]

            assert [g for g, _ in api_top5] == [g for g, _ in offline_top5], (
                f"Top-5 gloss mismatch for {model_name} clip {clip_id}: "
                f"API={api_top5} vs Offline={offline_top5}"
            )
            for (g_api, p_api), (g_off, p_off) in zip(api_top5, offline_top5):
                assert abs(p_api - p_off) < 1e-4, (
                    f"Confidence mismatch for {model_name} clip {clip_id} ({g_api}): "
                    f"API={p_api} vs Offline={p_off}"
                )
