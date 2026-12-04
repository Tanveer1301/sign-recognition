"""Smoke, security, and graceful-degradation tests for the FastAPI backend."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(project_root=PROJECT_ROOT))


def test_overview_and_models_endpoints(client: TestClient) -> None:
    st = client.get("/api/status")
    assert st.status_code == 200
    sdata = st.json()
    assert sdata["landmarks_version"] == "v1"
    assert sdata["num_classes"] == 100
    assert sdata["total_clips"] == 2035
    assert len(sdata["stages"]) == 6

    md = client.get("/api/models")
    assert md.status_code == 200
    mdata = md.json()
    by_name = {m["name"]: m for m in mdata["models"]}
    assert by_name["spoter"]["status"] == "available"
    assert by_name["video3d"]["status"] == "unavailable"
    assert by_name["videomae"]["status"] == "unavailable"


def test_dataset_explorer_endpoints(client: TestClient) -> None:
    gl = client.get("/api/glosses?q=acc")
    assert gl.status_code == 200
    assert any(g["gloss"] == "accident" for g in gl.json()["glosses"])

    cl = client.get("/api/clips?gloss=accident&split=test")
    assert cl.status_code == 200
    clips = cl.json()["clips"]
    assert len(clips) >= 1
    cid = clips[0]["clip_id"]

    fr = client.get(f"/api/clip/{cid}/frames")
    assert fr.status_code == 200
    assert fr.json()["num_frames"] == 16

    img = client.get(f"/api/clip/{cid}/frame/0")
    assert img.status_code == 200
    assert img.headers["content-type"].startswith("image/jpeg")

    lm = client.get(f"/api/clip/{cid}/landmarks")
    assert lm.status_code == 200
    lm_data = lm.json()
    assert lm_data["num_frames"] == 16
    assert lm_data["num_keypoints"] == 49
    assert len(lm_data["landmarks_raw"]) == 16

    rep = client.get("/api/data/report")
    assert rep.status_code == 200
    assert "WLASL100" in rep.json()["markdown"]


def test_results_endpoints(client: TestClient) -> None:
    summ = client.get("/api/results/summary")
    assert summ.status_code == 200
    sdata = summ.json()
    assert len(sdata["raw_rows"]) >= 3
    assert any(m["model"] == "video3d" and m["status"] == "not trained yet" for m in sdata["missing_models"])

    pc = client.get("/api/results/per_class?model=spoter")
    assert pc.status_code == 200
    rows = pc.json()["rows"]
    assert len(rows) == 100
    # Verify worst-first F1 sort order
    f1s = [r["f1"] for r in rows]
    assert f1s == sorted(f1s)

    reps = client.get("/api/results/reports")
    assert reps.status_code == 200
    assert "confusion_matrix_spoter.png" in reps.json()["artifacts"]

    art = client.get("/api/results/artifact/confusion_matrix_spoter.png")
    assert art.status_code == 200
    assert art.headers["content-type"].startswith("image/png")


def test_stub_and_docs_endpoints(client: TestClient) -> None:
    for route in ("/api/sentence/status", "/api/animation/status", "/api/game/status"):
        res = client.get(route)
        assert res.status_code == 200
        assert res.json()["status"] == "not_started"

    docs = client.get("/docs")
    assert docs.status_code == 200


def test_path_traversal_protection(client: TestClient) -> None:
    for bad_id in ("..%2F..%2Fetc%2Fpasswd", "../secret", "bad/id", "bad.id"):
        r1 = client.get(f"/api/clip/{bad_id}/frames")
        assert r1.status_code in (400, 404)
        r2 = client.get(f"/api/clip/{bad_id}/landmarks")
        assert r2.status_code in (400, 404)

    bad_art = client.get("/api/results/artifact/..%2Fconfigs%2Fdefault.yaml")
    assert bad_art.status_code in (400, 404)
    bad_art2 = client.get("/api/results/artifact/secret.txt")
    assert bad_art2.status_code == 400


def test_predict_validation_and_dataset_clip(client: TestClient) -> None:
    # Reject invalid upload extension
    bad_upload = client.post(
        "/api/predict",
        data={"models": "spoter"},
        files={"video": ("evil.exe", b"notavideo", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400
    assert "detail" in bad_upload.json()

    # Reject unavailable model
    bad_model = client.post(
        "/api/predict",
        data={"models": "video3d", "clip_id": "00625"},
    )
    assert bad_model.status_code == 400

    # Valid dataset clip prediction
    ok = client.post("/api/predict", data={"models": "spoter", "clip_id": "00625"})
    assert ok.status_code == 200
    body = ok.json()
    assert len(body["predictions"]) == 1
    assert len(body["predictions"][0]["top5"]) == 5


def test_missing_results_files_handled_gracefully(tmp_path: Path) -> None:
    # Copy only configs/default.yaml into an empty temporary project directory
    (tmp_path / "configs").mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "configs" / "default.yaml", tmp_path / "configs" / "default.yaml")
    (tmp_path / "data").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "checkpoints").mkdir()

    empty_client = TestClient(create_app(project_root=tmp_path, config_path=tmp_path / "configs" / "default.yaml"))
    st = empty_client.get("/api/status")
    assert st.status_code == 200
    assert st.json()["stages"][0]["status"] == "not_started"

    summ = empty_client.get("/api/results/summary")
    assert summ.status_code == 200
    assert summ.json()["raw_rows"] == []
    assert len(summ.json()["missing_models"]) >= 3

    pc = empty_client.get("/api/results/per_class?model=spoter")
    assert pc.status_code == 404
    assert "detail" in pc.json()


def test_public_demo_mode_blocks_raw_dataset_images(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "1")
    res = client.get("/api/clip/00625/frame/0")
    assert res.status_code == 403
    assert "C-UDA" in res.json()["detail"]
