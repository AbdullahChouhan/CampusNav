"""Tests for FastAPI inference, navigation, Prometheus metrics, and drift endpoints."""

import io
from fastapi.testclient import TestClient
from PIL import Image

from src.api.app import create_app


class DummyClassifier:
    source = "unit-test"
    model_version = "v-test"
    classes = [
        "f_g_cafe",
        "f_g_lobby",
        "f_f1_east_corridor",
        "f_f23_west_corridor",
        "f_north_stairwell",
    ]
    meta = {"model_name": "CampusNav-ResNet18-Test"}

    def predict(self, img: Image.Image, top_k: int = 3):
        return {
            "predicted_class": "f_g_cafe",
            "confidence": 0.91,
            "top_k": [
                {"location": "f_g_cafe", "confidence": 0.91},
                {"location": "f_g_lobby", "confidence": 0.06},
                {"location": "f_north_stairwell", "confidence": 0.03},
            ][:top_k],
            "latency_ms": 12.5,
        }


def _make_dummy_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(120, 140, 160)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health_and_locations(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "preds.jsonl"))
    client = TestClient(create_app(classifier=DummyClassifier()))

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

    r_loc = client.get("/locations")
    assert r_loc.status_code == 200
    assert "F3" in r_loc.json()["rooms"]


def test_predict_navigate_and_monitoring(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "preds.jsonl"))
    client = TestClient(create_app(classifier=DummyClassifier()))

    # 1. /predict with image upload
    r_pred = client.post(
        "/predict",
        files={"file": ("hallway.jpg", _make_dummy_jpeg(), "image/jpeg")},
    )
    assert r_pred.status_code == 200
    assert r_pred.json()["predicted_class"] == "f_g_cafe"
    assert r_pred.json()["resolved_node"] == "f_g_cafe"

    # 2. /navigate with manual dropdown start (no photo)
    r_nav_manual = client.post(
        "/navigate",
        data={
            "start_floor": "G",
            "start_room": "Cafe",
            "end_floor": "F1",
            "end_room": "HOD Office",
        },
    )
    assert r_nav_manual.status_code == 200
    assert r_nav_manual.json()["route"]["path"] == ["f_g_cafe", "f_g_lobby", "f_f1_south_junction"]
    assert r_nav_manual.json()["floorplan_image"].startswith("data:image/png;base64,")

    # 3. /navigate with photo start
    r_nav_photo = client.post(
        "/navigate",
        data={"end_floor": "F3", "end_room": "Lab 15"},
        files={"file": ("cafe.jpg", _make_dummy_jpeg(), "image/jpeg")},
    )
    assert r_nav_photo.status_code == 200
    assert r_nav_photo.json()["prediction"]["predicted_class"] == "f_g_cafe"

    # 4. /metrics and /monitoring/summary
    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "campusnav_requests_total" in r_metrics.text

    r_mon = client.get("/monitoring/summary")
    assert r_mon.status_code == 200
    assert r_mon.json()["total_logged_predictions"] >= 2

    # 5. /monitoring/trigger-retrain (dry-run mode without token)
    r_ret = client.post("/monitoring/trigger-retrain?force=true")
    assert r_ret.status_code == 200
    assert "mode" in r_ret.json()
