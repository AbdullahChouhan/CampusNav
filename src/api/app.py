"""FastAPI inference, navigation, monitoring, and web UI server for CampusNav."""

from __future__ import annotations

import io
import os
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.api.model_loader import OnnxLocationClassifier
from src.monitoring.drift import DriftMonitor, compute_image_stats, trigger_github_retrain
from src.navigation.floorplan import render_route_base64
from src.navigation.graph import CampusNavigator

START_TIME = time.time()

# Prometheus metrics
REQUEST_COUNT = Counter(
    "campusnav_requests_total",
    "Total API requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "campusnav_request_latency_seconds",
    "Inference and navigation request latency in seconds",
    ["endpoint"],
)
PREDICTED_CLASS_COUNT = Counter(
    "campusnav_predicted_class_total",
    "Predicted indoor location class counts",
    ["location_class"],
)
CONFIDENCE_HIST = Histogram(
    "campusnav_prediction_confidence",
    "Top-1 prediction confidence distribution",
    buckets=(0.2, 0.4, 0.55, 0.7, 0.85, 0.95, 1.0),
)
DRIFT_PSI_GAUGE = Gauge(
    "campusnav_prediction_drift_psi",
    "Current Population Stability Index (PSI) of live predictions vs training distribution",
)
BRIGHTNESS_Z_GAUGE = Gauge(
    "campusnav_brightness_drift_zscore",
    "Current image brightness shift z-score vs training reference",
)


def create_app(classifier: Any | None = None) -> FastAPI:
    app = FastAPI(
        title="CampusNav Indoor Localization & Navigation API",
        version="2.0.0",
        description="Production FastAPI + ONNX Runtime inference, F-Block Dijkstra routing, and drift monitoring.",
    )

    navigator = CampusNavigator(os.getenv("NAVIGATION_GRAPH_PATH", "configs/navigation_graph.yaml"))
    monitor = DriftMonitor(
        reference_path=os.getenv("REFERENCE_STATS_PATH", "configs/reference_stats.json"),
        log_path=os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl"),
    )

    state: dict[str, Any] = {
        "classifier": classifier,
        "load_error": None,
        "loading": False,
    }
    load_lock = threading.Lock()

    def get_classifier() -> OnnxLocationClassifier:
        if state["classifier"] is not None:
            return state["classifier"]
        with load_lock:
            if state["classifier"] is None:
                state["loading"] = True
                try:
                    state["classifier"] = OnnxLocationClassifier(
                        onnx_path=os.getenv("ONNX_MODEL_PATH", "models/resnet18_main.onnx"),
                        meta_path=os.getenv("MODEL_META_PATH", "models/model_meta.json"),
                    )
                    state["load_error"] = None
                except Exception as exc:
                    state["load_error"] = str(exc)
                    raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}")
                finally:
                    state["loading"] = False
        return state["classifier"]

    @app.on_event("startup")
    def _warmup() -> None:
        if state["classifier"] is None:
            def _bg_load() -> None:
                try:
                    get_classifier()
                except Exception:
                    pass

            threading.Thread(target=_bg_load, daemon=True).start()

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        html_path = Path(__file__).parent / "static" / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        clf = state["classifier"]
        return {
            "status": "ok" if clf is not None else ("loading" if state["loading"] else "degraded"),
            "model_loaded": clf is not None,
            "model_name": clf.meta.get("model_name", "CampusNav-ResNet18") if clf else None,
            "model_source": clf.source if clf else None,
            "model_version": clf.model_version if clf else None,
            "num_classes": len(clf.classes) if clf else 0,
            "load_error": state["load_error"],
            "uptime_sec": round(time.time() - START_TIME, 2),
        }

    @app.get("/locations")
    def locations() -> dict[str, Any]:
        return navigator.get_directory()

    @app.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        floor_hint: str | None = Form(default=None),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            raw = await file.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            REQUEST_COUNT.labels(endpoint="/predict", status="400").inc()
            raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}")

        clf = get_classifier()
        result = clf.predict(img, top_k=3)
        img_stats = compute_image_stats(img)

        resolved_node, candidate_floors = navigator.resolve_prediction_to_node(
            result["predicted_class"], floor_hint=floor_hint or None
        )
        node_meta = navigator.node_info[resolved_node]

        total_sec = time.perf_counter() - t0
        REQUEST_COUNT.labels(endpoint="/predict", status="200").inc()
        REQUEST_LATENCY.labels(endpoint="/predict").observe(total_sec)
        PREDICTED_CLASS_COUNT.labels(location_class=result["predicted_class"]).inc()
        CONFIDENCE_HIST.observe(result["confidence"])

        monitor.record(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            latency_ms=result["latency_ms"],
            image_stats=img_stats,
            endpoint="/predict",
        )
        drift_snap = monitor.summary()
        DRIFT_PSI_GAUGE.set(drift_snap["prediction_psi"])
        BRIGHTNESS_Z_GAUGE.set(drift_snap["brightness_zscore"])

        return {
            **result,
            "resolved_node": resolved_node,
            "resolved_label": node_meta["label"],
            "resolved_floor": node_meta["floor"],
            "candidate_floors": candidate_floors,
            "needs_floor_confirmation": len(candidate_floors) > 1 and not floor_hint,
        }

    @app.post("/navigate")
    async def navigate(
        end_floor: str = Form(...),
        end_room: str = Form(...),
        start_floor: str | None = Form(default=None),
        start_room: str | None = Form(default=None),
        file: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        prediction_info: dict[str, Any] | None = None

        if file is not None and file.filename:
            try:
                raw = await file.read()
                img = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as exc:
                REQUEST_COUNT.labels(endpoint="/navigate", status="400").inc()
                raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}")

            clf = get_classifier()
            pred = clf.predict(img, top_k=3)
            img_stats = compute_image_stats(img)
            start_node, candidate_floors = navigator.resolve_prediction_to_node(
                pred["predicted_class"], floor_hint=start_floor or None
            )
            start_display = navigator.node_info[start_node]["label"]
            prediction_info = {
                **pred,
                "candidate_floors": candidate_floors,
                "needs_floor_confirmation": len(candidate_floors) > 1 and not start_floor,
            }

            PREDICTED_CLASS_COUNT.labels(location_class=pred["predicted_class"]).inc()
            CONFIDENCE_HIST.observe(pred["confidence"])
            monitor.record(
                predicted_class=pred["predicted_class"],
                confidence=pred["confidence"],
                latency_ms=pred["latency_ms"],
                image_stats=img_stats,
                endpoint="/navigate",
            )
            drift_snap = monitor.summary()
            DRIFT_PSI_GAUGE.set(drift_snap["prediction_psi"])
            BRIGHTNESS_Z_GAUGE.set(drift_snap["brightness_zscore"])
        else:
            if not start_floor or not start_room:
                REQUEST_COUNT.labels(endpoint="/navigate", status="400").inc()
                raise HTTPException(
                    status_code=400,
                    detail="Provide either a hallway photo or both start_floor and start_room.",
                )
            try:
                start_node = navigator.resolve_room(start_floor, start_room)
                start_display = start_room
            except ValueError as exc:
                REQUEST_COUNT.labels(endpoint="/navigate", status="400").inc()
                raise HTTPException(status_code=400, detail=str(exc))

        try:
            end_node = navigator.resolve_room(end_floor, end_room)
        except ValueError as exc:
            REQUEST_COUNT.labels(endpoint="/navigate", status="400").inc()
            raise HTTPException(status_code=400, detail=str(exc))

        route = navigator.shortest_path(start_node, end_node)
        route_image_uri = render_route_base64(
            navigator, route, start_label=start_display, end_label=end_room
        )

        REQUEST_COUNT.labels(endpoint="/navigate", status="200").inc()
        REQUEST_LATENCY.labels(endpoint="/navigate").observe(time.perf_counter() - t0)

        return {
            "prediction": prediction_info,
            "start_display": start_display,
            "end_display": end_room,
            "route": route,
            "floorplan_image": route_image_uri,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/monitoring/summary")
    def monitoring_summary() -> dict[str, Any]:
        return monitor.summary()

    @app.post("/monitoring/trigger-retrain")
    def monitoring_trigger_retrain(force: bool = True) -> dict[str, Any]:
        summary = monitor.summary()
        if not force and not summary["drift_detected"]:
            return {
                "triggered": False,
                "mode": "skipped",
                "message": "No drift detected; skipping retraining trigger.",
                "summary": summary,
            }
        reason = "; ".join(summary["drift_reasons"]) if summary["drift_reasons"] else "manual_trigger"
        result = trigger_github_retrain(reason=reason)
        return {**result, "drift_detected": summary["drift_detected"]}

    return app


app = create_app()
