"""ONNX Runtime model loader with automatic DagsHub MLflow Registry fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image


class OnnxLocationClassifier:
    """Lightweight CPU inference wrapper using ONNX Runtime (~100 MB RAM)."""

    def __init__(
        self,
        onnx_path: str | Path = "models/resnet18_main.onnx",
        meta_path: str | Path = "models/model_meta.json",
    ):
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path)
        self.source = "local"
        self.model_version = "local"
        self.session = None
        self.meta: dict[str, Any] = {}

        if not (self.onnx_path.exists() and self.meta_path.exists()):
            self._download_from_mlflow()

        self._load_session()

    def _download_from_mlflow(self) -> None:
        """Fetch latest Staging ONNX bundle from DagsHub MLflow Model Registry."""
        import mlflow
        from mlflow.tracking import MlflowClient

        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            "https://dagshub.com/AbdullahChouhan/CampusNav.mlflow",
        )
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        model_name = os.getenv("MLFLOW_ONNX_MODEL_NAME", "CampusNav-ResNet18-ONNX")

        try:
            mv = client.get_model_version_by_alias(model_name, "staging")
        except Exception:
            versions = client.search_model_versions(f"name='{model_name}'")
            if not versions:
                raise FileNotFoundError(
                    f"Neither local ONNX weights ({self.onnx_path}) nor MLflow model '{model_name}' found."
                )
            mv = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]

        self.onnx_path.parent.mkdir(parents=True, exist_ok=True)
        local_dir = Path(
            mlflow.artifacts.download_artifacts(
                run_id=mv.run_id,
                artifact_path="onnx_bundle",
                dst_path=str(self.onnx_path.parent / "_mlflow_cache"),
            )
        )
        downloaded_onnx = local_dir / "resnet18_main.onnx"
        downloaded_meta = local_dir / "model_meta.json"
        if downloaded_onnx.exists():
            self.onnx_path.write_bytes(downloaded_onnx.read_bytes())
        if downloaded_meta.exists():
            self.meta_path.write_bytes(downloaded_meta.read_bytes())

        self.source = f"mlflow:{model_name}"
        self.model_version = f"v{mv.version}"

    def _load_session(self) -> None:
        import onnxruntime as ort

        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = self.meta["classes"]
        self.img_size: tuple[int, int] = tuple(self.meta["img_size"])
        self.mean = np.array(self.meta["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(self.meta["std"], dtype=np.float32).reshape(3, 1, 1)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "2"))
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, img: Image.Image) -> np.ndarray:
        rgb = img.convert("RGB").resize((self.img_size[1], self.img_size[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        norm = (chw - self.mean) / self.std
        return np.expand_dims(norm, axis=0)

    def predict(self, img: Image.Image, top_k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        tensor = self.preprocess(img)
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        logits = logits - np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        order = np.argsort(probs)[::-1][:top_k]
        top_preds = [
            {"location": self.classes[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in order
        ]
        return {
            "predicted_class": top_preds[0]["location"],
            "confidence": top_preds[0]["confidence"],
            "top_k": top_preds,
            "latency_ms": round(latency_ms, 2),
        }
