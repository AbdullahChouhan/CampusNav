"""Live prediction logging, data/prediction drift tracking (PSI & z-score), and retraining hook."""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any
from urllib import request as urllib_request
from urllib.error import URLError

import numpy as np
from PIL import Image


def compute_image_stats(img: Image.Image) -> dict[str, float]:
    """Compute brightness, contrast, and sharpness features for incoming images."""
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness = float(np.mean(gx ** 2) + np.mean(gy ** 2))
    return {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "sharpness": sharpness,
    }


def compute_psi(expected: dict[str, float], actual_counts: Counter, eps: float = 1e-4) -> float:
    """Compute Population Stability Index (PSI) between training and live class distributions."""
    total = sum(actual_counts.values())
    if total == 0:
        return 0.0
    psi = 0.0
    for cls, exp_p in expected.items():
        act_p = max(actual_counts.get(cls, 0) / total, eps)
        e_p = max(exp_p, eps)
        psi += (act_p - e_p) * float(np.log(act_p / e_p))
    return float(max(0.0, psi))


class DriftMonitor:
    """Tracks live prediction logs, latency, confidence, and drift against training reference stats."""

    def __init__(
        self,
        reference_path: str | Path = "configs/reference_stats.json",
        log_path: str | Path = "logs/predictions.jsonl",
        window_size: int = 500,
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.window: deque[dict[str, Any]] = deque(maxlen=window_size)

        ref_file = Path(reference_path)
        if ref_file.exists():
            self.reference = json.loads(ref_file.read_text(encoding="utf-8"))
        else:
            self.reference = {
                "reference_samples": 0,
                "class_distribution": {},
                "image_stats": {
                    "brightness_mean": 0.5,
                    "brightness_std": 0.2,
                    "contrast_mean": 0.2,
                    "contrast_std": 0.1,
                    "sharpness_mean": 0.005,
                    "sharpness_std": 0.005,
                },
                "thresholds": {
                    "psi_drift_alert": 0.25,
                    "min_mean_confidence": 0.55,
                    "brightness_zscore_alert": 2.5,
                },
            }

        # Hydrate recent events if log file exists
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines()[-window_size:]:
                try:
                    self.window.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    def record(
        self,
        predicted_class: str,
        confidence: float,
        latency_ms: float,
        image_stats: dict[str, float],
        endpoint: str = "/predict",
    ) -> dict[str, Any]:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "predicted_class": predicted_class,
            "confidence": round(float(confidence), 4),
            "latency_ms": round(float(latency_ms), 2),
            "brightness": round(float(image_stats["brightness"]), 4),
            "contrast": round(float(image_stats["contrast"]), 4),
            "sharpness": round(float(image_stats["sharpness"]), 6),
        }
        self.window.append(event)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return event

    def summary(self) -> dict[str, Any]:
        n = len(self.window)
        ref_dist = self.reference.get("class_distribution", {})
        ref_img = self.reference.get("image_stats", {})
        thresholds = self.reference.get("thresholds", {})

        if n == 0:
            return {
                "total_logged_predictions": 0,
                "mean_latency_ms": 0.0,
                "mean_confidence": 0.0,
                "prediction_psi": 0.0,
                "brightness_zscore": 0.0,
                "drift_detected": False,
                "drift_reasons": [],
                "live_class_counts": {},
                "reference_class_distribution": ref_dist,
                "recent_predictions": [],
            }

        counts = Counter(e["predicted_class"] for e in self.window)
        mean_lat = float(np.mean([e["latency_ms"] for e in self.window]))
        mean_conf = float(np.mean([e["confidence"] for e in self.window]))
        mean_bright = float(np.mean([e["brightness"] for e in self.window]))

        psi = compute_psi(ref_dist, counts)
        b_mean = float(ref_img.get("brightness_mean", 0.5))
        b_std = float(ref_img.get("brightness_std", 0.2))
        bright_z = abs(mean_bright - b_mean) / max(b_std, 1e-6)

        reasons: list[str] = []
        if n >= 10 and psi > float(thresholds.get("psi_drift_alert", 0.25)):
            reasons.append(f"Prediction PSI ({psi:.3f}) exceeded threshold ({thresholds.get('psi_drift_alert', 0.25)})")
        if n >= 5 and mean_conf < float(thresholds.get("min_mean_confidence", 0.55)):
            reasons.append(f"Mean confidence ({mean_conf:.3f}) dropped below {thresholds.get('min_mean_confidence', 0.55)}")
        if n >= 5 and bright_z > float(thresholds.get("brightness_zscore_alert", 2.5)):
            reasons.append(f"Image brightness shift z-score ({bright_z:.2f}) exceeded {thresholds.get('brightness_zscore_alert', 2.5)}")

        return {
            "total_logged_predictions": n,
            "mean_latency_ms": round(mean_lat, 2),
            "mean_confidence": round(mean_conf, 4),
            "prediction_psi": round(psi, 4),
            "brightness_zscore": round(bright_z, 3),
            "drift_detected": len(reasons) > 0,
            "drift_reasons": reasons,
            "live_class_counts": dict(counts),
            "reference_class_distribution": ref_dist,
            "recent_predictions": list(self.window)[-10:][::-1],
        }


def trigger_github_retrain(reason: str = "manual_or_drift_trigger") -> dict[str, Any]:
    """Trigger the GitHub Actions `retrain.yml` workflow via repository_dispatch / workflow_dispatch."""
    token = os.getenv("GITHUB_RETRAIN_TOKEN") or os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPO", "AbdullahChouhan/CampusNav")

    if not token:
        return {
            "triggered": False,
            "mode": "dry_run",
            "repo": repo,
            "reason": reason,
            "message": (
                "Retraining hook verified in dry-run mode (set GITHUB_RETRAIN_TOKEN env var "
                "to dispatch .github/workflows/retrain.yml live)."
            ),
        }

    url = f"https://api.github.com/repos/{repo}/actions/workflows/retrain.yml/dispatches"
    payload = json.dumps({"ref": "main", "inputs": {"reason": reason}}).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "CampusNav-DriftMonitor",
        },
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=10) as resp:
            return {
                "triggered": resp.status in (200, 201, 204),
                "mode": "live",
                "http_status": resp.status,
                "repo": repo,
                "reason": reason,
                "message": "Dispatched GitHub Actions retraining workflow (retrain.yml).",
            }
    except URLError as exc:
        return {
            "triggered": False,
            "mode": "error",
            "repo": repo,
            "reason": reason,
            "message": f"Failed to dispatch retraining workflow: {exc}",
        }
