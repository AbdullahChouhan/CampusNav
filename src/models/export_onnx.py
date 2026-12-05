"""Export trained ResNet-18 checkpoint to ONNX and compute reference drift statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml
import mlflow

from src.models.train_resnet import build_resnet18
from src.tracking.mlflow_utils import configure_mlflow, assign_stage_or_alias


def compute_image_stats(img: Image.Image) -> dict[str, float]:
    """Compute lightweight brightness, contrast, and edge-sharpness statistics for drift tracking."""
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness = float(np.mean(gx ** 2) + np.mean(gy ** 2))
    return {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "sharpness": sharpness,
    }


def export_checkpoint_to_onnx(
    ckpt_path: Path = Path("models/resnet18_main.pth"),
    onnx_path: Path = Path("models/resnet18_main.onnx"),
    meta_path: Path = Path("models/model_meta.json"),
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_to_idx: dict[str, int] = ckpt["class_to_idx"]
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    classes = [idx_to_class[i] for i in range(len(idx_to_class))]
    img_size = list(ckpt["img_size"])
    dropout = float(ckpt.get("dropout", 0.0))

    model = build_resnet18(num_classes=len(classes), pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, img_size[0], img_size[1], dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )

    meta = {
        "model_name": "CampusNav-ResNet18",
        "classes": classes,
        "img_size": img_size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported ONNX model ({onnx_path.stat().st_size / (1024*1024):.1f} MB) -> {onnx_path}")
    return meta


def build_reference_stats(
    train_csv: Path = Path("data/splits/train.csv"),
    out_path: Path = Path("configs/reference_stats.json"),
) -> dict:
    df = pd.read_csv(train_csv)
    counts = df["location_label"].value_counts().sort_index()
    total = int(len(df))
    class_dist = {k: float(v / total) for k, v in counts.items()}

    brightness, contrast, sharpness = [], [], []
    for p in df["image_path"]:
        with Image.open(p) as im:
            st = compute_image_stats(im)
            brightness.append(st["brightness"])
            contrast.append(st["contrast"])
            sharpness.append(st["sharpness"])

    ref = {
        "reference_samples": total,
        "class_distribution": class_dist,
        "image_stats": {
            "brightness_mean": float(np.mean(brightness)),
            "brightness_std": float(np.std(brightness) + 1e-6),
            "contrast_mean": float(np.mean(contrast)),
            "contrast_std": float(np.std(contrast) + 1e-6),
            "sharpness_mean": float(np.mean(sharpness)),
            "sharpness_std": float(np.std(sharpness) + 1e-6),
        },
        "thresholds": {
            "psi_drift_alert": 0.25,
            "min_mean_confidence": 0.55,
            "brightness_zscore_alert": 2.5,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    print(f"Saved reference drift stats ({total} train images) -> {out_path}")
    return ref


def upload_onnx_to_mlflow(onnx_path: Path, meta_path: Path) -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        mlflow_cfg = yaml.safe_load(f)["mlflow"]

    client = configure_mlflow(mlflow_cfg["experiment_name"])
    model_name = f"{mlflow_cfg['registered_model_name']}-ONNX"
    try:
        client.create_registered_model(model_name)
    except Exception:
        pass

    with mlflow.start_run(run_name="export_onnx_staging") as run:
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx_bundle")
        mlflow.log_artifact(str(meta_path), artifact_path="onnx_bundle")
        source = f"{run.info.artifact_uri}/onnx_bundle"
        mv = client.create_model_version(
            name=model_name,
            source=source,
            run_id=run.info.run_id,
            description="Production ONNX bundle (resnet18_main.onnx + model_meta.json)",
        )
        assign_stage_or_alias(client, model_name, mv.version, stage="Staging")
        print(f"Registered {model_name} v{mv.version} -> Staging")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true", help="Upload ONNX bundle to MLflow Staging")
    args = parser.parse_args()

    onnx_path = Path("models/resnet18_main.onnx")
    meta_path = Path("models/model_meta.json")
    export_checkpoint_to_onnx(onnx_path=onnx_path, meta_path=meta_path)
    build_reference_stats()
    if args.register:
        upload_onnx_to_mlflow(onnx_path, meta_path)


if __name__ == "__main__":
    main()
