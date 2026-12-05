"""Validate extracted frames, labels, duplicates, and class/recording coverage."""

import hashlib
import json
from pathlib import Path
import pandas as pd
from PIL import Image
import yaml


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["data"]
    with open("configs/locations.yaml", "r", encoding="utf-8") as f:
        valid_locations = set(yaml.safe_load(f)["locations"])

    manifest_path = Path(params["manifest_csv"])
    df = pd.read_csv(manifest_path)

    errors = []
    warnings = []
    if df[["image_path", "location_label", "recording_id"]].isnull().any().any():
        errors.append("Manifest contains null values.")

    invalid_labels = set(df["location_label"]) - valid_locations
    if invalid_labels:
        errors.append(f"Invalid labels found: {sorted(invalid_labels)}")

    hashes = {}
    duplicate_count = 0
    for img_path_str in df["image_path"]:
        img_path = Path(img_path_str)
        if not img_path.exists():
            errors.append(f"Missing image file: {img_path}")
            continue
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as exc:
            errors.append(f"Corrupt image {img_path}: {exc}")
            continue

        digest = file_md5(img_path)
        if digest in hashes:
            duplicate_count += 1
        else:
            hashes[digest] = img_path_str

    min_frames = int(params.get("min_frames_per_class", 10))
    min_rec = int(params.get("min_recordings_per_class", 1))
    class_counts = df["location_label"].value_counts().to_dict()
    rec_per_class = df.groupby("location_label")["recording_id"].nunique().to_dict()
    low_recording_classes = []

    for loc in sorted(valid_locations):
        n_frames = class_counts.get(loc, 0)
        n_recs = rec_per_class.get(loc, 0)
        if n_recs < min_rec:
            errors.append(f"Class '{loc}' has {n_recs} recordings (min required: {min_rec}).")
        if n_frames < min_frames:
            errors.append(f"Class '{loc}' has {n_frames} frames (min required: {min_frames}).")
        elif n_recs < 3:
            low_recording_classes.append(loc)
            warnings.append(
                f"Class '{loc}' has {n_recs} recording(s) ({n_frames} frames); "
                "will use guard-banded temporal-block fallback in split_data."
            )

    report = {
        "total_images": int(len(df)),
        "total_classes": int(len(valid_locations)),
        "duplicate_images": duplicate_count,
        "class_counts": class_counts,
        "recordings_per_class": rec_per_class,
        "low_recording_classes": low_recording_classes,
        "warnings": warnings,
        "errors": errors,
        "passed": len(errors) == 0,
    }

    report_path = Path("reports/metrics/validation_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not report["passed"]:
        raise ValueError(f"Data validation failed: {errors}")

    print(
        f"Validation passed ({len(df)} images, {len(valid_locations)} classes, "
        f"{len(low_recording_classes)} temporal-fallback classes). Report saved to {report_path}"
    )


if __name__ == "__main__":
    main()
