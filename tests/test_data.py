"""Tests for configuration, face blurring, and nested video path resolution."""

from pathlib import Path
import numpy as np
from skimage import data as skdata
import yaml

from src.data.extract_frames import anonymize_faces, load_face_detector, resolve_video_path


def test_locations_config():
    with open("configs/locations.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["building"] == "F"
    assert set(cfg["floors"]) >= {"G", "F1", "F2", "F3"}
    assert len(cfg["locations"]) >= 6
    for loc in cfg["locations"]:
        assert loc.startswith("f_")


def test_face_blurring_pipeline():
    detector = load_face_detector()
    sample_img = skdata.astronaut()
    blurred = anonymize_faces(sample_img, detector)
    assert blurred.shape == sample_img.shape
    assert not np.array_equal(blurred, sample_img)


def test_nested_video_path_resolution(tmp_path):
    nested = tmp_path / "f_block" / "3rd_floor" / "evening"
    nested.mkdir(parents=True)
    dummy_vid = nested / "loop1.mp4"
    dummy_vid.write_bytes(b"fake")

    assert resolve_video_path(tmp_path, "f_block/3rd_floor/evening/loop1.mp4") == dummy_vid
    assert resolve_video_path(tmp_path, "loop1.mp4") == dummy_vid
    assert Path("data/raw_videos/f_block/3rd_floor/evening.dvc").exists()
