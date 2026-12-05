"""Tests for model definitions and drift metric calculations."""

from collections import Counter
import pytest

from src.monitoring.drift import compute_psi


def test_resnet18_head_shape():
    torch = pytest.importorskip("torch")
    from src.models.train_resnet import build_resnet18

    model = build_resnet18(num_classes=12, pretrained=False, dropout=0.3)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 12)


def test_psi_drift_computation():
    ref = {"a": 0.5, "b": 0.5}
    identical = Counter({"a": 50, "b": 50})
    shifted = Counter({"a": 95, "b": 5})
    assert compute_psi(ref, identical) < 0.01
    assert compute_psi(ref, shifted) > 0.25
