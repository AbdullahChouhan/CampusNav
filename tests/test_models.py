"""Tests for model definitions."""

import torch

from src.models.train_resnet import build_resnet18


def test_resnet18_head_shape():
    model = build_resnet18(num_classes=6, pretrained=False, dropout=0.3)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 6)
