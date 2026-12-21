import pytest
import torch

from neurovision.config import load_config
from neurovision.kaggle import hardware
from neurovision.models.losses import objective
from neurovision.models.unet3d import build


def test_full_topology_cpu_gradient():
    """Exercise all production layers with a small synthetic spatial input."""
    cfg = load_config("configs/full.yaml")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    net = build(cfg)
    image = torch.randn(1, 4, 32, 32, 32)
    logits = net(image)
    assert logits.shape == (1, 3, 32, 32, 32)
    loss = objective(logits, torch.zeros_like(logits))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_gpu_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        hardware()
