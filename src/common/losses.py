"""Configurable PyTorch objectives, with the existing defaults preserved.

The regression Transformer predicts *standardized* Ratings. Accordingly,
Huber's delta is expressed in normalized target units, not Rating points.
"""
from __future__ import annotations

import math
from collections.abc import Mapping


REGRESSION_LOSSES = frozenset({"mse", "mae", "huber"})
CLASSIFICATION_LOSSES = frozenset({"cross_entropy", "focal"})


def loss_spec(cfg, *, default: str) -> dict:
    """Normalize a loss string or YAML mapping; reject invalid parameters early."""
    raw = cfg.get("loss", default)
    if isinstance(raw, str):
        spec = {"name": raw}
    elif isinstance(raw, Mapping):
        spec = dict(raw)
    else:
        raise ValueError("loss must be a name or a mapping with a 'name' field")
    name = spec.get("name")
    if not isinstance(name, str) or not name or not name.isidentifier():
        raise ValueError("loss.name must be a simple name")
    if name == "huber":
        if set(spec) - {"name", "delta"}:
            raise ValueError(f"Unsupported Huber parameters: {set(spec) - {'name', 'delta'}}")
        delta = spec.get("delta", 1.0)
        if isinstance(delta, bool) or not isinstance(delta, (float, int)) or not math.isfinite(delta) or delta <= 0:
            raise ValueError("loss.delta must be a finite positive number")
        spec["delta"] = float(delta)
    elif name == "focal":
        if set(spec) - {"name", "gamma"}:
            raise ValueError(f"Unsupported focal parameters: {set(spec) - {'name', 'gamma'}}")
        gamma = spec.get("gamma", 2.0)
        if isinstance(gamma, bool) or not isinstance(gamma, (float, int)) or not math.isfinite(gamma) or gamma < 0:
            raise ValueError("loss.gamma must be finite and >= 0")
        spec["gamma"] = float(gamma)
    elif set(spec) != {"name"}:
        raise ValueError(f"Loss {name!r} does not accept extra parameters")
    return spec


def regression_loss(cfg):
    """Create a PyTorch loss callable; import torch only for training."""
    from torch import nn

    spec = loss_spec(cfg, default="mse")
    name = spec["name"]
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        return nn.HuberLoss(delta=spec["delta"])
    raise ValueError(f"Unsupported regression loss {name!r}: expected {sorted(REGRESSION_LOSSES)}")


def classification_loss(cfg, *, weight=None):
    """Return CE or focal loss for class-index targets with optional class weights.

    Focal loss is mean(weight[target] * (1-p_t)**gamma * -log(p_t)).
    This differs from PyTorch weighted CrossEntropyLoss's weight-normalized
    mean. The default CE path retains the original PyTorch behavior exactly.
    """
    from torch import nn
    import torch.nn.functional as F

    spec = loss_spec(cfg, default="cross_entropy")
    if spec["name"] == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weight)
    if spec["name"] != "focal":
        raise ValueError(f"Unsupported classification loss {spec['name']!r}: expected {sorted(CLASSIFICATION_LOSSES)}")
    gamma = spec["gamma"]

    class FocalLoss(nn.Module):
        def __init__(self):
            super().__init__()
            if weight is not None:
                self.register_buffer("class_weight", weight.detach().clone())
            else:
                self.class_weight = None

        def forward(self, logits, target):
            logp = F.log_softmax(logits, dim=-1)
            log_pt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
            # Stable for near-certain predictions and fractional gamma.
            error_prob = (-log_pt.expm1()).clamp_min(log_pt.new_tensor(1e-30))
            losses = -(error_prob ** gamma) * log_pt
            if self.class_weight is not None:
                losses = losses * self.class_weight[target]
            return losses.mean()

    return FocalLoss()
