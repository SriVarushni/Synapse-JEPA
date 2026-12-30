"""Fold-local conditioning and deterministic full-batch logistic fitting."""

import torch
from torch import nn
from torch.nn import functional as F


def conditioning(features, observed):
    pool = features[observed].double()
    if not len(pool):
        raise ValueError("Cannot fit conditioning without clean or observed training slots")
    mean = pool.mean(dim=0)
    scale = pool.std(dim=0, correction=0).clamp_min(1e-6)
    return mean.to(features), scale.to(features)


def transform(features, observed, stats=None):
    if stats is not None:
        mean, scale = stats
        features = (features - mean) / scale
    normalized = F.normalize(features, dim=-1)
    return torch.where(observed[..., None], normalized, 0)


def masked_mean(features, visible):
    if not visible.any(dim=-1).all():
        raise ValueError("A probe input must contain some visible features")
    return (features * visible[..., None]).sum(dim=-2) / visible.sum(dim=-1, keepdim=True)


def fit_logistic(x, labels, C, *, device="cpu"):
    """Fit with full-batch L-BFGS and an unpenalized intercept."""
    x, labels = x.detach().to(device).double(), labels.detach().to(device).double()
    positives = labels.sum()
    negatives = len(labels) - positives
    if not (positives > 0 and negatives > 0):
        raise ValueError("Both classes are required")
    coefficient = nn.Parameter(torch.zeros(x.shape[-1], dtype=x.dtype, device=x.device))
    intercept = nn.Parameter(torch.zeros((), dtype=x.dtype, device=x.device))
    weights = torch.where(labels > 0.5, len(labels)/(2*positives), len(labels)/(2*negatives))
    optimizer = torch.optim.LBFGS([coefficient, intercept], max_iter=250, tolerance_grad=1e-9,
                                 tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (weights * F.binary_cross_entropy_with_logits(x @ coefficient + intercept, labels,
                                                             reduction="none")).sum()
        loss = loss + coefficient.square().sum() / (2 * C)
        loss.backward()
        return loss

    optimizer.step(closure)
    return coefficient.detach().cpu(), intercept.detach().cpu()
