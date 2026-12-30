"""Low-capacity attentive and linear frozen-feature probes."""

import torch
from torch import nn
from torch.nn import functional as F


class AttentionProbe(nn.Module):
    def __init__(self, dim, groups, width):
        super().__init__()
        self.project = nn.Linear(dim, width)
        self.position = nn.Parameter(torch.zeros(groups, width))
        self.status = nn.Embedding(2, width)
        self.query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.query, std=width**-0.5)
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                        nn.GELU(), nn.Linear(width, 1))

    def forward(self, features, missing, valid):
        tokens = F.gelu(self.project(features) + self.position + self.status(missing.long()))
        weight = (tokens @ self.query).masked_fill(~valid, -torch.inf).softmax(dim=1)
        return self.classifier((tokens * weight[..., None]).sum(dim=1)).squeeze(-1)


class LinearProbe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.classifier = nn.Linear(dim, 1)

    def forward(self, features, missing, valid):
        summary = (features * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return self.classifier(summary).squeeze(-1)


def recover_linear(features, missing):
    """Fill missing group positions from their nearest observed latent vectors."""
    groups = features.shape[1]
    positions = torch.arange(groups, device=features.device).expand(len(features), -1)
    previous = torch.where(missing, -1, positions).cummax(dim=1).values
    following = torch.where(missing, groups, positions).flip(1).cummin(dim=1).values.flip(1)
    previous = torch.where(previous < 0, following, previous)
    following = torch.where(following == groups, previous, following)
    a = features.gather(1, previous[..., None].expand_as(features))
    b = features.gather(1, following[..., None].expand_as(features))
    fraction = (positions - previous) / (following - previous).clamp_min(1)
    filled = a + (b - a) * fraction[..., None]
    return torch.where(missing[..., None], F.normalize(filled, dim=-1), features)