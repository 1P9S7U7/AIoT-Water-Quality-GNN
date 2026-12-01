"""Spatio-temporal models for weekly water-quality forecasting."""
from __future__ import annotations

import torch
from torch import nn


class GraphConv(nn.Module):
    """One graph-convolution step with symmetric normalized adjacency."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError("adj must be a square [N, N] matrix")
        # The processed adjacency already contains self-loops. Do not add a
        # second identity matrix here; normalize the supplied graph exactly once.
        a = adj.to(device=x.device, dtype=x.dtype)
        degree = a.sum(dim=1).clamp_min(1e-12)
        inv_sqrt = degree.rsqrt()
        normalized = inv_sqrt[:, None] * a * inv_sqrt[None, :]
        aggregated = torch.einsum("ij,btjf->btif", normalized, x)
        return torch.relu(self.linear(aggregated))


class STGNN(nn.Module):
    def __init__(self, features: int = 4, hidden: int = 32, horizon: int = 1):
        super().__init__()
        self.gcn = GraphConv(features, hidden)
        # Preserve the station-local signal alongside spatial aggregation.
        # This residual path prevents graph mixing from erasing local dynamics.
        self.gru = nn.GRU(features + hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, features * horizon)
        self.horizon = horizon

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        z = self.gcn(x, adj)
        b, t, n, h = z.shape
        z = torch.cat([x, z], dim=-1)
        z = z.permute(0, 2, 1, 3).reshape(b * n, t, self.gru.input_size)
        out, _ = self.gru(z)
        y = self.head(out[:, -1]).reshape(b, n, self.horizon, -1)
        return y[:, :, -1]


class GRUBaseline(nn.Module):
    """Temporal-only baseline with an independent sequence per station."""

    def __init__(self, features: int = 4, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, x: torch.Tensor, adj=None) -> torch.Tensor:
        b, t, n, f = x.shape
        z = x.permute(0, 2, 1, 3).reshape(b * n, t, f)
        out, _ = self.gru(z)
        return self.head(out[:, -1]).reshape(b, n, f)
