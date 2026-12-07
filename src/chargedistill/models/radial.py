"""Chebyshev radial basis with a smooth cutoff."""
from __future__ import annotations

import torch
import torch.nn as nn


class ChebyshevRadialBasis(nn.Module):
    """Chebyshev polynomial radial basis multiplied by a (1 - (r/r_max)^2)^2 cutoff."""

    def __init__(self, n_basis: int = 8, r_max: float = 6.0):
        super().__init__()
        self.n_basis = n_basis
        self.r_max = r_max

    def cutoff_fn(self, r: torch.Tensor) -> torch.Tensor:
        x = r / self.r_max
        return torch.where(r < self.r_max, (1 - x ** 2) ** 2, torch.zeros_like(r))

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        x = 2.0 * r / self.r_max - 1.0
        x = torch.clamp(x, -1.0, 1.0)
        basis = [torch.ones_like(x), x]
        for _ in range(2, self.n_basis):
            basis.append(2 * x * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1) * self.cutoff_fn(r).unsqueeze(-1)
